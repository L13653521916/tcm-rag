from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.core.llm import chat_completion
from app.memory.layered_memory import LayeredMemory
from app.retrieval.hybrid_retriever import RetrievalResult, get_retriever


TCM_ENTITIES = [
    "桂枝", "麻黄", "芍药", "茯苓", "白术", "甘草", "生姜", "大枣", "黄芪",
    "半夏", "厚朴", "银翘散", "白虎汤", "桂枝汤", "麻黄汤", "苓桂术甘汤",
    "太阳病", "中风", "伤寒", "痰饮", "心悸", "卫分", "气分", "营分", "血分",
]


@dataclass
class AgentTrace:
    thoughts: list[str] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False


SYSTEM_PROMPT = """你是中医领域知识问答助手。你必须基于检索到的证据回答，不得编造。
工作流程（CoT+ReAct）：
1. 分析问题，判断是否需要检索
2. 若需要，给出检索关键词并等待证据
3. 评估证据一致性与充分性
4. 证据不足时明确拒答，不可错误自信
5. 回答必须引用证据来源，格式：[来源: doc_id/section]

可用动作（仅输出 JSON）：
{"action":"search","query":"检索词"}
{"action":"answer","content":"最终回答","confidence":0.0-1.0,"citations":["doc_id/section"]}
{"action":"refuse","reason":"拒答原因"}
"""


class TCMReActAgent:
    def __init__(self, memory: LayeredMemory):
        self.memory = memory
        self.retriever = get_retriever()

    def _extract_entities(self, text: str) -> list[str]:
        return [e for e in TCM_ENTITIES if e in text]

    def _evidence_consistency(self, results: list[RetrievalResult]) -> float:
        if len(results) <= 1:
            return 0.6 if results else 0.0
        try:
            from app.core.embedding import EmbeddingService

            vecs = EmbeddingService().embed([r.content for r in results])
            sims = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    sims.append(float(vecs[i] @ vecs[j]))
            return sum(sims) / len(sims) if sims else 0.5
        except Exception:
            return 0.5

    def _run_search(self, query: str) -> list[RetrievalResult]:
        return self.retriever.search(query)

    def _parse_action(self, text: str) -> dict | None:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None

    def run(self, question: str, session_id: str) -> dict:
        from app.config import get_settings

        settings = get_settings()
        trace = AgentTrace()
        memory_ctx = self.memory.get_context(session_id, question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"对话记忆：\n{memory_ctx}\n\n用户问题：{question}\n\n请先思考，再输出 action JSON。",
            },
        ]

        evidence: list[RetrievalResult] = []
        final_answer = ""
        confidence = 0.0
        refused = False

        for step in range(settings.agent_max_iterations):
            reply = chat_completion(messages, temperature=0.2)
            trace.thoughts.append(reply)
            action = self._parse_action(reply)

            if not action:
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": "请严格输出 JSON action。"})
                continue

            act = action.get("action")
            trace.actions.append(action)

            if act == "search":
                query = action.get("query", question)
                results = self._run_search(query)
                evidence.extend(results)
                obs = "\n\n".join(
                    f"[{i+1}] doc={r.doc_id} section={r.section} score={r.score:.3f}\n{r.content}"
                    for i, r in enumerate(results)
                )
                consistency = self._evidence_consistency(results)
                trace.evidence.append({"query": query, "count": len(results), "consistency": consistency})
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Observation:\n{obs}\n\n证据一致性={consistency:.2f}。若充分请 answer，否则继续 search 或 refuse。",
                    }
                )
                continue

            if act == "refuse":
                refused = True
                final_answer = action.get("reason", "证据不足，无法可靠回答。")
                confidence = 0.0
                break

            if act == "answer":
                final_answer = action.get("content", "")
                confidence = float(action.get("confidence", 0.5))
                citations = action.get("citations", [])
                if confidence < 0.5 or not evidence:
                    refused = True
                    final_answer = "证据不足或置信度过低，建议补充问题或上传更多文献。"
                    confidence = 0.0
                else:
                    if citations:
                        final_answer += "\n\n引用：" + "；".join(citations)
                break

        if not final_answer and not refused:
            if evidence:
                context = "\n".join(r.content for r in evidence[:5])
                final_answer = chat_completion(
                    [
                        {"role": "system", "content": "根据证据简洁回答，附引用。"},
                        {"role": "user", "content": f"问题：{question}\n证据：\n{context}"},
                    ]
                )
                confidence = 0.6
            else:
                final_answer = "未检索到足够证据，无法回答。"
                refused = True

        entities = self._extract_entities(question + final_answer)
        importance = min(1.0, 0.3 + 0.1 * len(entities))
        self.memory.add_turn(session_id, question, final_answer, importance, entities)

        trace.confidence = confidence
        trace.refused = refused

        return {
            "answer": final_answer,
            "confidence": confidence,
            "refused": refused,
            "evidence": [
                {
                    "chunk_id": r.chunk_id,
                    "doc_id": r.doc_id,
                    "section": r.section,
                    "content": r.content,
                    "score": r.score,
                }
                for r in evidence[:10]
            ],
            "trace": {
                "thoughts": trace.thoughts,
                "actions": trace.actions,
                "evidence_checks": trace.evidence,
                "confidence": trace.confidence,
                "refused": trace.refused,
            },
        }
