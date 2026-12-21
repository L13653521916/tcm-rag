import json
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy.orm import Session

from app.core.database import LongTermMemory, Message
from app.config import get_settings


@dataclass
class ShortTermTurn:
    question: str
    answer: str
    importance: float
    entities: list[str] = field(default_factory=list)
    round_idx: int = 0


class LayeredMemory:
    """短期：滑动窗口 + 摘要；长期：BGE 相似度 + importance + NLI 冲突检测。"""

    def __init__(self, db: Session):
        self.db = db
        self.settings = get_settings()
        self.short_term: dict[str, deque[ShortTermTurn]] = {}
        self.window_size = 6
        self.importance_threshold = 0.55
        self.decay_rate = 0.85

    def _get_window(self, session_id: str) -> deque[ShortTermTurn]:
        if session_id not in self.short_term:
            self.short_term[session_id] = deque(maxlen=self.window_size)
        return self.short_term[session_id]

    def _decayed_importance(self, turn: ShortTermTurn, current_round: int) -> float:
        delta = current_round - turn.round_idx
        return turn.importance * (self.decay_rate ** max(delta, 0))

    def _embed(self, text: str) -> np.ndarray:
        from app.core.embedding import EmbeddingService

        return EmbeddingService().embed([text])[0]

    def _nli_conflict(self, new_text: str, old_text: str) -> bool:
        """简易冲突检测：双向关键词否定 + 嵌入差异。"""
        neg_pairs = [("宜", "忌"), ("用", "禁用"), ("温", "寒"), ("虚", "实")]
        for a, b in neg_pairs:
            if (a in new_text and b in old_text) or (b in new_text and a in old_text):
                return True
        try:
            v1 = self._embed(new_text)
            v2 = self._embed(old_text)
            sim = float(v1 @ v2)
            if sim < 0.35:
                return True
        except Exception:
            pass
        return False

    def get_context(self, session_id: str, question: str) -> str:
        window = self._get_window(session_id)
        current_round = len(window)
        parts: list[str] = []

        for turn in window:
            imp = self._decayed_importance(turn, current_round)
            if imp < 0.15:
                continue
            ent = "、".join(turn.entities) if turn.entities else "无"
            parts.append(f"Q: {turn.question}\nA: {turn.answer}\n[importance={imp:.2f}, 实体={ent}]")

        long_terms = self.db.query(LongTermMemory).filter(LongTermMemory.session_id == session_id).all()
        if long_terms and question:
            q_vec = self._embed(question)
            scored = []
            for mem in long_terms:
                vec = np.array(json.loads(mem.embedding_json), dtype=np.float32)
                sim = float(q_vec @ vec)
                scored.append((sim * mem.importance, mem.content))
            scored.sort(reverse=True)
            for score, content in scored[:3]:
                parts.append(f"[长期记忆 score={score:.2f}] {content}")

        if not parts:
            return "（无历史记忆）"
        if len("\n".join(parts)) > 2000:
            return "\n".join(parts[:3]) + "\n...（较早对话已压缩）"
        return "\n".join(parts)

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        importance: float,
        entities: list[str],
    ) -> None:
        window = self._get_window(session_id)
        turn = ShortTermTurn(
            question=question,
            answer=answer,
            importance=importance,
            entities=entities,
            round_idx=len(window),
        )
        window.append(turn)

        self.db.add(
            Message(session_id=session_id, role="user", content=question, trace_json="{}")
        )
        self.db.add(
            Message(session_id=session_id, role="assistant", content=answer, trace_json="{}")
        )
        self.db.commit()

        if importance >= self.importance_threshold:
            summary = f"问：{question} 答：{answer}"
            existing = self.db.query(LongTermMemory).filter(LongTermMemory.session_id == session_id).all()
            for mem in existing:
                if self._nli_conflict(summary, mem.content):
                    return
            vec = self._embed(summary)
            self.db.add(
                LongTermMemory(
                    session_id=session_id,
                    content=summary,
                    importance=importance,
                    embedding_json=json.dumps(vec.tolist()),
                )
            )
            self.db.commit()
