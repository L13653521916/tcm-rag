from __future__ import annotations

import json
import logging
from statistics import mean
from typing import Any

import ragas
from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_precision, context_recall, faithfulness

from app.config import EVAL_DIR, get_settings
from app.core.llm import chat_completion
from app.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

RAGAS_METRICS = [faithfulness, context_precision, context_recall]
METRIC_NAMES = ["faithfulness", "context_precision", "context_recall"]


def _build_ragas_llm() -> LangchainLLMWrapper:
    settings = get_settings()
    if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
        raise ValueError("请先在 backend/.env 中配置有效的 LLM_API_KEY")
    llm = ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.llm_api_key,
        openai_api_base=settings.llm_api_base,
        temperature=0,
        request_timeout=180,
        max_retries=2,
    )
    return LangchainLLMWrapper(llm)


def _generate_answer(question: str, contexts: list[str]) -> str:
    if not contexts:
        return "未检索到相关上下文，无法回答。"
    context = "\n\n".join(contexts)
    return chat_completion(
        [
            {"role": "system", "content": "你是中医问答评估助手。仅根据给定上下文简洁回答，不要编造。"},
            {"role": "user", "content": f"问题：{question}\n\n上下文：\n{context}"},
        ],
        temperature=0.1,
    )


def _prepare_samples(items: list[dict], retriever: HybridRetriever) -> tuple[dict[str, list], list[dict]]:
    settings = get_settings()
    questions: list[str] = []
    answers: list[str] = []
    contexts_list: list[list[str]] = []
    ground_truths: list[str] = []
    meta: list[dict] = []

    total = len(items)
    for idx, item in enumerate(items, start=1):
        logger.info("RAGAS 准备样本 %s/%s (%s)", idx, total, item.get("id"))
        question = item["question"]
        retrieved = retriever.search(question, top_k=settings.top_k_rerank)
        contexts = [r.content for r in retrieved]
        answer = _generate_answer(question, contexts)

        questions.append(question)
        answers.append(answer)
        contexts_list.append(contexts if contexts else [""])
        ground_truths.append(item["ground_truth"])
        meta.append(
            {
                "id": item.get("id"),
                "category": item.get("category"),
                "expected_doc": item.get("expected_doc", ""),
                "retrieved_doc_ids": [r.doc_id for r in retrieved],
                "answer": answer,
            }
        )

    payload = {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    }
    return payload, meta


def _aggregate_scores(result) -> dict[str, float]:
    scores: dict[str, float] = {}
    score_map = getattr(result, "_scores_dict", None) or {}

    if score_map:
        source = score_map
    elif isinstance(result.scores, list):
        source = {
            name: [row.get(name) for row in result.scores if isinstance(row, dict) and row.get(name) is not None]
            for name in METRIC_NAMES
        }
    else:
        source = result.scores if isinstance(result.scores, dict) else {}

    for name in METRIC_NAMES:
        values = source.get(name, [])
        numeric = [float(v) for v in values if v is not None]
        scores[name] = round(mean(numeric), 4) if numeric else 0.0
    return scores


def _per_sample_rows(result, meta: list[dict], ground_truths: list[str]) -> list[dict]:
    df = result.to_pandas()
    rows: list[dict] = []
    for idx, row in df.iterrows():
        sample = {
            "id": meta[idx]["id"],
            "category": meta[idx].get("category"),
            "question": row.get("user_input", ""),
            "answer": meta[idx]["answer"],
            "ground_truth": ground_truths[idx],
            "expected_doc": meta[idx]["expected_doc"],
            "retrieved_doc_ids": meta[idx]["retrieved_doc_ids"],
        }
        for name in METRIC_NAMES:
            value = row.get(name)
            sample[name] = round(float(value), 4) if value is not None else None
        rows.append(sample)
    return rows


def run_ragas_evaluation(limit: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    test_path = EVAL_DIR / "test_set.json"
    if not test_path.exists():
        raise FileNotFoundError(f"测试集不存在: {test_path}")

    all_items = json.loads(test_path.read_text(encoding="utf-8"))
    sample_limit = settings.eval_sample_limit if limit is None else limit
    items = all_items if sample_limit <= 0 else all_items[:sample_limit]

    if not items:
        raise ValueError("测试集为空或未选择评估样本")

    retriever = HybridRetriever()
    if not retriever.load():
        raise RuntimeError("检索索引未构建，请先运行 build_index")

    payload, meta = _prepare_samples(items, retriever)
    dataset = Dataset.from_dict(payload)

    logger.info("开始 RAGAS 评估，样本数=%s", len(items))
    ragas_llm = _build_ragas_llm()
    result = evaluate(dataset, metrics=RAGAS_METRICS, llm=ragas_llm)

    aggregated = _aggregate_scores(result)
    per_sample = _per_sample_rows(result, meta, payload["ground_truth"])

    report: dict[str, Any] = {
        "engine": "ragas",
        "ragas_version": getattr(ragas, "__version__", "unknown"),
        "total": len(items),
        "dataset_total": len(all_items),
        "eval_limit": sample_limit,
        "faithfulness": aggregated["faithfulness"],
        "context_precision": aggregated["context_precision"],
        "context_recall": aggregated["context_recall"],
        "note": (
            f"使用 RAGAS 标准指标；当前评估 {len(items)}/{len(all_items)} 条。"
            "可在 .env 设置 EVAL_SAMPLE_LIMIT=0 评估全部（耗时较长）。"
        ),
        "samples": per_sample[:8],
        "per_sample": per_sample,
    }

    out = EVAL_DIR / "last_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
