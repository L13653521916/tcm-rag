from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from app.chunking.semantic_chunker import TextChunk
from app.config import INDEX_DIR, get_settings
from app.core.embedding import EmbeddingService


@dataclass
class RetrievalResult:
    chunk_id: str
    doc_id: str
    content: str
    section: str
    score: float
    source: str = "hybrid"
    metadata: dict | None = None


class HybridRetriever:
    def __init__(self):
        self.settings = get_settings()
        self.embedding_service = EmbeddingService()
        self.chunks: list[TextChunk] = []
        self.faiss_index: faiss.Index | None = None
        self.bm25: BM25Okapi | None = None
        self._reranker = None
        self._reranker_available = True
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

    def _tokenize(self, text: str) -> list[str]:
        return list(jieba.cut_for_search(text))

    def build(self, chunks: list[TextChunk]) -> None:
        self.chunks = chunks
        texts = [c.content for c in chunks]
        vectors = self.embedding_service.embed(texts)
        dim = vectors.shape[1]
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
        index.add(vectors)
        self.faiss_index = index

        corpus = [self._tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(corpus)

        faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
        with open(INDEX_DIR / "chunks.pkl", "wb") as f:
            pickle.dump(chunks, f)
        with open(INDEX_DIR / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)

    def load(self) -> bool:
        index_path = INDEX_DIR / "faiss.index"
        chunks_path = INDEX_DIR / "chunks.pkl"
        bm25_path = INDEX_DIR / "bm25.pkl"
        if not (index_path.exists() and chunks_path.exists() and bm25_path.exists()):
            return False
        self.faiss_index = faiss.read_index(str(index_path))
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        with open(bm25_path, "rb") as f:
            self.bm25 = pickle.load(f)

        probe = self.embedding_service.embed(["维度校验"])
        if probe.shape[1] != self.faiss_index.d:
            raise RuntimeError(
                f"向量维度不一致：索引={self.faiss_index.d}，当前 embedding={probe.shape[1]}。"
                "请重新运行 build_index（前端点「构建索引」）。"
            )
        return True

    def _rerank(self, query: str, candidate_chunks: list[TextChunk], fused_scores: dict[str, float]) -> tuple[list[tuple[TextChunk, float]], bool]:
        """返回 (排序结果, 是否使用了 CrossEncoder 重排)。"""
        if not self.settings.use_reranker or not self._reranker_available:
            return [(c, fused_scores.get(c.chunk_id, 0.0)) for c in candidate_chunks], False

        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder("BAAI/bge-reranker-base")
            pairs = [[query, c.content] for c in candidate_chunks]
            rerank_scores = self._reranker.predict(pairs)
            return list(zip(candidate_chunks, [float(s) for s in rerank_scores])), True
        except Exception:
            self._reranker_available = False
            return [(c, fused_scores.get(c.chunk_id, 0.0)) for c in candidate_chunks], False

    def _rrf_fusion(self, dense_ids: list[int], sparse_ids: list[int], k: int = 60) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_ids):
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank + 1)
        for rank, idx in enumerate(sparse_ids):
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def _ocr_noise_score(self, text: str) -> float:
        if not text:
            return 1.0
        weird = len(re.findall(r"[^\u4e00-\u9fff\w\s，。；：、（）【】《》""''·\-—\n]", text))
        repeat = len(re.findall(r"(.)\1{4,}", text))
        return min(1.0, (weird + repeat * 2) / max(len(text), 1) * 10)

    def _secondary_filter(self, results: list[RetrievalResult], use_rerank_scores: bool) -> list[RetrievalResult]:
        filtered: list[RetrievalResult] = []
        score_threshold = self.settings.rerank_score_threshold if use_rerank_scores else 0.0
        for r in results:
            if len(r.content.strip()) < 20:
                continue
            if self._ocr_noise_score(r.content) > 0.15:
                continue
            if use_rerank_scores and r.score < score_threshold:
                continue
            filtered.append(r)
        return filtered

    def search(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        if not self.faiss_index or not self.bm25 or not self.chunks:
            raise RuntimeError("索引未构建，请先运行 scripts/build_index.py")

        top_k = top_k or self.settings.top_k_recall
        query_vec = self.embedding_service.embed([query])
        _, dense_idx = self.faiss_index.search(query_vec, top_k)
        dense_ids = [int(i) for i in dense_idx[0] if i >= 0]

        sparse_scores = self.bm25.get_scores(self._tokenize(query))
        sparse_ids = np.argsort(sparse_scores)[::-1][:top_k].tolist()

        fused = self._rrf_fusion(dense_ids, sparse_ids)[:top_k]
        fused_score_map = {self.chunks[i].chunk_id: score for i, score in fused}
        candidate_chunks = [self.chunks[i] for i, _ in fused]

        ranked, used_reranker = self._rerank(query, candidate_chunks, fused_score_map)
        ranked = sorted(ranked, key=lambda x: x[1], reverse=True)
        ranked = ranked[: self.settings.top_k_rerank]

        results = [
            RetrievalResult(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                content=c.content,
                section=c.section,
                score=float(s),
                metadata=c.metadata,
            )
            for c, s in ranked
        ]
        return self._secondary_filter(results, used_reranker)


_retriever: HybridRetriever | None = None


def reset_retriever() -> None:
    global _retriever
    _retriever = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
        if not _retriever.load():
            raise RuntimeError("检索索引不存在，请运行: python -m scripts.build_index")
    return _retriever
