from __future__ import annotations

import hashlib
from functools import lru_cache

import logging

import jieba
import numpy as np
from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)


class FallbackEmbedder:
    """无网络时的轻量 embedding（jieba + 哈希向量）。"""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in jieba.cut_for_search(text):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 1) % 2 == 0 else -1.0
                vectors[i, idx] += sign
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
        return vectors


@lru_cache(maxsize=1)
def _get_sentence_transformer():
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    return SentenceTransformer(settings.local_embedding_model)


class EmbeddingService:
    def __init__(self):
        self.settings = get_settings()
        self._fallback = FallbackEmbedder()
        self._use_fallback = False
        self._api_client: OpenAI | None = None

    def _api(self) -> OpenAI:
        if self._api_client is None:
            self._api_client = OpenAI(
                api_key=self.settings.embedding_api_key or self.settings.llm_api_key,
                base_url=self.settings.embedding_api_base or self.settings.llm_api_base,
            )
        return self._api_client

    def _embed_api(self, texts: list[str]) -> np.ndarray:
        batch_size = max(1, self.settings.embedding_batch_size)
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._api().embeddings.create(model=self.settings.embedding_model, input=batch)
            all_vectors.extend(item.embedding for item in response.data)
        return np.array(all_vectors, dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.settings.use_fallback_embedding:
            return self._fallback.encode(texts)

        api_key = self.settings.embedding_api_key or self.settings.llm_api_key
        use_api = (not self.settings.use_local_embedding) and api_key and api_key != "your_api_key_here"
        if use_api:
            try:
                return self._embed_api(texts)
            except Exception as exc:
                logger.error("Embedding API 调用失败: %s", exc)
                if not self.settings.use_fallback_embedding:
                    raise RuntimeError(f"Embedding API 失败: {exc}") from exc
                self._use_fallback = True
                return self._fallback.encode(texts)

        if self._use_fallback:
            return self._fallback.encode(texts)

        try:
            vectors = _get_sentence_transformer().encode(texts, normalize_embeddings=True)
            return np.array(vectors, dtype=np.float32)
        except Exception as exc:
            if not self.settings.use_fallback_embedding:
                raise RuntimeError(f"本地 Embedding 加载失败: {exc}") from exc
            self._use_fallback = True
            return self._fallback.encode(texts)
