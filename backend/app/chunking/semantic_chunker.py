from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import tiktoken

from app.config import get_settings


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    content: str
    section: str
    token_count: int
    metadata: dict


def _get_encoder():
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    enc = _get_encoder()
    if enc:
        return len(enc.encode(text))
    return len(text) // 2


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题做语义边界切分。"""
    sections: list[tuple[str, str]] = []
    current_title = "正文"
    current_lines: list[str] = []
    for line in text.splitlines():
        if re.match(r"^#{1,4}\s+", line):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = re.sub(r"^#{1,4}\s+", "", line).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))
    return [(t, c) for t, c in sections if c.strip()]


def _token_fallback_split(text: str, max_tokens: int, overlap: int) -> list[str]:
    """超过 token 上限时按 token 硬切并保留 overlap。"""
    enc = _get_encoder()
    if not enc:
        step = max_tokens * 2
        ov = overlap * 2
        return [text[i : i + step] for i in range(0, len(text), step - ov) if text[i : i + step].strip()]

    tokens = enc.encode(text)
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        if end >= len(tokens):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _semantic_paragraph_split(text: str, threshold: float = 0.75) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) <= 1:
        return paragraphs

    try:
        from app.core.embedding import EmbeddingService

        embedder = EmbeddingService()
        vectors = embedder.embed(paragraphs)
        merged: list[str] = [paragraphs[0]]
        for i in range(1, len(paragraphs)):
            sim = float(np.dot(vectors[i - 1], vectors[i]))
            if sim >= threshold and count_tokens(merged[-1] + "\n\n" + paragraphs[i]) < get_settings().chunk_size:
                merged[-1] = merged[-1] + "\n\n" + paragraphs[i]
            else:
                merged.append(paragraphs[i])
        return merged
    except Exception:
        return paragraphs


def chunk_document(doc_id: str, content: str, metadata: dict | None = None) -> list[TextChunk]:
    settings = get_settings()
    metadata = metadata or {}
    chunks: list[TextChunk] = []
    idx = 0

    sections = _split_by_headings(content) if "#" in content else [("正文", content)]
    for section_title, section_text in sections:
        semantic_units = _semantic_paragraph_split(section_text, settings.semantic_threshold)
        for unit in semantic_units:
            token_len = count_tokens(unit)
            if token_len <= settings.chunk_size:
                chunk_id = f"{doc_id}_chunk_{idx}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        content=unit,
                        section=section_title,
                        token_count=token_len,
                        metadata={**metadata, "section": section_title},
                    )
                )
                idx += 1
            else:
                for part in _token_fallback_split(unit, settings.chunk_size, settings.chunk_overlap):
                    chunk_id = f"{doc_id}_chunk_{idx}"
                    chunks.append(
                        TextChunk(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            content=part,
                            section=section_title,
                            token_count=count_tokens(part),
                            metadata={**metadata, "section": section_title, "fallback": True},
                        )
                    )
                    idx += 1
    return chunks
