"""Build Faiss + BM25 index from raw documents."""
from __future__ import annotations

import json
from sqlalchemy.orm import Session

from app.chunking.semantic_chunker import chunk_document
from app.config import RAW_DATA_DIR, get_settings
from app.core.database import Chunk, Document, SessionLocal, init_db
from app.parsers.document_parser import load_all_documents
from app.retrieval.hybrid_retriever import HybridRetriever, reset_retriever


def run_build_index(db: Session | None = None) -> tuple[int, int]:
    settings = get_settings()
    close_db = False
    if db is None:
        init_db()
        db = SessionLocal()
        close_db = True

    documents = load_all_documents(RAW_DATA_DIR)
    if not documents:
        raise FileNotFoundError(f"未在 {RAW_DATA_DIR} 找到文档")

    db.query(Chunk).delete()
    db.query(Document).delete()
    db.commit()

    all_chunks = []
    for doc in documents:
        db.add(
            Document(
                doc_id=doc.doc_id,
                title=doc.title,
                category=doc.category,
                source=doc.source,
                file_path=doc.file_path,
            )
        )
        chunks = chunk_document(doc.doc_id, doc.content, doc.metadata)
        for c in chunks:
            db.add(
                Chunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    content=c.content,
                    section=c.section,
                    token_count=c.token_count,
                    metadata_json=json.dumps(c.metadata, ensure_ascii=False),
                )
            )
            all_chunks.append(c)

    db.commit()

    retriever = HybridRetriever()
    retriever.build(all_chunks)
    reset_retriever()

    if close_db:
        db.close()

    return len(documents), len(all_chunks)


if __name__ == "__main__":
    doc_n, chunk_n = run_build_index()
    print(f"完成：{doc_n} 篇文档，{chunk_n} 个 chunk")
