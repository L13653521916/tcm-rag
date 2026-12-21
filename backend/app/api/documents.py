from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.config import RAW_DATA_DIR
from app.core.database import Chunk, Document, get_db, init_db
from app.models.schemas import BuildIndexResponse, DocumentInfo, SearchRequest
from app.parsers.document_parser import load_all_documents
from app.chunking.semantic_chunker import chunk_document
from app.retrieval.hybrid_retriever import HybridRetriever

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.get("", response_model=list[DocumentInfo])
def list_documents(db: Session = Depends(get_db)):
    init_db()
    docs = db.query(Document).all()
    result = []
    for d in docs:
        count = db.query(Chunk).filter(Chunk.doc_id == d.doc_id).count()
        result.append(
            DocumentInfo(
                doc_id=d.doc_id,
                title=d.title,
                category=d.category,
                source=d.source,
                chunk_count=count,
            )
        )
    return result


@router.post("/build-index", response_model=BuildIndexResponse)
def build_index_api(db: Session = Depends(get_db)):
    from scripts.build_index import run_build_index
    from app.retrieval.hybrid_retriever import reset_retriever

    try:
        doc_count, chunk_count = run_build_index(db)
        reset_retriever()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    return BuildIndexResponse(
        document_count=doc_count,
        chunk_count=chunk_count,
        message="索引构建完成",
    )


@router.post("/search")
def search(req: SearchRequest):
    retriever = HybridRetriever()
    if not retriever.load():
        raise HTTPException(status_code=503, detail="索引未构建，请先调用 /api/documents/build-index")
    results = retriever.search(req.query, top_k=req.top_k)
    return [
        {
            "chunk_id": r.chunk_id,
            "doc_id": r.doc_id,
            "section": r.section,
            "content": r.content,
            "score": r.score,
        }
        for r in results
    ]
