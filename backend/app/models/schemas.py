from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default")


class ChatResponse(BaseModel):
    answer: str
    confidence: float
    refused: bool
    evidence: list[dict]
    trace: dict
    session_id: str


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    category: str
    source: str
    chunk_count: int = 0


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


class BuildIndexResponse(BaseModel):
    document_count: int
    chunk_count: int
    message: str
