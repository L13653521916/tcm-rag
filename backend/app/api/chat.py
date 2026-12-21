import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.agent.react_agent import TCMReActAgent
from app.core.database import Conversation, Document, get_db, init_db
from app.memory.layered_memory import LayeredMemory
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    init_db()
    if not db.query(Conversation).filter(Conversation.session_id == req.session_id).first():
        db.add(Conversation(session_id=req.session_id))
        db.commit()

    memory = LayeredMemory(db)
    agent = TCMReActAgent(memory)

    try:
        result = agent.run(req.question, req.session_id)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答失败: {e}") from e

    return ChatResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        refused=result["refused"],
        evidence=result["evidence"],
        trace=result["trace"],
        session_id=req.session_id,
    )


@router.post("/session")
def new_session(db: Session = Depends(get_db)):
    init_db()
    session_id = str(uuid.uuid4())[:8]
    db.add(Conversation(session_id=session_id))
    db.commit()
    return {"session_id": session_id}
