from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

from app.dependencies import get_db
from app.agents.concierge.graph import ConciergeAgentPipeline, ConciergeTools

router = APIRouter(prefix="/chat", tags=["AI Chatbot"])


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    language: str = "english"


@router.post("/")
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    """
    Multi-turn Buyer Concierge chatbot endpoint.
    Maintains conversation session state and accumulated filters across turns.
    """
    pipeline = ConciergeAgentPipeline()
    res = pipeline.process_turn(
        db=db,
        message=req.message,
        session_id=req.session_id,
        incoming_filters=req.filters,
        language=req.language
    )

    return {
        "reply": res["reply"],
        "session_id": res["session_id"],
        "accumulated_filters": res["accumulated_filters"],
        "properties": res["properties"],
        "total": res["total_matches"]
    }


@router.get("/due-diligence-summary/{property_id}")
def get_due_diligence_summary_chat(property_id: int, db: Session = Depends(get_db)):
    """
    Returns structured due diligence summary (Condition Score, Risk Badge, citations, leverage points)
    without exposing raw document text.
    """
    summary = ConciergeTools.get_due_diligence_summary(db=db, property_id=property_id)
    return summary
