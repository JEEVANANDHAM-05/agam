from sqlalchemy.orm import Session
from typing import Optional, Dict, Any
from app.agents.concierge.graph import ConciergeAgentPipeline


class ChatService:
    @staticmethod
    def process_message(
        db: Session,
        message: str,
        language: str = "english",
        session_id: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Process user message via Concierge Agent pipeline.
        """
        pipeline = ConciergeAgentPipeline()
        res = pipeline.process_turn(
            db=db,
            message=message,
            session_id=session_id,
            incoming_filters=filters,
            language=language
        )
        return res["reply"]
