"""
Phase 6 — Buyer Concierge Agent Pipeline.

Multi-turn tool-calling assistant that helps buyers search, filter, compare properties,
and review structured due-diligence summaries without exposing raw document text.
Uses get_cloud_llm() (Groq) for fast natural-language conversation.
"""

import json
import logging
import uuid
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from app.agents.common.llm import get_cloud_llm
from app.agents.common.tracing import traced_node
from app.services.search_service import search_properties_semantic

logger = logging.getLogger("agam.agents.concierge.graph")

# Server-side conversation state store keyed by session_id
CONVERSATION_SESSIONS: Dict[str, Dict[str, Any]] = {}


class ConciergeTools:

    @staticmethod
    def semantic_property_search(db: Optional[Session], query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Wraps Phase 3 pre-filtered FAISS vector search."""
        if not db:
            return []

        from app.models.property import Property
        from app.models.property_image import PropertyImage
        from sqlalchemy import and_

        base_filter = [
            Property.moderation_status == "approved",
            Property.status.in_(["published", None])
        ]

        bhk_filter = (filters or {}).get("bhk") or (filters or {}).get("type")

        candidate_query = db.query(PropertyImage.id).join(
            Property, PropertyImage.property_id == Property.id
        ).filter(and_(*base_filter))

        if bhk_filter:
            candidate_query = candidate_query.filter(Property.bhk.contains(str(bhk_filter)))

        candidate_image_ids = [row[0] for row in candidate_query.all()]

        matched_image_ids = search_properties_semantic(query, candidate_image_ids=candidate_image_ids)

        matched_prop_ids = []
        if matched_image_ids:
            matched_prop_ids = [
                row[0] for row in db.query(PropertyImage.property_id).filter(
                    PropertyImage.id.in_(matched_image_ids)
                ).all() if row[0]
            ]

        db_query = db.query(Property).filter(and_(*base_filter))
        if matched_prop_ids:
            db_query = db_query.filter(Property.id.in_(matched_prop_ids))
        if bhk_filter:
            db_query = db_query.filter(Property.bhk.contains(str(bhk_filter)))

        results = db_query.limit(10).all()
        return [
            {
                "id": p.id,
                "property_id": p.property_id,
                "title": p.title,
                "location": p.location,
                "price": p.price,
                "bhk": p.bhk,
                "sqft": p.sqft,
                "quality_score": p.quality_score,
                "tags": json.loads(p.tags) if p.tags else []
            }
            for p in results
        ]

    @staticmethod
    def get_property_details(db: Session, property_id: int) -> Dict[str, Any]:
        """Fetches property details by ID."""
        from app.models.property import Property
        prop = db.query(Property).filter(Property.id == property_id).first()
        if not prop:
            return {"error": "Property not found"}

        return {
            "id": prop.id,
            "property_id": prop.property_id,
            "title": prop.title,
            "location": prop.location,
            "price": prop.price,
            "bhk": prop.bhk,
            "sqft": prop.sqft,
            "furnishing": prop.furnishing,
            "quality_score": prop.quality_score,
            "room_type": prop.room_type,
            "tags": json.loads(prop.tags) if prop.tags else []
        }

    @staticmethod
    def get_due_diligence_summary(db: Session, property_id: int) -> Dict[str, Any]:
        """
        Returns Phase 1 report Condition Score, Risk Badge, verdict, and citations.
        STRICT REQUIREMENT: NEVER returns raw document text verbatim.
        """
        from app.services.document_agent import DocumentAgent
        from app.models.property import Property
        from app.models.document import Document
        from app.models.property_image import PropertyImage

        prop = db.query(Property).filter(Property.id == property_id).first()
        if not prop:
            return {"error": "Property not found"}

        docs = db.query(Document).filter(Document.property_id == property_id).all()
        doc_analyses = []
        for d in docs:
            if d.analysis_result:
                try:
                    doc_analyses.append(json.loads(d.analysis_result))
                except Exception:
                    pass

        images = db.query(PropertyImage).filter(PropertyImage.property_id == property_id).all()
        avg_q = prop.quality_score or 7.5
        if images:
            avg_q = sum(i.quality_score for i in images) / len(images)

        tags = json.loads(prop.tags) if prop.tags else []

        synthesis = DocumentAgent.synthesize_due_diligence(
            property_title=prop.title or "Property",
            property_price=prop.price or "$0",
            property_location=prop.location or "Location",
            image_quality_avg=avg_q,
            photo_tags=tags,
            doc_analyses=doc_analyses
        )

        # Sanitize output: return structured summary ONLY (no raw document text)
        return {
            "property_id": prop.id,
            "overall_score": synthesis.get("overall_score"),
            "verdict": synthesis.get("verdict"),
            "risk_assessment": synthesis.get("risk_assessment"),
            "photo_vs_document_alignment": synthesis.get("photo_vs_document_alignment"),
            "negotiation_leverage_points": synthesis.get("negotiation_leverage_points"),
            "citations": synthesis.get("citations", []),
            "disclaimer": synthesis.get("disclaimer")
        }

    @staticmethod
    def compare_properties(db: Session, property_ids: List[int]) -> List[Dict[str, Any]]:
        """Compares multiple properties side-by-side."""
        results = []
        for pid in property_ids:
            details = ConciergeTools.get_property_details(db, pid)
            if "error" not in details:
                results.append(details)
        return results


class ConciergeAgentPipeline:
    """
    Buyer Concierge Agent supporting multi-turn filter state and tool execution.
    """

    @traced_node("concierge_chat_turn")
    def process_turn(
        self,
        db: Session,
        message: str,
        session_id: Optional[str] = None,
        incoming_filters: Optional[Dict[str, Any]] = None,
        language: str = "english"
    ) -> Dict[str, Any]:
        """
        Executes a turn in the multi-turn concierge conversation.
        """
        if not session_id:
            session_id = f"sess-{uuid.uuid4().hex[:12]}"

        session_state = CONVERSATION_SESSIONS.get(session_id, {
            "session_id": session_id,
            "accumulated_filters": {},
            "history": []
        })

        accumulated_filters = session_state.get("accumulated_filters", {})
        if incoming_filters:
            accumulated_filters.update(incoming_filters)

        # Extract search filters from natural language query
        query_lower = message.lower()
        if "3bhk" in query_lower or "3 bhk" in query_lower or "3 bed" in query_lower:
            accumulated_filters["bhk"] = "3 BHK"
        elif "2bhk" in query_lower or "2 bhk" in query_lower or "2 bed" in query_lower:
            accumulated_filters["bhk"] = "2 BHK"
        elif "1bhk" in query_lower or "1 bhk" in query_lower or "1 bed" in query_lower:
            accumulated_filters["bhk"] = "1 BHK"

        if "balcony" in query_lower:
            accumulated_filters["balcony"] = True
        if "pool" in query_lower or "swimming" in query_lower:
            accumulated_filters["amenity"] = "pool"

        # Execute semantic property search with accumulated filters
        properties = ConciergeTools.semantic_property_search(
            db=db,
            query=message,
            filters=accumulated_filters
        )

        llm = get_cloud_llm()

        system_prompt = (
            "You are Agam Concierge, a luxury real estate AI advisor.\n"
            f"Respond primarily in {language}.\n"
            f"Current Accumulated Filters: {json.dumps(accumulated_filters)}\n"
            f"Matching Properties Found: {json.dumps(properties)}\n"
            "Help the buyer narrow their preferences across conversation turns.\n"
            "Be professional, friendly, concise, and highlight verified scores and key features."
        )

        try:
            response = llm.invoke(f"{system_prompt}\n\nBuyer User: {message}")
            reply = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.warning(f"Concierge cloud LLM call fallback: {e}")
            reply = (
                f"I found {len(properties)} properties matching your criteria ({', '.join(f'{k}:{v}' for k,v in accumulated_filters.items())}). "
                "Would you like to review their due-diligence scores or compare them?"
            )

        # Record conversation history turn
        session_state["history"].append({"user": message, "assistant": reply})
        session_state["accumulated_filters"] = accumulated_filters
        CONVERSATION_SESSIONS[session_id] = session_state

        return {
            "session_id": session_id,
            "reply": reply,
            "accumulated_filters": accumulated_filters,
            "properties": properties,
            "total_matches": len(properties)
        }
