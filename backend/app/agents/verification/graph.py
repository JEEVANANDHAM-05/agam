"""
Phase 2 — Verification & Anti-Fraud Agent LangGraph Pipeline.

Local LLM ONLY module that compares property listing text against image room distribution
and due-diligence document findings to detect misrepresentations and fraud.
"""

import json
import logging
from typing import Dict, Any, List, Optional, TypedDict
from sqlalchemy.orm import Session

from app.agents.common.llm import get_local_llm
from app.agents.common.schemas import VerificationFlag, SeverityLevel
from app.agents.common.tracing import traced_node

logger = logging.getLogger("agam.agents.verification.graph")


class VerificationState(TypedDict, total=False):
    property_id: int
    title: str
    description: str
    bhk: str
    room_type_distribution: Dict[str, int]
    due_diligence_defects: List[Dict[str, Any]]
    flags: List[Dict[str, Any]]
    db_session: Optional[Any]
    has_high_severity: bool


# ── NODE 1: Compare Claims ───────────────────────────────────────────────────

@traced_node("compare_claims")
def compare_claims_node(state: VerificationState) -> VerificationState:
    """
    Node 1: Local LLM compares property text description against:
    (a) BHK/bedroom count field
    (b) Room type distribution from uploaded images
    (c) Defect list from DueDiligenceReport
    """
    title = state.get("title", "")
    description = state.get("description", "")
    bhk = state.get("bhk", "")
    dist = state.get("room_type_distribution", {})
    defects = state.get("due_diligence_defects", [])

    llm = get_local_llm()

    prompt = f"""
    You are an Anti-Fraud Listing Verifier for a real estate platform.
    Analyze the property listing claims against physical image evidence and inspection findings:

    Listing Title: {title}
    Listing BHK/Type: {bhk}
    Listing Description: {description}

    Observed Image Room Types: {json.dumps(dist)}
    Inspection Defect Findings: {json.dumps(defects)}

    Identify any contradictions, misrepresentations, or fraud concerns:
    - Claimed bedrooms/bathrooms vs photos available.
    - Claims of "perfect/new condition" vs reported inspection defects.
    - Unsubstantiated structural claims.

    Return ONLY a JSON array of objects with keys:
    - "flag_type": string code e.g. "bedroom_mismatch", "defect_unmentioned", "condition_contradiction"
    - "severity": "low" | "medium" | "high"
    - "explanation": concise human-readable explanation of the mismatch
    """

    flags = []

    try:
        response = llm.invoke(prompt)
        text_content = response.content if hasattr(response, "content") else str(response)

        cleaned = text_content.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]

        parsed = json.loads(cleaned.strip())
        if isinstance(parsed, list):
            flags = parsed
    except Exception as e:
        logger.warning(f"Node 1 compare_claims error: {e}. Executing rule-based comparison.")

    # Rule-based fallback verification if LLM returned 0 flags or failed
    rule_flags = run_rule_based_verification(bhk, description, dist, defects)
    if not flags:
        flags = rule_flags
    else:
        # Merge rule flags to guarantee high accuracy
        existing_types = {f.get("flag_type") for f in flags}
        for rf in rule_flags:
            if rf["flag_type"] not in existing_types:
                flags.append(rf)

    state["flags"] = flags
    state["has_high_severity"] = any(f.get("severity") == "high" for f in flags)
    logger.info(f"Node 1 (compare_claims) generated {len(flags)} verification flags.")
    return state


# ── NODE 2: Persist Flags (Pure Python) ──────────────────────────────────────

@traced_node("persist_flags")
def persist_flags_node(state: VerificationState) -> VerificationState:
    """
    Node 2: Pure Python node. Writes generated flags to PROPERTY_VERIFICATION_FLAGS table.
    """
    property_id = state.get("property_id")
    flags = state.get("flags", [])
    db: Optional[Session] = state.get("db_session")

    if property_id and db and flags:
        try:
            from app.models.verification_flag import PropertyVerificationFlag

            for flag in flags:
                db_flag = PropertyVerificationFlag(
                    property_id=property_id,
                    flag_type=flag.get("flag_type", "discrepancy"),
                    severity=flag.get("severity", "medium"),
                    explanation=flag.get("explanation", "Listing claim discrepancy flagged."),
                    resolved=False
                )
                db.add(db_flag)
            db.commit()
            logger.info(f"Node 2 (persist_flags) saved {len(flags)} flags for property {property_id}.")
        except Exception as e:
            logger.error(f"Node 2 persist_flags DB error: {e}")
            if db:
                db.rollback()

    return state


# ── NODE 3: Admin Escalation (Pure Python) ───────────────────────────────────

@traced_node("admin_escalation")
def admin_escalation_node(state: VerificationState) -> VerificationState:
    """
    Node 3: Pure Python node. If any flag has severity='high', triggers admin moderation queue flag.
    """
    property_id = state.get("property_id")
    flags = state.get("flags", [])
    db: Optional[Session] = state.get("db_session")

    high_flags = [f for f in flags if f.get("severity") == "high"]

    if property_id and db and high_flags:
        try:
            from app.models.property import Property
            prop = db.query(Property).filter(Property.id == property_id).first()
            if prop:
                reasons = "; ".join(f.get("explanation", "") for f in high_flags[:2])
                prop.moderation_status = "flagged"
                prop.moderation_reason = f"Verification Agent Flag [HIGH]: {reasons}"
                db.commit()
                logger.info(f"Node 3 (admin_escalation) flagged property {property_id} for admin review.")
        except Exception as e:
            logger.error(f"Node 3 admin_escalation DB error: {e}")
            if db:
                db.rollback()

    return state


# ── PIPELINE RUNNER ─────────────────────────────────────────────────────────

class VerificationGraphPipeline:
    """
    Executes the Verification / Anti-Fraud agent graph.
    """

    def __init__(self):
        self._build_graph()

    def _build_graph(self):
        try:
            from langgraph.graph import StateGraph, END
            graph = StateGraph(VerificationState)

            graph.add_node("compare_claims", compare_claims_node)
            graph.add_node("persist_flags", persist_flags_node)
            graph.add_node("admin_escalation", admin_escalation_node)

            graph.set_entry_point("compare_claims")
            graph.add_edge("compare_claims", "persist_flags")
            graph.add_edge("persist_flags", "admin_escalation")
            graph.add_edge("admin_escalation", END)

            self.compiled_graph = graph.compile()
            self.use_langgraph = True
        except Exception as e:
            logger.warning(f"LangGraph not compiled for VerificationGraph ({e}). Using sequential runner.")
            self.use_langgraph = False

    def run(self, property_id: int, db: Session) -> List[Dict[str, Any]]:
        """
        Gathers property listing data, photo room types, and due diligence defects, then runs graph.
        """
        from app.models.property import Property
        from app.models.property_image import PropertyImage
        from app.models.document import Document

        prop = db.query(Property).filter(Property.id == property_id).first()
        if not prop:
            return []

        images = db.query(PropertyImage).filter(PropertyImage.property_id == property_id).all()
        room_distribution: Dict[str, int] = {}
        for img in images:
            rt = img.room_type or "unclassified"
            room_distribution[rt] = room_distribution.get(rt, 0) + 1

        docs = db.query(Document).filter(Document.property_id == property_id).all()
        defects = []
        for d in docs:
            if d.analysis_result:
                try:
                    res = json.loads(d.analysis_result)
                    defects.extend(res.get("defects", []))
                except Exception:
                    pass

        initial_state: VerificationState = {
            "property_id": prop.id,
            "title": prop.title or "",
            "description": f"{prop.title or ''} {prop.location or ''} {prop.furnishing or ''}",
            "bhk": prop.bhk or "",
            "room_type_distribution": room_distribution,
            "due_diligence_defects": defects,
            "flags": [],
            "db_session": db,
            "has_high_severity": False
        }

        if self.use_langgraph:
            try:
                final_state = self.compiled_graph.invoke(initial_state)
                return final_state.get("flags") or []
            except Exception as ex:
                logger.warning(f"LangGraph execution error: {ex}. Running fallback.")

        state = compare_claims_node(initial_state)
        state = persist_flags_node(state)
        state = admin_escalation_node(state)
        return state.get("flags") or []


def run_rule_based_verification(
    bhk: str,
    description: str,
    dist: Dict[str, int],
    defects: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Deterministic rule-based anti-fraud checker."""
    flags = []

    # Check BHK claim vs photos
    bhk_upper = (bhk or "").upper()
    if "3 BHK" in bhk_upper or "3BHK" in bhk_upper or "3 BED" in bhk_upper:
        bedroom_photos = dist.get("bedroom", 0) + dist.get("bed_room", 0)
        if bedroom_photos > 0 and bedroom_photos < 2:
            flags.append({
                "flag_type": "bedroom_count_mismatch",
                "severity": "high",
                "explanation": f"Listing claims {bhk}, but only {bedroom_photos} bedroom-type photo exists in gallery."
            })

    # Check severe inspection defects vs listing condition claim
    high_defects = [d for d in defects if d.get("severity") in ("high", SeverityLevel.high.value if hasattr(SeverityLevel, "high") else "high")]
    if high_defects:
        flags.append({
            "flag_type": "defect_contradiction",
            "severity": "high",
            "explanation": f"Inspection document reports critical defects ({high_defects[0].get('issue', 'structural issue')}), but listing claims standard condition."
        })

    return flags
