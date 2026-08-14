from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from app.dependencies import get_db
from app.models.property import Property
from app.models.property_image import PropertyImage
from app.services.search_service import search_properties_semantic
import json

router = APIRouter(prefix="/search", tags=["Search"])


@router.get("/")
def search(
    q: str = Query(None),
    type: str = Query(None),
    semantic: bool = Query(False),
    db: Session = Depends(get_db)
):
    """
    Search properties by keyword, type, or AI-semantic CLIP vector search.
    Only returns APPROVED listings — rejected/flagged/pending are hidden from buyers.
    """
    from sqlalchemy import or_, and_

    base_filter = [
        Property.moderation_status == "approved",
        Property.status.in_(["published", None]),
    ]

    results = []

    # ── 1. Enhanced CLIP + BLIP + Pre-filtered FAISS Search Path ───────────────
    if semantic and q and q.strip():
        try:
            from app.services.enhanced_search_service import search_properties_enhanced
            results = search_properties_enhanced(
                db=db,
                query_text=q.strip(),
                bhk=type,
                use_llm_decomposition=False  # Fast search bar: CLIP + style + BLIP rerank (no LLM latency)
            )
        except Exception as e:
            print(f"[Search] Enhanced search fallback to keyword due to: {e}")

    # ── 2. Keyword fallback path if semantic yields 0 or semantic=False ─────
    if not results:
        if q and q.strip():
            keywords = q.lower().split()
            keyword_filters = []
            for kw in keywords:
                kw_or_filter = or_(
                    Property.title.contains(kw),
                    Property.location.contains(kw),
                    Property.tags.contains(kw),
                    Property.room_type.contains(kw),
                    Property.furnishing.contains(kw)
                )
                keyword_filters.append(kw_or_filter)

            query = db.query(Property).filter(and_(*base_filter, *keyword_filters))
        else:
            query = db.query(Property).filter(and_(*base_filter))

        if type:
            query = query.filter(Property.bhk.contains(type))

        results = query.all()

    parsed_results = []
    for p in results:
        parsed_results.append({
            "id": p.id,
            "property_id": p.property_id,
            "owner_id": p.owner_id,
            "seller_id": p.seller_id or p.owner_id,
            "title": p.title,
            "location": p.location,
            "price": p.price,
            "bhk": p.bhk,
            "sqft": p.sqft,
            "furnishing": p.furnishing,
            "status": p.status or "published",
            "image": p.image,
            "quality_score": p.quality_score,
            "room_type": p.room_type,
            "ai_verified": p.ai_verified,
            "tags": json.loads(p.tags) if p.tags else [],
            "detections": json.loads(p.detections) if p.detections else [],
            "raw_quality": json.loads(p.raw_quality) if p.raw_quality else {}
        })

    return {
        "query": q,
        "semantic": semantic,
        "results": parsed_results,
        "total": len(parsed_results)
    }