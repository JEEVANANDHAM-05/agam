"""
Phase 5 — Enhanced Unified Search Service.

Integrates CLIP candidate retrieval, multi-label style pre-filtering, BLIP ITM reranking,
LLM query decomposition, and 80th-percentile score aggregation into a unified search pipeline.

Feature Switches:
- ENABLE_BLIP_RERANK (default: True)
- ENABLE_LLM_DECOMPOSITION (default: True)
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from app.services.clip_service import encode_text, classify_style_multi_label
from app.services.blip_service import rerank_candidates
from app.agents.search.query_decomposer import decompose_query
from app.search.aggregation import aggregate_room_scoped, aggregate_holistic, aggregate_compositional_min_pooling, aggregate_hybrid_compositional_holistic
from app.vector_store.faiss_index import search_vector

logger = logging.getLogger("agam.services.enhanced_search")

ENABLE_BLIP_RERANK = os.getenv("ENABLE_BLIP_RERANK", "true").lower() == "true"
ENABLE_LLM_DECOMPOSITION = os.getenv("ENABLE_LLM_DECOMPOSITION", "true").lower() == "true"


def search_properties_enhanced(
    db: Session,
    query_text: str,
    bhk: Optional[str] = None,
    use_llm_decomposition: bool = True,
    top_k: int = 50
) -> List[Dict[str, Any]]:
    """
    Unified enhanced search entrypoint.
    """
    from app.models.property import Property
    from app.models.property_image import PropertyImage
    from sqlalchemy import and_

    base_filter = [
        Property.moderation_status == "approved",
        Property.status.in_(["published", None])
    ]

    # 1. Query Decomposition (Phase 3)
    query_plan = None
    if ENABLE_LLM_DECOMPOSITION and use_llm_decomposition:
        query_plan = decompose_query(query_text)
        aggregation_mode = query_plan.query_type
    else:
        aggregation_mode = "holistic_percentile" if any(w in query_text.lower() for w in ["traditional", "cozy", "house", "villa", "luxury"]) else "room_scoped_max"

    # Extract sub-query prompts, weights, and signal types
    sub_prompts = [sq.prompt for sq in query_plan.sub_queries] if (query_plan and query_plan.sub_queries) else [query_text]
    sub_weights = [sq.weight for sq in query_plan.sub_queries] if (query_plan and query_plan.sub_queries) else [1.0]
    sub_signals = [sq.signal_type for sq in query_plan.sub_queries] if (query_plan and query_plan.sub_queries) else ["FEATURE"]

    # 2. Candidate Pre-filtering & CLIP Sub-Query Union Vector Search (Phases 1 & 3)
    candidate_query = db.query(PropertyImage.id).join(
        Property, PropertyImage.property_id == Property.id
    ).filter(and_(*base_filter))

    if bhk:
        candidate_query = candidate_query.filter(Property.bhk.contains(bhk))

    candidate_image_ids = [row[0] for row in candidate_query.all()]
    print(f"[LOG Candidate Pre-filter] DB approved candidate_image_ids count={len(candidate_image_ids)}")

    # Refinement 3: Independent Sub-Query Candidate Generation (Candidate Union Pool)
    matched_image_ids = []
    if query_plan and len(query_plan.sub_queries) > 1:
        union_set = set()
        for sq in query_plan.sub_queries:
            sub_vec = encode_text(sq.prompt)
            sub_ids = search_vector(sub_vec, top_k=top_k, candidate_image_ids=candidate_image_ids)
            print(f"[LOG 1 - CLIP Sub-Query Search] sub_prompt='{sq.prompt}' (signal={sq.signal_type}, weight={sq.weight}) -> candidate_ids_count={len(sub_ids)}")
            union_set.update(sub_ids)
        matched_image_ids = list(union_set)
        print(f"[LOG Candidate Union Pool] total unique candidate images across all sub-queries={len(matched_image_ids)}")
    else:
        query_vector = encode_text(query_text)
        matched_image_ids = search_vector(query_vector, top_k=top_k, candidate_image_ids=candidate_image_ids)
        print(f"[LOG 1 - Single CLIP Search] query='{query_text}' -> candidate_ids_count={len(matched_image_ids)}")

    if not matched_image_ids:
        return []

    images = db.query(PropertyImage).filter(PropertyImage.id.in_(matched_image_ids)).all()
    img_path_map = {img.id: img.image_url for img in images if img.image_url}

    # 3. BLIP ITM GPU Reranking (Phase 2) — Score each candidate against EACH sub-query prompt independently
    image_sub_scores_map: Dict[int, List[float]] = {}
    if ENABLE_BLIP_RERANK and matched_image_ids:
        matched_image_ids, image_sub_scores_map = rerank_candidates(
            query=query_text,
            candidate_image_ids=matched_image_ids,
            sub_prompts=sub_prompts,
            k=top_k,
            image_paths=img_path_map
        )
        print(f"[LOG Rerank Bounding] top-K bounded candidates count={len(matched_image_ids)}")

    # 4. Group Images by Property & Attach Sub-Query Scores
    prop_image_map: Dict[int, List[Dict[str, Any]]] = {}

    for img in images:
        pid = img.property_id
        if pid not in prop_image_map:
            prop_image_map[pid] = []

        style_tags = []
        if img.style_tags:
            try:
                style_tags = json.loads(img.style_tags)
            except Exception:
                pass

        # Fetch real BLIP ITM per-sub-query score array for this image
        sub_scores = image_sub_scores_map.get(
            img.id,
            [round(1.0 / (matched_image_ids.index(img.id) + 1), 4)] * len(sub_prompts) if img.id in matched_image_ids else [0.1] * len(sub_prompts)
        )
        overall_score = float(np.mean(sub_scores)) if sub_scores else 0.1

        prop_image_map[pid].append({
            "image_id": img.id,
            "room_type": img.room_type,
            "style_tags": style_tags,
            "sub_scores": sub_scores,
            "score": overall_score
        })

    # 5. Calculate property-level aggregated scores using REAL sub_scores
    prop_scores = []
    q_type = query_plan.query_type if query_plan else "concrete"

    for pid, img_scores in prop_image_map.items():
        if q_type == "compositional" and query_plan and len(query_plan.sub_queries) > 1:
            # Pick best matching image's per-sub-query BLIP ITM scores for this property
            best_img = max(img_scores, key=lambda item: item["score"])
            image_sub_scores = best_img["sub_scores"]

            style_adjectives = [sq.prompt.replace("a photo of a ", "").replace("-style room", "").strip() for sq in query_plan.sub_queries if sq.signal_type == "STYLE"]
            style_tag = style_adjectives[0] if style_adjectives else None

            final_score = aggregate_hybrid_compositional_holistic(
                sub_scores=image_sub_scores[:len(sub_weights)],
                image_scores=img_scores,
                style_tag=style_tag,
                signal_types=sub_signals,
                weights=sub_weights
            )
        elif q_type == "holistic":
            target_style = query_text.split()[0] if query_text else None
            final_score = aggregate_holistic(img_scores, target_style=target_style)
        else:
            target_room = query_plan.sub_queries[0].prompt if (query_plan and query_plan.sub_queries) else None
            final_score = aggregate_room_scoped(img_scores, target_room=target_room)

        prop_scores.append((final_score, pid))

    prop_scores.sort(key=lambda x: x[0], reverse=True)

    # 5. Retrieve & Serialize Properties
    target_prop_ids = [ps[1] for ps in prop_scores]
    props = db.query(Property).filter(Property.id.in_(target_prop_ids)).all()
    prop_dict = {p.id: p for p in props}

    results = []
    for score, pid in prop_scores:
        if pid in prop_dict:
            p = prop_dict[pid]
            results.append({
                "id": p.id,
                "property_id": p.property_id,
                "title": p.title,
                "location": p.location,
                "price": p.price,
                "bhk": p.bhk,
                "sqft": p.sqft,
                "furnishing": p.furnishing,
                "quality_score": p.quality_score,
                "match_score": score,
                "aggregation_mode": aggregation_mode,
                "image": p.image,
                "tags": json.loads(p.tags) if p.tags else []
            })

    return results
