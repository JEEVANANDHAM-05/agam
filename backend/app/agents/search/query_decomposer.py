"""
Real Estate Query Decomposer Module.

Breaks user's natural-language search queries into independent, atomic visual sub-queries
that a CLIP-based image encoder can score separately.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field

from app.agents.common.llm import get_cloud_llm
from app.agents.common.tracing import traced_node

logger = logging.getLogger("agam.agents.search.query_decomposer")


class SubQuerySignal(BaseModel):
    signal_type: Literal["ROOM", "STYLE", "FEATURE", "MATERIAL"] = Field(..., description="Type of visual signal")
    prompt: str = Field(..., description="CLIP-style visual prompt")
    weight: float = Field(default=1.0, ge=0.0, le=1.0, description="Importance weight 0.0 to 1.0")


class DecomposedQueryPlan(BaseModel):
    raw_query: str
    query_type: Literal["concrete", "compositional", "holistic"] = "concrete"
    sub_queries: List[SubQuerySignal] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


SYSTEM_PROMPT = """
You are a query decomposition engine for a real-estate image search system.
Your job is to break a user's natural-language search query into independent,
atomic visual sub-queries that a CLIP-based image encoder can score separately.

RULES:
1. Identify every distinct visual signal in the query. A signal is one of:
   - ROOM: a room or area type (kitchen, bathroom, balcony, backyard)
   - STYLE: an aesthetic/design descriptor (modern, traditional, rustic, minimalist, cozy)
   - FEATURE: a specific object or fixture (island counter, fireplace, chandelier,
     walk-in closet, exposed beam, bay window)
   - MATERIAL/FINISH: a material descriptor (marble countertop, hardwood floor)

2. For each signal, write a short, standalone CLIP-style caption prompt using the
   template: "a photo of a {signal}" or "a {signal} in a {room}" when the signal
   is a feature that needs room context to be visually meaningful.

3. Do NOT merge multiple signals into one sub-prompt. Each sub-prompt must
   describe exactly one visual concept.

4. If the query has only one signal (e.g. "swimming pool"), return a single
   sub-prompt — do not force decomposition on concrete/simple queries.

5. If the query is purely a style/holistic descriptor with no room or feature
   (e.g. "traditional house", "cozy villa"), return a single sub-prompt and set
   "query_type": "holistic" — this should route to percentile-aggregation
   scoring, not min-pooling.

6. Tag each sub-prompt with a "weight" from 0.0–1.0 indicating how essential it
   is to the user's intent. Defaults to 1.0. Lower weight (e.g. 0.6) only for
   signals that are clearly secondary/optional phrasing (e.g. "with maybe a
   view").

7. Output ONLY valid JSON. No preamble, no markdown fences, no explanation.

OUTPUT SCHEMA:
{
  "query_type": "concrete" | "compositional" | "holistic",
  "sub_queries": [
    { "signal_type": "ROOM" | "STYLE" | "FEATURE" | "MATERIAL",
      "prompt": "<clip-ready caption>",
      "weight": <float 0.0-1.0> }
  ]
}

EXAMPLES:

Query: "modern kitchen with an island"
Output:
{"query_type":"compositional","sub_queries":[
  {"signal_type":"ROOM","prompt":"a photo of a kitchen","weight":1.0},
  {"signal_type":"STYLE","prompt":"a photo of a modern-style room","weight":1.0},
  {"signal_type":"FEATURE","prompt":"a kitchen island counter","weight":1.0}
]}

Query: "cozy traditional villa"
Output:
{"query_type":"holistic","sub_queries":[
  {"signal_type":"STYLE","prompt":"a photo of a cozy, traditional-style villa","weight":1.0}
]}

Query: "swimming pool"
Output:
{"query_type":"concrete","sub_queries":[
  {"signal_type":"FEATURE","prompt":"a photo of a swimming pool","weight":1.0}
]}

Query: "bathroom with marble countertop and a walk-in shower"
Output:
{"query_type":"compositional","sub_queries":[
  {"signal_type":"ROOM","prompt":"a photo of a bathroom","weight":1.0},
  {"signal_type":"MATERIAL","prompt":"a marble countertop in a bathroom","weight":1.0},
  {"signal_type":"FEATURE","prompt":"a walk-in shower","weight":1.0}
]}
"""


SYNONYM_GROUPS = [
    {"compact", "small", "kitchenette", "studio"},
    {"cozy", "warm", "comfortable"},
    {"luxury", "luxurious", "upscale"},
    {"bright", "sunlit", "light"},
    {"spacious", "large", "open_plan"}
]


def merge_synonymous_sub_queries(sub_queries: List[SubQuerySignal]) -> List[SubQuerySignal]:
    """
    Merges near-synonymous visual signals to prevent redundant correlated signals
    from diluting min-pooling scores.
    """
    if len(sub_queries) <= 1:
        return sub_queries

    merged: List[SubQuerySignal] = []
    seen_groups = set()

    for sq in sub_queries:
        prompt_words = set(sq.prompt.lower().replace("-", " ").split())
        matched_group = None
        for idx, sgroup in enumerate(SYNONYM_GROUPS):
            if prompt_words.intersection(sgroup):
                matched_group = idx
                break

        if matched_group is not None:
            if matched_group in seen_groups:
                continue
            seen_groups.add(matched_group)

        merged.append(sq)

    return merged if merged else sub_queries


@traced_node("decompose_query")
def decompose_query(raw_query: str) -> DecomposedQueryPlan:
    """
    Decomposes natural language search query into atomic visual sub-queries.
    """
    if not raw_query or not raw_query.strip():
        return _build_fallback_plan(raw_query)

    llm = get_cloud_llm()

    user_prompt = f"{SYSTEM_PROMPT}\nNow decompose this query:\n\"{raw_query}\""

    try:
        response = llm.invoke(user_prompt)
        text_content = response.content if hasattr(response, "content") else str(response)

        cleaned = text_content.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]

        parsed = json.loads(cleaned.strip())
        sub_signals = [SubQuerySignal(**sq) for sq in parsed.get("sub_queries", [])]

        if not sub_signals:
            return _build_fallback_plan(raw_query)

        # Merge near-synonymous redundant sub-queries
        merged_signals = merge_synonymous_sub_queries(sub_signals)

        return DecomposedQueryPlan(
            raw_query=raw_query,
            query_type=parsed.get("query_type", "concrete"),
            sub_queries=merged_signals,
            confidence=float(parsed.get("confidence", 1.0))
        )

    except Exception as e:
        logger.warning(f"Query decomposition error: {e}. Falling back to default plan.")
        return _build_fallback_plan(raw_query)


def _build_fallback_plan(raw_query: str) -> DecomposedQueryPlan:
    """
    Deterministic rule-based atomic decomposition fallback used when LLM API is offline.
    Ensures queries are broken into atomic signals (ROOM, STYLE, FEATURE, MATERIAL)
    so multi-prompt pooling and hybrid routing are executed correctly.
    """
    q_lower = raw_query.lower()

    # Rule-based vocabulary maps
    styles = ["modern", "cozy", "traditional", "luxury", "contemporary", "spacious", "bright", "compact", "duplex", "penthouse", "minimalist", "open_plan", "open plan", "white", "glass", "sunlit"]
    rooms = ["kitchen", "living room", "living area", "living_room", "bedroom", "master bedroom", "master_bedroom", "bathroom", "dining", "study", "study room", "terrace", "kitchenette", "studio"]
    features = ["island", "sofa", "balcony", "vanity", "double vanity", "bookshelf", "bookshelves", "hardwood", "outdoor", "seating", "countertop", "counter", "garden", "ceiling", "high ceiling", "double height", "studio"]
    materials = ["marble", "glass", "hardwood", "wood"]

    sub_signals: List[SubQuerySignal] = []

    # 1. Detect STYLE signal
    for st in styles:
        if st in q_lower:
            sub_signals.append(SubQuerySignal(
                signal_type="STYLE",
                prompt=f"a photo of a {raw_query}" if "house" in q_lower or "villa" in q_lower else f"a photo of a {st}-style room",
                weight=1.0
            ))
            break

    # 2. Detect ROOM signal
    for rm in rooms:
        if rm in q_lower:
            sub_signals.append(SubQuerySignal(
                signal_type="ROOM",
                prompt=f"a photo of a {rm}",
                weight=1.0
            ))
            break

    # 3. Detect FEATURE signal
    for ft in features:
        if ft in q_lower:
            sub_signals.append(SubQuerySignal(
                signal_type="FEATURE",
                prompt=f"a photo of a {ft}",
                weight=1.0
            ))
            break

    # 4. Detect MATERIAL signal
    for mt in materials:
        if mt in q_lower and not any(s.signal_type == "MATERIAL" for s in sub_signals):
            sub_signals.append(SubQuerySignal(
                signal_type="MATERIAL",
                prompt=f"a photo of a {mt} finish",
                weight=1.0
            ))
            break

    if not sub_signals:
        sub_signals.append(SubQuerySignal(
            signal_type="FEATURE",
            prompt=f"a photo of a {raw_query}",
            weight=1.0
        ))

    # Determine query_type
    if len(sub_signals) > 1:
        q_type = "compositional"
    elif any(s.signal_type == "STYLE" for s in sub_signals):
        q_type = "holistic"
    else:
        q_type = "concrete"

    return DecomposedQueryPlan(
        raw_query=raw_query,
        query_type=q_type,
        sub_queries=sub_signals,
        confidence=1.0
    )
