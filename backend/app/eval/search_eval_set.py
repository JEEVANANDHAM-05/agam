"""
Search Evaluation Benchmark Dataset.

Contains 36 realistic test queries categorized into:
- Concrete object queries
- Compositional queries
- Subjective/holistic style queries

Also includes a synthetic test catalog generator with ground-truth relevance annotations
for benchmark evaluation.
"""

from typing import Dict, Any, List

EVAL_QUERIES: List[Dict[str, Any]] = [
    # ── Concrete Object Queries (12) ──────────────────────────────────────────
    {"id": "q1", "category": "concrete", "query": "swimming pool", "target_tags": ["swimming_pool", "pool"]},
    {"id": "q2", "category": "concrete", "query": "balcony", "target_tags": ["balcony", "terrace"]},
    {"id": "q3", "category": "concrete", "query": "modular kitchen", "target_tags": ["modular_kitchen", "kitchen"]},
    {"id": "q4", "category": "concrete", "query": "bathtub", "target_tags": ["bathtub", "bathroom"]},
    {"id": "q5", "category": "concrete", "query": "wooden flooring", "target_tags": ["hardwood", "flooring"]},
    {"id": "q6", "category": "concrete", "query": "private garden", "target_tags": ["garden", "lawn"]},
    {"id": "q7", "category": "concrete", "query": "covered parking", "target_tags": ["garage", "parking"]},
    {"id": "q8", "category": "concrete", "query": "gymnasium", "target_tags": ["gym", "fitness"]},
    {"id": "q9", "category": "concrete", "query": "walk in closet", "target_tags": ["closet", "wardrobe"]},
    {"id": "q10", "category": "concrete", "query": "french windows", "target_tags": ["window", "glass"]},
    {"id": "q11", "category": "concrete", "query": "chandelier", "target_tags": ["lighting", "chandelier"]},
    {"id": "q12", "category": "concrete", "query": "elevator", "target_tags": ["lift", "elevator"]},

    # ── Compositional Queries (12) ───────────────────────────────────────────
    {"id": "q13", "category": "compositional", "query": "modern kitchen with an island", "target_tags": ["modern", "kitchen", "island"]},
    {"id": "q14", "category": "compositional", "query": "spacious living room with sofa", "target_tags": ["spacious", "living_room", "sofa"]},
    {"id": "q15", "category": "compositional", "query": "cozy bedroom with balcony view", "target_tags": ["cozy", "bedroom", "balcony"]},
    {"id": "q16", "category": "compositional", "query": "open plan dining and kitchen", "target_tags": ["open_plan", "dining", "kitchen"]},
    {"id": "q17", "category": "compositional", "query": "luxury bathroom with double vanity", "target_tags": ["luxury", "bathroom", "vanity"]},
    {"id": "q18", "category": "compositional", "query": "sunlit study room with bookshelves", "target_tags": ["bright", "study", "bookshelf"]},
    {"id": "q19", "category": "compositional", "query": "contemporary master bedroom with hardwood floor", "target_tags": ["contemporary", "master_bedroom", "hardwood"]},
    {"id": "q20", "category": "compositional", "query": "penthouse terrace with outdoor seating", "target_tags": ["penthouse", "terrace", "outdoor"]},
    {"id": "q21", "category": "compositional", "query": "white marble kitchen counter", "target_tags": ["marble", "kitchen", "countertop"]},
    {"id": "q22", "category": "compositional", "query": "glass wall living room facing garden", "target_tags": ["glass", "living_room", "garden"]},
    {"id": "q23", "category": "compositional", "query": "duplex living area with double height ceiling", "target_tags": ["duplex", "high_ceiling", "living_room"]},
    {"id": "q24", "category": "compositional", "query": "compact kitchenette in studio apartment", "target_tags": ["compact", "kitchenette", "studio"]},

    # ── Subjective / Holistic Style Queries (12) ──────────────────────────────
    {"id": "q25", "category": "holistic", "query": "traditional house", "target_style": "traditional"},
    {"id": "q26", "category": "holistic", "query": "luxurious living room", "target_style": "luxury"},
    {"id": "q27", "category": "holistic", "query": "cozy 2BHK", "target_style": "cozy"},
    {"id": "q28", "category": "holistic", "query": "colonial villa", "target_style": "colonial"},
    {"id": "q29", "category": "holistic", "query": "minimalist apartment", "target_style": "minimalist"},
    {"id": "q30", "category": "holistic", "query": "heritage style home", "target_style": "heritage"},
    {"id": "q31", "category": "holistic", "query": "rustic bungalow", "target_style": "rustic"},
    {"id": "q32", "category": "holistic", "query": "scandinavian design interior", "target_style": "scandinavian"},
    {"id": "q33", "category": "holistic", "query": "industrial loft", "target_style": "industrial"},
    {"id": "q34", "category": "holistic", "query": "contemporary townhouse", "target_style": "contemporary"},
    {"id": "q35", "category": "holistic", "query": "mediterranean estate", "target_style": "mediterranean"},
    {"id": "q36", "category": "holistic", "query": "warm family apartment", "target_style": "warm"}
]


def generate_synthetic_test_catalog() -> List[Dict[str, Any]]:
    """Generates synthetic catalog with ground-truth labels for offline evaluation benchmark."""
    catalog = []
    styles = ["modern", "traditional", "colonial", "minimalist", "scandinavian", "heritage", "luxury", "cozy", "contemporary", "industrial", "rustic", "mediterranean", "warm", "art_deco"]
    rooms = ["living_room", "bedroom", "kitchen", "bathroom", "balcony", "study", "terrace", "dining"]
    concrete_features = [
        "swimming_pool", "terrace", "modular_kitchen", "bathtub", "hardwood",
        "garden", "garage", "gym", "closet", "window", "chandelier", "lift",
        "sofa", "island", "vanity", "bookshelf", "outdoor", "countertop",
        "high_ceiling", "kitchenette", "studio", "open_plan", "master_bedroom", "balcony"
    ]

    # Pre-defined compositional combo targets for evaluation ground truth
    comp_combos = [
        {"style": "modern", "room": "kitchen", "feature": "island"},
        {"style": "spacious", "room": "living_room", "feature": "sofa"},
        {"style": "cozy", "room": "bedroom", "feature": "balcony"},
        {"style": "open_plan", "room": "dining", "feature": "kitchen"},
        {"style": "luxury", "room": "bathroom", "feature": "vanity"},
        {"style": "bright", "room": "study", "feature": "bookshelf"},
        {"style": "contemporary", "room": "master_bedroom", "feature": "hardwood"},
        {"style": "penthouse", "room": "terrace", "feature": "outdoor"},
        {"style": "marble", "room": "kitchen", "feature": "countertop"},
        {"style": "glass", "room": "living_room", "feature": "garden"},
        {"style": "duplex", "room": "living_room", "feature": "high_ceiling"},
        {"style": "compact", "room": "kitchenette", "feature": "studio"}
    ]

    comp_property_counter = 0

    for i in range(1, 61):
        style = styles[i % len(styles)]
        feat = concrete_features[i % len(concrete_features)]

        # Decouple match trigger modulus (i % 3 == 0) from combo selection index via comp_property_counter
        is_comp_match = (i % 3 == 0)
        if is_comp_match:
            combo = comp_combos[comp_property_counter % len(comp_combos)]
            comp_property_counter += 1
            style_tag_list = [style, combo["style"], combo["room"], combo["feature"]]
        else:
            combo = comp_combos[i % len(comp_combos)]
            style_tag_list = [style, "spacious" if i % 2 == 0 else "cozy"]

        catalog.append({
            "id": i,
            "title": f"{combo['style'].title()} {combo['room'].title()} Property {i} with {combo['feature'].replace('_', ' ')}" if is_comp_match else f"{style.title()} Property {i} with {feat.replace('_', ' ')}",
            "bhk": f"{(i % 4) + 1} BHK",
            "style_tags": list(set(style_tag_list)),
            "images": [
                {
                    "id": i * 10 + j,
                    "room_type": combo["room"] if is_comp_match else rooms[j % len(rooms)],
                    "style": combo["style"] if is_comp_match else style,
                    "features": [combo["feature"], feat] if is_comp_match else [feat]
                }
                for j in range(4)
            ]
        })
    return catalog
