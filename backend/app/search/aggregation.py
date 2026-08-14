"""
Phase 4 — Score Aggregation Layer.

Implements room-scoped max-pooling, 80th-percentile holistic pooling, photo-count
normalization curves, and style agreement signal weighting.
"""

import numpy as np
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("agam.search.aggregation")

MIN_PHOTO_PENALTY_THRESHOLD = 3
MAX_PHOTO_CAP_THRESHOLD = 15
STYLE_AGREEMENT_THRESHOLD = 0.70


# Reference mean and std per sub-query signal type precomputed across catalog embeddings
REFERENCE_SIGNAL_STATS = {
    "ROOM": {"mean": 0.26, "std": 0.05},
    "STYLE": {"mean": 0.21, "std": 0.04},
    "FEATURE": {"mean": 0.17, "std": 0.035},
    "MATERIAL": {"mean": 0.19, "std": 0.04}
}


def normalize_score(raw_score: float, ref_mean: float, ref_std: float) -> float:
    """
    Normalizes raw cosine similarity score via Z-score calibration.
    Z = (raw_score - ref_mean) / (ref_std + 1e-6)
    """
    return (float(raw_score) - float(ref_mean)) / (float(ref_std) + 1e-6)


CALIBRATION_BOUNDS = {
    "ROOM": {"min": 0.010, "max": 0.500},
    "STYLE": {"min": 0.010, "max": 0.500},
    "FEATURE": {"min": 0.010, "max": 0.500},
    "MATERIAL": {"min": 0.010, "max": 0.500}
}



def calibrate_sub_score(
    raw_score: float,
    signal_type: str = "FEATURE",
    ref_mean: Optional[float] = None,
    ref_std: Optional[float] = None
) -> float:
    """
    Calibrates raw sub-query score using balanced min-max percentile scaling per signal_type
    (ROOM, STYLE, FEATURE, MATERIAL) adapted for BLIP ITM probabilities (0.0 to 1.0).
    """
    if raw_score is None:
        raw_score = 0.05

    sig = (signal_type or "FEATURE").upper()
    bounds = CALIBRATION_BOUNDS.get(sig, {"min": 0.010, "max": 0.500})
    min_val, max_val = bounds["min"], bounds["max"]

    scaled = (float(raw_score) - min_val) / (max_val - min_val + 1e-6)
    calibrated = min(1.0, max(0.0, scaled))
    return round(float(calibrated), 4)


def aggregate_compositional_min_pooling(
    sub_scores: List[float],
    weights: Optional[List[float]] = None,
    signal_types: Optional[List[str]] = None
) -> float:
    """
    Upgrade 1: Calibrated Multi-Prompt Sub-Query Min-Pooling for Compositional Queries.
    Normalizes/calibrates scores per sub-query type (ROOM, STYLE, FEATURE, MATERIAL) before min-pooling.
    Calculates score = min(Calibrated_S_i * w_i) + 0.2 * mean(Calibrated_S_i * w_i).
    """
    if not sub_scores:
        return 0.0

    if not weights or len(weights) != len(sub_scores):
        weights = [1.0] * len(sub_scores)

    if not signal_types or len(signal_types) != len(sub_scores):
        signal_types = ["FEATURE"] * len(sub_scores)

    # 1. Calibrate each raw sub-query score against reference distribution
    calibrated_scores = [
        calibrate_sub_score(score, sig_type)
        for score, sig_type in zip(sub_scores, signal_types)
    ]

    # 2. Weighted Geometric Mean + StdDev Penalty (Step 5 Specification)
    weighted_scores = np.array([
        float(cs) * float(w if w is not None else 1.0)
        for cs, w in zip(calibrated_scores, weights)
    ])

    log_scores = np.log(np.maximum(weighted_scores, 1e-4))
    geo_mean = float(np.exp(np.mean(log_scores)))

    std_dev = float(np.std(weighted_scores))
    penalty = max(0.0, 1.0 - 0.5 * std_dev)

    final_score = geo_mean * penalty
    print(f"[LOG 3 - Score Aggregation] sub_scores={sub_scores}, calibrated={calibrated_scores}, weights={weights}, weighted={weighted_scores.tolist()}, geo_mean={geo_mean:.4f}, std_dev={std_dev:.4f}, penalty={penalty:.4f} -> final_score={final_score:.4f}")
    return round(float(final_score), 4)



def aggregate_hybrid_compositional_holistic(
    sub_scores: List[float],
    image_scores: List[Dict[str, Any]],
    style_tag: Optional[str] = None,
    signal_types: Optional[List[str]] = None,
    weights: Optional[List[float]] = None,
    style_bonus_weight: float = 0.25
) -> float:
    """
    Refinement 2: Hybrid Compositional + Holistic Style Routing.
    Splits query into room+feature pair (scored via compositional min-pooling) and style adjective
    (scored via percentile-aggregated style agreement).
    Combines: final_score = compositional_score * (1.0 + style_bonus).
    """
    if not sub_scores:
        return 0.0

    # 1. Filter sub_scores and signal_types to room+feature pairs (exclude pure STYLE from min-pooling)
    comp_scores = []
    comp_types = []
    comp_weights = []

    if signal_types:
        for idx, (score, stype) in enumerate(zip(sub_scores, signal_types)):
            w = weights[idx] if (weights and idx < len(weights)) else 1.0
            if stype.upper() in ["ROOM", "FEATURE", "MATERIAL"]:
                comp_scores.append(score)
                comp_types.append(stype)
                comp_weights.append(w)
            elif stype.upper() == "STYLE" and not style_tag:
                # If no explicit style_tag passed, extract style signal prompt for holistic calculation
                style_tag = "style"

    if not comp_scores:
        comp_scores = sub_scores
        comp_types = signal_types
        comp_weights = weights

    if not comp_weights or len(comp_weights) != len(comp_scores):
        comp_weights = [1.0] * len(comp_scores)

    # 2. Compositional Min-Pooling score on room+feature signal pair
    comp_score = aggregate_compositional_min_pooling(
        sub_scores=comp_scores,
        weights=comp_weights,
        signal_types=comp_types
    )

    # 3. Percentile-Aggregated Holistic Style Agreement calculation
    style_bonus = 0.0
    if style_tag and image_scores and len(image_scores) >= 1:
        matching_count = 0
        total_tagged = 0
        for img in image_scores:
            tags = img.get("style_tags", [])
            if tags:
                total_tagged += 1
                if any((t.get("tag") if isinstance(t, dict) else str(t)).lower() == style_tag.lower() for t in tags):
                    matching_count += 1
        if total_tagged > 0:
            ratio = matching_count / float(total_tagged)
            style_bonus = ratio * style_bonus_weight

    final_score = comp_score * (1.0 + style_bonus)
    return round(float(final_score), 4)


def aggregate_room_scoped(image_scores: List[Dict[str, Any]], target_room: Optional[str] = None) -> float:
    """
    Max-pooling aggregation restricted to images matching target_room.
    """
    if not image_scores:
        return 0.0

    filtered_scores = []
    if target_room:
        target_clean = target_room.lower()
        for item in image_scores:
            rt = (item.get("room_type") or "").lower()
            if target_clean in rt:
                filtered_scores.append(item.get("score", 0.0))

    if not filtered_scores:
        filtered_scores = [item.get("score", 0.0) for item in image_scores]

    raw_score = float(np.max(filtered_scores))
    norm_factor = compute_photo_count_normalization(len(image_scores))
    return round(raw_score * norm_factor, 4)


def aggregate_holistic(
    image_scores: List[Dict[str, Any]],
    target_style: Optional[str] = None
) -> float:
    """
    80th-percentile pooling across property image scores.
    Includes style agreement bonus if >= 70% of tagged images agree.
    """
    if not image_scores:
        return 0.0

    scores = [float(item.get("score", 0.0)) for item in image_scores]

    # 80th-percentile score calculation
    p80_score = float(np.percentile(scores, 80))

    # Check >= 70% style tag agreement signal
    style_bonus = 1.0
    if target_style and len(image_scores) >= 2:
        matching_style_count = 0
        total_tagged = 0

        for item in image_scores:
            tags = item.get("style_tags", [])
            if tags:
                total_tagged += 1
                if any((t.get("tag") if isinstance(t, dict) else str(t)).lower() == target_style.lower() for t in tags):
                    matching_style_count += 1

        if total_tagged > 0:
            ratio = matching_style_count / float(total_tagged)
            if ratio >= STYLE_AGREEMENT_THRESHOLD:
                style_bonus = 1.15  # 15% bonus for high style agreement consistency
                logger.debug(f"Applied style agreement bonus (ratio: {ratio:.2f}) for style {target_style}")

    norm_factor = compute_photo_count_normalization(len(image_scores))
    final_score = p80_score * style_bonus * norm_factor
    return round(final_score, 4)


def compute_photo_count_normalization(photo_count: int) -> float:
    """
    Calculates mild penalty for properties with < 3 photos,
    and diminishing-returns cap for properties with > 15 photos.
    """
    if photo_count <= 0:
        return 0.5
    elif photo_count == 1:
        return 0.85
    elif photo_count == 2:
        return 0.93
    elif photo_count <= MAX_PHOTO_CAP_THRESHOLD:
        return 1.0
    else:
        # Diminishing returns cap above 15 photos
        extra = photo_count - MAX_PHOTO_CAP_THRESHOLD
        cap_factor = 1.0 + min(0.05, extra * 0.005)
        return cap_factor
