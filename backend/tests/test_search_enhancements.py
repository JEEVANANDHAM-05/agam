"""
Smoke & Unit Tests for Agam 2.0 Dynamic Search Enhancements (CLIP + BLIP Architecture).
"""

import os
import sys
import unittest

# Ensure backend root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config_style_vocab import STYLE_LABELS
from app.services.clip_service import classify_style_multi_label
from app.services.blip_service import generate_caption, rerank_candidates
from app.agents.search.query_decomposer import decompose_query, _build_fallback_plan
from app.search.aggregation import (
    aggregate_room_scoped,
    aggregate_holistic,
    compute_photo_count_normalization
)


class TestSearchEnhancements(unittest.TestCase):

    def test_style_vocabulary_vocab(self):
        """Verify style labels vocabulary configuration."""
        self.assertTrue(len(STYLE_LABELS) >= 10)
        self.assertIn("modern", STYLE_LABELS)
        self.assertIn("traditional", STYLE_LABELS)

    def test_blip_short_circuit_and_caching(self):
        """Verify BLIP ITM reranking short-circuit on dominant CLIP candidate margin."""
        candidates = [101, 102, 103]
        # Candidate 1 holds dominant margin (0.90 - 0.70 = 0.20 > 0.15 margin)
        clip_scores = [0.90, 0.70, 0.65]

        reranked = rerank_candidates("modern kitchen", candidates, k=50, clip_scores=clip_scores)
        self.assertEqual(reranked, candidates)  # Unchanged ordering due to short-circuit

    def test_query_decomposition_fallback(self):
        """Verify fallback plan handles ambiguous queries gracefully."""
        plan = _build_fallback_plan("traditional house")
        self.assertEqual(plan.query_type, "holistic")
        self.assertIn("traditional house", plan.sub_queries[0].prompt)

    def test_photo_count_normalization(self):
        """Verify photo-count normalization curve applies mild penalty for <3 photos and cap for >15."""
        norm_1 = compute_photo_count_normalization(1)
        norm_5 = compute_photo_count_normalization(5)
        norm_20 = compute_photo_count_normalization(20)

        self.assertLess(norm_1, norm_5)
        self.assertEqual(norm_5, 1.0)
        self.assertGreater(norm_20, 1.0)

    def test_aggregation_pooling(self):
        """Verify max-pooling and 80th-percentile holistic pooling behavior."""
        image_scores = [
            {"score": 0.95, "room_type": "kitchen"},
            {"score": 0.60, "room_type": "bedroom"},
            {"score": 0.40, "room_type": "bathroom"}
        ]

        room_scoped = aggregate_room_scoped(image_scores, target_room="kitchen")
        holistic = aggregate_holistic(image_scores, target_style=None)

        self.assertTrue(room_scoped > 0.0)
        self.assertTrue(holistic > 0.0)
        self.assertGreaterEqual(room_scoped, holistic)


if __name__ == "__main__":
    unittest.main()
