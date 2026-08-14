"""
Smoke & Unit Tests for Phase 6 (Buyer Concierge Agent) and Phase 7 (Seller Coach Agent).
"""

import os
import sys
import unittest

# Ensure backend root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.agents.concierge.graph import ConciergeAgentPipeline, ConciergeTools
from app.agents.coach.chain import SellerCoachChain


class TestPhase6ConciergeAgent(unittest.TestCase):

    def test_concierge_filter_accumulation(self):
        """Verify multi-turn concierge conversation accumulates search filters."""
        pipeline = ConciergeAgentPipeline()

        # Turn 1
        res1 = pipeline.process_turn(
            db=None,
            message="Show me 3 BHK apartments in downtown",
            session_id="test-session-123"
        )
        self.assertEqual(res1["accumulated_filters"].get("bhk"), "3 BHK")

        # Turn 2: narrowing search with balcony keyword
        res2 = pipeline.process_turn(
            db=None,
            message="now only show properties with a balcony",
            session_id="test-session-123"
        )
        self.assertEqual(res2["accumulated_filters"].get("bhk"), "3 BHK")
        self.assertTrue(res2["accumulated_filters"].get("balcony"))


class TestPhase7SellerCoachAgent(unittest.TestCase):

    def test_seller_coach_chain_fallback(self):
        """Verify SellerCoachChain generates actionable recommendations."""
        coach = SellerCoachChain()
        mock_image_data = [
            {"id": 1, "room_type": "kitchen", "quality_score": 3.4, "tags": ["kitchen"], "is_cover": False},
            {"id": 2, "room_type": "bedroom", "quality_score": 8.1, "tags": ["bedroom"], "is_cover": True}
        ]

        class DummyProp:
            id = 10
            title = "Sample Apartment"
            quality_score = 5.75

        res = coach._build_rule_based_suggestions(DummyProp(), mock_image_data)
        self.assertIn("actionable_suggestions", res)
        self.assertTrue(len(res["actionable_suggestions"]) > 0)
        self.assertIn("kitchen", res["actionable_suggestions"][0].lower())


if __name__ == "__main__":
    unittest.main()
