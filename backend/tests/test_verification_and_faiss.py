"""
Smoke & Unit Tests for Phase 2 (Verification Agent) and Phase 3 (FAISS Pre-Filter).
"""

import os
import sys
import time
import unittest
import numpy as np

# Ensure backend root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.agents.verification.graph import (
    compare_claims_node,
    persist_flags_node,
    admin_escalation_node,
    run_rule_based_verification,
    VerificationState
)
from app.vector_store.faiss_index import store_vector, search_vector


class TestPhase2VerificationAgent(unittest.TestCase):

    def test_mismatch_claim_detection(self):
        """Verify verification agent detects claim vs photo evidence mismatch."""
        initial_state: VerificationState = {
            "property_id": 99,
            "title": "Luxury 3 BHK Penthouse",
            "description": "Spacious 3 BHK with ocean view.",
            "bhk": "3 BHK",
            "room_type_distribution": {"living_room": 2, "kitchen": 1},  # 0 bedrooms
            "due_diligence_defects": [
                {"category": "Roofing", "issue": "Severe roof water leak", "severity": "high"}
            ],
            "flags": [],
            "db_session": None,
            "has_high_severity": False
        }

        state = compare_claims_node(initial_state)
        flags = state.get("flags", [])

        self.assertTrue(len(flags) >= 1)
        has_bedroom_flag = any(f.get("flag_type") == "bedroom_count_mismatch" for f in flags)
        has_defect_flag = any(f.get("flag_type") == "defect_contradiction" for f in flags)

        self.assertTrue(has_bedroom_flag or has_defect_flag)
        self.assertTrue(state.get("has_high_severity"))

    def test_rule_based_anti_fraud_checker(self):
        """Verify deterministic fallback rule checker produces high severity flags."""
        flags = run_rule_based_verification(
            bhk="3 BHK",
            description="3 BHK apartment",
            dist={"bathroom": 1},
            defects=[{"category": "Plumbing", "issue": "Main pipe burst", "severity": "high"}]
        )
        self.assertTrue(len(flags) >= 1)
        severities = [f["severity"] for f in flags]
        self.assertIn("high", severities)


class TestPhase3FAISSPreFilter(unittest.TestCase):

    def test_candidate_pre_filtering(self):
        """Verify search_vector strictly restricts results to candidate_image_ids."""
        # Insert test vectors into FAISS index
        v1 = np.random.rand(512).astype("float32")
        v2 = np.random.rand(512).astype("float32")
        v3 = np.random.rand(512).astype("float32")

        store_vector(v1, property_image_id=101)
        store_vector(v2, property_image_id=102)
        store_vector(v3, property_image_id=103)

        start_time = time.time()
        # Restrict candidate set strictly to [102]
        results = search_vector(v2, top_k=5, candidate_image_ids=[102])
        elapsed_ms = (time.time() - start_time) * 1000

        self.assertIn(102, results)
        self.assertNotIn(101, results)
        self.assertNotIn(103, results)
        self.assertLess(elapsed_ms, 50.0)  # Sub-50ms query response

    def test_empty_candidate_set(self):
        """Verify empty candidate set returns empty list immediately."""
        v = np.random.rand(512).astype("float32")
        results = search_vector(v, top_k=5, candidate_image_ids=[])
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
