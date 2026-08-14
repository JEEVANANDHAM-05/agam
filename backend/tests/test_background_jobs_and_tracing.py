"""
Smoke & Unit Tests for Phase 4 (Background Job Execution) and Phase 5 (Tracing & Observability).
"""

import os
import sys
import unittest

# Ensure backend root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.workers.job_queue import enqueue_document_analysis
from app.agents.common.tracing import traced_node


class TestPhase4BackgroundJobs(unittest.TestCase):

    def test_enqueue_document_analysis(self):
        """Verify enqueue_document_analysis generates job_id immediately."""
        job_id = enqueue_document_analysis(doc_id=999, property_id=888)
        self.assertIsNotNone(job_id)
        self.assertTrue(job_id.startswith("job-"))


class TestPhase5Tracing(unittest.TestCase):

    def test_traced_node_decorator(self):
        """Verify @traced_node decorator wraps node functions without throwing exceptions."""

        @traced_node("test_mock_node")
        def dummy_node(state):
            state["counter"] = state.get("counter", 0) + 1
            return state

        result = dummy_node({"document_id": 123, "counter": 0})
        self.assertEqual(result["counter"], 1)


if __name__ == "__main__":
    unittest.main()
