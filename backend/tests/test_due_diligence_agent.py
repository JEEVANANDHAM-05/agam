"""
Smoke & Unit Tests for Phase 0 and Phase 1: Due-Diligence Agent & Agentic Common Architecture.
"""

import os
import sys
import unittest
from typing import Dict, Any

# Ensure backend root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.agents.common.schemas import DueDiligenceReport, Defect, SeverityLevel
from app.agents.common.llm import get_local_llm, get_cloud_llm
from app.agents.due_diligence.pdf_extractor import extract_text_from_pdf_with_ocr
from app.agents.due_diligence.graph import (
    DueDiligenceGraphPipeline,
    extract_defects_node,
    classify_severity_node,
    verify_classifications_node,
    cross_reference_photos_node,
    estimate_costs_node,
    synthesize_report_node,
    DueDiligenceState
)
from app.services.document_agent import DocumentAgent


class TestDueDiligenceAgent(unittest.TestCase):

    def test_phase_0_schema_validation(self):
        """Verify Pydantic v2 DueDiligenceReport schema validation."""
        defect = Defect(
            category="Plumbing",
            issue="Water seepage under sink",
            severity=SeverityLevel.medium,
            source_quote="Moisture seepage observed under bathroom sink.",
            confidence=0.88,
            estimated_repair_cost="$300 - $600"
        )

        report = DueDiligenceReport(
            overall_condition="Needs Repair",
            risk_level="Moderate",
            summary="Inspection report indicates minor plumbing defect under sink.",
            defects=[defect],
            red_flags=["Address water seepage to avoid mold."],
            positive_highlights=["Roof in good condition."],
            overall_score=7.8,
            verdict="Proceed with credit allowance.",
            citations=["Moisture seepage observed under bathroom sink."]
        )

        data = report.model_dump()
        self.assertEqual(data["overall_condition"], "Needs Repair")
        self.assertEqual(len(data["defects"]), 1)
        self.assertEqual(data["defects"][0]["category"], "Plumbing")
        self.assertEqual(data["citations"], ["Moisture seepage observed under bathroom sink."])

    def test_phase_0_llm_factory(self):
        """Verify LLM factory returns non-null models for local and cloud."""
        local_llm = get_local_llm()
        self.assertIsNotNone(local_llm)

        cloud_llm = get_cloud_llm()
        self.assertIsNotNone(cloud_llm)

    def test_phase_1_graph_pipeline_nodes(self):
        """Verify state transitions through all 6 nodes of the DueDiligenceGraph."""
        initial_state: DueDiligenceState = {
            "file_path": "dummy.pdf",
            "doc_type": "inspection_report",
            "property_id": 1,
            "raw_text": "Sample inspection text. Roof shingles in fair condition. Moisture seepage noted near master bathroom fixtures. Electrical panel updated.",
            "defects": [],
            "verifier_feedback": [],
            "retry_count": 0,
            "photo_correlation_summary": {},
            "report": None,
            "citations": [],
            "error": None
        }

        # Step 1: Extract defects
        s1 = extract_defects_node(initial_state)
        self.assertIn("defects", s1)
        self.assertIsInstance(s1["defects"], list)

        # Step 2: Classify severity
        s2 = classify_severity_node(s1)
        for d in s2["defects"]:
            self.assertIn("severity", d)
            self.assertIn("source_quote", d)

        # Step 3: Verify classifications
        s3 = verify_classifications_node(s2)
        self.assertIsNotNone(s3)

        # Step 4: Cross-reference photos
        s4 = cross_reference_photos_node(s3)
        self.assertIn("photo_correlation_summary", s4)

        # Step 5: Estimate costs
        s5 = estimate_costs_node(s4)
        for d in s5["defects"]:
            self.assertIn("estimated_repair_cost", d)

        # Step 6: Synthesize report
        s6 = synthesize_report_node(s5)
        self.assertIn("report", s6)
        report = s6["report"]
        self.assertIn(report["overall_condition"], ("Good", "Fair", "Needs Repair", "Severe Defects"))
        self.assertIn("citations", report)
        self.assertIsInstance(report["citations"], list)

    def test_phase_1_security_hard_constraint_audit(self):
        """
        Hard Constraint Verification:
        Verify no import or usage of Groq/cloud LLM APIs exists inside app/agents/due_diligence/.
        """
        due_diligence_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app", "agents", "due_diligence"))

        cloud_keywords = ["GroqService", "from app.services.groq_service", "import Groq", "ChatGroq", "openai", "anthropic"]

        for root, _, files in os.walk(due_diligence_dir):
            for file in files:
                if file.endswith(".py"):
                    filepath = os.path.join(root, file)
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                        for keyword in cloud_keywords:
                            self.assertNotIn(keyword, content, f"Hard Constraint Violated: Found '{keyword}' in {filepath}")


if __name__ == "__main__":
    unittest.main()
