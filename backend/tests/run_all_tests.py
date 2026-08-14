"""
Master Test Suite Runner for Agam 2.0 Agentic Architecture (Phases 0 to 7).
Runs unit tests across all test modules and generates execution status metrics.
"""

import os
import sys
import unittest

# Ensure backend root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tests.test_due_diligence_agent import TestDueDiligenceAgent
from tests.test_verification_and_faiss import TestPhase2VerificationAgent, TestPhase3FAISSPreFilter
from tests.test_background_jobs_and_tracing import TestPhase4BackgroundJobs, TestPhase5Tracing
from tests.test_concierge_and_coach import TestPhase6ConciergeAgent, TestPhase7SellerCoachAgent
from tests.test_search_enhancements import TestSearchEnhancements


def run_master_test_suite():
    suite = unittest.TestSuite()

    loader = unittest.TestLoader()
    suite.addTests(loader.loadTestsFromTestCase(TestDueDiligenceAgent))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase2VerificationAgent))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase3FAISSPreFilter))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase4BackgroundJobs))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase5Tracing))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase6ConciergeAgent))
    suite.addTests(loader.loadTestsFromTestCase(TestPhase7SellerCoachAgent))
    suite.addTests(loader.loadTestsFromTestCase(TestSearchEnhancements))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "="*60)
    print(f"Master Test Suite Execution Summary:")
    print(f"Total Tests Run: {result.testsRun}")
    print(f"Passed: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*60)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_master_test_suite()
    sys.exit(0 if success else 1)
