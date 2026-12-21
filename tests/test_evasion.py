"""
Tests for Evasion Detection Module
"""

import unittest
from src.processing.evasion_detector import EvasionDetector


class TestEvasionDetector(unittest.TestCase):
    def setUp(self):
        self.detector = EvasionDetector(evasion_threshold=0.50)

    def test_evasive_quantification_refusal(self):
        question = "Can you quantify how much the export control affected profit and what percentage was lost?"
        answer = "We are monitoring the situation closely and remain focused on long-term growth opportunities."

        res = self.detector.evaluate_pair(question, answer)
        self.assertTrue(res["is_evasive"])
        self.assertGreaterEqual(res["evasion_score"], 0.50)
        self.assertIn("quantification", res["reason"].lower())

    def test_direct_numerical_response(self):
        question = "Can you tell us what revenue was for Data Center this quarter?"
        answer = "Data Center revenue was $39 billion, up 73% year-on-year."

        res = self.detector.evaluate_pair(question, answer)
        self.assertFalse(res["is_evasive"])
        self.assertLess(res["evasion_score"], 0.40)

    def test_three_rules_independently(self):
        """Verify Quantitative Avoidance, Hedging Phrases, and Brevity Anomaly rules independently."""
        # Rule 1 alone (long non-numeric answer to quant question -> 0.10 + 0.40 = 0.50 -> evasive)
        r1 = self.detector.evaluate_pair(
            "How much did automotive revenue grow this quarter?",
            " ".join(["qualitative"] * 30),
        )
        self.assertAlmostEqual(r1["evasion_score"], 0.50, places=3)
        self.assertTrue(r1["is_evasive"])

        # Rule 2: 1 hedging phrase alone -> 0.10 + 0.20 = 0.30 (below threshold); 2 phrases -> 0.50 (evasive)
        r2_one = self.detector.evaluate_pair(
            "What are customer demand trends?",
            "It is too early to tell given the broad ecosystem of partners " + " ".join(["context"] * 25),
        )
        self.assertAlmostEqual(r2_one["evasion_score"], 0.30, places=3)
        self.assertFalse(r2_one["is_evasive"])

        r2_two = self.detector.evaluate_pair(
            "What are customer demand trends?",
            "It is too early to tell and hard to predict right now " + " ".join(["context"] * 25),
        )
        self.assertAlmostEqual(r2_two["evasion_score"], 0.50, places=3)
        self.assertTrue(r2_two["is_evasive"])

        # Rule 3: brevity (<25 words, no numbers) alone -> 0.10 + 0.15 = 0.25 (not evasive alone)
        r3 = self.detector.evaluate_pair("Are wafer costs rising?", "Yes, slightly on leading nodes.")
        self.assertAlmostEqual(r3["evasion_score"], 0.25, places=3)
        self.assertFalse(r3["is_evasive"])


if __name__ == "__main__":
    unittest.main()
