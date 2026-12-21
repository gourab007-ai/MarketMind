"""
Tests for Financial Metric Extraction Module
"""

import unittest
from src.processing.metric_extractor import FinancialMetricExtractor
from src.db.models import SpeakerRole


class TestFinancialMetricExtractor(unittest.TestCase):
    def setUp(self):
        self.extractor = FinancialMetricExtractor()

    def test_extract_reported_revenue(self):
        sentence = "We delivered another strong quarter with revenue of $44 billion, up 69% year-over-year."
        metrics = self.extractor.extract_from_sentence(
            sentence=sentence,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=False,
            call_period="Q1 FY2026",
        )
        metric_names = [m["metric_name"] for m in metrics]
        self.assertIn("revenue", metric_names)
        self.assertIn("revenue_growth_yoy", metric_names)

        rev = next(m for m in metrics if m["metric_name"] == "revenue")
        self.assertEqual(rev["value"], 44.0)
        self.assertEqual(rev["unit"], "USD_B")
        self.assertFalse(rev["is_guidance"])

    def test_extract_guidance_revenue(self):
        sentence = "Total revenue is expected to be $45 billion, plus or minus 2%."
        metrics = self.extractor.extract_from_sentence(
            sentence=sentence,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=True,
            call_period="Q1 FY2026",
        )
        guidance = next((m for m in metrics if m["metric_name"] == "guidance_revenue"), None)
        self.assertIsNotNone(guidance)
        self.assertEqual(guidance["value"], 45.0)
        self.assertTrue(guidance["is_guidance"])

    def test_extract_eps_and_margins(self):
        sentence = "Non-GAAP diluted EPS was $1.07, and gross margin reached 54.0%."
        metrics = self.extractor.extract_from_sentence(
            sentence=sentence,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=False,
            call_period="Q4 FY2023",
        )
        names = {m["metric_name"] for m in metrics}
        self.assertTrue(any("gross_margin" in name or "eps" in name for name in names))

    def test_excludes_forward_guidance_and_annual_revenue_from_actuals(self):
        guidance_sent = "We expect second-quarter revenue of $11.5 billion to $12.5 billion."
        m_guide = self.extractor.extract_from_sentence(
            sentence=guidance_sent,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=False,
            call_period="Q1 FY2023",
        )
        self.assertFalse(any(m["metric_name"] == "revenue" and not m["is_guidance"] for m in m_guide))

        annual_sent = "Full year revenue was $27 billion, flat from the prior year."
        m_ann = self.extractor.extract_from_sentence(
            sentence=annual_sent,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=False,
            call_period="Q4 FY2023",
        )
        self.assertEqual([m for m in m_ann if m["metric_name"] == "revenue"], [])

    def test_clause_level_gaap_and_non_gaap_gross_margin_disambiguation(self):
        sentence = "Moving to the rest of the P&L, GAAP gross margin was 43.5% and non-GAAP gross margin was 45.9%."
        metrics = self.extractor.extract_from_sentence(
            sentence=sentence,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=False,
            call_period="Q2 FY2023",
        )
        by_name = {m["metric_name"]: m["value"] for m in metrics}
        self.assertEqual(by_name.get("gaap_gross_margin"), 43.5)
        self.assertEqual(by_name.get("non_gaap_gross_margin"), 45.9)

    def test_extract_eur_net_sales(self):
        sentence = "Total net sales for the quarter came in at €6.7 billion."
        metrics = self.extractor.extract_from_sentence(
            sentence=sentence,
            speaker_role=SpeakerRole.CFO,
            is_outlook_context=False,
            call_period="Q1 FY2023",
        )
        rev = next((m for m in metrics if m["metric_name"] == "revenue"), None)
        self.assertIsNotNone(rev)
        self.assertEqual(rev["value"], 6.7)
        self.assertEqual(rev["unit"], "EUR_B")
        self.assertEqual(rev["currency"], "EUR")


if __name__ == "__main__":
    unittest.main()
