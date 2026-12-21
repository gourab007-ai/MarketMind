"""
Tests for Feature Engineering & Within-Ticker QoQ Metric Calculations
"""

import unittest
import numpy as np
import pandas as pd

from src.features.feature_builder import add_sentiment_deltas, compute_qoq_metrics


class TestFeatureBuilderQoQ(unittest.TestCase):
    def test_no_cross_ticker_qoq_comparison(self):
        """QoQ deltas must group strictly by ticker even when call_ids are interleaved."""
        calls = pd.DataFrame([
            {"call_id": 1, "ticker": "AMD", "quarter": "Q4", "fiscal_year": 2024},
            {"call_id": 2, "ticker": "NVDA", "quarter": "Q1", "fiscal_year": 2025},
            {"call_id": 3, "ticker": "AMD", "quarter": "Q1", "fiscal_year": 2025},
            {"call_id": 4, "ticker": "NVDA", "quarter": "Q2", "fiscal_year": 2025},
        ])
        metrics = pd.DataFrame([
            {"call_id": 1, "metric_name": "revenue", "value": 6.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 2, "metric_name": "revenue", "value": 26.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 3, "metric_name": "revenue", "value": 6.6, "unit": "USD_B", "is_guidance": False},
            {"call_id": 4, "metric_name": "revenue", "value": 30.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 1, "metric_name": "non_gaap_gross_margin", "value": 52.0, "unit": "percent", "is_guidance": False},
            {"call_id": 2, "metric_name": "non_gaap_gross_margin", "value": 75.0, "unit": "percent", "is_guidance": False},
            {"call_id": 3, "metric_name": "non_gaap_gross_margin", "value": 54.0, "unit": "percent", "is_guidance": False},
            {"call_id": 4, "metric_name": "non_gaap_gross_margin", "value": 76.5, "unit": "percent", "is_guidance": False},
        ])
        res = compute_qoq_metrics(calls, metrics).set_index("call_id")

        # First quarter for each ticker must be NaN (never compared across companies)
        self.assertTrue(pd.isna(res.loc[1, "revenue_qoq_pct"]))
        self.assertTrue(pd.isna(res.loc[2, "revenue_qoq_pct"]))
        self.assertTrue(pd.isna(res.loc[2, "margin_qoq_pp"]))

        # Fiscal year transition Q4 FY2024 -> Q1 FY2025 for AMD: (6.6 - 6.0) / 6.0 * 100 = +10.0%
        self.assertAlmostEqual(res.loc[3, "revenue_qoq_pct"], 10.0, places=3)
        self.assertAlmostEqual(res.loc[3, "margin_qoq_pp"], 2.0, places=3)

        # NVDA Q1 -> Q2 FY2025: (30 - 26) / 26 * 100 = 15.3846%
        self.assertAlmostEqual(res.loc[4, "revenue_qoq_pct"], (4.0 / 26.0) * 100.0, places=3)
        self.assertAlmostEqual(res.loc[4, "margin_qoq_pp"], 1.5, places=3)

    def test_missing_previous_quarter_gap_yields_nan(self):
        """Skipping a quarter (Q1 -> Q3) must not compute a fake QoQ change."""
        calls = pd.DataFrame([
            {"call_id": 10, "ticker": "INTC", "quarter": "Q1", "fiscal_year": 2024},
            {"call_id": 11, "ticker": "INTC", "quarter": "Q3", "fiscal_year": 2024},
        ])
        metrics = pd.DataFrame([
            {"call_id": 10, "metric_name": "revenue", "value": 12.7, "unit": "USD_B", "is_guidance": False},
            {"call_id": 11, "metric_name": "revenue", "value": 13.3, "unit": "USD_B", "is_guidance": False},
        ])
        res = compute_qoq_metrics(calls, metrics).set_index("call_id")
        self.assertTrue(pd.isna(res.loc[10, "revenue_qoq_pct"]))
        self.assertTrue(pd.isna(res.loc[11, "revenue_qoq_pct"]))

    def test_unit_consistency_and_ignores_yoy_percentages_and_guidance(self):
        """revenue_growth_yoy (percent) and guidance rows must never pollute revenue_qoq_pct."""
        calls = pd.DataFrame([
            {"call_id": 20, "ticker": "ASML", "quarter": "Q1", "fiscal_year": 2024},
            {"call_id": 21, "ticker": "ASML", "quarter": "Q2", "fiscal_year": 2024},
        ])
        metrics = pd.DataFrame([
            {"call_id": 20, "metric_name": "revenue", "value": 5.3, "unit": "EUR_B", "is_guidance": False},
            {"call_id": 20, "metric_name": "revenue_growth_yoy", "value": 180.0, "unit": "percent", "is_guidance": False},
            {"call_id": 20, "metric_name": "guidance_revenue", "value": 6.0, "unit": "EUR_B", "is_guidance": True},
            {"call_id": 21, "metric_name": "revenue", "value": 6.2, "unit": "EUR_B", "is_guidance": False},
            {"call_id": 21, "metric_name": "revenue", "value": 99.0, "unit": "USD_B", "is_guidance": False},
        ])
        res = compute_qoq_metrics(calls, metrics).set_index("call_id")
        expected_qoq = ((6.2 - 5.3) / 5.3) * 100.0
        self.assertAlmostEqual(res.loc[21, "revenue_qoq_pct"], expected_qoq, places=3)
        self.assertEqual(res.loc[21, "revenue_unit"], "EUR_B")

    def test_unresolved_mislabeled_pdf_excluded_from_lag_chain(self):
        """Unresolved/mislabeled records must not contaminate adjacent quarters' QoQ deltas."""
        calls = pd.DataFrame([
            {"call_id": 1, "ticker": "NVDA", "quarter": "Q3", "fiscal_year": 2024, "date_verification_status": "verified_pdf_header"},
            {"call_id": 2, "ticker": "NVDA", "quarter": "Q4", "fiscal_year": 2024, "date_verification_status": "unresolved_mislabeled_pdf"},
            {"call_id": 3, "ticker": "NVDA", "quarter": "Q1", "fiscal_year": 2025, "date_verification_status": "verified_pdf_header"},
        ])
        metrics = pd.DataFrame([
            {"call_id": 1, "metric_name": "revenue", "value": 18.1, "unit": "USD_B", "is_guidance": False},
            {"call_id": 2, "metric_name": "revenue", "value": 26.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 3, "metric_name": "revenue", "value": 26.0, "unit": "USD_B", "is_guidance": False},
        ])
        res = compute_qoq_metrics(calls, metrics).set_index("call_id")
        self.assertTrue(pd.isna(res.loc[2, "revenue_qoq_pct"]))
        # Q1 FY2025 has no verified Q4 FY2024 predecessor -> must be NaN (not 0.0% from mislabeled Q4)
        self.assertTrue(pd.isna(res.loc[3, "revenue_qoq_pct"]))

    def test_sentiment_deltas_preserve_missingness_and_fiscal_order(self):
        """Sentiment deltas must not compare real sentiment against an imputed zero."""
        df = pd.DataFrame([
            {"call_id": 1, "ticker": "INTC", "quarter": "Q1", "fiscal_year": 2024, "sent_ceo": 0.50, "sent_cfo": np.nan},
            {"call_id": 2, "ticker": "INTC", "quarter": "Q2", "fiscal_year": 2024, "sent_ceo": np.nan, "sent_cfo": 0.40},
            {"call_id": 3, "ticker": "INTC", "quarter": "Q3", "fiscal_year": 2024, "sent_ceo": 0.30, "sent_cfo": 0.55},
        ])
        out = add_sentiment_deltas(df).set_index("call_id")
        self.assertTrue(pd.isna(out.loc[1, "sent_ceo_delta"]))
        self.assertTrue(pd.isna(out.loc[2, "sent_ceo_delta"]))
        self.assertTrue(pd.isna(out.loc[3, "sent_ceo_delta"]))  # prev Q2 was NaN
        self.assertTrue(pd.isna(out.loc[2, "sent_cfo_delta"]))  # prev Q1 was NaN
        self.assertAlmostEqual(out.loc[3, "sent_cfo_delta"], 0.15, places=4)


if __name__ == "__main__":
    unittest.main()
