"""
Tests for feature and prediction drift monitoring engine.
"""

import json
from pathlib import Path
import unittest
import numpy as np

from src.models.monitoring import (
    calculate_psi,
    calculate_ks,
    DriftMonitor,
    PSI_STABLE_THRESHOLD,
    PSI_CRITICAL_THRESHOLD,
)


HAS_LOCAL_DRIFT_INPUTS = (
    (Path("models/final_model.pkl").exists() or Path("models/lightgbm_marketmind_v1.pkl").exists())
    and (Path("data/processed/train_matrix.parquet").exists() or Path("data/processed/features/train_matrix.parquet").exists())
)


class TestDriftMonitoring(unittest.TestCase):
    def test_psi_identical_distributions(self):
        """PSI of identical distributions should be ~0.0."""
        np.random.seed(42)
        ref = np.random.normal(loc=0.0, scale=1.0, size=500)
        cur = np.random.normal(loc=0.0, scale=1.0, size=500)
        psi = calculate_psi(ref, cur)
        self.assertLess(psi, PSI_STABLE_THRESHOLD)

    def test_psi_drifted_distribution(self):
        """PSI of significantly shifted distribution should exceed critical threshold."""
        np.random.seed(42)
        ref = np.random.normal(loc=0.0, scale=1.0, size=500)
        cur = np.random.normal(loc=2.5, scale=1.0, size=500)
        psi = calculate_psi(ref, cur)
        self.assertGreater(psi, PSI_CRITICAL_THRESHOLD)

    def test_psi_edge_cases(self):
        """PSI handles constant values, empty arrays, and NaNs without crashing."""
        self.assertEqual(calculate_psi(np.array([]), np.array([])), 0.0)
        self.assertEqual(calculate_psi(np.array([5.0, 5.0]), np.array([5.0, 5.0])), 0.0)
        self.assertEqual(calculate_psi(np.array([np.nan, 1.0]), np.array([1.0, np.nan])), 0.0)

    def test_ks_statistic_and_pvalue(self):
        """Kolmogorov-Smirnov test detects significant distributional difference."""
        np.random.seed(42)
        ref = np.random.normal(loc=0.0, scale=1.0, size=200)
        cur = np.random.normal(loc=3.0, scale=1.0, size=200)
        res = calculate_ks(ref, cur)
        self.assertIn("statistic", res)
        self.assertIn("p_value", res)
        self.assertTrue(res["drift_detected"])
        self.assertLess(res["p_value"], 0.05)

    @unittest.skipUnless(HAS_LOCAL_DRIFT_INPUTS, "Requires local feature matrix and trained model artifacts")
    def test_drift_monitor_analysis_schema(self):
        """DriftMonitor returns complete structured report dictionary."""
        monitor = DriftMonitor()
        report = monitor.run_drift_analysis()

        self.assertIn("overall_status", report)
        self.assertIn(report["overall_status"], ["HEALTHY", "WARNING", "CRITICAL"])
        self.assertIn("feature_metrics", report)
        self.assertIn("prediction_drift", report)
        self.assertIn("recommendations", report)

        # Ensure all 13 features are evaluated
        self.assertEqual(len(report["feature_metrics"]), 13)
        for feat, metrics in report["feature_metrics"].items():
            self.assertIn("psi", metrics)
            self.assertIn("ks_statistic", metrics)
            self.assertIn("drift_level", metrics)
            self.assertIn(metrics["drift_level"], ["STABLE", "MODERATE", "CRITICAL"])

    @unittest.skipUnless(HAS_LOCAL_DRIFT_INPUTS, "Requires local feature matrix and trained model artifacts")
    def test_drift_report_generation(self):
        """DriftMonitor saves valid JSON and HTML reports."""
        monitor = DriftMonitor()
        report = monitor.run_drift_analysis()
        json_path, html_path = monitor.save_reports(report)

        self.assertTrue(json_path.exists())
        self.assertTrue(html_path.exists())

        with open(json_path) as f:
            saved_json = json.load(f)
        self.assertEqual(saved_json["total_features_evaluated"], 13)

        html_text = html_path.read_text(encoding="utf-8")
        self.assertIn("MarketMind — Feature & Prediction Drift Monitor", html_text)

    @unittest.skipUnless(HAS_LOCAL_DRIFT_INPUTS and Path("reports/drift_report.json").exists(), "Requires local dataset, model, and drift report artifacts")
    def test_zero_variance_and_psi_ks_separation(self):
        """Zero-variance features must be flagged NOT_APPLICABLE and PSI never conflated with KS significance."""
        monitor = DriftMonitor()
        report = monitor.run_drift_analysis(ref_years=[2023, 2024], cur_years=[2026])

        self.assertEqual(report["reference_years"], [2023, 2024])
        self.assertEqual(report["current_years"], [2026])
        self.assertIn("discrepancy_count", report["zero_variance_features"])
        self.assertEqual(report["feature_metrics"]["discrepancy_count"]["psi_level"], "NOT_APPLICABLE")
        self.assertFalse(report["feature_metrics"]["discrepancy_count"]["ks_significant"])

        # High PSI without KS significance (momentum_30d: p >= 0.05) must NOT be flagged ks_significant
        mom = report["feature_metrics"]["momentum_30d"]
        self.assertGreaterEqual(mom["psi"], PSI_CRITICAL_THRESHOLD)
        self.assertFalse(mom["ks_significant"])

        # Phase 8 deliverables exist
        for p in (
            Path("reports/drift_report.json"),
            Path("reports/drift_analysis.md"),
            Path("reports/figures/drift_psi_ks_summary.png"),
            Path("reports/figures/drift_distributions.png"),
        ):
            self.assertTrue(p.exists(), f"Missing Phase 8 artifact: {p}")


if __name__ == "__main__":
    unittest.main()
