"""
Tests for ML Model (LightGBM) & SHAP Explainer Modules
"""

import json
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.explainer import predict_with_shap, predict_batch, _load_model


HAS_MODEL = Path("models/final_model.pkl").exists() or Path("models/lightgbm_marketmind_v1.pkl").exists()
HAS_MATRIX = Path("data/processed/train_matrix.parquet").exists() or Path("data/processed/features/train_matrix.parquet").exists()
HAS_REPORTS = Path("reports/model_metrics.json").exists()


class TestModelAndExplainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = Path("models/lightgbm_marketmind_v1.pkl")
        cls.features_path = Path("models/feature_columns.json")
        cls.metrics_path = Path("models/model_metrics.json")

    @unittest.skipUnless(HAS_MODEL, "Requires local trained model artifacts")
    def test_model_artifacts_exist(self):
        """Assert that trained model and metadata artifacts exist."""
        self.assertTrue(self.model_path.exists(), "Model pickle file missing")
        self.assertTrue(self.features_path.exists(), "Feature columns JSON missing")
        self.assertTrue(self.metrics_path.exists(), "Model metrics JSON missing")

    def test_feature_columns_contract(self):
        """Assert exactly 13 feature columns are expected by the trained model."""
        with open(self.features_path) as f:
            features = json.load(f)
        self.assertEqual(len(features), 13)
        expected = [
            "sent_ceo", "sent_cfo", "sent_analyst", "sent_ceo_delta", "sent_cfo_delta",
            "evasion_mean", "evasion_max", "evasive_count", "revenue_qoq_pct",
            "margin_qoq_pp", "discrepancy_count", "momentum_30d", "volatility_30d"
        ]
        self.assertEqual(sorted(features), sorted(expected))

    @unittest.skipUnless(HAS_MODEL, "Requires local trained model artifacts")
    def test_single_prediction_with_shap(self):
        """Verify single prediction outputs correct schema and valid probabilities."""
        sample_features = {
            "sent_ceo": 0.65,
            "sent_cfo": 0.50,
            "sent_analyst": 0.20,
            "sent_ceo_delta": 0.10,
            "sent_cfo_delta": 0.05,
            "evasion_mean": 0.25,
            "evasion_max": 0.40,
            "evasive_count": 1,
            "revenue_qoq_pct": 8.5,
            "margin_qoq_pp": 1.2,
            "discrepancy_count": 0,
            "momentum_30d": 5.0,
            "volatility_30d": 25.0,
        }
        res = predict_with_shap(sample_features)

        self.assertIn("predicted_label", res)
        self.assertIn(res["predicted_label"], ["POSITIVE", "NEUTRAL", "NEGATIVE"])

        # Check probabilities sum to ~1.0
        probs = res["probabilities"]
        prob_sum = sum(probs.values())
        self.assertAlmostEqual(prob_sum, 1.0, places=2)

        # Check SHAP values structure
        shap_vals = res["shap_values"]
        self.assertEqual(len(shap_vals), 13)
        self.assertTrue(all("feature" in s and "shap_value" in s for s in shap_vals))

    @unittest.skipUnless(HAS_MODEL, "Requires local trained model artifacts")
    def test_batch_prediction_with_missing_columns(self):
        """Assert predict_batch handles dataframes with missing columns without crashing."""
        df_incomplete = pd.DataFrame([
            {"sent_ceo": 0.70, "revenue_qoq_pct": 12.0},
            {"sent_ceo": -0.40, "revenue_qoq_pct": -5.0},
        ])
        res = predict_batch(df_incomplete)

        self.assertEqual(len(res), 2)
        self.assertIn("predicted_label", res.columns)
        self.assertIn("confidence", res.columns)
        self.assertTrue(all(p in ["POSITIVE", "NEUTRAL", "NEGATIVE"] for p in res["predicted_label"]))

    def test_split_leakage_guards_reject_overlap_and_bad_order(self):
        """Strict chronological split validation must reject overlapping or reversed years."""
        from src.models.trainer import validate_split_years

        # Valid strict chronological split passes
        validate_split_years([2023, 2024], [2025], [2026])

        # Legacy leaked split (2024 in both train and val) must raise ValueError
        with self.assertRaises(ValueError):
            validate_split_years([2023, 2024, 2025], [2024], [2026])

        # Val after Test must raise ValueError
        with self.assertRaises(ValueError):
            validate_split_years([2023], [2026], [2025])

    @unittest.skipUnless(HAS_MODEL and HAS_REPORTS, "Requires local trained model and report artifacts")
    def test_reproducibility_artifacts_and_strict_split_metrics(self):
        """Verify Phase 5 deliverables exist with disjoint 2023-2024 / 2025 / 2026 split metadata."""
        final_model = Path("models/final_model.pkl")
        report_metrics = Path("reports/model_metrics.json")
        report_md = Path("reports/model_evaluation.md")
        cm_png = Path("reports/confusion_matrix.png")

        for p in (final_model, report_metrics, report_md, cm_png):
            self.assertTrue(p.exists(), f"Missing artifact: {p}")

        with open(report_metrics, encoding="utf-8") as f:
            m = json.load(f)

        self.assertEqual(m["train_years"], [2023, 2024])
        self.assertEqual(m["val_years"], [2025])
        self.assertEqual(m["test_years"], [2026])
        self.assertTrue(m["split_config"]["disjoint_call_ids_verified"])
        self.assertIn("dataset_sha256", m)
        self.assertIn("random_seed", m)
        self.assertIn("package_versions", m)
        self.assertIn("majority_class", m["baselines"])
        self.assertIn("logistic_regression", m["baselines"])

    @unittest.skipUnless(HAS_MODEL, "Requires local trained model artifacts")
    def test_shap_additivity_and_class_specific_explanations(self):
        """SHAP base_value + sum(attributions) must match raw class margin for every class."""
        sample_with_nans = {
            "sent_ceo": 0.42,
            "sent_cfo": None,
            "sent_analyst": 0.15,
            "revenue_qoq_pct": 11.5,
            "margin_qoq_pp": 1.2,
            "discrepancy_count": 0,
            "momentum_30d": 6.0,
            "volatility_30d": 35.0,
        }
        for cls_name in ("NEGATIVE", "NEUTRAL", "POSITIVE"):
            res = predict_with_shap(sample_with_nans, target_class=cls_name)
            self.assertEqual(res["explained_class"], cls_name)
            self.assertLess(res["additivity_error"], 1e-6)
            self.assertEqual(len(res["shap_values"]), 13)
            cfo_item = next(x for x in res["shap_values"] if x["feature"] == "sent_cfo")
            self.assertIsNone(cfo_item["value"])

    @unittest.skipUnless(HAS_MODEL and HAS_MATRIX and HAS_REPORTS, "Requires local dataset, model, and SHAP figure artifacts")
    def test_phase6_shap_figures_and_importance_distinction(self):
        """Verify all 5 Phase 6 SHAP plots exist and split/gain/SHAP importances are distinguished."""
        from src.models.explainer import compute_global_shap_comparison

        for fname in (
            "shap_summary.png",
            "shap_feature_importance.png",
            "shap_explanation_positive.png",
            "shap_explanation_negative.png",
            "shap_explanation_neutral.png",
        ):
            self.assertTrue((Path("reports/figures") / fname).exists(), f"Missing {fname}")
        self.assertTrue(Path("reports/shap_explainability_report.md").exists())

        df = pd.read_parquet("data/processed/train_matrix.parquet").head(10)
        bundle = compute_global_shap_comparison(df)
        self.assertLess(bundle["max_additivity_error"], 1e-10)
        cols = set(bundle["comparison"].columns)
        self.assertTrue({"mean_abs_shap_total", "lgbm_split_importance", "lgbm_gain_importance"}.issubset(cols))


if __name__ == "__main__":
    unittest.main()
