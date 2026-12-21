"""
Tests for quantitative strategy backtesting module.
"""

import unittest
from pathlib import Path
from src.backtesting.backtester import run_backtest, _compute_max_drawdown

HAS_LOCAL_ARTIFACTS = (
    (Path("models/final_model.pkl").exists() or Path("models/lightgbm_marketmind_v1.pkl").exists())
    and (Path("data/processed/train_matrix.parquet").exists() or Path("data/processed/features/train_matrix.parquet").exists())
)


class TestBacktester(unittest.TestCase):
    def test_max_drawdown_calculation(self):
        """Max drawdown should accurately measure peak-to-trough percentage drop."""
        dd = _compute_max_drawdown([100.0, 120.0, 90.0, 110.0])
        self.assertAlmostEqual(dd, -25.0, places=2)
        self.assertEqual(_compute_max_drawdown([]), 0.0)

    @unittest.skipUnless(HAS_LOCAL_ARTIFACTS, "Requires local feature matrix and trained model artifacts")
    def test_run_backtest_schema_and_metrics(self):
        """run_backtest returns complete backtest summary and equity curve."""
        res = run_backtest(horizon="1d")
        self.assertEqual(res["horizon"], "1d")
        for key in [
            "total_calls",
            "total_trades",
            "long_trades",
            "short_trades",
            "win_rate",
            "cumulative_return_pct",
            "benchmark_cumulative_return_pct",
            "sharpe_ratio",
            "max_drawdown_pct",
            "equity_curve",
        ]:
            self.assertIn(key, res)

        self.assertGreater(res["total_calls"], 0)
        self.assertGreaterEqual(res["win_rate"], 0.0)
        self.assertLessEqual(res["win_rate"], 1.0)
        self.assertLessEqual(res["max_drawdown_pct"], 0.0)

    def test_invalid_horizon_raises(self):
        """Invalid horizon should raise ValueError."""
        with self.assertRaises(ValueError):
            run_backtest(horizon="7d")

    @unittest.skipUnless(HAS_LOCAL_ARTIFACTS and Path("reports/backtest_metrics.json").exists(), "Requires local dataset, model, and backtest report artifacts")
    def test_strict_2026_oos_defaults_and_accounting_identities(self):
        """Default backtest must run strictly on 2026 OOS with consistent gross metrics and chronological dates."""
        from pathlib import Path
        from src.backtesting.backtester import run_confidence_sensitivity

        res = run_backtest(horizon="1d")
        self.assertEqual(res["years"], [2026])
        self.assertEqual(res["returns_basis"], "gross")
        self.assertEqual(res["transaction_costs_bps"], 0.0)
        self.assertEqual(
            res["total_trades"] + res["neutral_excluded"] + res["below_confidence_excluded"] + res["missing_return_excluded"],
            res["total_calls"],
        )
        self.assertEqual(res["long_trades"] + res["short_trades"], res["total_trades"])
        self.assertAlmostEqual(
            res["excess_return_pct"],
            round(res["cumulative_return_pct"] - res["benchmark_cumulative_return_pct"], 2),
            places=2,
        )

        # Verify strictly chronological trade dates and zero pre-2026 leakage
        dates = [pt["call_date"] for pt in res["equity_curve"]]
        self.assertEqual(dates, sorted(dates))
        self.assertTrue(all(d.startswith("2026-") for d in dates))
        self.assertTrue(all(pt["signal"] in ("POSITIVE", "NEGATIVE") for pt in res["equity_curve"]))

        # Confidence threshold monotonically reduces or maintains trade count
        sens = run_confidence_sensitivity(horizon="1d", years=[2026], thresholds=[0.0, 0.60, 0.80])
        self.assertGreaterEqual(sens[0]["total_trades"], sens[1]["total_trades"])
        self.assertGreaterEqual(sens[1]["total_trades"], sens[2]["total_trades"])

        # Phase 7 artifacts exist
        for p in (
            Path("reports/backtest_metrics.json"),
            Path("reports/backtest_analysis.md"),
            Path("reports/figures/equity_curve.png"),
            Path("reports/figures/drawdown_curve.png"),
        ):
            self.assertTrue(p.exists(), f"Missing artifact: {p}")


if __name__ == "__main__":
    unittest.main()
