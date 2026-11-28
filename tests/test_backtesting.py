"""
Tests for Stage 4: Quantitative Strategy Backtesting Module
"""

import unittest
from src.backtesting.backtester import run_backtest, _compute_max_drawdown


class TestBacktester(unittest.TestCase):
    def test_max_drawdown_calculation(self):
        """Max drawdown should accurately measure peak-to-trough percentage drop."""
        dd = _compute_max_drawdown([100.0, 120.0, 90.0, 110.0])
        self.assertAlmostEqual(dd, -25.0, places=2)
        self.assertEqual(_compute_max_drawdown([]), 0.0)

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


if __name__ == "__main__":
    unittest.main()
