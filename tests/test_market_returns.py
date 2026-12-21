"""
Tests for Market Returns, Event-Study Session Alignment, and Label Generation
"""

import math
import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.features.market_returns import (
    classify_abnormal_return,
    compute_aligned_returns,
    select_event_sessions,
)


class TestMarketReturnsAndLabels(unittest.TestCase):
    def setUp(self):
        # 6 trading sessions (Mon-Fri + next Mon, skipping Sat/Sun 2024-10-19/20)
        dates = pd.to_datetime([
            "2024-10-14",
            "2024-10-15",
            "2024-10-16",
            "2024-10-17",
            "2024-10-18",
            "2024-10-21",
        ])
        self.prices = pd.DataFrame(
            {
                "NVDA": [100.0, 102.0, 110.0, 112.0, 115.0, 118.0],
                "ASML": [800.0, 670.0, 630.0, 640.0, 650.0, 660.0],
                "TSM":  [180.0, 182.0, np.nan, 200.0, 204.0, 206.0],
                "SMH":  [250.0, 250.0, 255.0, 260.0, 262.5, 265.0],
            },
            index=dates,
        )

    def test_exact_classification_thresholds(self):
        """Verify strict > +1.5% POSITIVE, < -1.5% NEGATIVE, inclusive NEUTRAL."""
        self.assertEqual(classify_abnormal_return(0.015001), "POSITIVE")
        self.assertEqual(classify_abnormal_return(0.015), "NEUTRAL")
        self.assertEqual(classify_abnormal_return(0.0), "NEUTRAL")
        self.assertEqual(classify_abnormal_return(-0.015), "NEUTRAL")
        self.assertEqual(classify_abnormal_return(-0.015001), "NEGATIVE")
        self.assertIsNone(classify_abnormal_return(None))
        self.assertIsNone(classify_abnormal_return(float("nan")))

    def test_amc_simple_return_not_log_return(self):
        """AMC call on 2024-10-15 uses 2024-10-15 Close -> 2024-10-16 Close (simple return)."""
        res = compute_aligned_returns("NVDA", "SMH", date(2024, 10, 15), "AMC", 1, self.prices)
        self.assertEqual(res["base_session_date"], date(2024, 10, 15))
        self.assertEqual(res["end_session_date"], date(2024, 10, 16))

        expected_stock = (110.0 - 102.0) / 102.0
        expected_bench = (255.0 - 250.0) / 250.0
        log_stock = math.log(110.0 / 102.0)

        self.assertAlmostEqual(res["stock_return"], expected_stock, places=8)
        self.assertNotAlmostEqual(res["stock_return"], log_stock, places=4)
        self.assertAlmostEqual(res["bench_return"], expected_bench, places=8)
        self.assertAlmostEqual(res["abnormal_return"], expected_stock - expected_bench, places=8)

    def test_bmo_and_intraday_use_prior_close_as_base_session(self):
        """BMO / INTRADAY release on 2024-10-15 uses 2024-10-14 Close -> 2024-10-15 Close."""
        for timing in ("BMO", "INTRADAY"):
            res1 = compute_aligned_returns("ASML", "SMH", date(2024, 10, 15), timing, 1, self.prices)
            self.assertEqual(res1["base_session_date"], date(2024, 10, 14))
            self.assertEqual(res1["end_session_date"], date(2024, 10, 15))
            self.assertAlmostEqual(res1["stock_return"], (670.0 - 800.0) / 800.0, places=8)
            self.assertAlmostEqual(res1["bench_return"], 0.0, places=8)

            # T+3 spans 3 trading sessions: 2024-10-14 -> 2024-10-17
            res3 = compute_aligned_returns("ASML", "SMH", date(2024, 10, 15), timing, 3, self.prices)
            self.assertEqual(res3["base_session_date"], date(2024, 10, 14))
            self.assertEqual(res3["end_session_date"], date(2024, 10, 17))
            self.assertAlmostEqual(res3["stock_return"], (640.0 - 800.0) / 800.0, places=8)
            self.assertAlmostEqual(res3["bench_return"], (260.0 - 250.0) / 250.0, places=8)

    def test_stock_and_benchmark_sessions_always_match_with_missing_day(self):
        """If stock has a missing price on 2024-10-16, BOTH stock and SMH skip 2024-10-16 together."""
        # TSM has NaN on 2024-10-16; BMO call on 2024-10-17 must use 2024-10-15 -> 2024-10-17 for BOTH TSM & SMH
        res = compute_aligned_returns("TSM", "SMH", date(2024, 10, 17), "BMO", 1, self.prices)
        self.assertEqual(res["base_session_date"], date(2024, 10, 15))
        self.assertEqual(res["end_session_date"], date(2024, 10, 17))
        expected_stock = (200.0 - 182.0) / 182.0
        expected_bench = (260.0 - 250.0) / 250.0
        self.assertAlmostEqual(res["stock_return"], expected_stock, places=8)
        self.assertAlmostEqual(res["bench_return"], expected_bench, places=8)

    def test_unresolved_returns_none_never_neutral(self):
        """Unresolved call date must return None for returns and label."""
        base, end = select_event_sessions([date(2024, 10, 14), date(2024, 10, 15)], None, "UNRESOLVED", 1)
        self.assertIsNone(base)
        self.assertIsNone(end)
        res = compute_aligned_returns("NVDA", "SMH", None, "UNRESOLVED", 1, self.prices)
        self.assertIsNone(res["abnormal_return"])
        self.assertIsNone(classify_abnormal_return(res["abnormal_return"]))


if __name__ == "__main__":
    unittest.main()
