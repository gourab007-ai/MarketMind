"""
Comprehensive Regression Test Suite (Phase 10)

Explicitly guards all 12 critical research & engineering invariants:
  1. Missing-date handling
  2. Date verification metadata integrity
  3. Ticker-specific QoQ calculations
  4. Fiscal-year transitions (Q4 -> Q1) & gap handling
  5. Feature leakage prevention (pre-call prices & train-only preprocessing)
  6. Chronological split exclusivity
  7. Market return calculations (simple returns & AR identity)
  8. Classification thresholds (+/-1.5% inclusive NEUTRAL)
  9. Backtesting math (equity, drawdown, excess return, Sharpe)
 10. PSI & KS drift calculations (tied-bin fallback & PSI/KS separation)
 11. RAG retrieval & metadata filtering
 12. Evasion detector rules & Q&A segment pairing
"""

import math
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


class TestPhase10RegressionSuite(unittest.TestCase):
    # 1. Missing-date handling
    def test_01_missing_date_handling_across_pipeline(self):
        from src.features.market_returns import classify_abnormal_return, compute_aligned_returns
        from src.ingestion.transcript_parser import TranscriptParser
        from src.models.trainer import prepare_splits

        parser = TranscriptParser(use_verified_metadata=False)
        meta = parser.extract_metadata(
            Path("data/raw/transcripts/ASML/2024/ASML_Q2_2024.pdf"),
            "ASML Q2 2024 Earnings Transcript without a header date.",
        )
        self.assertIsNone(meta["call_date"])
        self.assertEqual(meta["date_source"], "unresolved")

        prices = pd.DataFrame(
            {"ASML": [900.0, 910.0], "SMH": [250.0, 252.0]},
            index=pd.to_datetime(["2024-07-16", "2024-07-17"]),
        )
        ret = compute_aligned_returns("ASML", "SMH", None, "UNRESOLVED", 1, prices)
        self.assertIsNone(ret["abnormal_return"])
        self.assertIsNone(classify_abnormal_return(ret["abnormal_return"]))

        # Unresolved rows must be excluded cleanly by prepare_splits
        df = pd.DataFrame([
            {"call_id": 1, "call_date": "2023-05-01", "date_verification_status": "verified_pdf_header", "label": "POSITIVE"},
            {"call_id": 2, "call_date": None, "date_verification_status": "unresolved_mislabeled_pdf", "label": None},
            {"call_id": 3, "call_date": "2025-05-01", "date_verification_status": "verified_pdf_header", "label": "NEGATIVE"},
            {"call_id": 4, "call_date": "2026-05-01", "date_verification_status": "verified_pdf_header", "label": "NEUTRAL"},
        ])
        _, _, tr, va, te, _, work = prepare_splits(df, [2023, 2024], [2025], [2026])
        self.assertEqual(len(work), 3)
        self.assertNotIn(2, work["call_id"].tolist())
        self.assertEqual((int(tr.sum()), int(va.sum()), int(te.sum())), (1, 1, 1))

    # 2. Date verification metadata integrity
    @unittest.skipUnless(Path("data/metadata/verified_call_dates.csv").exists(), "Requires local verified_call_dates.csv")
    def test_02_verified_call_dates_metadata_integrity(self):
        vc_path = Path("data/metadata/verified_call_dates.csv")
        self.assertTrue(vc_path.exists())
        vc = pd.read_csv(vc_path)
        self.assertEqual(len(vc), 95)
        self.assertEqual(vc["call_id"].nunique(), 95)

        verified = vc[vc["verification_status"].astype(str).str.startswith("verified")].copy()
        self.assertEqual(len(verified), 93)

        # Only genuine NVDA Q1 FY2027 (call_id=63) may fall on May 20
        may20 = verified[verified["verified_call_date"].astype(str).str.endswith("-05-20")]
        self.assertEqual(may20["call_id"].tolist(), [63])

        # Zero duplicate (ticker, verified_call_date)
        self.assertEqual(int(verified.duplicated(subset=["ticker", "verified_call_date"]).sum()), 0)

        # Every sec_filing record has a traceable sec.gov URL
        sec_rows = verified[verified["date_source"] == "sec_filing"]
        self.assertGreaterEqual(len(sec_rows), 31)
        self.assertTrue(sec_rows["source_url"].astype(str).str.startswith("https://www.sec.gov/").all())

        # Strict chronological dates per ticker when ordered by (fiscal_year, quarter)
        verified["qnum"] = verified["quarter"].str[1].astype(int)
        verified["dt"] = pd.to_datetime(verified["verified_call_date"])
        for _, grp in verified.sort_values(["ticker", "fiscal_year", "qnum"]).groupby("ticker"):
            self.assertTrue(grp["dt"].is_monotonic_increasing)

    # 3. Ticker-specific QoQ calculations on rebuilt train_matrix
    @unittest.skipUnless(Path("data/processed/train_matrix.parquet").exists(), "Requires local train_matrix.parquet")
    def test_03_ticker_specific_qoq_on_train_matrix(self):
        from src.features.feature_builder import add_fiscal_order

        df = pd.read_parquet("data/processed/train_matrix.parquet")
        df_ord = add_fiscal_order(df)
        for _, grp in df_ord.groupby("ticker"):
            first = grp.sort_values("fiscal_index").iloc[0]
            self.assertTrue(pd.isna(first["revenue_qoq_pct"]))
            self.assertTrue(pd.isna(first["margin_qoq_pp"]))
            self.assertTrue(pd.isna(first["sent_ceo_delta"]))
            self.assertTrue(pd.isna(first["sent_cfo_delta"]))

        # Zero infinite values anywhere in the 13 features
        for col in ("revenue_qoq_pct", "margin_qoq_pp", "momentum_30d", "volatility_30d"):
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            self.assertEqual(int(np.isinf(vals).sum()), 0)

    # 4. Fiscal-year transitions (Q4 -> Q1) vs non-consecutive gap (Q4 -> Q2)
    def test_04_fiscal_year_transition_and_gap(self):
        from src.features.feature_builder import compute_qoq_metrics

        calls = pd.DataFrame([
            {"call_id": 1, "ticker": "QCOM", "quarter": "Q4", "fiscal_year": 2025},
            {"call_id": 2, "ticker": "QCOM", "quarter": "Q1", "fiscal_year": 2026},
            {"call_id": 3, "ticker": "QCOM", "quarter": "Q3", "fiscal_year": 2026},  # Q2 missing
        ])
        metrics = pd.DataFrame([
            {"call_id": 1, "metric_name": "revenue", "value": 10.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 2, "metric_name": "revenue", "value": 12.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 3, "metric_name": "revenue", "value": 11.0, "unit": "USD_B", "is_guidance": False},
            {"call_id": 1, "metric_name": "non_gaap_gross_margin", "value": 55.0, "unit": "percent", "is_guidance": False},
            {"call_id": 2, "metric_name": "non_gaap_gross_margin", "value": 57.5, "unit": "percent", "is_guidance": False},
            {"call_id": 3, "metric_name": "non_gaap_gross_margin", "value": 56.0, "unit": "percent", "is_guidance": False},
        ])
        res = compute_qoq_metrics(calls, metrics).set_index("call_id")
        self.assertTrue(pd.isna(res.loc[1, "revenue_qoq_pct"]))
        self.assertAlmostEqual(res.loc[2, "revenue_qoq_pct"], 20.0, places=3)
        self.assertAlmostEqual(res.loc[2, "margin_qoq_pp"], 2.5, places=3)
        self.assertTrue(pd.isna(res.loc[3, "revenue_qoq_pct"]))
        self.assertTrue(pd.isna(res.loc[3, "margin_qoq_pp"]))

    # 5. Feature leakage prevention (pre-call prices + train-only preprocessing)
    def test_05_zero_future_price_and_preprocessing_leakage(self):
        from src.features.feature_builder import _get_pre_call_features
        from src.models.trainer import train_baselines

        # Build 40 trading days where call_date is day 35; mutate day 35..39 by +500%
        idx = pd.bdate_range("2025-01-02", periods=40)
        base_prices = pd.DataFrame(
            {sym: np.linspace(100.0, 120.0, 40) for sym in ["NVDA", "AMD", "INTC", "QCOM", "TSM", "ASML", "MRVL"]},
            index=idx,
        )
        spiked_prices = base_prices.copy()
        spiked_prices.iloc[35:] *= 6.0  # Massive event-day & post-call jump

        call_df = pd.DataFrame([{"call_id": 99, "ticker": "NVDA", "call_date": idx[35].date()}])

        with patch("src.features.feature_builder.yf.download", return_value=base_prices):
            f_base = _get_pre_call_features(call_df)
        with patch("src.features.feature_builder.yf.download", return_value=spiked_prices):
            f_spiked = _get_pre_call_features(call_df)

        self.assertAlmostEqual(float(f_base.loc[0, "momentum_30d"]), float(f_spiked.loc[0, "momentum_30d"]), places=6)
        self.assertAlmostEqual(float(f_base.loc[0, "volatility_30d"]), float(f_spiked.loc[0, "volatility_30d"]), places=6)

        # Verify Logistic Regression imputer/scaler fit ONLY on train_mask (unaffected by val/test)
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(30, 4)).astype(np.float32)
        X[0, 0] = np.nan
        y = np.array([0, 1, 2] * 10, dtype=np.int32)
        train_mask = np.array([True] * 20 + [False] * 10)

        X_mut = X.copy()
        X_mut[20:] = 99999.0  # Extreme contamination in val/test rows only
        b1 = train_baselines(X, y, train_mask)["logistic_regression"]
        b2 = train_baselines(X_mut, y, train_mask)["logistic_regression"]

        np.testing.assert_allclose(b1.named_steps["imputer"].statistics_, b2.named_steps["imputer"].statistics_)
        np.testing.assert_allclose(b1.named_steps["scaler"].mean_, b2.named_steps["scaler"].mean_)

    # 6. Split exclusivity on real train_matrix
    @unittest.skipUnless(Path("data/processed/train_matrix.parquet").exists(), "Requires local train_matrix.parquet")
    def test_06_chronological_split_exclusivity(self):
        from src.models.trainer import prepare_splits

        df = pd.read_parquet("data/processed/train_matrix.parquet")
        _, _, tr, va, te, _, work = prepare_splits(df, [2023, 2024], [2025], [2026])

        tr_ids = set(work.loc[tr, "call_id"])
        va_ids = set(work.loc[va, "call_id"])
        te_ids = set(work.loc[te, "call_id"])
        self.assertTrue(tr_ids.isdisjoint(va_ids))
        self.assertTrue(tr_ids.isdisjoint(te_ids))
        self.assertTrue(va_ids.isdisjoint(te_ids))
        self.assertLess(work.loc[tr, "call_date_dt"].max(), work.loc[va, "call_date_dt"].min())
        self.assertLess(work.loc[va, "call_date_dt"].max(), work.loc[te, "call_date_dt"].min())

    # 7 & 8. Return calculations & classification thresholds across all 93 verified market labels
    @unittest.skipUnless(Path("data/processed/market_labels.parquet").exists(), "Requires local market_labels.parquet")
    def test_07_and_08_return_identity_and_thresholds_on_market_labels(self):
        from src.features.market_returns import classify_abnormal_return

        ml = pd.read_parquet("data/processed/market_labels.parquet")
        verified = ml[~ml["date_verification_status"].astype(str).str.startswith("unresolved")]
        self.assertEqual(len(verified), 93)

        # AR = stock - benchmark (within 4dp rounding tolerance)
        err_1d = ((verified["return_1d"] - verified["bench_return_1d"]) - verified["abnormal_return_1d"]).abs().max()
        err_3d = ((verified["return_3d"] - verified["bench_return_3d"]) - verified["abnormal_return_3d"]).abs().max()
        self.assertLessEqual(err_1d, 0.0002)
        self.assertLessEqual(err_3d, 0.0002)

        # Every single row matches exact +/-1.5% rules
        for _, r in verified.iterrows():
            expected = classify_abnormal_return(float(r["abnormal_return_1d"]) / 100.0)
            self.assertEqual(r["label"], expected)

    # 9. Exact deterministic backtesting calculation
    def test_09_backtest_exact_compounding_drawdown_and_sharpe(self):
        from src.backtesting.backtester import run_backtest

        # 4 synthetic 2026 calls: POS (+10% AR), NEUTRAL (excluded), NEG (-20% AR -> +20% trade), NEG (+10% AR -> -10% trade)
        synth = pd.DataFrame([
            {"call_id": 1, "ticker": "NVDA", "quarter": "Q1", "fiscal_year": 2026, "call_date": "2026-02-01",
             "date_verification_status": "verified_pdf_header", "label": "POSITIVE",
             "return_1d": 12.0, "bench_return_1d": 2.0, "abnormal_return_1d": 10.0,
             "predicted_label": "POSITIVE", "confidence": 0.80},
            {"call_id": 2, "ticker": "AMD", "quarter": "Q1", "fiscal_year": 2026, "call_date": "2026-03-01",
             "date_verification_status": "verified_pdf_header", "label": "NEUTRAL",
             "return_1d": 0.0, "bench_return_1d": 0.0, "abnormal_return_1d": 0.0,
             "predicted_label": "NEUTRAL", "confidence": 0.90},
            {"call_id": 3, "ticker": "INTC", "quarter": "Q1", "fiscal_year": 2026, "call_date": "2026-04-01",
             "date_verification_status": "verified_pdf_header", "label": "NEGATIVE",
             "return_1d": -18.0, "bench_return_1d": 2.0, "abnormal_return_1d": -20.0,
             "predicted_label": "NEGATIVE", "confidence": 0.75},
            {"call_id": 4, "ticker": "MRVL", "quarter": "Q1", "fiscal_year": 2026, "call_date": "2026-05-01",
             "date_verification_status": "verified_pdf_header", "label": "POSITIVE",
             "return_1d": 11.0, "bench_return_1d": 1.0, "abnormal_return_1d": 10.0,
             "predicted_label": "NEGATIVE", "confidence": 0.65},
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pq = Path(tmpdir) / "synth.parquet"
            synth.to_parquet(tmp_pq, index=False)
            with patch("src.models.explainer.predict_batch", side_effect=lambda d: d):
                res = run_backtest(horizon="1d", years=[2026], matrix_path=tmp_pq, min_confidence=0.0)

        self.assertEqual(res["total_calls"], 4)
        self.assertEqual(res["neutral_excluded"], 1)
        self.assertEqual(res["total_trades"], 3)
        self.assertEqual((res["long_trades"], res["short_trades"]), (1, 2))
        self.assertAlmostEqual(res["win_rate"], 2 / 3, places=4)

        # Compounded equity: 100 * 1.10 * 1.20 * 0.90 = 118.80 (+18.80%)
        self.assertAlmostEqual(res["cumulative_return_pct"], 18.80, places=2)
        # Peak was 132.0 -> trough 118.80 -> MaxDD = -10.00%
        self.assertAlmostEqual(res["max_drawdown_pct"], -10.00, places=2)
        # Observed Sharpe: mean([10, 20, -10]) / std(ddof=1) * sqrt(3)
        rets = np.array([10.0, 20.0, -10.0])
        expected_sr = round((rets.mean() / rets.std(ddof=1)) * math.sqrt(3), 2)
        self.assertAlmostEqual(res["sharpe_ratio"], expected_sr, places=2)

    # 10. PSI tied-bin fallback & KS separation
    def test_10_psi_tied_quantiles_do_not_collapse_to_zero(self):
        from src.models.monitoring import calculate_ks, calculate_psi

        # Tied reference values (4 of 5 equal to 0.10) previously collapsed into 1 bin -> PSI=0.0
        ref = np.array([0.10, 0.10, 0.10, 0.10, 0.30])
        cur = np.array([0.25, 0.30, 0.30, 0.30])
        psi = calculate_psi(ref, cur)
        self.assertGreater(psi, 0.25)

        ks = calculate_ks(ref, cur)
        self.assertGreater(ks["statistic"], 0.0)
        self.assertTrue(0.0 <= ks["p_value"] <= 1.0)

    # 11. RAG SEC 10-K/10-Q retrieval & metadata filtering
    def test_11_rag_sec_retrieval_and_filter_compliance(self):
        from src.rag.vector_store import _get_collection, query_similar

        coll = _get_collection()
        sec_sample = coll.get(where={"doc_type": {"$eq": "10-K"}}, limit=1, include=[])
        if not sec_sample["ids"]:
            self.skipTest("SEC 10-K chunks not populated in this environment")

        res = query_similar("NVIDIA risk factors revenue fiscal year", n=3, ticker="NVDA", doc_type="10-K")
        self.assertGreater(len(res), 0)
        self.assertTrue(all(r["metadata"].get("ticker") == "NVDA" for r in res))
        self.assertTrue(all(r["metadata"].get("doc_type") == "10-K" for r in res))

    # 12. Evasion detector Q&A pairing integrity
    def test_12_evasion_qa_pairing_no_duplicate_executive_matches(self):
        from src.db.models import SegmentType, SpeakerRole, TranscriptSegment
        from src.processing.evasion_detector import EvasionDetector

        det = EvasionDetector()
        segs = [
            TranscriptSegment(call_id=1, segment_order=0, speaker_role=SpeakerRole.ANALYST, segment_type=SegmentType.QA_QUESTION, text="How much revenue?"),
            TranscriptSegment(call_id=1, segment_order=1, speaker_role=SpeakerRole.CEO, segment_type=SegmentType.QA_ANSWER, text="Revenue was $10 billion."),
            TranscriptSegment(call_id=1, segment_order=2, speaker_role=SpeakerRole.CFO, segment_type=SegmentType.QA_ANSWER, text="Adding margin color."),
        ]
        pairs = det.pair_qa_segments(segs)
        # Should pair Q only once with primary respondent, avoiding duplicate pairing
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][1].speaker_role, SpeakerRole.CEO)


if __name__ == "__main__":
    unittest.main()
