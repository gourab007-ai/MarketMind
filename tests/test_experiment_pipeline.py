"""
Tests for Phase 11 — Reproducible Experiment Pipeline & Fail-Fast Gates.

Verifies:
  - Unresolved dates halt execution unless an explicit documented override is supplied.
  - --allow-unresolved-dates without a non-empty --override-reason is rejected.
  - Infinite (+inf/-inf) or out-of-bounds feature values halt unconditionally (no override).
  - Direct strict_date_check / infinite-value guards in trainer.py and backtester.py.
  - Generated reports/experiment_manifest.json schema, hashes, and artifact integrity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtesting.backtester import run_backtest
from src.models.trainer import prepare_splits
from src.run_experiment import (
    MANIFEST_PATH,
    PROJECT_ROOT,
    TRAIN_MATRIX_PATH,
    VERIFIED_DATES_PATH,
    ExperimentValidationError,
    validate_dates_and_features,
)


HAS_LOCAL_DATA = VERIFIED_DATES_PATH.exists() and TRAIN_MATRIX_PATH.exists()
HAS_MANIFEST = MANIFEST_PATH.exists()


def _write_temp_matrix(tmp_path: Path, df: pd.DataFrame) -> Path:
    path = tmp_path / "train_matrix.parquet"
    df.to_parquet(path, index=False)
    return path


class TestSyntheticFailFastGate:
    """Runs unconditionally in clean CI without requiring private local datasets."""

    def test_synthetic_unresolved_and_infinite_guards(self, tmp_path):
        vc_path = tmp_path / "verified_call_dates.csv"
        pd.DataFrame([
            {"call_id": 1, "ticker": "NVDA", "quarter": "Q1", "fiscal_year": 2025, "verified_call_date": "2025-05-28", "verification_status": "verified_pdf_header"},
            {"call_id": 2, "ticker": "NVDA", "quarter": "Q2", "fiscal_year": 2025, "verified_call_date": "", "verification_status": "unresolved"},
        ]).to_csv(vc_path, index=False)

        tm_df = pd.DataFrame([
            {
                "call_id": 1, "ticker": "NVDA", "quarter": "Q1", "fiscal_year": 2025,
                "call_date": "2025-05-28", "date_verification_status": "verified_pdf_header",
                "sent_ceo": 0.4, "sent_cfo": 0.3, "sent_analyst": 0.1,
                "sent_ceo_delta": np.nan, "sent_cfo_delta": np.nan,
                "evasion_mean": 0.1, "evasion_max": 0.1, "evasive_count": 0.0,
                "revenue_qoq_pct": np.nan, "margin_qoq_pp": np.nan,
                "discrepancy_count": 0.0, "momentum_30d": 5.0, "volatility_30d": 30.0,
            },
            {
                "call_id": 2, "ticker": "NVDA", "quarter": "Q2", "fiscal_year": 2025,
                "call_date": None, "date_verification_status": "unresolved",
                "sent_ceo": 0.2, "sent_cfo": 0.2, "sent_analyst": 0.0,
                "sent_ceo_delta": np.nan, "sent_cfo_delta": np.nan,
                "evasion_mean": 0.1, "evasion_max": 0.1, "evasive_count": 0.0,
                "revenue_qoq_pct": np.nan, "margin_qoq_pp": np.nan,
                "discrepancy_count": 0.0, "momentum_30d": np.nan, "volatility_30d": np.nan,
            },
        ])
        tm_path = _write_temp_matrix(tmp_path, tm_df)

        with pytest.raises(ExperimentValidationError, match="PIPELINE HALTED.*unresolved"):
            validate_dates_and_features(vc_path, tm_path, allow_unresolved_dates=False)

        audit = validate_dates_and_features(vc_path, tm_path, allow_unresolved_dates=True, override_reason="Unit test override")
        assert audit["override_applied"] is True
        assert audit["unresolved_call_ids"] == [2]

        tm_df.loc[0, "momentum_30d"] = np.inf
        tm_path_inf = _write_temp_matrix(tmp_path, tm_df)
        with pytest.raises(ExperimentValidationError, match="Infinite feature values"):
            validate_dates_and_features(vc_path, tm_path_inf, allow_unresolved_dates=True, override_reason="Cannot bypass inf")


@pytest.mark.skipif(not HAS_LOCAL_DATA, reason="Requires local verified_call_dates.csv and train_matrix.parquet")
class TestExperimentValidationGate:
    def test_halts_on_unresolved_dates_without_override(self):
        with pytest.raises(ExperimentValidationError, match="PIPELINE HALTED.*unresolved"):
            validate_dates_and_features(
                verified_dates_path=VERIFIED_DATES_PATH,
                train_matrix_path=TRAIN_MATRIX_PATH,
                allow_unresolved_dates=False,
            )

    def test_rejects_override_without_reason(self):
        with pytest.raises(ExperimentValidationError, match="--override-reason"):
            validate_dates_and_features(
                verified_dates_path=VERIFIED_DATES_PATH,
                train_matrix_path=TRAIN_MATRIX_PATH,
                allow_unresolved_dates=True,
                override_reason="   ",
            )

    def test_passes_with_documented_override_on_current_dataset(self):
        audit = validate_dates_and_features(
            verified_dates_path=VERIFIED_DATES_PATH,
            train_matrix_path=TRAIN_MATRIX_PATH,
            allow_unresolved_dates=True,
            override_reason="Research audit: exclude mislabeled NVDA PDFs call_id=54, 58",
        )
        assert audit["override_applied"] is True
        assert sorted(audit["unresolved_call_ids"]) == [54, 58]
        assert audit["infinite_values"] == 0
        assert audit["duplicate_ticker_dates"] == 0

    def test_blocks_infinite_features_even_with_override(self, tmp_path):
        df = pd.read_parquet(TRAIN_MATRIX_PATH).copy()
        df.loc[df.index[0], "revenue_qoq_pct"] = np.inf
        bad_path = _write_temp_matrix(tmp_path, df)

        with pytest.raises(ExperimentValidationError, match="Infinite feature values"):
            validate_dates_and_features(
                verified_dates_path=VERIFIED_DATES_PATH,
                train_matrix_path=bad_path,
                allow_unresolved_dates=True,
                override_reason="Valid override reason must NOT bypass infinite features",
            )

    def test_blocks_out_of_bounds_sentiment(self, tmp_path):
        df = pd.read_parquet(TRAIN_MATRIX_PATH).copy()
        df.loc[df.index[0], "sent_ceo"] = 1.75
        bad_path = _write_temp_matrix(tmp_path, df)

        with pytest.raises(ExperimentValidationError, match="exceeds \\[-1, 1\\]"):
            validate_dates_and_features(
                verified_dates_path=VERIFIED_DATES_PATH,
                train_matrix_path=bad_path,
                allow_unresolved_dates=True,
                override_reason="Valid override reason",
            )

    def test_blocks_first_quarter_cross_company_qoq_leak(self, tmp_path):
        df = pd.read_parquet(TRAIN_MATRIX_PATH).copy()
        # Force a non-null QoQ value on the earliest fiscal quarter of NVDA
        nvda_idx = df[df["ticker"] == "NVDA"].sort_values(["fiscal_year", "quarter"]).index[0]
        df.loc[nvda_idx, "revenue_qoq_pct"] = 42.0
        bad_path = _write_temp_matrix(tmp_path, df)

        with pytest.raises(ExperimentValidationError, match="Cross-company QoQ leak"):
            validate_dates_and_features(
                verified_dates_path=VERIFIED_DATES_PATH,
                train_matrix_path=bad_path,
                allow_unresolved_dates=True,
                override_reason="Valid override reason",
            )


@pytest.mark.skipif(not HAS_LOCAL_DATA, reason="Requires local train_matrix.parquet")
class TestDirectTrainerAndBacktesterGuards:
    def test_trainer_strict_date_check_rejects_unresolved(self):
        df = pd.read_parquet(TRAIN_MATRIX_PATH)
        with pytest.raises(ValueError, match="unresolved call date"):
            prepare_splits(df, strict_date_check=True)

    def test_trainer_unconditionally_rejects_infinite_features(self):
        df = pd.read_parquet(TRAIN_MATRIX_PATH).copy()
        df.loc[df.index[0], "momentum_30d"] = -np.inf
        with pytest.raises(ValueError, match="Invalid feature values"):
            prepare_splits(df, strict_date_check=False)

    def test_backtester_strict_date_check_rejects_unresolved(self):
        with pytest.raises(ValueError, match="unresolved call date"):
            run_backtest(matrix_path=TRAIN_MATRIX_PATH, strict_date_check=True)

    def test_backtester_unconditionally_rejects_infinite_values(self, tmp_path):
        df = pd.read_parquet(TRAIN_MATRIX_PATH).copy()
        df.loc[df.index[0], "volatility_30d"] = np.inf
        bad_path = _write_temp_matrix(tmp_path, df)
        with pytest.raises(ValueError, match="infinite values"):
            run_backtest(matrix_path=bad_path, strict_date_check=False)


@pytest.mark.skipif(not HAS_MANIFEST, reason="Requires local experiment_manifest.json")
class TestExperimentManifest:
    def test_manifest_exists_and_all_artifacts_verified(self):
        assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        for key in (
            "manifest_version",
            "run_timestamp_utc",
            "command",
            "override_audit",
            "code_version",
            "configuration",
            "environment",
            "input_datasets",
            "stages",
            "output_artifacts",
        ):
            assert key in manifest, f"Missing manifest key: {key}"

        assert manifest["configuration"]["train_years"] == [2023, 2024]
        assert manifest["configuration"]["val_years"] == [2025]
        assert manifest["configuration"]["test_years"] == [2026]
        assert manifest["configuration"]["random_seed"] == 42

        assert len(manifest["input_datasets"]) >= 5
        for rel_path, meta in manifest["input_datasets"].items():
            assert meta["exists"] is True, f"Input dataset missing: {rel_path}"
            assert isinstance(meta["sha256"], str) and len(meta["sha256"]) == 64
            assert (PROJECT_ROOT / rel_path).exists()

        assert len(manifest["output_artifacts"]) >= 15
        for rel_path, meta in manifest["output_artifacts"].items():
            assert meta["exists"] is True, f"Output artifact missing: {rel_path}"
            assert isinstance(meta["sha256"], str) and len(meta["sha256"]) == 64
            assert (PROJECT_ROOT / rel_path).exists()
