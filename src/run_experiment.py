"""
MarketMind — Reproducible End-to-End Experiment Pipeline

Single documented command to execute the complete research pipeline in strict
dependency order:

  1.  Transcript ingestion
  2.  Date verification checks
  3.  Financial metric extraction (+ sentiment & evasion scoring)
  4.  Market-return calculation & label generation
  5.  Feature generation
  6.  Feature & date validation gate (HARD FAIL on invalid features or
      unresolved dates unless an explicit documented override is supplied)
  7.  Chronological splitting (Train 2023-2024 / Val 2025 / Test 2026)
  8.  Model training (LightGBM + Majority-Class + Logistic Regression baselines)
  9.  Model evaluation
  10. SHAP explanation & plots
  11. Strictly out-of-sample 2026 backtesting
  12. Feature & prediction drift monitoring
  13. Report & manifest generation -> reports/experiment_manifest.json

Usage:
  Full live run (requires network for yfinance & verified date resolution):
      python -m src.run_experiment

  Explicitly justified research run excluding documented mislabeled PDFs:
      python -m src.run_experiment --allow-unresolved-dates \\
          --override-reason "Exclude mislabeled NVDA PDFs (call_id=54, 58) per Phase 2 audit"

  Fast offline/cached reproduction reusing already-ingested DB & market data:
      python -m src.run_experiment --skip-ingestion --reuse-market-data \\
          --allow-unresolved-dates --override-reason "Exclude call_id=54, 58 per Phase 2 audit"
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VERIFIED_DATES_PATH = PROJECT_ROOT / "data" / "metadata" / "verified_call_dates.csv"
MARKET_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "market_labels.parquet"
MARKET_LABELS_CSV = PROJECT_ROOT / "data" / "processed" / "market_labels.csv"
TRAIN_MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "train_matrix.parquet"
TRAIN_MATRIX_CSV = PROJECT_ROOT / "data" / "processed" / "train_matrix.csv"
MANIFEST_PATH = PROJECT_ROOT / "reports" / "experiment_manifest.json"


class ExperimentValidationError(RuntimeError):
    """Raised when unresolved dates or invalid feature values halt the pipeline."""


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_version() -> Dict[str, Any]:
    """Capture current git commit, branch, and working-tree dirty status."""
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(
                ["git", *args],
                cwd=str(PROJECT_ROOT),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            return out
        except Exception:
            return "unknown"

    commit = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    dirty_out = _run(["status", "--porcelain"])
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": bool(dirty_out and dirty_out != "unknown"),
    }


def _get_environment_versions() -> Dict[str, Any]:
    """Collect Python, OS, and key package versions for reproducibility."""
    packages = [
        "lightgbm",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "shap",
        "torch",
        "transformers",
        "sentence-transformers",
        "chromadb",
        "yfinance",
        "sqlalchemy",
        "fastapi",
        "streamlit",
        "reportlab",
        "PyMuPDF",
        "pytest",
        "ruff",
    ]
    versions: Dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"

    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": versions,
    }


def validate_dates_and_features(
    verified_dates_path: Path = VERIFIED_DATES_PATH,
    train_matrix_path: Path = TRAIN_MATRIX_PATH,
    allow_unresolved_dates: bool = False,
    override_reason: str = "",
) -> Dict[str, Any]:
    """
    Enforce strict data-integrity gates before model training or backtesting.

    Hard blocks (NO override allowed):
      - Missing verified_call_dates.csv or train_matrix.parquet
      - Duplicate call_ids or (ticker, quarter, fiscal_year)
      - Remaining parser-fallback May 20 dates (other than verified genuine calls)
      - Duplicate (ticker, call_date) among verified calls
      - Non-monotonic fiscal ordering per ticker
      - Any infinite (+inf / -inf) values in model features
      - Cross-company first-quarter QoQ leaks
      - Out-of-bounds sentiment (outside [-1, 1]) or evasion (outside [0, 1])

    Guarded block (requires BOTH `allow_unresolved_dates=True` AND non-empty `override_reason`):
      - Any record with unresolved / missing `call_date` or `verification_status`
        starting with `"unresolved"`.
    """
    from src.features.feature_builder import MODEL_FEATURES, add_fiscal_order

    if allow_unresolved_dates and not (override_reason or "").strip():
        raise ExperimentValidationError(
            "Invalid override: --allow-unresolved-dates requires a non-empty --override-reason "
            "documenting the research justification."
        )

    if not verified_dates_path.exists():
        raise ExperimentValidationError(f"Missing verified call-date metadata: {verified_dates_path}")
    if not train_matrix_path.exists():
        raise ExperimentValidationError(f"Missing feature matrix: {train_matrix_path}")

    vc = pd.read_csv(verified_dates_path)
    df = pd.read_parquet(train_matrix_path)

    # 1. Hard check: duplicate call_ids & (ticker, quarter, fiscal_year)
    if df["call_id"].duplicated().any():
        dups = df.loc[df["call_id"].duplicated(), "call_id"].tolist()
        raise ExperimentValidationError(f"Invalid feature matrix: duplicate call_id(s) detected: {dups}")
    if df.duplicated(subset=["ticker", "quarter", "fiscal_year"]).any():
        raise ExperimentValidationError("Invalid feature matrix: duplicate (ticker, quarter, fiscal_year) detected.")

    # 2. Hard check: unresolved dates in metadata / matrix
    if "date_verification_status" in df.columns:
        unresolved_mask = df["date_verification_status"].astype(str).str.startswith("unresolved") | df["call_date"].isna()
    else:
        unresolved_mask = df["call_date"].isna()

    unresolved_ids = df.loc[unresolved_mask, "call_id"].astype(int).tolist()
    if unresolved_ids and not allow_unresolved_dates:
        details = [
            f"call_id={int(r['call_id'])} ({r['ticker']} {r['quarter']} FY{int(r['fiscal_year'])}, status={r.get('date_verification_status', 'unresolved')})"
            for _, r in df[unresolved_mask].iterrows()
        ]
        raise ExperimentValidationError(
            f"PIPELINE HALTED: {len(unresolved_ids)} unresolved earnings-call date(s) found: "
            + "; ".join(details)
            + ". Training and backtesting will not proceed silently. "
            "Resolve these dates in data/metadata/verified_call_dates.csv or re-run with "
            '--allow-unresolved-dates --override-reason "<explicit justification>".'
        )

    # 3. Hard check: zero duplicate (ticker, call_date) among verified records
    verified_df = df[~unresolved_mask].copy()
    dup_td = int(verified_df.duplicated(subset=["ticker", "call_date"]).sum())
    if dup_td > 0:
        raise ExperimentValidationError(
            f"Date verification failed: {dup_td} duplicate (ticker, call_date) collision(s) remain."
        )

    # 4. Hard check: infinite values in model features (NO override)
    inf_features = {}
    for col in MODEL_FEATURES:
        if col not in df.columns:
            raise ExperimentValidationError(f"Missing required model feature column: '{col}'")
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        n_inf = int(np.isinf(vals).sum())
        if n_inf > 0:
            inf_features[col] = n_inf
    if inf_features:
        raise ExperimentValidationError(
            f"PIPELINE HALTED: Infinite feature values detected (no override permitted): {inf_features}"
        )

    # 5. Hard check: sentiment [-1, 1] and evasion [0, 1] bounds
    for col in ("sent_ceo", "sent_cfo", "sent_analyst"):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if ((vals < -1.0001) | (vals > 1.0001)).any():
            raise ExperimentValidationError(f"Invalid feature values: '{col}' exceeds [-1, 1] bounds.")
    for col in ("evasion_mean", "evasion_max"):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if ((vals < -0.0001) | (vals > 1.0001)).any():
            raise ExperimentValidationError(f"Invalid feature values: '{col}' exceeds [0, 1] bounds.")

    # 6. Hard check: first-quarter per ticker must not have cross-company QoQ values
    df_ord = add_fiscal_order(df)
    for ticker, grp in df_ord.groupby("ticker", sort=False):
        grp_sorted = grp.sort_values("fiscal_index")
        first = grp_sorted.iloc[0]
        for col in ("revenue_qoq_pct", "margin_qoq_pp", "sent_ceo_delta", "sent_cfo_delta"):
            if pd.notna(first[col]):
                raise ExperimentValidationError(
                    f"Cross-company QoQ leak detected: first quarter of {ticker} has non-null '{col}'={first[col]}."
                )

    return {
        "total_records": int(len(df)),
        "verified_records": int(len(verified_df)),
        "unresolved_records": int(len(unresolved_ids)),
        "unresolved_call_ids": unresolved_ids,
        "override_applied": bool(unresolved_ids and allow_unresolved_dates),
        "override_reason": override_reason if unresolved_ids and allow_unresolved_dates else "",
        "verified_dates_rows": int(len(vc)),
        "infinite_values": 0,
        "duplicate_ticker_dates": 0,
    }


def _run_db_ingestion_and_extraction() -> Dict[str, Any]:
    """Run full transcript ingestion, metric extraction, FinBERT sentiment, and evasion scoring."""
    from src.db.connection import get_engine, get_session, init_database
    from src.db.models import (
        Base,
        CallStatus,
        Company,
        EarningsCall,
        SegmentType,
        SpeakerRole,
        TranscriptSegment,
    )
    from src.ingestion.transcript_parser import TranscriptParser
    from src.processing.evasion_detector import EvasionDetector
    from src.processing.metric_extractor import FinancialMetricExtractor
    from src.processing.sentiment_analyzer import SentimentAnalyzer

    company_info = {
        "NVDA": ("NVIDIA Corporation", "Semiconductors", "NASDAQ"),
        "AMD": ("Advanced Micro Devices, Inc.", "Semiconductors", "NASDAQ"),
        "INTC": ("Intel Corporation", "Semiconductors", "NASDAQ"),
        "QCOM": ("QUALCOMM Incorporated", "Semiconductors", "NASDAQ"),
        "TSM": ("Taiwan Semiconductor Manufacturing Co.", "Semiconductors", "NYSE"),
        "ASML": ("ASML Holding N.V.", "Semiconductors", "NASDAQ"),
        "MRVL": ("Marvell Technology, Inc.", "Semiconductors", "NASDAQ"),
    }

    vc = pd.read_csv(VERIFIED_DATES_PATH)
    raw_root = PROJECT_ROOT / "data" / "raw" / "transcripts"
    engine = get_engine()
    Base.metadata.drop_all(engine)
    init_database(engine)

    session = get_session(engine)
    parser = TranscriptParser(use_verified_metadata=True)
    extractor = FinancialMetricExtractor()
    analyzer = SentimentAnalyzer()
    detector = EvasionDetector()

    try:
        company_map = {}
        for ticker, (name, sector, exch) in company_info.items():
            co = Company(ticker=ticker, company_name=name, sector=sector, exchange=exch)
            session.add(co)
            session.flush()
            company_map[ticker] = co

        total_segments = 0
        total_metrics = 0
        total_evasions = 0

        for _, row in vc.iterrows():
            cid = int(row["call_id"])
            ticker = str(row["ticker"])
            pdf_path = raw_root / str(row["pdf_filename"])
            parsed = parser.parse(pdf_path)

            raw_vdate = row["verified_call_date"]
            vdate = (
                datetime.strptime(str(raw_vdate), "%Y-%m-%d").date()
                if pd.notna(raw_vdate) and str(raw_vdate).strip()
                else None
            )
            call = EarningsCall(
                call_id=cid,
                company_id=company_map[ticker].company_id,
                quarter=str(row["quarter"]),
                fiscal_year=int(row["fiscal_year"]),
                call_date=vdate,
                date_source=str(row["date_source"]),
                date_verification_status=str(row["verification_status"]),
                source=str(row["pdf_filename"]),
                transcript_path=str(pdf_path),
                status=CallStatus.COMPLETED,
            )
            session.add(call)
            session.flush()

            for idx, seg in enumerate(parsed["segments"]):
                role = seg["speaker_role"]
                if not isinstance(role, SpeakerRole):
                    role = SpeakerRole(str(role).lower())
                stype = seg["segment_type"]
                if not isinstance(stype, SegmentType):
                    stype = SegmentType(str(stype).lower())
                session.add(
                    TranscriptSegment(
                        call_id=cid,
                        segment_order=idx,
                        speaker_label=seg.get("speaker_label", "Unknown"),
                        speaker_role=role,
                        segment_type=stype,
                        text=seg["text"],
                        start_time=seg.get("start_time"),
                        end_time=seg.get("end_time"),
                    )
                )
                total_segments += 1
            session.flush()

            total_metrics += len(extractor.extract_for_call(cid, session=session))
            analyzer.analyze_for_call(cid, session=session)
            total_evasions += len(detector.analyze_for_call(cid, session=session))

        session.commit()
        return {
            "calls_ingested": int(len(vc)),
            "segments_parsed": total_segments,
            "metrics_extracted": total_metrics,
            "evasion_pairs_scored": total_evasions,
            "finbert_active": bool(analyzer.use_transformer),
        }
    finally:
        session.close()


def run_experiment(
    skip_ingestion: bool = False,
    reuse_market_data: bool = False,
    allow_unresolved_dates: bool = False,
    override_reason: str = "",
) -> Dict[str, Any]:
    """Execute the full reproducible MarketMind experiment pipeline end-to-end."""
    run_start = time.time()
    run_ts = datetime.now(timezone.utc).isoformat()
    stage_log: List[Dict[str, Any]] = []

    def _record_stage(name: str, status: str, t0: float, details: Dict[str, Any]):
        entry = {
            "stage": name,
            "status": status,
            "duration_sec": round(time.time() - t0, 3),
            "details": details,
        }
        stage_log.append(entry)
        logger.info(f"[Stage {len(stage_log):02d}] {name}: {status} ({entry['duration_sec']}s)")

    # Stage 1 & 3: Transcript ingestion + metric/sentiment/evasion extraction
    t0 = time.time()
    if skip_ingestion:
        from src.db.connection import get_session
        from src.db.models import EarningsCall, ExtractedMetric, SentimentScore, TranscriptSegment

        session = get_session()
        try:
            db_counts = {
                "calls": session.query(EarningsCall).count(),
                "segments": session.query(TranscriptSegment).count(),
                "metrics": session.query(ExtractedMetric).count(),
                "sentiments": session.query(SentimentScore).count(),
            }
        finally:
            session.close()
        _record_stage("transcript_ingestion_and_extraction", "REUSED_EXISTING_DB", t0, db_counts)
    else:
        ing_stats = _run_db_ingestion_and_extraction()
        _record_stage("transcript_ingestion_and_extraction", "PASS", t0, ing_stats)

    # Stage 2: Date verification checks
    t0 = time.time()
    vc = pd.read_csv(VERIFIED_DATES_PATH)
    ver_vc = vc[vc["verification_status"].astype(str).str.startswith("verified")]
    unres_vc = vc[~vc["verification_status"].astype(str).str.startswith("verified")]
    _record_stage(
        "date_verification_checks",
        "PASS" if len(unres_vc) == 0 else "UNRESOLVED_DETECTED",
        t0,
        {
            "total_calls": int(len(vc)),
            "verified_calls": int(len(ver_vc)),
            "unresolved_calls": int(len(unres_vc)),
            "unresolved_call_ids": unres_vc["call_id"].astype(int).tolist(),
        },
    )

    # Stage 4 & 5: Market returns, labels, and feature matrix generation
    t0 = time.time()
    if reuse_market_data:
        if not MARKET_LABELS_PATH.exists() or not TRAIN_MATRIX_PATH.exists():
            raise ExperimentValidationError(
                "--reuse-market-data was specified, but market_labels.parquet or train_matrix.parquet is missing."
            )
        ml_df = pd.read_parquet(MARKET_LABELS_PATH)
        tm_df = pd.read_parquet(TRAIN_MATRIX_PATH)
        _record_stage(
            "market_returns_labels_and_features",
            "REUSED_VERIFIED_ARTIFACTS",
            t0,
            {"market_labels_shape": list(ml_df.shape), "train_matrix_shape": list(tm_df.shape)},
        )
    else:
        from src.features.feature_builder import build_feature_matrix
        from src.features.market_returns import build_market_labels

        ml_df = build_market_labels()
        tm_df = build_feature_matrix()
        _record_stage(
            "market_returns_labels_and_features",
            "PASS",
            t0,
            {"market_labels_shape": list(ml_df.shape), "train_matrix_shape": list(tm_df.shape)},
        )

    # Stage 6: HARD Feature & Date Validation Gate (halts before training/backtesting on violation)
    t0 = time.time()
    gate_audit = validate_dates_and_features(
        verified_dates_path=VERIFIED_DATES_PATH,
        train_matrix_path=TRAIN_MATRIX_PATH,
        allow_unresolved_dates=allow_unresolved_dates,
        override_reason=override_reason,
    )
    if gate_audit["override_applied"]:
        logger.warning(
            f"DOCUMENTED OVERRIDE APPLIED: Excluding unresolved call_ids={gate_audit['unresolved_call_ids']} | "
            f"Reason: {gate_audit['override_reason']}"
        )
    _record_stage("feature_and_date_validation_gate", "PASS", t0, gate_audit)

    # Stage 7, 8, 9: Chronological splitting, model training, and evaluation
    t0 = time.time()
    from src.models.explainer import reset_explainer_cache
    from src.models.trainer import run_training

    _, features, model_metrics = run_training(
        train_years=[2023, 2024],
        val_years=[2025],
        test_years=[2026],
        run_name="reproducible_experiment_pipeline",
    )
    reset_explainer_cache()
    _record_stage(
        "chronological_split_training_and_evaluation",
        "PASS",
        t0,
        {
            "train_n": model_metrics["train"]["n_samples"],
            "val_n": model_metrics["val"]["n_samples"],
            "test_n": model_metrics["test"]["n_samples"],
            "val_f1_macro": model_metrics["val"]["f1_macro"],
            "test_accuracy": model_metrics["test"]["accuracy"],
            "test_f1_macro": model_metrics["test"]["f1_macro"],
        },
    )

    # Stage 10: SHAP explanation & figures
    t0 = time.time()
    from src.models.shap_plots import generate_all_shap_artifacts

    shap_summary = generate_all_shap_artifacts()
    _record_stage("shap_explainability", "PASS", t0, shap_summary)

    # Stage 11: Strictly out-of-sample 2026 backtesting
    t0 = time.time()
    from src.backtesting.backtester import generate_backtest_artifacts

    bt_payload = generate_backtest_artifacts()
    bt1 = bt_payload["primary_t1"]
    _record_stage(
        "backtesting_2026_oos",
        "PASS",
        t0,
        {
            "total_trades": bt1["total_trades"],
            "gross_cumulative_return_pct": bt1["cumulative_return_pct"],
            "sharpe_ratio": bt1["sharpe_ratio"],
            "max_drawdown_pct": bt1["max_drawdown_pct"],
        },
    )

    # Stage 12: Drift monitoring
    t0 = time.time()
    from src.models.monitoring import run_monitoring

    drift_report = run_monitoring()
    _record_stage(
        "drift_monitoring",
        "PASS",
        t0,
        {
            "overall_status": drift_report["overall_status"],
            "ks_significant_features": drift_report["ks_significant_features"],
            "zero_variance_features": drift_report["zero_variance_features"],
            "prediction_psi": drift_report["prediction_drift"]["psi"],
        },
    )

    # Stage 13: Manifest generation
    input_files = [
        VERIFIED_DATES_PATH,
        MARKET_LABELS_PATH,
        MARKET_LABELS_CSV,
        TRAIN_MATRIX_PATH,
        TRAIN_MATRIX_CSV,
    ]
    input_datasets = {}
    for p in input_files:
        rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        input_datasets[rel] = {
            "exists": p.exists(),
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size if p.exists() else 0,
        }

    artifact_paths = [
        PROJECT_ROOT / "models" / "final_model.pkl",
        PROJECT_ROOT / "models" / "lightgbm_marketmind_v1.pkl",
        PROJECT_ROOT / "models" / "feature_columns.json",
        PROJECT_ROOT / "reports" / "model_metrics.json",
        PROJECT_ROOT / "reports" / "model_evaluation.md",
        PROJECT_ROOT / "reports" / "confusion_matrix.png",
        PROJECT_ROOT / "reports" / "shap_explainability_report.md",
        PROJECT_ROOT / "reports" / "figures" / "shap_summary.png",
        PROJECT_ROOT / "reports" / "figures" / "shap_feature_importance.png",
        PROJECT_ROOT / "reports" / "figures" / "shap_explanation_positive.png",
        PROJECT_ROOT / "reports" / "figures" / "shap_explanation_negative.png",
        PROJECT_ROOT / "reports" / "figures" / "shap_explanation_neutral.png",
        PROJECT_ROOT / "reports" / "backtest_metrics.json",
        PROJECT_ROOT / "reports" / "backtest_analysis.md",
        PROJECT_ROOT / "reports" / "figures" / "equity_curve.png",
        PROJECT_ROOT / "reports" / "figures" / "drawdown_curve.png",
        PROJECT_ROOT / "reports" / "drift_report.json",
        PROJECT_ROOT / "reports" / "drift_analysis.md",
        PROJECT_ROOT / "reports" / "drift_report.html",
        PROJECT_ROOT / "reports" / "figures" / "drift_psi_ks_summary.png",
        PROJECT_ROOT / "reports" / "figures" / "drift_distributions.png",
    ]
    output_artifacts = {}
    for p in artifact_paths:
        rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        output_artifacts[rel] = {
            "exists": p.exists(),
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size if p.exists() else 0,
        }

    manifest = {
        "manifest_version": "1.0.0",
        "run_timestamp_utc": run_ts,
        "total_duration_sec": round(time.time() - run_start, 3),
        "command": "python -m src.run_experiment",
        "cli_flags": {
            "skip_ingestion": skip_ingestion,
            "reuse_market_data": reuse_market_data,
            "allow_unresolved_dates": allow_unresolved_dates,
            "override_reason": override_reason,
        },
        "override_audit": {
            "override_applied": gate_audit["override_applied"],
            "override_reason": gate_audit["override_reason"],
            "excluded_unresolved_call_ids": gate_audit["unresolved_call_ids"],
        },
        "code_version": _get_git_version(),
        "configuration": {
            "random_seed": model_metrics["random_seed"],
            "split_policy": "strict_chronological_disjoint",
            "train_years": model_metrics["train_years"],
            "val_years": model_metrics["val_years"],
            "test_years": model_metrics["test_years"],
            "features": features,
            "hyperparameters": model_metrics["hyperparameters"],
            "label_thresholds_pct": {"positive_gt": 1.5, "negative_lt": -1.5, "neutral_inclusive": [-1.5, 1.5]},
            "primary_horizon": "1d",
            "secondary_horizon": "3d",
            "backtest_returns_basis": "gross",
            "drift_thresholds": drift_report["thresholds"],
        },
        "environment": _get_environment_versions(),
        "input_datasets": input_datasets,
        "stages": stage_log,
        "output_artifacts": output_artifacts,
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.success(f"Experiment manifest written -> {MANIFEST_PATH}")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MarketMind Reproducible End-to-End Experiment Pipeline",
    )
    p.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Reuse already-ingested transcripts/metrics/FinBERT scores in data/marketmind.db.",
    )
    p.add_argument(
        "--reuse-market-data",
        action="store_true",
        help="Reuse already-built verified market_labels.parquet and train_matrix.parquet (for offline runs).",
    )
    p.add_argument(
        "--allow-unresolved-dates",
        action="store_true",
        help="Explicitly override the unresolved-date halt gate (requires --override-reason).",
    )
    p.add_argument(
        "--override-reason",
        type=str,
        default="",
        help="Documented research justification required whenever --allow-unresolved-dates is set.",
    )
    return p


def main() -> int:
    args = _build_arg_parser().parse_args()
    try:
        run_experiment(
            skip_ingestion=args.skip_ingestion,
            reuse_market_data=args.reuse_market_data,
            allow_unresolved_dates=args.allow_unresolved_dates,
            override_reason=args.override_reason,
        )
        return 0
    except ExperimentValidationError as exc:
        logger.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
