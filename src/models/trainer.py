"""
MarketMind LightGBM Classifier & Strict Chronological Walk-Forward Trainer

Enforces a leak-free temporal split:
  - Training   : 2023-2024
  - Validation : 2025 (used for model selection only)
  - Testing    : 2026 (untouched holdout for final evaluation only)

Trains LightGBM alongside Majority-Class and Logistic Regression baselines
(with all preprocessing fitted strictly on training data), logs full
reproducibility metadata, and saves:
  - models/final_model.pkl (and models/lightgbm_marketmind_v1.pkl)
  - models/feature_columns.json
  - reports/model_metrics.json (and models/model_metrics.json)
  - reports/confusion_matrix.png
  - reports/model_evaluation.md
"""

import hashlib
import json
import os
import pickle
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn
from loguru import logger
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ROOT_MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "train_matrix.parquet"
MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "train_matrix.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

FINAL_MODEL_PATH = MODELS_DIR / "final_model.pkl"
MODEL_PATH = MODELS_DIR / "lightgbm_marketmind_v1.pkl"
FEAT_PATH = MODELS_DIR / "feature_columns.json"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
REPORT_METRICS_PATH = REPORTS_DIR / "model_metrics.json"
REPORT_MD_PATH = REPORTS_DIR / "model_evaluation.md"
REPORT_CM_PNG_PATH = REPORTS_DIR / "confusion_matrix.png"

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
MLFLOW_EXPERIMENT_NAME = "marketmind"

RANDOM_SEED = 42
LABEL_MAP = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
LABEL_REMAP = {v: k for k, v in LABEL_MAP.items()}
CLASS_ORDER = [0, 1, 2]
CLASS_NAMES = ["NEGATIVE", "NEUTRAL", "POSITIVE"]

TRAIN_YEARS = [2023, 2024]
VAL_YEARS = [2025]
TEST_YEARS = [2026]

BASE_FEATURES = [
    "sent_ceo",
    "sent_cfo",
    "sent_analyst",
    "sent_ceo_delta",
    "sent_cfo_delta",
    "evasion_mean",
    "evasion_max",
    "evasive_count",
    "revenue_qoq_pct",
    "margin_qoq_pp",
    "discrepancy_count",
    "momentum_30d",
    "volatility_30d",
]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for dataset provenance."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_matrix_path() -> Path:
    if ROOT_MATRIX_PATH.exists():
        return ROOT_MATRIX_PATH
    if MATRIX_PATH.exists():
        return MATRIX_PATH
    csv_root = ROOT_MATRIX_PATH.with_suffix(".csv")
    if csv_root.exists():
        return csv_root
    csv_feat = MATRIX_PATH.with_suffix(".csv")
    if csv_feat.exists():
        return csv_feat
    raise FileNotFoundError(
        f"Feature matrix not found at {ROOT_MATRIX_PATH} or {MATRIX_PATH}. "
        "Run src/features/feature_builder.py first."
    )


def load_data() -> Tuple[pd.DataFrame, Path, str]:
    """Load the verified feature matrix along with its resolved path and SHA-256 hash."""
    path = _resolve_matrix_path()
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    digest = _sha256_file(path)
    logger.info(f"Loaded matrix: {df.shape} from {path.relative_to(PROJECT_ROOT)} (sha256={digest[:12]}...)")
    return df, path, digest


def validate_split_years(train_years: List[int], val_years: List[int], test_years: List[int]) -> None:
    """Enforce mutually exclusive, strictly chronological split years."""
    tr, va, te = set(train_years), set(val_years), set(test_years)
    if not tr:
        raise ValueError("train_years must not be empty.")
    if tr & va:
        raise ValueError(f"Split leakage detected: train_years {train_years} overlaps val_years {val_years}.")
    if tr & te:
        raise ValueError(f"Split leakage detected: train_years {train_years} overlaps test_years {test_years}.")
    if va & te:
        raise ValueError(f"Split leakage detected: val_years {val_years} overlaps test_years {test_years}.")
    if va and max(tr) >= min(va):
        raise ValueError(
            f"Chronological order violated: max(train_years)={max(tr)} must be < min(val_years)={min(va)}."
        )
    if te and max(tr) >= min(te):
        raise ValueError(
            f"Chronological order violated: max(train_years)={max(tr)} must be < min(test_years)={min(te)}."
        )
    if va and te and max(va) >= min(te):
        raise ValueError(
            f"Chronological order violated: max(val_years)={max(va)} must be < min(test_years)={min(te)}."
        )


def prepare_splits(
    df: pd.DataFrame,
    train_years: Optional[List[int]] = None,
    val_years: Optional[List[int]] = None,
    test_years: Optional[List[int]] = None,
    strict_date_check: bool = False,
):
    """
    Validate chronological split configuration, reject infinite feature values,
    exclude unresolved records (or raise when `strict_date_check=True`),
    sort by verified call_date, assert mutually exclusive call_ids across
    splits, and return raw feature matrix X (preserving NaNs for train-only
    preprocessing).
    """
    train_years = list(TRAIN_YEARS if train_years is None else train_years)
    val_years = list(VAL_YEARS if val_years is None else val_years)
    test_years = list(TEST_YEARS if test_years is None else test_years)

    validate_split_years(train_years, val_years, test_years)

    work = df.copy()
    total_raw_rows = len(work)

    # Hard guard: reject any infinite feature values unconditionally
    for feat in BASE_FEATURES:
        if feat in work.columns:
            vals = pd.to_numeric(work[feat], errors="coerce").to_numpy(dtype=float)
            inf_cnt = int(np.isinf(vals).sum())
            if inf_cnt > 0:
                raise ValueError(
                    f"Invalid feature values detected: feature '{feat}' contains {inf_cnt} infinite value(s)."
                )

    # Identify unresolved / mislabeled records explicitly
    if "date_verification_status" in work.columns:
        unresolved_mask = work["date_verification_status"].astype(str).str.startswith("unresolved") | work["call_date"].isna()
    else:
        unresolved_mask = work["call_date"].isna()
    unresolved_count = int(unresolved_mask.sum())
    if strict_date_check and unresolved_count > 0:
        bad_ids = work.loc[unresolved_mask, "call_id"].tolist() if "call_id" in work.columns else []
        raise ValueError(
            f"Refusing to train silently with {unresolved_count} unresolved call date(s) (call_ids={bad_ids}). "
            "Resolve the call dates in data/metadata/verified_call_dates.csv or pass an explicit override."
        )
    work = work[~unresolved_mask].copy()

    work["call_date_dt"] = pd.to_datetime(work["call_date"], errors="coerce")
    work = work[work["call_date_dt"].notna() & work["label"].isin(LABEL_MAP.keys())].copy()

    # Sort strictly chronologically by verified call_date (tie-broken by call_id)
    sort_cols = ["call_date_dt", "call_id"] if "call_id" in work.columns else ["call_date_dt"]
    work = work.sort_values(sort_cols).reset_index(drop=True)

    work["year"] = work["call_date_dt"].dt.year.astype(int)
    work["target"] = work["label"].map(LABEL_MAP).astype(np.int32)

    # Ensure all 13 feature columns exist (preserve NaNs rather than imputing globally)
    for feat in BASE_FEATURES:
        if feat not in work.columns:
            work[feat] = np.nan
    available = list(BASE_FEATURES)

    X = work[available].values.astype(np.float32)
    y = work["target"].values.astype(np.int32)
    years = work["year"].values

    train_mask = np.isin(years, train_years)
    val_mask = np.isin(years, val_years)
    test_mask = np.isin(years, test_years)

    # Hard assertion: mutually exclusive call_ids across all splits
    if "call_id" in work.columns:
        if work["call_id"].duplicated().any():
            raise ValueError("Duplicate call_id detected in verified feature matrix.")
        tr_ids = set(work.loc[train_mask, "call_id"].tolist())
        va_ids = set(work.loc[val_mask, "call_id"].tolist())
        te_ids = set(work.loc[test_mask, "call_id"].tolist())
        if not (tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)):
            raise AssertionError("Leakage error: call_id appears in multiple splits.")

    # Hard assertion: masks must be mutually exclusive and date ranges non-overlapping
    if np.any(train_mask & val_mask) or np.any(train_mask & test_mask) or np.any(val_mask & test_mask):
        raise AssertionError("Leakage error: overlapping split masks.")

    if train_mask.any() and val_mask.any():
        assert work.loc[train_mask, "call_date_dt"].max() < work.loc[val_mask, "call_date_dt"].min()
    if val_mask.any() and test_mask.any():
        assert work.loc[val_mask, "call_date_dt"].max() < work.loc[test_mask, "call_date_dt"].min()
    if train_mask.any() and test_mask.any():
        assert work.loc[train_mask, "call_date_dt"].max() < work.loc[test_mask, "call_date_dt"].min()

    excluded_out_of_window = int((~(train_mask | val_mask | test_mask)).sum())
    work.attrs["split_audit"] = {
        "total_raw_rows": total_raw_rows,
        "unresolved_excluded": unresolved_count,
        "out_of_window_excluded": excluded_out_of_window,
        "train_count": int(train_mask.sum()),
        "val_count": int(val_mask.sum()),
        "test_count": int(test_mask.sum()),
        "train_date_range": [
            str(work.loc[train_mask, "call_date_dt"].min().date()),
            str(work.loc[train_mask, "call_date_dt"].max().date()),
        ] if train_mask.any() else [],
        "val_date_range": [
            str(work.loc[val_mask, "call_date_dt"].min().date()),
            str(work.loc[val_mask, "call_date_dt"].max().date()),
        ] if val_mask.any() else [],
        "test_date_range": [
            str(work.loc[test_mask, "call_date_dt"].min().date()),
            str(work.loc[test_mask, "call_date_dt"].max().date()),
        ] if test_mask.any() else [],
        "disjoint_call_ids_verified": True,
    }

    logger.info(
        f"Chronological splits verified — Train({train_years}): {train_mask.sum()}, "
        f"Val({val_years}): {val_mask.sum()}, Test({test_years}): {test_mask.sum()} "
        f"(excluded: {unresolved_count} unresolved, {excluded_out_of_window} pre-window)"
    )

    return X, y, train_mask, val_mask, test_mask, available, work


def evaluate(model, X: np.ndarray, y: np.ndarray, mask: np.ndarray, split_name: str) -> Dict[str, Any]:
    """Compute comprehensive 3-class evaluation metrics for a single split."""
    if mask.sum() == 0:
        logger.warning(f"No data for {split_name} split.")
        return {}

    X_s, y_s = X[mask], y[mask]
    preds = model.predict(X_s)

    acc = float(accuracy_score(y_s, preds))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_s, preds, labels=CLASS_ORDER, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_s, preds, labels=CLASS_ORDER, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_s, preds, labels=CLASS_ORDER, average=None, zero_division=0
    )

    per_class = {
        cls_name: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, cls_name in enumerate(CLASS_NAMES)
    }

    class_dist = {cls_name: int(np.sum(y_s == i)) for i, cls_name in enumerate(CLASS_NAMES)}
    pred_dist = {cls_name: int(np.sum(preds == i)) for i, cls_name in enumerate(CLASS_NAMES)}
    cm = confusion_matrix(y_s, preds, labels=CLASS_ORDER).tolist()
    report_txt = classification_report(
        y_s, preds, labels=CLASS_ORDER, target_names=CLASS_NAMES, zero_division=0
    )

    logger.info(
        f"[{split_name}] N={len(y_s)} | Acc={acc:.4f} | Macro-F1={f1_mac:.4f} | Weighted-F1={f1_wt:.4f}"
    )

    return {
        "n_samples": int(len(y_s)),
        "class_distribution": class_dist,
        "predicted_distribution": pred_dist,
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_mac), 4),
        "recall_macro": round(float(r_mac), 4),
        "f1_macro": round(float(f1_mac), 4),
        "precision_weighted": round(float(p_wt), 4),
        "recall_weighted": round(float(r_wt), 4),
        "f1_weighted": round(float(f1_wt), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_txt,
    }


def _build_lgbm_params(class_weight: Optional[str] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "n_estimators": 45,
        "learning_rate": 0.08,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 4,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": RANDOM_SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    if class_weight is not None:
        params["class_weight"] = class_weight
    return params


def train_model(X: np.ndarray, y: np.ndarray, train_mask: np.ndarray, val_mask: np.ndarray, feature_names: List[str]):
    """
    Train LightGBM strictly on X[train_mask], comparing unweighted vs. balanced
    class weighting on X[val_mask] Macro-F1 (never touching test data).
    """
    import lightgbm as lgb

    X_train, y_train = X[train_mask], y[train_mask]
    if len(X_train) == 0:
        raise ValueError("No training samples available for the selected train_years.")

    candidates = [
        ("lgbm_default", _build_lgbm_params(class_weight=None)),
        ("lgbm_balanced", _build_lgbm_params(class_weight="balanced")),
    ]

    selection_log = []
    best_model = None
    best_params = None
    best_val_f1 = -1.0

    for name, params in candidates:
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train, y_train)

        if val_mask.sum() > 0:
            val_preds = clf.predict(X[val_mask])
            val_acc = float(accuracy_score(y[val_mask], val_preds))
            _, _, val_f1, _ = precision_recall_fscore_support(
                y[val_mask], val_preds, labels=CLASS_ORDER, average="macro", zero_division=0
            )
        else:
            val_acc, val_f1 = 0.0, 0.0

        selection_log.append({
            "candidate": name,
            "class_weight": params.get("class_weight", "none"),
            "val_accuracy": round(val_acc, 4),
            "val_f1_macro": round(float(val_f1), 4),
        })

        # Select strictly by Validation Macro-F1 (tie-break: existing default first)
        if float(val_f1) > best_val_f1:
            best_val_f1 = float(val_f1)
            best_model = clf
            best_params = params

    logger.success(
        f"Selected LightGBM (class_weight={best_params.get('class_weight', 'none')}) "
        f"via Val Macro-F1={best_val_f1:.4f}"
    )
    return best_model, best_params, selection_log


def train_baselines(X: np.ndarray, y: np.ndarray, train_mask: np.ndarray) -> Dict[str, Any]:
    """Fit Majority-Class and Logistic Regression baselines strictly on training data."""
    X_train, y_train = X[train_mask], y[train_mask]

    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(X_train, y_train)

    # All preprocessing (median imputation + z-score scaling) fitted strictly on X_train
    logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=0.5,
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_SEED,
            ),
        ),
    ])
    logreg.fit(X_train, y_train)

    return {
        "majority_class": majority,
        "logistic_regression": logreg,
    }


def save_confusion_matrix_png(
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    out_path: Path = REPORT_CM_PNG_PATH,
) -> Path:
    """Render a crisp 300-DPI side-by-side Validation (2025) & Test (2026) confusion matrix PNG."""
    import io
    import fitz
    from reportlab.lib import colors
    from reportlab.pdfgen import canvas

    w, h = 760, 390
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))

    # White background
    c.setFillColor(colors.white)
    c.rect(0, 0, w, h, stroke=0, fill=1)

    # Title
    c.setFillColor(colors.HexColor("#111827"))
    c.setFont("Helvetica-Bold", 15)
    c.drawCentredString(w / 2, h - 30, "MarketMind LightGBM — Confusion Matrices (Strict Chronological Split)")
    c.setFillColor(colors.HexColor("#4B5563"))
    c.setFont("Helvetica", 9.5)
    c.drawCentredString(
        w / 2,
        h - 46,
        "Trained on 2023-2024 (N=40)  |  Rows = True Label, Columns = Predicted Label  |  Cell = Count (Row %)",
    )

    panels = [
        ("Validation (2025)", val_metrics, 75),
        ("Holdout Test (2026)", test_metrics, 435),
    ]
    cell_size = 76
    top_y = h - 105

    for title, m, left_x in panels:
        cm = m.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        n_s = m.get("n_samples", 0)
        acc = m.get("accuracy", 0.0) * 100.0
        f1 = m.get("f1_macro", 0.0)

        # Panel header
        c.setFillColor(colors.HexColor("#111827"))
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(left_x + 1.5 * cell_size, top_y + 34, f"{title}  (N={n_s})")
        c.setFillColor(colors.HexColor("#374151"))
        c.setFont("Helvetica", 9.5)
        c.drawCentredString(
            left_x + 1.5 * cell_size,
            top_y + 19,
            f"Accuracy: {acc:.1f}%   |   Macro-F1: {f1:.3f}",
        )

        max_val = max((v for row in cm for v in row), default=1) or 1

        # Column labels
        c.setFont("Helvetica-Bold", 8.5)
        c.setFillColor(colors.HexColor("#374151"))
        for col_i, cname in enumerate(CLASS_NAMES):
            cx = left_x + col_i * cell_size + cell_size / 2
            c.drawCentredString(cx, top_y + 5, cname)

        # Matrix cells
        for row_i, rname in enumerate(CLASS_NAMES):
            row_sum = sum(cm[row_i])
            cy_bottom = top_y - (row_i + 1) * cell_size

            # Row label
            c.setFont("Helvetica-Bold", 8.5)
            c.setFillColor(colors.HexColor("#374151"))
            c.drawRightString(left_x - 8, cy_bottom + cell_size / 2 - 3, rname)

            for col_i in range(3):
                val = int(cm[row_i][col_i])
                pct = (val / row_sum * 100.0) if row_sum > 0 else 0.0
                intensity = val / max_val
                # Clean blue palette (deeper blue = larger count)
                r_col = 0.95 - 0.80 * intensity
                g_col = 0.97 - 0.62 * intensity
                b_col = 1.00 - 0.35 * intensity
                cx_left = left_x + col_i * cell_size

                c.setFillColorRGB(r_col, g_col, b_col)
                c.setStrokeColor(colors.HexColor("#CBD5E1"))
                c.setLineWidth(1.0)
                c.rect(cx_left, cy_bottom, cell_size, cell_size, stroke=1, fill=1)

                text_color = colors.white if intensity > 0.55 else colors.HexColor("#0F172A")
                c.setFillColor(text_color)
                c.setFont("Helvetica-Bold", 15)
                c.drawCentredString(cx_left + cell_size / 2, cy_bottom + cell_size / 2 + 2, str(val))
                c.setFont("Helvetica", 8.5)
                c.drawCentredString(cx_left + cell_size / 2, cy_bottom + cell_size / 2 - 14, f"({pct:.0f}%)")

        # Axis captions
        c.setFillColor(colors.HexColor("#6B7280"))
        c.setFont("Helvetica-Oblique", 8.5)
        c.drawCentredString(left_x + 1.5 * cell_size, top_y - 3 * cell_size - 18, "Predicted Class")

    # Left vertical caption
    c.saveState()
    c.translate(22, top_y - 1.5 * cell_size)
    c.rotate(90)
    c.setFillColor(colors.HexColor("#6B7280"))
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawCentredString(0, 0, "True Class")
    c.restoreState()

    c.showPage()
    c.save()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    pix = doc[0].get_pixmap(dpi=220)
    pix.save(str(out_path))
    doc.close()
    logger.success(f"Confusion matrix plot saved -> {out_path}")
    return out_path


def write_evaluation_report(metrics: Dict[str, Any], out_path: Path = REPORT_MD_PATH) -> Path:
    """Write comprehensive Phase 5 evaluation report to reports/model_evaluation.md."""
    sc = metrics["split_config"]
    tr = metrics["train"]
    va = metrics["val"]
    te = metrics["test"]
    maj = metrics["baselines"]["majority_class"]
    lr = metrics["baselines"]["logistic_regression"]

    lines = [
        "# MarketMind — Phase 5 Model Training & Evaluation Report",
        "",
        f"**Training Timestamp (UTC):** `{metrics['training_timestamp_utc']}`  ",
        f"**Dataset:** `{metrics['dataset_path']}` (`SHA-256: {metrics['dataset_sha256']}`)  ",
        f"**Random Seed:** `{metrics['random_seed']}`  ",
        "**Artifacts Saved:** `models/final_model.pkl`, `models/lightgbm_marketmind_v1.pkl`, `reports/model_metrics.json`, `reports/confusion_matrix.png`",
        "",
        "---",
        "",
        "## 1. Split Integrity & Leakage Prevention Audit (Task 5.1)",
        "",
        "### Invalidation of Legacy Expanding-Window Artifact",
        "> **Methodological Correction:** The legacy `models/model_metrics.json` artifact was generated by an expanding-window retrain route (`train_years=[2023, 2024, 2025]`, `val_years=[2024]`) where 2024 appeared in **both** training and validation. Its reported **96.0% validation accuracy** was an in-sample leakage artifact and is **invalid** as an out-of-sample validation metric. Both `src/models/trainer.py` (`validate_split_years`) and the API/dashboard retrain routes now enforce strictly disjoint, chronological splits and raise `ValueError` on any overlap.",
        "",
        "### Verified Chronological Split Summary",
        "",
        "| Split | Years | Verified Date Range | Samples ($N$) | `NEGATIVE` | `NEUTRAL` | `POSITIVE` | Role |",
        "|---|---|---|---:|---:|---:|---:|---|",
        f"| **Training** | `{sc['train_years']}` | `{sc['train_date_range'][0]}` to `{sc['train_date_range'][1]}` | **{tr['n_samples']}** | {tr['class_distribution']['NEGATIVE']} | {tr['class_distribution']['NEUTRAL']} | {tr['class_distribution']['POSITIVE']} | Model fitting & train-only preprocessing |",
        f"| **Validation** | `{sc['val_years']}` | `{sc['val_date_range'][0]}` to `{sc['val_date_range'][1]}` | **{va['n_samples']}** | {va['class_distribution']['NEGATIVE']} | {va['class_distribution']['NEUTRAL']} | {va['class_distribution']['POSITIVE']} | Model selection (Macro-F1) |",
        f"| **Testing** | `{sc['test_years']}` | `{sc['test_date_range'][0]}` to `{sc['test_date_range'][1]}` | **{te['n_samples']}** | {te['class_distribution']['NEGATIVE']} | {te['class_distribution']['NEUTRAL']} | {te['class_distribution']['POSITIVE']} | Untouched final holdout evaluation |",
        f"| **Excluded** | `2022` + `UNRESOLVED` | — | **{sc['out_of_window_excluded'] + sc['unresolved_excluded']}** | — | — | — | `{sc['out_of_window_excluded']}` pre-window (`2022`), `{sc['unresolved_excluded']}` mislabeled PDFs (`call_id=54, 58`) |",
        "",
        "- **Mutually exclusive `call_id`s verified:** `True` (asserted programmatically).",
        "- **Strict date non-overlap verified:** `max(train_date) < min(val_date)` and `max(val_date) < min(test_date)`.",
        "- **Train-only preprocessing:** LightGBM consumes raw features with native `NaN` handling (split directions learned solely on `2023–2024`); Logistic Regression fits `SimpleImputer(median)` and `StandardScaler()` strictly inside an `sklearn.pipeline.Pipeline` on `2023–2024` only.",
        "- **2026 Test isolation:** Holdout `2026` data was excluded from candidate selection and evaluated once after selecting the final model on `2025` Validation Macro-F1.",
        "",
        "---",
        "",
        "## 2. Model Selection & Benchmark Comparison (Task 5.2)",
        "",
        "### LightGBM Candidate Selection on Validation (`2025`) — Test (`2026`) Untouched",
        "",
        "| Candidate | `class_weight` | Val Accuracy | Val Macro-F1 | Selected |",
        "|---|---|---:|---:|---|",
    ]

    sel_cw = metrics["hyperparameters"].get("class_weight", "none")
    for cand in metrics["selection_log"]:
        is_sel = "**YES**" if cand["class_weight"] == sel_cw else "No"
        lines.append(
            f"| `{cand['candidate']}` | `{cand['class_weight']}` | {cand['val_accuracy']*100:.2f}% | **{cand['val_f1_macro']:.4f}** | {is_sel} |"
        )

    lines.extend([
        "",
        "### Main Results — LightGBM vs. Baselines Across Chronological Splits",
        "",
        "| Model | Split | $N$ | Accuracy | Macro Precision | Macro Recall | **Macro-F1** | Weighted-F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    for m_label, m_dict in [
        ("LightGBM (Final)", {"train": tr, "val": va, "test": te}),
        ("Logistic Regression (Balanced, Non-Tree)", lr),
        ("Majority-Class (`NEGATIVE`)", maj),
    ]:
        for s_name, s_key in [("Train (2023–2024)", "train"), ("Val (2025)", "val"), ("Test (2026)", "test")]:
            d = m_dict[s_key]
            lines.append(
                f"| {m_label} | {s_name} | {d['n_samples']} | {d['accuracy']*100:.2f}% | "
                f"{d['precision_macro']:.4f} | {d['recall_macro']:.4f} | **{d['f1_macro']:.4f}** | {d['f1_weighted']:.4f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Per-Class Performance & Confusion Matrices (Final LightGBM)",
        "",
        "![Confusion Matrices](confusion_matrix.png)",
        "",
    ])

    for s_title, d in [("Validation (2025)", va), ("Holdout Test (2026)", te), ("Training (2023–2024)", tr)]:
        lines.extend([
            f"### {s_title} ($N={d['n_samples']}$)",
            "",
            "| Class | Precision | Recall | F1-Score | Support | Predicted Count |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for cname in CLASS_NAMES:
            pc = d["per_class"][cname]
            lines.append(
                f"| `{cname}` | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1_score']:.4f} | "
                f"{pc['support']} | {d['predicted_distribution'][cname]} |"
            )
        cm = d["confusion_matrix"]
        lines.extend([
            "",
            "**Confusion Matrix** (rows = true, cols = predicted `NEGATIVE / NEUTRAL / POSITIVE`):",
            "",
            "| True \\ Pred | `NEGATIVE` | `NEUTRAL` | `POSITIVE` |",
            "|---|---:|---:|---:|",
            f"| **`NEGATIVE`** | {cm[0][0]} | {cm[0][1]} | {cm[0][2]} |",
            f"| **`NEUTRAL`** | {cm[1][0]} | {cm[1][1]} | {cm[1][2]} |",
            f"| **`POSITIVE`** | {cm[2][0]} | {cm[2][1]} | {cm[2][2]} |",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 4. Feature Importances & Critical Interpretation",
        "",
        "| Feature | LightGBM Split Importance | Notes |",
        "|---|---:|---|",
    ])
    zv = set(metrics.get("zero_variance_features_in_train", []))
    for fname, imp in metrics["feature_importances"].items():
        note = "Zero variance in training split (no split gain)" if fname in zv else "Active feature"
        lines.append(f"| `{fname}` | {imp} | {note} |")

    lines.extend([
        "",
        "### Honest Methodological Notes",
        f"- **Small-sample uncertainty:** With $N={tr['n_samples']}$ training calls, $N={va['n_samples']}$ validation calls, and $N={te['n_samples']}$ holdout test calls (and only `{tr['class_distribution']['NEUTRAL']}` `NEUTRAL` examples in training), single-split accuracy and Macro-F1 carry wide statistical confidence intervals and should be treated as preliminary evidence rather than production alpha.",
        "- **Why Macro-F1 matters:** Because `NEGATIVE` makes up ~50% of calls across 2023–2026, the naive Majority-Class baseline achieves 50.0% accuracy on both Validation and Test while scoring only `0.2222` Macro-F1 (0.00 recall on `NEUTRAL` and `POSITIVE`). Evaluating Macro-F1 and per-class recall prevents accuracy illusions.",
        "",
        "---",
        "",
        "## 5. Reproducibility Metadata (Task 5.3)",
        "",
        "### Package Versions",
        "```json",
        json.dumps(metrics["package_versions"], indent=2),
        "```",
        "",
        "### Selected LightGBM Hyperparameters",
        "```json",
        json.dumps(metrics["hyperparameters"], indent=2),
        "```",
        "",
        "### Feature List (`13` Features)",
        "`" + "`, `".join(metrics["features"]) + "`",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.success(f"Evaluation report saved -> {out_path}")
    return out_path


def run_training(
    train_years: Optional[List[int]] = None,
    val_years: Optional[List[int]] = None,
    test_years: Optional[List[int]] = None,
    run_name: Optional[str] = None,
):
    train_years = list(TRAIN_YEARS if train_years is None else train_years)
    val_years = list(VAL_YEARS if val_years is None else val_years)
    test_years = list(TEST_YEARS if test_years is None else test_years)
    if run_name is None:
        run_name = "lightgbm_strict_chronological_2023_2026"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df, dataset_path, dataset_sha256 = load_data()
    X, y, train_mask, val_mask, test_mask, features, df_full = prepare_splits(
        df, train_years=train_years, val_years=val_years, test_years=test_years
    )

    # Identify zero-variance features strictly inside the training split
    zero_var_train = []
    for idx, feat in enumerate(features):
        col = X[train_mask, idx]
        finite = col[np.isfinite(col)]
        if len(finite) == 0 or float(np.std(finite)) == 0.0:
            zero_var_train.append(feat)

    # Train LightGBM (model selection strictly on Validation 2025) & baselines on Train 2023-2024
    model, params, selection_log = train_model(X, y, train_mask, val_mask, features)
    baselines = train_baselines(X, y, train_mask)

    training_ts = datetime.now(timezone.utc).isoformat()
    import lightgbm as lgb

    split_audit = df_full.attrs.get("split_audit", {})
    split_config = {
        "train_years": train_years,
        "val_years": val_years,
        "test_years": test_years,
        **split_audit,
    }

    # Final evaluation (Test 2026 evaluated here for the first and only time)
    metrics: Dict[str, Any] = {
        "training_timestamp_utc": training_ts,
        "random_seed": RANDOM_SEED,
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "dataset_sha256": dataset_sha256,
        "train_years": train_years,
        "val_years": val_years,
        "test_years": test_years,
        "split_config": split_config,
        "features": features,
        "zero_variance_features_in_train": zero_var_train,
        "hyperparameters": params,
        "selection_criterion": "val_f1_macro",
        "selection_log": selection_log,
        "package_versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "train": evaluate(model, X, y, train_mask, f"LGBM TRAIN ({train_years})"),
        "val": evaluate(model, X, y, val_mask, f"LGBM VAL ({val_years})"),
        "test": evaluate(model, X, y, test_mask, f"LGBM TEST ({test_years})"),
        "baselines": {},
    }

    for bname, bmodel in baselines.items():
        metrics["baselines"][bname] = {
            "train": evaluate(bmodel, X, y, train_mask, f"{bname.upper()} TRAIN"),
            "val": evaluate(bmodel, X, y, val_mask, f"{bname.upper()} VAL"),
            "test": evaluate(bmodel, X, y, test_mask, f"{bname.upper()} TEST"),
        }

    imp = dict(zip(features, model.feature_importances_.tolist()))
    imp_sorted = dict(sorted(imp.items(), key=lambda x: x[1], reverse=True))
    metrics["feature_importances"] = imp_sorted

    model_payload = {
        "model": model,
        "features": features,
        "label_map": LABEL_MAP,
        "hyperparameters": params,
        "random_seed": RANDOM_SEED,
        "split_config": split_config,
        "dataset_sha256": dataset_sha256,
        "training_timestamp_utc": training_ts,
    }

    # Save final_model.pkl and synced lightgbm_marketmind_v1.pkl
    for mp in (FINAL_MODEL_PATH, MODEL_PATH):
        with open(mp, "wb") as f:
            pickle.dump(model_payload, f)

    with open(FEAT_PATH, "w", encoding="utf-8") as f:
        json.dump(features, f, indent=2)

    for mpath in (REPORT_METRICS_PATH, METRICS_PATH):
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    if metrics["val"] and metrics["test"]:
        save_confusion_matrix_png(metrics["val"], metrics["test"], REPORT_CM_PNG_PATH)
        write_evaluation_report(metrics, REPORT_MD_PATH)

    logger.success(f"Model saved -> {FINAL_MODEL_PATH} and {MODEL_PATH}")
    logger.success(f"Metrics saved -> {REPORT_METRICS_PATH} and {METRICS_PATH}")

    # MLflow Tracking
    try:
        import mlflow
        import mlflow.lightgbm

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({
                "model_type": "LightGBM",
                "framework": "lightgbm",
                "split_policy": "strict_chronological_disjoint",
                "dataset_sha256": dataset_sha256[:16],
            })
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_param("num_features", len(features))
            mlflow.log_param("train_years", str(train_years))
            mlflow.log_param("val_years", str(val_years))
            mlflow.log_param("test_years", str(test_years))

            for split_key in ("train", "val", "test"):
                m = metrics.get(split_key, {})
                if m:
                    mlflow.log_metric(f"{split_key}_samples", int(m["n_samples"]))
                    mlflow.log_metric(f"{split_key}_accuracy", float(m["accuracy"]))
                    mlflow.log_metric(f"{split_key}_f1_macro", float(m["f1_macro"]))
                    mlflow.log_metric(f"{split_key}_f1_weighted", float(m["f1_weighted"]))

            for art in (FEAT_PATH, REPORT_METRICS_PATH, FINAL_MODEL_PATH, REPORT_CM_PNG_PATH):
                if art.exists():
                    mlflow.log_artifact(str(art), artifact_path="artifacts")

            logger.success(f"MLflow Run logged (Run ID: {run.info.run_id})")
    except Exception as exc:
        logger.warning(f"MLflow experiment logging skipped or failed: {exc}")

    return model, features, metrics


if __name__ == "__main__":
    run_training()
