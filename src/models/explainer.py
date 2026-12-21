"""
MarketMind SHAP Explainability Utilities

Loads the final trained LightGBM classifier (`models/final_model.pkl`, falling
back to `models/lightgbm_marketmind_v1.pkl`) and computes TreeExplainer SHAP
feature attributions (in raw class log-odds / margin units) for single-call
and batch predictions.

Note on Feature Importance Definitions:
  - SHAP importance: Mean absolute TreeExplainer log-odds contribution
    `mean(|phi_j|)` evaluated on out-of-sample observations (class-specific
    and multi-class total).
  - LightGBM split importance: Number of times a feature is selected to split
    nodes during training (`importance_type="split"`).
  - LightGBM gain importance: Total training objective gain contributed by
    splits on a feature (`importance_type="gain"`).
"""

import json
import os
import pickle
import sys
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FINAL_MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pkl"
MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_marketmind_v1.pkl"
FEAT_PATH = PROJECT_ROOT / "models" / "feature_columns.json"

_CACHED_MODEL = None
_CACHED_FEATURES = None
_CACHED_LABEL_MAP = None
_CACHED_EXPLAINER = None
_CACHED_MODEL_PATH = None


def reset_explainer_cache() -> None:
    """Clear cached model and TreeExplainer instances."""
    global _CACHED_MODEL, _CACHED_FEATURES, _CACHED_LABEL_MAP, _CACHED_EXPLAINER, _CACHED_MODEL_PATH
    _CACHED_MODEL = None
    _CACHED_FEATURES = None
    _CACHED_LABEL_MAP = None
    _CACHED_EXPLAINER = None
    _CACHED_MODEL_PATH = None


def _download_model_if_configured() -> Optional[Path]:
    """Fetch a private trained model binary at startup when MODEL_URL is set."""
    model_url = os.getenv("MODEL_URL", "").strip()
    if not model_url:
        return None
    try:
        FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(model_url, headers={"User-Agent": "MarketMind/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        if not data:
            return None
        FINAL_MODEL_PATH.write_bytes(data)
        logger.info(f"Downloaded latest model artifact from MODEL_URL -> {FINAL_MODEL_PATH}")
        return FINAL_MODEL_PATH
    except Exception as exc:
        logger.warning(f"Failed to download model from MODEL_URL: {exc}")
        return None


def is_model_available() -> bool:
    """Return True if a trained model file exists locally or can be fetched via MODEL_URL."""
    return FINAL_MODEL_PATH.exists() or MODEL_PATH.exists() or bool(os.getenv("MODEL_URL", "").strip())


def _resolve_model_path() -> Path:
    if FINAL_MODEL_PATH.exists():
        return FINAL_MODEL_PATH
    if MODEL_PATH.exists():
        return MODEL_PATH
    downloaded = _download_model_if_configured()
    if downloaded and downloaded.exists():
        return downloaded
    raise FileNotFoundError(
        f"Model not found at {FINAL_MODEL_PATH} or {MODEL_PATH}. "
        "Run trainer.py locally or configure MODEL_URL in the environment."
    )


def _load_model():
    global _CACHED_MODEL, _CACHED_FEATURES, _CACHED_LABEL_MAP, _CACHED_MODEL_PATH
    resolved = _resolve_model_path()
    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == resolved:
        return _CACHED_MODEL, _CACHED_FEATURES, _CACHED_LABEL_MAP

    with open(resolved, "rb") as f:
        payload = pickle.load(f)
    _CACHED_MODEL = payload["model"]
    _CACHED_FEATURES = list(payload["features"])
    _CACHED_LABEL_MAP = dict(payload["label_map"])
    _CACHED_MODEL_PATH = resolved
    return _CACHED_MODEL, _CACHED_FEATURES, _CACHED_LABEL_MAP


def _get_explainer(model):
    global _CACHED_EXPLAINER
    import shap

    if _CACHED_EXPLAINER is None:
        _CACHED_EXPLAINER = shap.TreeExplainer(model)
    return _CACHED_EXPLAINER


def warm_up_explainer():
    """Pre-load final model and TreeExplainer into memory."""
    try:
        model, _, _ = _load_model()
        _get_explainer(model)
        logger.info("SHAP explainer warmed up and ready in memory.")
    except Exception as e:
        logger.debug(f"SHAP explainer warm-up skipped: {e}")


def _normalize_shap_array(shap_vals: Any, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Normalize TreeExplainer output across SHAP versions to shape (n_samples, n_features, n_classes)."""
    if isinstance(shap_vals, list):
        # Legacy SHAP returns list of n_classes arrays each of shape (n_samples, n_features)
        arr = np.stack([np.asarray(v, dtype=np.float64) for v in shap_vals], axis=-1)
    else:
        arr = np.asarray(shap_vals, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
    if arr.shape != (n_samples, n_features, n_classes):
        raise ValueError(
            f"Unexpected SHAP array shape {arr.shape}; expected {(n_samples, n_features, n_classes)}."
        )
    return arr


def _sanitize_feature_value(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        fval = float(val)
        return fval if np.isfinite(fval) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def predict_with_shap(feature_dict: dict, target_class: Optional[str] = None) -> dict:
    """
    Predict class and generate exact class-specific TreeExplainer SHAP values
    (in log-odds / raw margin space) for a single observation.

    Args:
        feature_dict: {feature_name: value} for model features (missing keys -> NaN).
        target_class: Optional class name ('NEGATIVE'|'NEUTRAL'|'POSITIVE') to explain;
                      defaults to the argmax predicted class.
    """
    model, features, label_map = _load_model()
    label_remap = {v: k for k, v in label_map.items()}
    n_classes = len(label_map)

    row_vals = [_sanitize_feature_value(feature_dict.get(f, np.nan)) for f in features]
    X_df = pd.DataFrame([row_vals], columns=features, dtype=np.float32)

    proba = model.predict_proba(X_df)[0]
    raw_margins = model.predict(X_df, raw_score=True)[0]
    pred_i = int(np.argmax(proba))
    conf = float(proba[pred_i])
    pred_label = label_remap.get(pred_i, "NEUTRAL")
    proba_dict = {label_remap[i]: round(float(p), 4) for i, p in enumerate(proba)}

    if target_class is not None:
        target_upper = target_class.upper()
        if target_upper not in label_map:
            raise ValueError(f"Unknown target_class={target_class!r}; expected one of {list(label_map.keys())}")
        explain_idx = int(label_map[target_upper])
    else:
        explain_idx = pred_i
    explained_class = label_remap[explain_idx]

    explainer = _get_explainer(model)
    raw_shap = explainer.shap_values(X_df)
    shap_arr = _normalize_shap_array(raw_shap, 1, len(features), n_classes)
    expected_vals = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)

    base_value = float(expected_vals[explain_idx])
    class_vals = shap_arr[0, :, explain_idx]
    reconstructed_margin = base_value + float(np.sum(class_vals))
    actual_margin = float(raw_margins[explain_idx])

    shap_list = []
    for feat, raw_v, sv in zip(features, row_vals, class_vals):
        clean_val = None if np.isnan(raw_v) else round(float(raw_v), 4)
        shap_list.append({
            "feature": feat,
            "value": clean_val,
            "shap_value": round(float(sv), 5),
            "direction": (
                f"Toward {explained_class}" if sv > 0
                else (f"Away from {explained_class}" if sv < 0 else "No effect")
            ),
        })
    shap_list.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    all_class_shap = {
        label_remap[c]: {
            "base_value": round(float(expected_vals[c]), 5),
            "margin": round(float(raw_margins[c]), 5),
            "attributions": {f: round(float(shap_arr[0, j, c]), 5) for j, f in enumerate(features)},
        }
        for c in range(n_classes)
    }

    return {
        "predicted_label": pred_label,
        "explained_class": explained_class,
        "base_value": round(base_value, 5),
        "predicted_margin": round(actual_margin, 5),
        "additivity_error": round(abs(reconstructed_margin - actual_margin), 10),
        "probabilities": proba_dict,
        "shap_values": shap_list,
        "class_shap_values": all_class_shap,
        "confidence": round(conf, 4),
    }


def compute_global_shap_comparison(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute global TreeExplainer SHAP values across a DataFrame and return an
    explicit comparison between:
      1. Mean |SHAP| importance (overall multi-class sum + per-class breakdown)
      2. LightGBM split importance (training split count)
      3. LightGBM gain importance (training loss reduction)
    """
    model, features, label_map = _load_model()
    label_remap = {v: k for k, v in label_map.items()}
    n_classes = len(label_map)

    X_df = pd.DataFrame(
        {f: pd.to_numeric(df[f], errors="coerce") if f in df.columns else np.nan for f in features},
        index=df.index,
    ).astype(np.float32)

    explainer = _get_explainer(model)
    shap_arr = _normalize_shap_array(explainer.shap_values(X_df), len(X_df), len(features), n_classes)
    expected_vals = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    raw_margins = model.predict(X_df, raw_score=True)
    max_additivity_error = float(np.max(np.abs((shap_arr.sum(axis=1) + expected_vals[None, :]) - raw_margins)))

    booster = model.booster_
    split_imp = booster.feature_importance(importance_type="split")
    gain_imp = booster.feature_importance(importance_type="gain")

    rows: List[Dict[str, Any]] = []
    for j, feat in enumerate(features):
        per_cls_mean_abs = {
            label_remap[c]: float(np.mean(np.abs(shap_arr[:, j, c])))
            for c in range(n_classes)
        }
        total_mean_abs = float(sum(per_cls_mean_abs.values()))
        rows.append({
            "feature": feat,
            "mean_abs_shap_total": round(total_mean_abs, 5),
            "mean_abs_shap_negative": round(per_cls_mean_abs["NEGATIVE"], 5),
            "mean_abs_shap_neutral": round(per_cls_mean_abs["NEUTRAL"], 5),
            "mean_abs_shap_positive": round(per_cls_mean_abs["POSITIVE"], 5),
            "lgbm_split_importance": int(split_imp[j]),
            "lgbm_gain_importance": round(float(gain_imp[j]), 4),
        })

    comparison_df = pd.DataFrame(rows).sort_values("mean_abs_shap_total", ascending=False).reset_index(drop=True)
    return {
        "features": features,
        "label_remap": label_remap,
        "X": X_df,
        "shap_values": shap_arr,
        "expected_values": expected_vals,
        "raw_margins": raw_margins,
        "max_additivity_error": max_additivity_error,
        "comparison": comparison_df,
    }


def predict_batch(df: pd.DataFrame, features: Optional[list] = None) -> pd.DataFrame:
    """Run predictions on a DataFrame with model features as columns (preserving native NaNs)."""
    model, feat_cols, label_map = _load_model()
    label_remap = {v: k for k, v in label_map.items()}

    if features is None:
        features = feat_cols

    df = df.copy()
    for f in features:
        if f not in df.columns:
            df[f] = np.nan

    X_df = df[features].astype(np.float32)

    proba = model.predict_proba(X_df)
    preds = np.argmax(proba, axis=1)
    confs = proba[np.arange(len(preds)), preds]

    df["predicted_label"] = [label_remap.get(p, "NEUTRAL") for p in preds]
    df["confidence"] = confs.round(4)
    return df


if __name__ == "__main__":
    sample = {
        "sent_ceo": 0.72, "sent_cfo": 0.60, "sent_analyst": 0.30,
        "sent_ceo_delta": 0.08, "sent_cfo_delta": 0.05,
        "evasion_mean": 0.42, "evasion_max": 0.75, "evasive_count": 3,
        "revenue_qoq_pct": 12.5, "margin_qoq_pp": 1.2,
        "discrepancy_count": 0, "momentum_30d": 8.3, "volatility_30d": 32.1,
    }
    result = predict_with_shap(sample)
    print(json.dumps({k: v for k, v in result.items() if k != "class_shap_values"}, indent=2))
