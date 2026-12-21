"""
MarketMind Feature Matrix Builder

Assembles the ML feature matrix by joining post-earnings market labels,
speaker-level sentiment, Q&A evasion scores, within-ticker QoQ financial
metric deltas, accountability discrepancy counts, and strictly pre-call
momentum/volatility.

Saves synchronized copies to:
  - data/processed/train_matrix.{parquet,csv}
  - data/processed/features/train_matrix.{parquet,csv}
"""

import re
import sys
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db.connection import get_session
from src.db.models import (
    AccountabilityFinding,
    EvasionScore,
    ExtractedMetric,
    SentimentScore,
)

LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "market_labels.parquet"
OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "features" / "train_matrix.parquet"
OUT_CSV = PROJECT_ROOT / "data" / "processed" / "features" / "train_matrix.csv"
ROOT_OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "train_matrix.parquet"
ROOT_OUT_CSV = PROJECT_ROOT / "data" / "processed" / "train_matrix.csv"

TICKERS = ["NVDA", "AMD", "INTC", "QCOM", "TSM", "ASML", "MRVL"]

# Primary reporting currency unit per ticker to guarantee unit-consistent QoQ deltas
PRIMARY_REVENUE_UNIT = {
    "NVDA": "USD_B",
    "AMD": "USD_B",
    "INTC": "USD_B",
    "QCOM": "USD_B",
    "TSM": "USD_B",
    "ASML": "EUR_B",
    "MRVL": "USD_B",
}

MODEL_FEATURES = [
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


def _quarter_to_int(quarter: str) -> int:
    """Parse fiscal quarter string ('Q1'..'Q4') into integer 1..4."""
    m = re.search(r"([1-4])", str(quarter or ""))
    if not m:
        raise ValueError(f"Invalid fiscal quarter: {quarter!r}")
    return int(m.group(1))


def add_fiscal_order(df: pd.DataFrame) -> pd.DataFrame:
    """Add integer quarter_num and monotonic fiscal_index = fiscal_year * 4 + quarter_num."""
    out = df.copy()
    out["quarter_num"] = out["quarter"].apply(_quarter_to_int)
    out["fiscal_index"] = out["fiscal_year"].astype(int) * 4 + out["quarter_num"]
    return out


def _is_resolved_row(row: pd.Series) -> bool:
    """Return False for calls explicitly flagged as unresolved/mislabeled."""
    status = str(row.get("date_verification_status", "verified") or "")
    return not status.startswith("unresolved")


def _get_sentiment_features(session) -> pd.DataFrame:
    """Pivot FinBERT/lexicon compound scores by speaker role per call.

    Missing speaker roles remain NaN (not imputed to 0.0) so downstream
    QoQ sentiment deltas never compare a real score against a missing speaker.
    """
    rows = session.query(SentimentScore).all()
    if not rows:
        return pd.DataFrame(columns=["call_id", "sent_ceo", "sent_cfo", "sent_analyst", "sent_unknown"])

    records = [
        {
            "call_id": s.call_id,
            "role": s.speaker_role.value.upper() if s.speaker_role else "UNKNOWN",
            "compound": s.compound_score,
        }
        for s in rows
    ]
    df = pd.DataFrame(records)
    agg = df.groupby(["call_id", "role"])["compound"].mean().unstack()
    agg.columns = [f"sent_{c.lower()}" for c in agg.columns]
    agg = agg.reset_index()

    for role in ("ceo", "cfo", "analyst", "unknown"):
        col = f"sent_{role}"
        if col not in agg.columns:
            agg[col] = np.nan
    return agg


def _get_evasion_features(session) -> pd.DataFrame:
    """Aggregate Q&A evasion scores per call. Calls with 0 parsed Q&A pairs remain NaN."""
    rows = session.query(EvasionScore).all()
    if not rows:
        return pd.DataFrame(columns=["call_id", "evasion_mean", "evasion_max", "evasive_count"])

    records = [
        {
            "call_id": e.call_id,
            "evasion_score": float(e.evasion_score),
            "is_evasive": int(bool(e.is_evasive)),
        }
        for e in rows
    ]
    df = pd.DataFrame(records)
    agg = (
        df.groupby("call_id")
        .agg(
            evasion_mean=("evasion_score", "mean"),
            evasion_max=("evasion_score", "max"),
            evasive_count=("is_evasive", "sum"),
        )
        .reset_index()
    )
    return agg


def _select_call_revenue(group: pd.DataFrame, ticker: str) -> tuple[float, str] | tuple[None, None]:
    """Select consolidated quarterly revenue for one call in the ticker's primary currency unit."""
    expected_unit = PRIMARY_REVENUE_UNIT.get(ticker, "USD_B")
    sub = group[
        (group["metric_name"] == "revenue")
        & (~group["is_guidance"].astype(bool))
        & (group["unit"] == expected_unit)
        & (group["value"].notna())
        & (group["value"] > 0)
    ]
    if sub.empty:
        return None, None

    # Headline consolidated quarterly revenue is reported first in prepared remarks
    # before segment-level breakdowns; order by appearance first, then confidence.
    sub = sub.sort_values(["order_idx", "confidence"], ascending=[True, False])
    best = sub.iloc[0]
    return float(best["value"]), str(best["unit"])


def _select_call_margins(group: pd.DataFrame) -> dict[str, float]:
    """Return available actual quarterly gross margins keyed by basis ('non_gaap', 'gaap')."""
    sub = group[
        group["metric_name"].isin(["non_gaap_gross_margin", "gaap_gross_margin"])
        & (~group["is_guidance"].astype(bool))
        & (group["unit"] == "percent")
        & (group["value"].notna())
        & (group["value"] > 0)
        & (group["value"] <= 100)
    ]
    result: dict[str, float] = {}
    if sub.empty:
        return result

    sub = sub.sort_values(["confidence", "order_idx"], ascending=[False, True])
    for basis, metric_key in (("non_gaap", "non_gaap_gross_margin"), ("gaap", "gaap_gross_margin")):
        hits = sub[sub["metric_name"] == metric_key]
        if not hits.empty:
            result[basis] = float(hits.iloc[0]["value"])
    return result


def compute_qoq_metrics(calls_df: pd.DataFrame, metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute unit-consistent, within-ticker QoQ revenue percentage change and
    gross-margin percentage-point change sorted by actual fiscal-quarter chronology.

    Guarantees:
      - Grouped strictly by `ticker` (never compares across different companies).
      - Sorted by `fiscal_index = fiscal_year * 4 + quarter_num` (handles Q4 -> Q1 transitions).
      - Requires consecutive fiscal quarters (`fiscal_index - prev_fiscal_index == 1`);
        missing previous quarters yield NaN rather than comparing across multi-quarter gaps.
      - Requires identical revenue currency/unit and positive previous revenue.
      - Compares gross margin on matching basis (Non-GAAP vs Non-GAAP or GAAP vs GAAP)
        whenever both bases are present; excludes unresolved/mislabeled calls from lag chains.
    """
    base = add_fiscal_order(calls_df[["call_id", "ticker", "quarter", "fiscal_year"] + (
        ["date_verification_status"] if "date_verification_status" in calls_df.columns else []
    )])

    # Map call_id -> extracted metrics
    rev_by_call: dict[int, tuple[Optional[float], Optional[str]]] = {}
    mgn_by_call: dict[int, dict[str, float]] = {}

    if not metrics_df.empty:
        mdf = metrics_df.copy()
        if "order_idx" not in mdf.columns:
            mdf["order_idx"] = np.arange(len(mdf))
        if "confidence" not in mdf.columns:
            mdf["confidence"] = 1.0
        ticker_map = base.set_index("call_id")["ticker"].to_dict()
        for cid, grp in mdf.groupby("call_id"):
            ticker = ticker_map.get(cid, "")
            rev_by_call[cid] = _select_call_revenue(grp, ticker)
            mgn_by_call[cid] = _select_call_margins(grp)

    out_rows = []
    for ticker, grp in base.groupby("ticker", sort=True):
        grp = grp.sort_values("fiscal_index")

        prev_valid_idx: Optional[int] = None
        prev_rev: Optional[float] = None
        prev_unit: Optional[str] = None
        prev_mgns: dict[str, float] = {}

        for _, row in grp.iterrows():
            cid = int(row["call_id"])
            fidx = int(row["fiscal_index"])
            resolved = _is_resolved_row(row)

            if not resolved:
                out_rows.append({
                    "call_id": cid,
                    "reported_revenue": np.nan,
                    "revenue_unit": None,
                    "reported_gross_margin": np.nan,
                    "revenue_qoq_pct": np.nan,
                    "margin_qoq_pp": np.nan,
                })
                # Do not update lag state with mislabeled PDF content
                continue

            curr_rev, curr_unit = rev_by_call.get(cid, (None, None))
            curr_mgns = mgn_by_call.get(cid, {})
            primary_mgn = curr_mgns.get("non_gaap", curr_mgns.get("gaap", np.nan))

            rev_qoq = np.nan
            mgn_qoq = np.nan

            is_consecutive = prev_valid_idx is not None and (fidx - prev_valid_idx) == 1
            if is_consecutive:
                if (
                    curr_rev is not None
                    and prev_rev is not None
                    and prev_rev > 0
                    and curr_unit == prev_unit
                ):
                    rev_qoq = round(((curr_rev - prev_rev) / prev_rev) * 100.0, 4)

                # Prefer same-basis margin comparison (Non-GAAP -> Non-GAAP, else GAAP -> GAAP)
                if "non_gaap" in curr_mgns and "non_gaap" in prev_mgns:
                    mgn_qoq = round(curr_mgns["non_gaap"] - prev_mgns["non_gaap"], 4)
                elif "gaap" in curr_mgns and "gaap" in prev_mgns:
                    mgn_qoq = round(curr_mgns["gaap"] - prev_mgns["gaap"], 4)
                elif not np.isnan(primary_mgn) and prev_mgns:
                    prev_primary = prev_mgns.get("non_gaap", prev_mgns.get("gaap"))
                    if prev_primary is not None:
                        mgn_qoq = round(primary_mgn - prev_primary, 4)

            out_rows.append({
                "call_id": cid,
                "reported_revenue": curr_rev if curr_rev is not None else np.nan,
                "revenue_unit": curr_unit,
                "reported_gross_margin": primary_mgn,
                "revenue_qoq_pct": rev_qoq,
                "margin_qoq_pp": mgn_qoq,
            })

            prev_valid_idx = fidx
            prev_rev = curr_rev
            prev_unit = curr_unit
            prev_mgns = curr_mgns

    return pd.DataFrame(out_rows)


def _get_metric_features(session, calls_df: pd.DataFrame) -> pd.DataFrame:
    """Query ExtractedMetric rows and delegate to compute_qoq_metrics."""
    rows = session.query(ExtractedMetric).order_by(ExtractedMetric.metric_id).all()
    if not rows:
        metrics_df = pd.DataFrame(
            columns=["call_id", "metric_name", "value", "unit", "is_guidance", "confidence", "order_idx"]
        )
    else:
        metrics_df = pd.DataFrame(
            [
                {
                    "call_id": m.call_id,
                    "metric_name": (m.metric_name or "").lower(),
                    "value": m.value,
                    "unit": m.unit,
                    "is_guidance": bool(m.is_guidance),
                    "confidence": float(m.confidence if m.confidence is not None else 1.0),
                    "order_idx": idx,
                }
                for idx, m in enumerate(rows)
            ]
        )
    return compute_qoq_metrics(calls_df, metrics_df)


def _get_accountability_features(session) -> pd.DataFrame:
    """Count accountability / discrepancy findings per call."""
    rows = session.query(AccountabilityFinding).all()
    if not rows:
        return pd.DataFrame(columns=["call_id", "discrepancy_count"])

    df = pd.DataFrame([{"call_id": r.call_id} for r in rows])
    return df.groupby("call_id").size().reset_index(name="discrepancy_count")


def _get_pre_call_features(call_dates: pd.DataFrame) -> pd.DataFrame:
    """
    For each verified (ticker, call_date), pull trading days strictly BEFORE
    call_date (zero same-day or post-call leakage) and compute:
      - momentum_30d  : cumulative simple return (%) over prior 30 trading days
      - volatility_30d: annualized std dev (%) of daily returns over prior 30 trading days
    Calls with missing/unresolved call_date receive NaN.
    """
    valid = call_dates[call_dates["call_date"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(
            [{"call_id": r["call_id"], "momentum_30d": np.nan, "volatility_30d": np.nan} for _, r in call_dates.iterrows()]
        )

    parsed_dates = [pd.Timestamp(d).date() for d in valid["call_date"]]
    start_bulk = min(parsed_dates) - timedelta(days=60)
    end_bulk = max(parsed_dates) + timedelta(days=5)

    logger.info("Downloading pre-call price history for momentum/volatility...")
    prices_raw = yf.download(
        TICKERS,
        start=start_bulk.strftime("%Y-%m-%d"),
        end=end_bulk.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    prices = prices_raw["Close"] if isinstance(prices_raw.columns, pd.MultiIndex) else prices_raw

    # Compute per-ticker daily returns AFTER dropping ticker-specific missing trading days
    per_ticker_ret: dict[str, pd.Series] = {}
    for sym in TICKERS:
        if sym in prices.columns:
            per_ticker_ret[sym] = prices[sym].dropna().pct_change().dropna()

    records = []
    for _, r in call_dates.iterrows():
        ticker = r["ticker"]
        raw_date = r["call_date"]
        call_id = int(r["call_id"])

        if pd.isna(raw_date) or ticker not in per_ticker_ret:
            records.append({"call_id": call_id, "momentum_30d": np.nan, "volatility_30d": np.nan})
            continue

        cdate = pd.Timestamp(raw_date).date()
        series = per_ticker_ret[ticker]
        # Strict inequality (< cdate) ensures zero same-day or post-call information leakage
        before = series[series.index.date < cdate]

        if len(before) >= 20:
            window = before.iloc[-30:]
            mom30 = round(float((1.0 + window).prod() - 1.0) * 100.0, 4)
            vol30 = round(float(window.std() * (252.0 ** 0.5)) * 100.0, 4)
        else:
            mom30 = np.nan
            vol30 = np.nan

        records.append({"call_id": call_id, "momentum_30d": mom30, "volatility_30d": vol30})

    return pd.DataFrame(records)


def add_sentiment_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute within-ticker consecutive-quarter deltas for CEO and CFO sentiment.

    Sorted strictly by fiscal chronology (`fiscal_year * 4 + quarter_num`).
    Missing speaker observations or non-consecutive quarters yield NaN rather
    than comparing real sentiment against an imputed zero.
    """
    out = add_fiscal_order(df)
    out = out.sort_values(["ticker", "fiscal_index"]).copy()
    out["sent_ceo_delta"] = np.nan
    out["sent_cfo_delta"] = np.nan

    for _, grp in out.groupby("ticker", sort=False):
        prev_idx: Optional[int] = None
        prev_ceo = np.nan
        prev_cfo = np.nan

        for row_idx, row in grp.iterrows():
            if not _is_resolved_row(row):
                continue

            fidx = int(row["fiscal_index"])
            curr_ceo = row.get("sent_ceo", np.nan)
            curr_cfo = row.get("sent_cfo", np.nan)

            if prev_idx is not None and (fidx - prev_idx) == 1:
                if pd.notna(curr_ceo) and pd.notna(prev_ceo):
                    out.at[row_idx, "sent_ceo_delta"] = round(float(curr_ceo) - float(prev_ceo), 6)
                if pd.notna(curr_cfo) and pd.notna(prev_cfo):
                    out.at[row_idx, "sent_cfo_delta"] = round(float(curr_cfo) - float(prev_cfo), 6)

            prev_idx = fidx
            prev_ceo = curr_ceo
            prev_cfo = curr_cfo

    return out.drop(columns=["quarter_num", "fiscal_index"])


def build_feature_matrix() -> pd.DataFrame:
    if not LABELS_PATH.exists():
        logger.error(f"Labels file not found: {LABELS_PATH}")
        logger.error("Run market_returns.py first: python -m src.features.market_returns")
        return pd.DataFrame()

    labels = pd.read_parquet(LABELS_PATH)
    logger.info(f"Loaded {len(labels)} labelled calls from {LABELS_PATH.name}")

    session = get_session()
    try:
        sent_df = _get_sentiment_features(session)
        evas_df = _get_evasion_features(session)
        metr_df = _get_metric_features(session, labels)
        acct_df = _get_accountability_features(session)
    finally:
        session.close()

    pre_df = _get_pre_call_features(labels[["call_id", "ticker", "call_date"]])

    df = labels.copy()
    for feature_df in (sent_df, evas_df, metr_df, acct_df, pre_df):
        if not feature_df.empty and "call_id" in feature_df.columns:
            df = df.merge(feature_df, on="call_id", how="left")

    # Ensure explicit 13-feature contract columns exist
    if "discrepancy_count" not in df.columns:
        df["discrepancy_count"] = 0
    else:
        df["discrepancy_count"] = df["discrepancy_count"].fillna(0).astype(int)

    for col in ("sent_ceo", "sent_cfo", "sent_analyst", "evasion_mean", "evasion_max", "evasive_count"):
        if col not in df.columns:
            df[col] = np.nan

    df = add_sentiment_deltas(df)

    # Sort deterministically by ticker and fiscal chronology
    df = add_fiscal_order(df).sort_values(["ticker", "fiscal_index"]).drop(columns=["quarter_num", "fiscal_index"]).reset_index(drop=True)

    logger.info(f"Model features assembled ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")

    for p_pq, p_csv in ((OUT_PARQUET, OUT_CSV), (ROOT_OUT_PARQUET, ROOT_OUT_CSV)):
        p_pq.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p_pq, index=False)
        df.to_csv(p_csv, index=False)

    logger.success(
        f"Train matrix saved -> {ROOT_OUT_PARQUET} and {OUT_PARQUET} ({df.shape[0]} rows x {df.shape[1]} cols)"
    )
    return df


if __name__ == "__main__":
    df = build_feature_matrix()
    if not df.empty:
        print(df[["call_id", "ticker", "quarter", "fiscal_year", "call_date", "revenue_qoq_pct", "margin_qoq_pp", "momentum_30d", "label"]].head(15).to_string(index=False))
        print(f"\nShape: {df.shape}")
        print(f"\nLabel counts:\n{df['label'].value_counts(dropna=False)}")
