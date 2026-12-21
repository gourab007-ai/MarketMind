"""
MarketMind Market Return Label Builder

Fetches dividend- and split-adjusted daily closing prices via yfinance
(`auto_adjust=True`) for the 7 tracked semiconductor equities and the VanEck
Semiconductor ETF benchmark (`SMH`), computes T+1 and T+3 simple cumulative
returns and abnormal returns on matched trading sessions, and assigns 3-class
direction labels.

Return Formula (Simple Return, NOT Logarithmic):
    stock_return_w   = (P_stock(t_w) - P_stock(t_0)) / P_stock(t_0)
    bench_return_w   = (P_SMH(t_w)   - P_SMH(t_0))   / P_SMH(t_0)
    abnormal_return  = stock_return_w - bench_return_w

Stored percentage columns multiply decimal returns by 100 (rounded to 4 dp).

Primary Classification Rules (on T+1 abnormal return `ar_1d`):
    - POSITIVE : ar_1d >  +0.015  (> +1.5%)
    - NEGATIVE : ar_1d <  -0.015  (< -1.5%)
    - NEUTRAL  : -0.015 <= ar_1d <= +0.015  (between -1.5% and +1.5%, inclusive)
    - None     : unresolved call_date or insufficient matched price history

Event-Study Session Selection (using US Eastern regular market hours 09:30-16:00 ET):
    - AMC (After Market Close, >= 16:00 ET):
        Base session t_0 = first common trading session d >= call_date (16:00 ET close
        is already fixed before the AMC release/call). Post-event sessions t_1, t_3
        are the 1st and 3rd trading sessions strictly after t_0.
    - BMO (Before Market Open, < 09:30 ET):
        Base session t_0 = last common trading session strictly before call_date (d < call_date).
        Post-event session t_1 = first common trading session d >= call_date (announcement day),
        and t_3 = t_0 + 3 trading sessions (t_1 + 2 trading sessions).
    - INTRADAY (09:30-16:00 ET):
        Daily adjusted close data cannot provide intraday execution precision.
        Base session t_0 = last common trading session d < call_date; t_1 = first session d >= call_date.
        Explicitly flagged as `INTRADAY` so downstream analyses do not conflate
        announcement-day close-to-close event moves with intraday entry prices.
    - DATE_ONLY (no verified timestamp):
        Uses base session t_0 = first common trading session d >= call_date and flags
        `session_timing = "DATE_ONLY"` to avoid claiming intraday precision.

Saves synchronized copies to:
    - data/processed/market_labels.{parquet,csv}
    - data/processed/features/market_labels.{parquet,csv}
"""

import sys
import warnings
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
from loguru import logger

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db.connection import get_session
from src.db.models import Company, EarningsCall

TICKERS = ["NVDA", "AMD", "INTC", "QCOM", "TSM", "ASML", "MRVL"]
BENCHMARK = "SMH"
THRESHOLD_POS = 0.015   # +1.5%
THRESHOLD_NEG = -0.015  # -1.5%
WINDOWS = [1, 3]

VERIFIED_METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "verified_call_dates.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "market_labels.parquet"
OUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "market_labels.csv"
ROOT_OUT_PATH = PROJECT_ROOT / "data" / "processed" / "market_labels.parquet"
ROOT_OUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "market_labels.csv"


def classify_abnormal_return(ar: Optional[float]) -> Optional[str]:
    """Assign 3-class label from decimal T+1 abnormal return using exact +/-1.5% rules."""
    if ar is None or pd.isna(ar):
        return None
    if ar > THRESHOLD_POS:
        return "POSITIVE"
    if ar < THRESHOLD_NEG:
        return "NEGATIVE"
    return "NEUTRAL"


def select_event_sessions(
    common_dates: list[date],
    call_date: Optional[date],
    session_timing: str,
    window: int,
) -> tuple[Optional[date], Optional[date]]:
    """
    Select matched (base_session_date, end_session_date) from sorted common trading
    sessions shared by both the stock and SMH benchmark.
    """
    if call_date is None or not common_dates or window < 1:
        return None, None

    timing = (session_timing or "DATE_ONLY").upper()
    if timing == "UNRESOLVED":
        return None, None

    if timing in ("BMO", "INTRADAY"):
        # Pre-event close is the last trading session strictly BEFORE call_date;
        # first post-event close (t_1) is the first trading session ON or AFTER call_date.
        before_indices = [i for i, d in enumerate(common_dates) if d < call_date]
        after_indices = [i for i, d in enumerate(common_dates) if d >= call_date]
        if not before_indices or not after_indices:
            return None, None
        base_idx = before_indices[-1]
        first_post_idx = after_indices[0]
        end_idx = first_post_idx + (window - 1)
    else:
        # AMC (or DATE_ONLY fallback): base session is the first trading session >= call_date
        # and post-event window steps `window` trading sessions forward.
        after_indices = [i for i, d in enumerate(common_dates) if d >= call_date]
        if not after_indices:
            return None, None
        base_idx = after_indices[0]
        end_idx = base_idx + window

    if end_idx >= len(common_dates):
        return None, None
    return common_dates[base_idx], common_dates[end_idx]


def compute_aligned_returns(
    ticker: str,
    benchmark: str,
    call_date: Optional[date],
    session_timing: str,
    window: int,
    prices: pd.DataFrame,
) -> dict:
    """
    Compute simple stock return, simple benchmark return, and abnormal return
    over the EXACT SAME pair of trading sessions (base_session_date -> end_session_date).
    """
    empty = {
        "stock_return": None,
        "bench_return": None,
        "abnormal_return": None,
        "base_session_date": None,
        "end_session_date": None,
    }
    if call_date is None or ticker not in prices.columns or benchmark not in prices.columns:
        return empty

    # Align on the intersection of non-null trading sessions for stock & benchmark
    pair = prices[[ticker, benchmark]].dropna()
    if pair.empty:
        return empty

    date_map = {ts.date(): ts for ts in pair.index}
    common_dates = sorted(date_map.keys())

    base_dt, end_dt = select_event_sessions(common_dates, call_date, session_timing, window)
    if base_dt is None or end_dt is None:
        return empty

    p_stock_0 = float(pair.loc[date_map[base_dt], ticker])
    p_stock_w = float(pair.loc[date_map[end_dt], ticker])
    p_bench_0 = float(pair.loc[date_map[base_dt], benchmark])
    p_bench_w = float(pair.loc[date_map[end_dt], benchmark])

    if p_stock_0 <= 0 or p_bench_0 <= 0:
        return empty

    stock_ret = (p_stock_w - p_stock_0) / p_stock_0
    bench_ret = (p_bench_w - p_bench_0) / p_bench_0
    ar = stock_ret - bench_ret

    return {
        "stock_return": stock_ret,
        "bench_return": bench_ret,
        "abnormal_return": ar,
        "base_session_date": base_dt,
        "end_session_date": end_dt,
    }


def _load_timing_metadata() -> dict[int, dict]:
    """Load verified session timing metadata keyed by call_id from verified_call_dates.csv."""
    if not VERIFIED_METADATA_PATH.exists():
        return {}
    meta_df = pd.read_csv(VERIFIED_METADATA_PATH)
    lookup: dict[int, dict] = {}
    for _, r in meta_df.iterrows():
        cid = int(r["call_id"])
        lookup[cid] = {
            "call_timestamp_et": str(r["call_timestamp_et"]) if pd.notna(r.get("call_timestamp_et")) else "",
            "session_timing": str(r["session_timing"]) if pd.notna(r.get("session_timing")) else "DATE_ONLY",
            "timing_source": str(r["timing_source"]) if pd.notna(r.get("timing_source")) else "date_only",
        }
    return lookup


def build_market_labels() -> pd.DataFrame:
    """
    Query every earnings call from the DB, download adjusted closing prices for
    verified dates, compute session-aligned T+1 and T+3 simple abnormal returns,
    assign labels, and write synchronized Parquet and CSV files.
    """
    session = get_session()
    try:
        rows = (
            session.query(EarningsCall, Company)
            .join(Company, Company.company_id == EarningsCall.company_id)
            .order_by(Company.ticker, EarningsCall.fiscal_year, EarningsCall.quarter)
            .all()
        )
    finally:
        session.close()

    if not rows:
        logger.error("No earnings calls found in DB. Run the ingestion pipeline first.")
        return pd.DataFrame()

    logger.info(f"Found {len(rows)} earnings calls to label.")
    timing_lookup = _load_timing_metadata()

    call_records = [(ec, co) for ec, co in rows]
    valid_dates = [
        ec.call_date
        for ec, _ in call_records
        if ec.call_date is not None and not str(ec.date_verification_status or "").startswith("unresolved")
    ]

    if not valid_dates:
        logger.error("No calls with verified call_date found in DB.")
        return pd.DataFrame()

    # Pull extra padding before earliest date (for BMO t_0 = d < call_date) and after latest date
    start_dt = min(valid_dates) - timedelta(days=10)
    end_dt = max(valid_dates) + timedelta(days=20)

    all_syms = TICKERS + [BENCHMARK]
    logger.info(f"Downloading adjusted close prices for {all_syms} from {start_dt} to {end_dt} ...")

    prices_raw = yf.download(
        all_syms,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if isinstance(prices_raw.columns, pd.MultiIndex):
        prices = prices_raw["Close"]
    else:
        prices = prices_raw[["Close"]].rename(columns={"Close": BENCHMARK})

    records = []
    for ec, co in call_records:
        ticker = co.ticker
        status = ec.date_verification_status or "unresolved"
        date_source = ec.date_source or "unresolved"
        is_resolved = ec.call_date is not None and not str(status).startswith("unresolved")
        call_date = ec.call_date if is_resolved else None

        tmeta = timing_lookup.get(ec.call_id, {})
        session_timing = tmeta.get("session_timing", "DATE_ONLY") if is_resolved else "UNRESOLVED"
        call_timestamp_et = tmeta.get("call_timestamp_et", "") if is_resolved else ""
        timing_source = tmeta.get("timing_source", "date_only") if is_resolved else "unresolved"

        row = {
            "call_id": ec.call_id,
            "ticker": ticker,
            "quarter": ec.quarter,
            "fiscal_year": ec.fiscal_year,
            "call_date": call_date,
            "call_timestamp_et": call_timestamp_et,
            "session_timing": session_timing,
            "timing_source": timing_source,
            "date_source": date_source,
            "date_verification_status": status,
            "base_session_date": None,
            "end_session_1d_date": None,
            "end_session_3d_date": None,
        }

        if not is_resolved:
            for w in WINDOWS:
                row[f"return_{w}d"] = None
                row[f"bench_return_{w}d"] = None
                row[f"abnormal_return_{w}d"] = None
            row["label"] = None
            records.append(row)
            continue

        for w in WINDOWS:
            res = compute_aligned_returns(
                ticker=ticker,
                benchmark=BENCHMARK,
                call_date=call_date,
                session_timing=session_timing,
                window=w,
                prices=prices,
            )
            if w == 1:
                row["base_session_date"] = res["base_session_date"]
                row["end_session_1d_date"] = res["end_session_date"]
                row["label"] = classify_abnormal_return(res["abnormal_return"])
            elif w == 3:
                row["end_session_3d_date"] = res["end_session_date"]

            row[f"return_{w}d"] = round(res["stock_return"] * 100, 4) if res["stock_return"] is not None else None
            row[f"bench_return_{w}d"] = round(res["bench_return"] * 100, 4) if res["bench_return"] is not None else None
            row[f"abnormal_return_{w}d"] = round(res["abnormal_return"] * 100, 4) if res["abnormal_return"] is not None else None

        records.append(row)

    df = pd.DataFrame(records)
    label_counts = df["label"].value_counts(dropna=False).to_dict() if "label" in df.columns else {}
    logger.info(f"Label distribution: {label_counts}")
    logger.info(f"Calls with 1-day return: {df['return_1d'].notna().sum()} / {len(df)}")

    for p_pq, p_csv in ((OUT_PATH, OUT_CSV_PATH), (ROOT_OUT_PATH, ROOT_OUT_CSV_PATH)):
        p_pq.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p_pq, index=False)
        df.to_csv(p_csv, index=False)

    logger.success(f"Saved market labels -> {ROOT_OUT_PATH} and {OUT_PATH}")
    return df


if __name__ == "__main__":
    df = build_market_labels()
    if not df.empty:
        print(
            df[[
                "ticker", "quarter", "fiscal_year", "call_date", "session_timing",
                "base_session_date", "end_session_1d_date", "return_1d", "abnormal_return_1d", "label"
            ]].to_string(index=False)
        )
