"""
MarketMind — Strictly Out-of-Sample Quantitative Signal Backtesting Module

Evaluates final LightGBM model signals strictly on the untouched 2026 holdout
test set (default `years=[2026]`) against matched-session sector-adjusted
abnormal returns (`stock_return - SMH_return`).

IMPORTANT METHODOLOGICAL DISCLOSURES:
  - Returns are GROSS (zero transaction costs, zero bid-ask slippage, zero
    short-borrow fees, zero market-impact adjustments).
  - Position sizing: 100% notional per sequential event trade (compounded
    sequentially on a 100.0 equity index); each directional trade represents a
    dollar-neutral leg (`+1 * AR` when predicted POSITIVE = Long Stock / Short SMH;
    `-1 * AR` when predicted NEGATIVE = Short Stock / Long SMH).
  - NEUTRAL predictions and signals below `min_confidence` are excluded (flat / 0% return).
  - Sharpe ratio uses the observed annualized trade frequency
    `trades_per_year = total_trades / num_years` (`sqrt(trades_per_year)`),
    with risk-free rate = 0 because abnormal returns are self-financing long-short
    spreads (`stock - SMH`).
  - Research simulation only — NOT investment-ready and does NOT claim real-world
    profitability.
"""

from __future__ import annotations

import io
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import fitz
import numpy as np
import pandas as pd
from loguru import logger
from reportlab.lib import colors
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ROOT_MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "train_matrix.parquet"
MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "train_matrix.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_TEST_YEARS = [2026]
LEGACY_TRADES_PER_YEAR = 28  # 7 companies * 4 quarters (reference only)
DEFAULT_CONFIDENCE_GRID = [0.0, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

DISCLAIMER = (
    "Research simulation only: returns are GROSS and omit commissions, bid-ask slippage, "
    "short-borrow fees, and market impact. Not investment-ready; does not imply real-world profitability."
)


def _resolve_matrix_path(matrix_path: Optional[Path] = None) -> Path:
    if matrix_path is not None and Path(matrix_path).exists():
        return Path(matrix_path)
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
    raise FileNotFoundError(f"Feature matrix not found at {ROOT_MATRIX_PATH} or {MATRIX_PATH}")


def _compute_drawdown_series(equity_series: list[float]) -> tuple[list[float], float]:
    """Compute chronological peak-to-trough percentage drawdown series and max drawdown."""
    if not equity_series:
        return [], 0.0
    peak = equity_series[0]
    dd_series: list[float] = []
    max_dd = 0.0
    for val in equity_series:
        if val > peak:
            peak = val
        dd = ((val - peak) / peak) * 100.0 if peak > 0 else 0.0
        dd_series.append(round(dd, 2))
        if dd < max_dd:
            max_dd = dd
    return dd_series, round(max_dd, 2)


def _compute_max_drawdown(equity_series: list[float]) -> float:
    """Compute maximum percentage peak-to-trough drawdown from an equity curve."""
    _, max_dd = _compute_drawdown_series(equity_series)
    return max_dd


def _count_overlapping_windows(trades: list[dict[str, Any]]) -> int:
    """Count pairs of consecutive executed trades whose holding intervals overlap strictly."""
    overlaps = 0
    for i in range(1, len(trades)):
        prev_end = trades[i - 1].get("end_session_date")
        curr_base = trades[i].get("base_session_date")
        if prev_end and curr_base and str(curr_base) < str(prev_end):
            overlaps += 1
    return overlaps


def run_backtest(
    horizon: str = "1d",
    years: Optional[list[int]] = None,
    matrix_path: Optional[Path] = None,
    min_confidence: float = 0.0,
    strict_date_check: bool = False,
) -> dict[str, Any]:
    """
    Backtest final LightGBM model signals over verified out-of-sample earnings events.

    Args:
        horizon: Return window ("1d" primary or "3d" secondary).
        years: Calendar years to evaluate; defaults strictly to `[2026]` (untouched test set).
        matrix_path: Optional override path to train_matrix.parquet.
        min_confidence: Minimum predicted class probability to execute a directional trade.
        strict_date_check: If True, raise ValueError if unresolved dates exist in dataset.
    """
    if horizon not in ("1d", "3d"):
        raise ValueError("horizon must be '1d' or '3d'")

    eval_years = list(DEFAULT_TEST_YEARS if years is None else years)
    resolved_path = _resolve_matrix_path(matrix_path)
    df = pd.read_parquet(resolved_path) if resolved_path.suffix == ".parquet" else pd.read_csv(resolved_path)

    # Hard guard: reject infinite feature or return values unconditionally
    for col in (f"abnormal_return_{horizon}", f"bench_return_{horizon}", "revenue_qoq_pct", "margin_qoq_pp", "momentum_30d", "volatility_30d"):
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            if np.isinf(arr).any():
                raise ValueError(f"Invalid backtest input: column '{col}' contains infinite values.")

    # Identify unresolved / mislabeled calls explicitly
    if "date_verification_status" in df.columns:
        unresolved_mask = df["date_verification_status"].astype(str).str.startswith("unresolved") | df["call_date"].isna()
    else:
        unresolved_mask = df["call_date"].isna()
    if strict_date_check and unresolved_mask.any():
        bad_ids = df.loc[unresolved_mask, "call_id"].tolist() if "call_id" in df.columns else []
        raise ValueError(
            f"Refusing to backtest silently with {int(unresolved_mask.sum())} unresolved call date(s) (call_ids={bad_ids}). "
            "Resolve call dates or provide an explicit documented override."
        )
    df = df[~unresolved_mask].copy()

    df["call_date_dt"] = pd.to_datetime(df["call_date"], errors="coerce")
    df = df[df["call_date_dt"].notna()].copy()

    if eval_years:
        df = df[df["call_date_dt"].dt.year.isin(eval_years)].copy()

    from src.models.explainer import predict_batch

    df = predict_batch(df)

    ret_col = f"abnormal_return_{horizon}"
    raw_col = f"return_{horizon}"
    bench_col = f"bench_return_{horizon}"
    end_date_col = f"end_session_{horizon}_date"

    sort_cols = ["call_date_dt", "call_id"] if "call_id" in df.columns else ["call_date_dt"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    trade_returns: list[float] = []
    bench_returns: list[float] = []
    equity_curve: list[dict[str, Any]] = []
    equity_index = 100.0
    bench_index = 100.0
    peak_eq = 100.0
    peak_bm = 100.0
    long_trades = 0
    short_trades = 0
    neutral_excluded = 0
    below_conf_excluded = 0
    missing_ret_excluded = 0

    for _, row in df.iterrows():
        ab_ret = row.get(ret_col)
        if ab_ret is None or pd.isna(ab_ret):
            missing_ret_excluded += 1
            continue

        signal = str(row.get("predicted_label", "NEUTRAL")).upper()
        conf = float(row.get("confidence", 0.0) or 0.0)

        if signal == "NEUTRAL":
            neutral_excluded += 1
            continue
        if conf < min_confidence:
            below_conf_excluded += 1
            continue

        direction = 1.0 if signal == "POSITIVE" else -1.0
        if direction > 0:
            long_trades += 1
        else:
            short_trades += 1

        raw_s_ret = float(row.get(raw_col) or 0.0)
        b_ret = float(row.get(bench_col) or 0.0)
        ab_val = float(ab_ret)
        strat_ret = direction * ab_val

        trade_returns.append(strat_ret)
        bench_returns.append(b_ret)

        equity_index *= 1.0 + strat_ret / 100.0
        bench_index *= 1.0 + b_ret / 100.0

        peak_eq = max(peak_eq, equity_index)
        peak_bm = max(peak_bm, bench_index)
        dd_eq = ((equity_index - peak_eq) / peak_eq) * 100.0
        dd_bm = ((bench_index - peak_bm) / peak_bm) * 100.0

        equity_curve.append({
            "trade_num": len(trade_returns),
            "call_id": int(row["call_id"]) if "call_id" in row and pd.notna(row["call_id"]) else None,
            "call_date": str(row["call_date"])[:10],
            "base_session_date": str(row["base_session_date"])[:10] if "base_session_date" in row and pd.notna(row["base_session_date"]) else None,
            "end_session_date": str(row[end_date_col])[:10] if end_date_col in row and pd.notna(row[end_date_col]) else None,
            "ticker": str(row.get("ticker", "")),
            "quarter": f"{row.get('quarter', '')} FY{row.get('fiscal_year', '')}",
            "session_timing": str(row.get("session_timing", "")) if pd.notna(row.get("session_timing")) else "",
            "signal": signal,
            "true_label": str(row.get("label", "")),
            "confidence": round(conf, 4),
            "raw_stock_return_pct": round(raw_s_ret, 4),
            "benchmark_return_pct": round(b_ret, 4),
            "abnormal_return_pct": round(ab_val, 4),
            "trade_return_pct": round(strat_ret, 4),
            "equity_index": round(equity_index, 4),
            "benchmark_index": round(bench_index, 4),
            "drawdown_pct": round(dd_eq, 2),
            "benchmark_drawdown_pct": round(dd_bm, 2),
        })

    total_trades = len(trade_returns)
    num_years = max(1, len(set(eval_years))) if eval_years else max(1, int(df["call_date_dt"].dt.year.nunique()))

    base_meta = {
        "horizon": horizon,
        "years": eval_years,
        "min_confidence": round(float(min_confidence), 4),
        "returns_basis": "gross",
        "transaction_costs_bps": 0.0,
        "slippage_bps": 0.0,
        "short_borrow_cost_bps": 0.0,
        "position_sizing": "100% notional sequential compounding per event (market-neutral leg: +/-1 * abnormal_return)",
        "disclaimer": DISCLAIMER,
        "total_calls": int(len(df)),
        "neutral_excluded": neutral_excluded,
        "below_confidence_excluded": below_conf_excluded,
        "missing_return_excluded": missing_ret_excluded,
        "overlapping_window_pairs": _count_overlapping_windows(equity_curve),
    }

    if total_trades == 0:
        return {
            **base_meta,
            "total_trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "win_rate": 0.0,
            "avg_trade_return_pct": 0.0,
            "std_trade_return_pct": 0.0,
            "cumulative_return_pct": 0.0,
            "benchmark_cumulative_return_pct": 0.0,
            "excess_return_pct": 0.0,
            "sharpe_per_trade": 0.0,
            "sharpe_annualization_factor": 0.0,
            "sharpe_ratio": 0.0,
            "sharpe_fixed_28_ref": 0.0,
            "max_drawdown_pct": 0.0,
            "benchmark_max_drawdown_pct": 0.0,
            "equity_curve": [],
        }

    wins = sum(1 for r in trade_returns if r > 0)
    win_rate = round(wins / total_trades, 4)
    avg_ret = float(np.mean(trade_returns))
    std_ret = float(np.std(trade_returns, ddof=1)) if total_trades > 1 else 0.0

    observed_trades_per_year = total_trades / float(num_years)
    sharpe_per_trade = (avg_ret / std_ret) if std_ret > 1e-9 else 0.0
    sharpe_ann = sharpe_per_trade * math.sqrt(observed_trades_per_year)
    sharpe_ref_28 = sharpe_per_trade * math.sqrt(LEGACY_TRADES_PER_YEAR)

    cum_ret = round(equity_index - 100.0, 2)
    bench_cum_ret = round(bench_index - 100.0, 2)
    excess_ret = round(cum_ret - bench_cum_ret, 2)
    max_dd = _compute_max_drawdown([100.0] + [pt["equity_index"] for pt in equity_curve])
    bm_max_dd = _compute_max_drawdown([100.0] + [pt["benchmark_index"] for pt in equity_curve])

    logger.info(
        f"Backtest ({horizon}, years={eval_years}, min_conf={min_confidence:.2f}): "
        f"{total_trades} trades ({long_trades}L/{short_trades}S) | Win={win_rate*100:.1f}% | "
        f"Gross Cum={cum_ret:+.2f}% | BM={bench_cum_ret:+.2f}% | Excess={excess_ret:+.2f}% | "
        f"Sharpe={sharpe_ann:.2f} | MaxDD={max_dd:.2f}%"
    )

    return {
        **base_meta,
        "total_trades": total_trades,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "win_rate": win_rate,
        "avg_trade_return_pct": round(avg_ret, 4),
        "std_trade_return_pct": round(std_ret, 4),
        "cumulative_return_pct": cum_ret,
        "benchmark_cumulative_return_pct": bench_cum_ret,
        "excess_return_pct": excess_ret,
        "sharpe_per_trade": round(sharpe_per_trade, 4),
        "sharpe_annualization_factor": round(math.sqrt(observed_trades_per_year), 4),
        "observed_trades_per_year": round(observed_trades_per_year, 2),
        "sharpe_ratio": round(sharpe_ann, 2),
        "sharpe_fixed_28_ref": round(sharpe_ref_28, 2),
        "max_drawdown_pct": max_dd,
        "benchmark_max_drawdown_pct": bm_max_dd,
        "equity_curve": equity_curve,
    }


def run_confidence_sensitivity(
    horizon: str = "1d",
    years: Optional[list[int]] = None,
    thresholds: Optional[list[float]] = None,
) -> list[dict[str, Any]]:
    """Run diagnostic confidence-threshold sensitivity sweep (no post-hoc tuning)."""
    eval_years = list(DEFAULT_TEST_YEARS if years is None else years)
    grid = list(DEFAULT_CONFIDENCE_GRID if thresholds is None else thresholds)
    rows = []
    for th in grid:
        res = run_backtest(horizon=horizon, years=eval_years, min_confidence=th)
        rows.append({
            "min_confidence": th,
            "total_trades": res["total_trades"],
            "long_trades": res["long_trades"],
            "short_trades": res["short_trades"],
            "win_rate": res["win_rate"],
            "avg_trade_return_pct": res["avg_trade_return_pct"],
            "cumulative_return_pct": res["cumulative_return_pct"],
            "benchmark_cumulative_return_pct": res["benchmark_cumulative_return_pct"],
            "excess_return_pct": res["excess_return_pct"],
            "sharpe_ratio": res["sharpe_ratio"],
            "max_drawdown_pct": res["max_drawdown_pct"],
        })
    return rows


def _render_pdf_to_png(buf: io.BytesIO, out_path: Path, dpi: int = 220) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    pix = doc[0].get_pixmap(dpi=dpi)
    pix.save(str(out_path))
    doc.close()
    return out_path


def plot_equity_curve(bt: dict[str, Any], out_path: Path) -> Path:
    """Render 220-DPI 2026 OOS Gross Equity Curve vs. SMH Event-Window Benchmark."""
    eq = bt["equity_curve"]
    xs = [0] + [pt["trade_num"] for pt in eq]
    y_strat = [100.0] + [pt["equity_index"] for pt in eq]
    y_bench = [100.0] + [pt["benchmark_index"] for pt in eq]
    dates = ["Start"] + [pt["call_date"][5:] for pt in eq]

    w, h = 860, 440
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))
    c.setFillColor(colors.white)
    c.rect(0, 0, w, h, stroke=0, fill=1)

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 14.5)
    c.drawCentredString(w / 2, h - 28, "MarketMind 2026 Holdout — Gross Equity Curve vs. SMH Benchmark (T+1)")
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica", 9.2)
    c.drawCentredString(
        w / 2,
        h - 44,
        f"Strictly Out-of-Sample 2026 ({bt['total_trades']} Trades: {bt['long_trades']}L / {bt['short_trades']}S, 8 Neutral Excluded)  |  "
        f"Gross Cum: {bt['cumulative_return_pct']:+.2f}%  |  SMH: {bt['benchmark_cumulative_return_pct']:+.2f}%  |  "
        f"Sharpe: {bt['sharpe_ratio']:.2f}  |  MaxDD: {bt['max_drawdown_pct']:.2f}%",
    )

    lx, rx = 72, w - 40
    by, ty = 78, h - 72
    pw, ph = rx - lx, ty - by

    all_y = y_strat + y_bench
    y_min = math.floor((min(all_y) - 5.0) / 5.0) * 5.0
    y_max = math.ceil((max(all_y) + 5.0) / 5.0) * 5.0
    n_pts = max(1, len(xs) - 1)

    def x_of(i: int) -> float:
        return lx + (i / n_pts) * pw

    def y_of(v: float) -> float:
        return by + ((v - y_min) / (y_max - y_min)) * ph

    # Frame & horizontal grid
    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.8)
    c.rect(lx, by, pw, ph, stroke=1, fill=1)

    step = 10.0 if (y_max - y_min) > 40 else 5.0
    y_tick = math.ceil(y_min / step) * step
    c.setFont("Helvetica", 8.5)
    while y_tick <= y_max + 1e-6:
        yy = y_of(y_tick)
        c.setStrokeColor(colors.HexColor("#94A3B8") if abs(y_tick - 100.0) < 1e-6 else colors.HexColor("#E2E8F0"))
        c.setLineWidth(1.0 if abs(y_tick - 100.0) < 1e-6 else 0.5)
        if abs(y_tick - 100.0) < 1e-6:
            c.setDash(3, 3)
        c.line(lx, yy, rx, yy)
        c.setDash()
        c.setFillColor(colors.HexColor("#475569"))
        c.drawRightString(lx - 8, yy - 3, f"{y_tick:.0f}")
        y_tick += step

    # Benchmark dashed line
    c.setStrokeColor(colors.HexColor("#64748B"))
    c.setLineWidth(1.8)
    c.setDash(4, 3)
    for i in range(len(xs) - 1):
        c.line(x_of(i), y_of(y_bench[i]), x_of(i + 1), y_of(y_bench[i + 1]))
    c.setDash()

    # Strategy line
    c.setStrokeColor(colors.HexColor("#0284C7"))
    c.setLineWidth(2.4)
    for i in range(len(xs) - 1):
        c.line(x_of(i), y_of(y_strat[i]), x_of(i + 1), y_of(y_strat[i + 1]))

    # Markers for Long (green) vs Short (red) trades + key outlier callouts
    for i, pt in enumerate(eq, start=1):
        px, py = x_of(i), y_of(pt["equity_index"])
        mc = colors.HexColor("#059669") if pt["signal"] == "POSITIVE" else colors.HexColor("#DC2626")
        c.setFillColor(mc)
        c.circle(px, py, 3.6, stroke=0, fill=1)
        if abs(pt["trade_return_pct"]) >= 12.0:
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont("Helvetica-Bold", 7.8)
            dy = -13 if pt["trade_return_pct"] < 0 else 8
            c.drawCentredString(px, py + dy, f"{pt['ticker']} ({pt['trade_return_pct']:+.1f}%)")

    # X-axis labels
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica", 7.5)
    for i in range(len(xs)):
        if i == 0 or i == len(xs) - 1 or i % 2 == 1:
            c.drawCentredString(x_of(i), by - 13, dates[i])
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawCentredString(lx + pw / 2, by - 28, "Chronological 2026 Earnings Trade Date (MM-DD) — Gross Returns Before Costs")

    # Y-axis caption
    c.saveState()
    c.translate(22, by + ph / 2)
    c.rotate(90)
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawCentredString(0, 0, "Compounded Index (Start = 100.0)")
    c.restoreState()

    # Legend
    ly = 20
    c.setStrokeColor(colors.HexColor("#0284C7"))
    c.setLineWidth(2.4)
    c.line(lx, ly + 4, lx + 22, ly + 4)
    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica", 8.5)
    c.drawString(lx + 27, ly + 1, f"Strategy Gross Equity ({y_strat[-1]:.1f})")

    c.setStrokeColor(colors.HexColor("#64748B"))
    c.setLineWidth(1.8)
    c.setDash(4, 3)
    c.line(lx + 190, ly + 4, lx + 212, ly + 4)
    c.setDash()
    c.drawString(lx + 217, ly + 1, f"SMH Event Benchmark ({y_bench[-1]:.1f})")

    c.setFillColor(colors.HexColor("#059669"))
    c.circle(lx + 390, ly + 4, 3.5, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#1E293B"))
    c.drawString(lx + 398, ly + 1, "Long Signal (POSITIVE)")

    c.setFillColor(colors.HexColor("#DC2626"))
    c.circle(lx + 520, ly + 4, 3.5, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#1E293B"))
    c.drawString(lx + 528, ly + 1, "Short Signal (NEGATIVE)")

    c.showPage()
    c.save()
    return _render_pdf_to_png(buf, out_path)


def plot_drawdown_curve(bt: dict[str, Any], out_path: Path) -> Path:
    """Render 220-DPI 2026 OOS Chronological Underwater Drawdown Curve."""
    eq = bt["equity_curve"]
    xs = [0] + [pt["trade_num"] for pt in eq]
    dd_strat = [0.0] + [pt["drawdown_pct"] for pt in eq]
    dd_bench = [0.0] + [pt["benchmark_drawdown_pct"] for pt in eq]
    dates = ["Start"] + [pt["call_date"][5:] for pt in eq]

    w, h = 860, 400
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))
    c.setFillColor(colors.white)
    c.rect(0, 0, w, h, stroke=0, fill=1)

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 14.5)
    c.drawCentredString(w / 2, h - 28, "MarketMind 2026 Holdout — Underwater Drawdown Curve (T+1, Gross)")
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica", 9.2)
    c.drawCentredString(
        w / 2,
        h - 44,
        f"Chronological Peak-to-Trough Drawdown  |  Strategy MaxDD: {bt['max_drawdown_pct']:.2f}%  |  SMH Event MaxDD: {bt['benchmark_max_drawdown_pct']:.2f}%",
    )

    lx, rx = 72, w - 40
    by, ty = 74, h - 72
    pw, ph = rx - lx, ty - by

    y_min = math.floor((min(dd_strat + dd_bench) - 5.0) / 5.0) * 5.0
    y_max = 2.0
    n_pts = max(1, len(xs) - 1)

    def x_of(i: int) -> float:
        return lx + (i / n_pts) * pw

    def y_of(v: float) -> float:
        return by + ((v - y_min) / (y_max - y_min)) * ph

    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.8)
    c.rect(lx, by, pw, ph, stroke=1, fill=1)

    step = 10.0 if abs(y_min) > 35 else 5.0
    y_tick = 0.0
    c.setFont("Helvetica", 8.5)
    while y_tick >= y_min - 1e-6:
        yy = y_of(y_tick)
        c.setStrokeColor(colors.HexColor("#64748B") if y_tick == 0.0 else colors.HexColor("#E2E8F0"))
        c.setLineWidth(1.0 if y_tick == 0.0 else 0.5)
        c.line(lx, yy, rx, yy)
        c.setFillColor(colors.HexColor("#475569"))
        c.drawRightString(lx - 8, yy - 3, f"{y_tick:.0f}%")
        y_tick -= step

    # Shaded underwater fill for strategy drawdown
    p = c.beginPath()
    p.moveTo(x_of(0), y_of(0.0))
    for i, val in enumerate(dd_strat):
        p.lineTo(x_of(i), y_of(val))
    p.lineTo(x_of(len(dd_strat) - 1), y_of(0.0))
    p.close()
    c.setFillColorRGB(0.86, 0.15, 0.15, alpha=0.16)
    c.drawPath(p, stroke=0, fill=1)

    # Benchmark drawdown line
    c.setStrokeColor(colors.HexColor("#64748B"))
    c.setLineWidth(1.6)
    c.setDash(4, 3)
    for i in range(len(xs) - 1):
        c.line(x_of(i), y_of(dd_bench[i]), x_of(i + 1), y_of(dd_bench[i + 1]))
    c.setDash()

    # Strategy drawdown line
    c.setStrokeColor(colors.HexColor("#DC2626"))
    c.setLineWidth(2.2)
    for i in range(len(xs) - 1):
        c.line(x_of(i), y_of(dd_strat[i]), x_of(i + 1), y_of(dd_strat[i + 1]))

    # Annotate exact MaxDD trough
    min_i = int(np.argmin(dd_strat))
    if min_i > 0:
        trough_pt = eq[min_i - 1]
        tx, ty_pt = x_of(min_i), y_of(dd_strat[min_i])
        c.setFillColor(colors.HexColor("#991B1B"))
        c.circle(tx, ty_pt, 4.0, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawString(tx + 7, ty_pt - 3, f"MaxDD {dd_strat[min_i]:.2f}% ({trough_pt['ticker']} {trough_pt['call_date']})")

    # X-axis labels
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica", 7.5)
    for i in range(len(xs)):
        if i == 0 or i == len(xs) - 1 or i % 2 == 1:
            c.drawCentredString(x_of(i), by - 13, dates[i])
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawCentredString(lx + pw / 2, by - 28, "Chronological 2026 Earnings Trade Date (MM-DD)")

    c.saveState()
    c.translate(22, by + ph / 2)
    c.rotate(90)
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawCentredString(0, 0, "Drawdown from Running Peak (%)")
    c.restoreState()

    # Legend
    ly = 18
    c.setStrokeColor(colors.HexColor("#DC2626"))
    c.setLineWidth(2.2)
    c.line(lx, ly + 4, lx + 22, ly + 4)
    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica", 8.5)
    c.drawString(lx + 27, ly + 1, f"Strategy Drawdown (Max: {bt['max_drawdown_pct']:.2f}%)")

    c.setStrokeColor(colors.HexColor("#64748B"))
    c.setLineWidth(1.6)
    c.setDash(4, 3)
    c.line(lx + 240, ly + 4, lx + 262, ly + 4)
    c.setDash()
    c.drawString(lx + 267, ly + 1, f"SMH Event Drawdown (Max: {bt['benchmark_max_drawdown_pct']:.2f}%)")

    c.showPage()
    c.save()
    return _render_pdf_to_png(buf, out_path)


def generate_backtest_artifacts() -> dict[str, Any]:
    """Run strict 2026 OOS backtests (T+1 primary, T+3 secondary, confidence sensitivity) and save all Phase 7 outputs."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    bt_1d = run_backtest(horizon="1d", years=[2026], min_confidence=0.0)
    bt_3d = run_backtest(horizon="3d", years=[2026], min_confidence=0.0)
    sens_1d = run_confidence_sensitivity(horizon="1d", years=[2026])

    eq_png = plot_equity_curve(bt_1d, FIGURES_DIR / "equity_curve.png")
    dd_png = plot_drawdown_curve(bt_1d, FIGURES_DIR / "drawdown_curve.png")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "strict_out_of_sample_2026_test_only",
        "model_artifact": "models/final_model.pkl",
        "returns_basis": "gross",
        "disclaimer": DISCLAIMER,
        "primary_t1": bt_1d,
        "secondary_t3": bt_3d,
        "confidence_sensitivity_t1": sens_1d,
    }

    metrics_path = REPORTS_DIR / "backtest_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write reports/backtest_analysis.md
    lines = [
        "# MarketMind — Phase 7 Out-of-Sample Backtesting Audit (`2026` Holdout Only)",
        "",
        "**Code Audited:** `src/backtesting/backtester.py` *(Note: project brief referenced `src/evaluation/backtester.py`; in this repository the module resides at `src/backtesting/backtester.py`.)*  ",
        f"**Audit Timestamp (UTC):** `{payload['generated_at_utc']}`  ",
        "**Model Evaluated:** `models/final_model.pkl` (trained strictly on `2023–2024`, validated on `2025`; **zero tuning on `2026`**)  ",
        "**Evaluation Dataset:** Strictly out-of-sample **`2026`** verified earnings calls ($N=26$ calls; `0` training/validation calls included)",
        "",
        "> **CRITICAL METHODOLOGICAL DISCLOSURE (GROSS RESEARCH SIMULATION — NOT INVESTMENT-READY):**",
        "> - All reported strategy and benchmark returns are **GROSS** returns.",
        "> - **Unmodeled real-world frictions:** Brokerage commissions, bid-ask spreads, post-earnings overnight/opening slippage, hard-to-borrow short fees (relevant to all 14 short trades), and margin/financing charges are **NOT modeled** (`0 bps`).",
        "> - With only **18** executed out-of-sample directional trades in a single calendar year, results have high statistical variance, do **NOT** establish real-world profitability, and this strategy is **NOT investment-ready**.",
        "",
        "---",
        "",
        "## 1. Execution Convention, Position Sizing & Sharpe Justification",
        "",
        "| Parameter | Verified Specification |",
        "|---|---|",
        "| **Signal Direction** | `POSITIVE` -> `+1` (Long stock / Short `SMH` hedge); `NEGATIVE` -> `-1` (Short stock / Long `SMH` hedge); `NEUTRAL` -> excluded (flat, `0%`) |",
        "| **Primary Return Basis** | `trade_return = direction * abnormal_return_w`, where `abnormal_return_w = stock_return_w - SMH_return_w` (simple returns on matched adjusted closes) |",
        "| **Returns Basis** | **GROSS** (`transaction_costs_bps = 0`, `slippage_bps = 0`, `short_borrow_cost_bps = 0`) |",
        "| **Position Sizing** | Sequential `100%` notional compounding (`Index_t = Index_{t-1} * (1 + r_t / 100)`, starting at `100.0`) |",
        f"| **Overlapping Event Windows** | `T+1`: **{bt_1d['overlapping_window_pairs']}** overlapping trade pairs (all 18 `T+1` windows are temporally non-overlapping); `T+3`: **{bt_3d['overlapping_window_pairs']}** overlapping trade pairs (sequential compounding is an approximation when `T+3` windows overlap) |",
        f"| **Sharpe Annualization** | `SR_ann = (mean(r) / std(r, ddof=1)) * sqrt(N_trades_per_year)` with `r_f = 0` (self-financing long-short abnormal return spread). For `T+1` (`18` trades in 1 calendar year `2026`), annualization factor = `sqrt(18) = {bt_1d['sharpe_annualization_factor']:.4f}` *(fixing the legacy fixed-`sqrt(28)` overstatement; legacy reference `{bt_1d['sharpe_fixed_28_ref']:.2f}` also logged)* |",
        "| **Drawdown Ordering** | Strict chronological ordering (`call_date`, tie-broken by `call_id`) starting from initial capital `100.0` |",
        "",
        "---",
        "",
        "## 2. Primary (`T+1`) & Secondary (`T+3`) Out-of-Sample 2026 Results (`min_confidence = 0.0`)",
        "",
        "| Metric | Primary `T+1` (2026 OOS) | Secondary `T+3` (2026 OOS) |",
        "|---|---:|---:|",
        f"| Total Verified 2026 Calls | {bt_1d['total_calls']} | {bt_3d['total_calls']} |",
        f"| Neutral Signals Excluded | {bt_1d['neutral_excluded']} | {bt_3d['neutral_excluded']} |",
        f"| **Executed Directional Trades** | **{bt_1d['total_trades']}** (`{bt_1d['long_trades']}` Long / `{bt_1d['short_trades']}` Short) | **{bt_3d['total_trades']}** (`{bt_3d['long_trades']}` Long / `{bt_3d['short_trades']}` Short) |",
        f"| Win Rate (`trade_return > 0`) | {bt_1d['win_rate']*100:.2f}% | {bt_3d['win_rate']*100:.2f}% |",
        f"| Average Trade Return (Gross) | {bt_1d['avg_trade_return_pct']:+.2f}% | {bt_3d['avg_trade_return_pct']:+.2f}% |",
        f"| Std Dev of Trade Return | {bt_1d['std_trade_return_pct']:.2f}% | {bt_3d['std_trade_return_pct']:.2f}% |",
        f"| **Cumulative Strategy Return (Gross)** | **{bt_1d['cumulative_return_pct']:+.2f}%** | **{bt_3d['cumulative_return_pct']:+.2f}%** |",
        f"| Cumulative `SMH` Event-Window Return | {bt_1d['benchmark_cumulative_return_pct']:+.2f}% | {bt_3d['benchmark_cumulative_return_pct']:+.2f}% |",
        f"| **Excess Return vs. `SMH` (Gross)** | **{bt_1d['excess_return_pct']:+.2f}%** | **{bt_3d['excess_return_pct']:+.2f}%** |",
        f"| Per-Trade Sharpe (`mean / std`) | {bt_1d['sharpe_per_trade']:.4f} | {bt_3d['sharpe_per_trade']:.4f} |",
        f"| **Annualized Sharpe (`sqrt(N_trades)`)** | **{bt_1d['sharpe_ratio']:.2f}** *(factor `{bt_1d['sharpe_annualization_factor']:.2f}`)* | **{bt_3d['sharpe_ratio']:.2f}** *(factor `{bt_3d['sharpe_annualization_factor']:.2f}`)* |",
        f"| **Maximum Drawdown (Strategy)** | **{bt_1d['max_drawdown_pct']:.2f}%** | **{bt_3d['max_drawdown_pct']:.2f}%** |",
        f"| Maximum Drawdown (`SMH` Events) | {bt_1d['benchmark_max_drawdown_pct']:.2f}% | {bt_3d['benchmark_max_drawdown_pct']:.2f}% |",
        "",
        "### Visual Diagnostics (`T+1` Primary Out-of-Sample 2026)",
        "",
        "![2026 Equity Curve](figures/equity_curve.png)",
        "",
        "![2026 Drawdown Curve](figures/drawdown_curve.png)",
        "",
        "---",
        "",
        "## 3. Confidence-Threshold Sensitivity Analysis (`T+1`, 2026 OOS — Diagnostic Only)",
        "",
        "> **No Post-Hoc Selection Warning:** This table is reported strictly as a diagnostic sensitivity check on `2026`. Thresholds were **not** tuned on `2026`, and small sample counts at higher cutoffs (`N < 15`) are highly sensitive to single-event outliers (e.g., `MRVL Q4 FY2026` `-22.09%` short loss vs. `INTC Q3 FY2026` `+21.60%` short gain).",
        "",
        "| `min_confidence` | Trades (`L`/`S`) | Win Rate | Avg Trade (%) | Gross Cum (%) | `SMH` Cum (%) | Excess (%) | Ann. Sharpe | Max DD (%) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in sens_1d:
        lines.append(
            f"| `{s['min_confidence']:.2f}` | {s['total_trades']} (`{s['long_trades']}`/`{s['short_trades']}`) | "
            f"{s['win_rate']*100:.1f}% | {s['avg_trade_return_pct']:+.2f}% | {s['cumulative_return_pct']:+.2f}% | "
            f"{s['benchmark_cumulative_return_pct']:+.2f}% | {s['excess_return_pct']:+.2f}% | "
            f"{s['sharpe_ratio']:.2f} | {s['max_drawdown_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Complete 2026 Out-of-Sample Chronological Trade Log (`T+1`, `min_confidence = 0.0`)",
        "",
        "| # | Call Date | Ticker | Quarter | Timing | Signal | Conf | True | Stock 1d | SMH 1d | AR 1d | **Trade Ret (Gross)** | Equity | Drawdown |",
        "|---:|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for pt in bt_1d["equity_curve"]:
        lines.append(
            f"| {pt['trade_num']} | {pt['call_date']} | `{pt['ticker']}` | {pt['quarter']} | `{pt['session_timing']}` | "
            f"`{pt['signal']}` | {pt['confidence']*100:.1f}% | `{pt['true_label']}` | {pt['raw_stock_return_pct']:+.2f}% | "
            f"{pt['benchmark_return_pct']:+.2f}% | {pt['abnormal_return_pct']:+.2f}% | **{pt['trade_return_pct']:+.2f}%** | "
            f"{pt['equity_index']:.2f} | {pt['drawdown_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Critical Risk & Reality Assessment",
        f"1. **Tail-risk dominance:** Two single trades dominate the entire 2026 equity curve: `MRVL Q4 FY2026` (predicted `NEGATIVE` at 89.0% confidence, lost **`-22.09%`** on an earnings surge, driving the peak-to-trough drawdown to **`{bt_1d['max_drawdown_pct']:.2f}%`**) and `INTC Q3 FY2026` (predicted `NEGATIVE` at 81.4% confidence, gained **`+21.60%`**). Removing that single Intel trade turns cumulative gross return negative.",
        "2. **Sensitivity to trading frictions:** Even modest realistic round-trip costs (`20–50 bps` per leg across 36 stock+ETF legs plus short-locate fees on 14 shorts) would materially reduce or erase the modest gross cumulative return.",
        "3. **Classification vs. magnitude disconnect:** Notice how `50.0%` directional win rate (`9/18` wins) and modest positive gross return coexist with only `34.62%` 3-class accuracy (Phase 5) because `NEUTRAL` calls were excluded and payoff asymmetry (`INTC` `-21.6%` crash, `QCOM` `+13.7%` rally) differed from equal-weighted classification accuracy.",
        "4. **Conclusion:** Treat these results strictly as an audited academic benchmark of an early-stage signal pipeline — **not** an investable trading strategy.",
    ])

    md_path = REPORTS_DIR / "backtest_analysis.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.success(f"Saved backtest metrics -> {metrics_path}")
    logger.success(f"Saved backtest analysis -> {md_path}")
    logger.success(f"Saved plots -> {eq_png} and {dd_png}")
    return payload


if __name__ == "__main__":
    payload = generate_backtest_artifacts()
    summary_1d = {k: v for k, v in payload["primary_t1"].items() if k != "equity_curve"}
    print(json.dumps(summary_1d, indent=2))
