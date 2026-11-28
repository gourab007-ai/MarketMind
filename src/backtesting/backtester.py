"""
MarketMind — Quantitative Signal Backtesting Module
===================================================
Evaluates historical MarketMind signal performance against post-earnings
sector-adjusted abnormal returns (vs. SMH ETF benchmark).

Metrics reported:
  - total_trades, long_trades, short_trades
  - win_rate
  - cumulative_return_pct
  - benchmark_cumulative_return_pct
  - sharpe_ratio (annualized assuming ~28 semiconductor earnings events/year)
  - max_drawdown_pct
  - equity_curve (chronological trade log)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "train_matrix.parquet"
DEFAULT_TRADES_PER_YEAR = 28  # 7 semiconductor companies * 4 quarters


def _compute_max_drawdown(equity_series: list[float]) -> float:
    """Compute maximum percentage peak-to-trough drawdown from an equity curve."""
    if not equity_series:
        return 0.0
    peak = equity_series[0]
    max_dd = 0.0
    for val in equity_series:
        if val > peak:
            peak = val
        if peak > 0:
            dd = ((val - peak) / peak) * 100.0
            if dd < max_dd:
                max_dd = dd
    return round(max_dd, 2)


def run_backtest(
    horizon: str = "1d",
    years: Optional[list[int]] = None,
    matrix_path: Path = MATRIX_PATH,
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    """
    Backtest LightGBM model signals over historical earnings events.

    Args:
        horizon: Return window ("1d" or "3d").
        years: Optional list of calendar years to restrict backtest (e.g., [2026]).
        matrix_path: Path to train_matrix.parquet.
        min_confidence: Minimum predicted probability to take a directional trade.
    """
    if horizon not in ("1d", "3d"):
        raise ValueError("horizon must be '1d' or '3d'")

    if not matrix_path.exists():
        csv_fallback = matrix_path.with_suffix(".csv")
        if csv_fallback.exists():
            df = pd.read_csv(csv_fallback)
        else:
            raise FileNotFoundError(f"Feature matrix not found at {matrix_path}")
    else:
        df = pd.read_parquet(matrix_path)

    from src.models.explainer import predict_batch

    df = predict_batch(df)
    df["call_date_dt"] = pd.to_datetime(df["call_date"])
    if years:
        df = df[df["call_date_dt"].dt.year.isin(years)].copy()

    ret_col = f"abnormal_return_{horizon}"
    bench_col = f"bench_return_{horizon}"
    if ret_col not in df.columns:
        ret_col = "abnormal_return_1d"
        bench_col = "bench_return_1d"

    df = df.sort_values("call_date_dt").reset_index(drop=True)

    trade_returns: list[float] = []
    bench_returns: list[float] = []
    equity_curve: list[dict[str, Any]] = []
    equity_index = 100.0
    bench_index = 100.0
    long_trades = 0
    short_trades = 0

    for _, row in df.iterrows():
        ab_ret = row.get(ret_col)
        if ab_ret is None or pd.isna(ab_ret):
            continue

        signal = str(row.get("predicted_label", "NEUTRAL")).upper()
        conf = float(row.get("confidence", 0.0) or 0.0)
        b_ret = float(row.get(bench_col) or 0.0)

        if conf < min_confidence or signal == "NEUTRAL":
            continue

        direction = 1.0 if signal == "POSITIVE" else -1.0
        if direction > 0:
            long_trades += 1
        else:
            short_trades += 1

        strat_ret = direction * float(ab_ret)
        trade_returns.append(strat_ret)
        bench_returns.append(b_ret)

        equity_index *= 1.0 + strat_ret / 100.0
        bench_index *= 1.0 + b_ret / 100.0

        equity_curve.append({
            "call_date": str(row["call_date"])[:10],
            "ticker": str(row.get("ticker", "")),
            "quarter": f"{row.get('quarter', '')} FY{row.get('fiscal_year', '')}",
            "signal": signal,
            "confidence": round(conf, 4),
            "trade_return_pct": round(strat_ret, 2),
            "benchmark_return_pct": round(b_ret, 2),
            "equity_index": round(equity_index, 2),
            "benchmark_index": round(bench_index, 2),
        })

    total_trades = len(trade_returns)
    if total_trades == 0:
        return {
            "horizon": horizon,
            "total_calls": int(len(df)),
            "total_trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "win_rate": 0.0,
            "avg_trade_return_pct": 0.0,
            "cumulative_return_pct": 0.0,
            "benchmark_cumulative_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "equity_curve": [],
        }

    wins = sum(1 for r in trade_returns if r > 0)
    win_rate = round(wins / total_trades, 4)
    avg_ret = float(np.mean(trade_returns))
    std_ret = float(np.std(trade_returns, ddof=1)) if total_trades > 1 else 0.0
    sharpe = (avg_ret / std_ret) * math.sqrt(DEFAULT_TRADES_PER_YEAR) if std_ret > 1e-9 else 0.0
    cum_ret = round(equity_index - 100.0, 2)
    bench_cum_ret = round(bench_index - 100.0, 2)
    max_dd = _compute_max_drawdown([100.0] + [pt["equity_index"] for pt in equity_curve])

    logger.info(
        f"Backtest ({horizon}): {total_trades} trades | Win Rate={win_rate*100:.1f}% | "
        f"Cum Return={cum_ret:+.2f}% | Sharpe={sharpe:.2f} | MaxDD={max_dd:.2f}%"
    )

    return {
        "horizon": horizon,
        "total_calls": int(len(df)),
        "total_trades": total_trades,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "win_rate": win_rate,
        "avg_trade_return_pct": round(avg_ret, 2),
        "cumulative_return_pct": cum_ret,
        "benchmark_cumulative_return_pct": bench_cum_ret,
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": max_dd,
        "equity_curve": equity_curve,
    }


if __name__ == "__main__":
    import json
    summary = run_backtest()
    summary_print = {k: v for k, v in summary.items() if k != "equity_curve"}
    print(json.dumps(summary_print, indent=2))
