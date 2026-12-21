"""
MarketMind Signal Overview & SHAP Waterfall Component
Displays LightGBM predictions, Plotly SHAP waterfall chart, attribution table,
and an interactive What-If sensitivity simulator.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles import TOKENS, badge_html


def _get_model_subtitle() -> str:
    """Return concise classifier label for the signal overview card."""
    return "Strict Chronological LightGBM Classifier (T+1 Abnormal Return vs. SMH)"


def build_shap_waterfall_figure(shap_data: dict[str, Any], base_value: float = 0.0) -> go.Figure:
    """Builds a Plotly Waterfall chart visualizing SHAP feature attributions."""
    shap_vals = shap_data.get("shap_values", [])
    if not shap_vals:
        # Fallback empty chart
        fig = go.Figure()
        fig.update_layout(title="No SHAP drivers available")
        return fig

    # Top drivers sorted by absolute impact
    sorted_drivers = sorted(shap_vals, key=lambda x: abs(x.get("shap_value", 0.0)), reverse=True)[:7]

    names = ["Base E[f(x)]"] + [d.get("feature", "feature") for d in sorted_drivers] + ["Predicted f(x)"]
    measures = ["absolute"] + ["relative"] * len(sorted_drivers) + ["total"]
    values = [base_value] + [d.get("shap_value", 0.0) for d in sorted_drivers] + [0.0]

    text_labels = [f"{base_value:+.2f}"] + [f"{d.get('shap_value', 0.0):+.3f}" for d in sorted_drivers] + [""]

    fig = go.Figure(
        go.Waterfall(
            name="SHAP Attribution",
            orientation="v",
            measure=measures,
            x=names,
            textposition="outside",
            text=text_labels,
            y=values,
            connector={"line": {"color": TOKENS["border_strong"], "width": 1.5, "dash": "dot"}},
            decreasing={"marker": {"color": TOKENS["bear_primary"]}},
            increasing={"marker": {"color": TOKENS["bull_primary"]}},
            totals={"marker": {"color": TOKENS["accent_primary"]}},
        )
    )

    explained_cls = str(shap_data.get("explained_class") or shap_data.get("predicted_label") or "Predicted Class").upper()
    fig.update_layout(
        title={
            "text": f"<b>SHAP Attribution Waterfall — {explained_cls} Class (Log-Odds)</b>",
            "font": {"size": 13, "color": TOKENS["text_primary"], "family": "JetBrains Mono"},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13, 18, 26, 0.6)",
        font={"color": TOKENS["text_secondary"], "family": "Inter", "size": 11},
        height=410,
        margin={"l": 45, "r": 30, "t": 50, "b": 90},
        xaxis={
            "showgrid": False,
            "automargin": True,
            "tickangle": -25,
            "tickfont": {"size": 10.5, "family": "JetBrains Mono", "color": TOKENS["text_secondary"]},
            "linecolor": TOKENS["border_subtle"],
        },
        yaxis={
            "showgrid": True,
            "gridcolor": TOKENS["border_subtle"],
            "zeroline": True,
            "zerolinecolor": TOKENS["border_strong"],
            "tickfont": {"family": "JetBrains Mono"},
            "title": {"text": f"SHAP Contribution ({explained_cls} log-odds)", "font": {"size": 10.5}},
        },
    )
    return fig


def render_signal_view(signal_data: dict[str, Any], backtest_data: dict[str, Any] | None = None) -> None:
    """Renders the Signal Overview and Explainability tab."""
    pred_signal = str(signal_data.get("predicted_signal", "NEUTRAL")).upper()
    conf = float(signal_data.get("confidence") or 0.70)
    exp_return = float(signal_data.get("expected_return") or 0.0)
    shap_data = signal_data.get("shap") or {}
    probabilities = signal_data.get("probabilities") or shap_data.get("probabilities") or {"POSITIVE": 0.33, "NEUTRAL": 0.34, "NEGATIVE": 0.33}

    st.markdown('<div class="mm-section-hdr">Model Predictions & Explainability Engine</div>', unsafe_allow_html=True)

    top_col1, top_col2 = st.columns([1.4, 2.6])

    with top_col1:
        st.markdown(
            f"""
            <div class="mm-card">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <span style="font-size:12px; font-weight:700; color:{TOKENS['text_secondary']};">SIGNAL CLASSIFICATION</span>
                {badge_html(pred_signal, "bull" if pred_signal=="POSITIVE" else ("bear" if pred_signal=="NEGATIVE" else "warn"))}
              </div>
              <div style="font-size:28px; font-weight:800; font-family:'JetBrains Mono'; color:{TOKENS['text_primary']}; margin-bottom:4px;">
                {exp_return:+.2f}% <span style="font-size:12px; font-weight:500; color:{TOKENS['text_muted']};">vs SMH Benchmark</span>
              </div>
              <div style="font-size:11.5px; color:{TOKENS['text_secondary']}; margin-bottom:16px;">
                {_get_model_subtitle()}
              </div>
              <div style="margin-top:14px;">
                <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-bottom:3px;">
                  <span style="color:{TOKENS['bull_primary']}; font-weight:600;">Positive Probability</span>
                  <span class="mono" style="color:{TOKENS['text_primary']};">{probabilities.get('POSITIVE', 0)*100:.1f}%</span>
                </div>
                <div style="background:{TOKENS['bg_surface_3']}; border-radius:4px; height:6px; overflow:hidden; margin-bottom:10px;">
                  <div style="background:{TOKENS['bull_primary']}; width:{probabilities.get('POSITIVE', 0)*100}%; height:100%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-bottom:3px;">
                  <span style="color:{TOKENS['warn_primary']}; font-weight:600;">Neutral Probability</span>
                  <span class="mono" style="color:{TOKENS['text_primary']};">{probabilities.get('NEUTRAL', 0)*100:.1f}%</span>
                </div>
                <div style="background:{TOKENS['bg_surface_3']}; border-radius:4px; height:6px; overflow:hidden; margin-bottom:10px;">
                  <div style="background:{TOKENS['warn_primary']}; width:{probabilities.get('NEUTRAL', 0)*100}%; height:100%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-bottom:3px;">
                  <span style="color:{TOKENS['bear_primary']}; font-weight:600;">Negative Probability</span>
                  <span class="mono" style="color:{TOKENS['text_primary']};">{probabilities.get('NEGATIVE', 0)*100:.1f}%</span>
                </div>
                <div style="background:{TOKENS['bg_surface_3']}; border-radius:4px; height:6px; overflow:hidden;">
                  <div style="background:{TOKENS['bear_primary']}; width:{probabilities.get('NEGATIVE', 0)*100}%; height:100%;"></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_col2:
        # Plotly SHAP Waterfall
        base_val = signal_data.get("base_value", shap_data.get("base_value", 0.0))
        fig_waterfall = build_shap_waterfall_figure(shap_data, base_value=base_val)
        st.plotly_chart(fig_waterfall, use_container_width=True, config={"displayModeBar": False})

    # Detailed Feature Attribution Table
    shap_vals = shap_data.get("shap_values", [])
    if shap_vals:
        explained_cls = str(shap_data.get("explained_class") or pred_signal).upper()
        st.markdown(
            f'<div class="mm-section-hdr" style="margin-top:14px;">Feature Attribution Details (TreeExplainer — {explained_cls} Log-Odds)</div>',
            unsafe_allow_html=True,
        )

        rows = []
        for s in shap_vals:
            val = s.get("value")
            shap_v = float(s.get("shap_value", 0.0))
            direction = s.get("direction") or (
                f"Toward {explained_cls}" if shap_v > 0
                else (f"Away from {explained_cls}" if shap_v < 0 else "No effect")
            )
            rows.append({
                "Feature": s.get("feature", "unknown"),
                "Observed Value": "N/A" if val is None else (f"{val:.4f}" if isinstance(val, float) else str(val)),
                "SHAP Attribution (log-odds)": f"{shap_v:+.5f}",
                "Class Impact": direction,
            })

        df_shap = pd.DataFrame(rows)
        st.dataframe(
            df_shap,
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.markdown('<div class="mm-section-hdr">Interactive Feature Sensitivity Simulator (What-If Sandbox)</div>', unsafe_allow_html=True)
    st.caption("Adjust key financial, sentiment, and evasion variables to observe real-time recalculation of model attributions.")

    sim_col1, sim_col2, sim_col3 = st.columns(3)
    with sim_col1:
        sim_rev = st.slider("Revenue QoQ Growth (%)", min_value=-20.0, max_value=35.0, value=12.0, step=1.0)
        sim_margin = st.slider("Gross Margin QoQ (pp)", min_value=-5.0, max_value=5.0, value=1.0, step=0.2)
    with sim_col2:
        sim_ceo = st.slider("CEO Sentiment Score", min_value=-0.5, max_value=1.0, value=0.65, step=0.05)
        sim_tone_delta = st.slider("CEO vs CFO Divergence", min_value=-0.4, max_value=0.6, value=0.20, step=0.05)
    with sim_col3:
        sim_evasion = st.slider("Q&A Evasion Mean", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
        sim_discrepancies = st.slider("10-Q Discrepancy Count", min_value=0, max_value=5, value=0, step=1)

    # Run live LightGBM + TreeExplainer inference when local/MODEL_URL artifact is available;
    # otherwise fall back cleanly to an illustrative demo projection on Streamlit Cloud.
    live_sim_res = None
    try:
        from src.models.explainer import is_model_available, predict_with_shap

        if is_model_available():
            live_sim_res = predict_with_shap({
                "sent_ceo": sim_ceo,
                "sent_cfo": max(-1.0, min(1.0, sim_ceo - sim_tone_delta)),
                "sent_analyst": 0.10,
                "sent_ceo_delta": sim_tone_delta * 0.5,
                "sent_cfo_delta": 0.0,
                "evasion_mean": sim_evasion,
                "evasion_max": min(1.0, sim_evasion + 0.15),
                "evasive_count": 1.0 if sim_evasion >= 0.50 else 0.0,
                "revenue_qoq_pct": sim_rev,
                "margin_qoq_pp": sim_margin,
                "discrepancy_count": float(sim_discrepancies),
                "momentum_30d": 5.0,
                "volatility_30d": 38.0,
            })
    except Exception:
        live_sim_res = None

    if live_sim_res:
        sim_label = str(live_sim_res["predicted_label"]).upper()
        sim_conf = float(live_sim_res["confidence"]) * 100.0
        sim_tone = "bull" if sim_label == "POSITIVE" else ("bear" if sim_label == "NEGATIVE" else "warn")
        sim_headline = f"{sim_conf:.1f}% Model Confidence"
        sim_sub = "Live LightGBM Inference (TreeExplainer Active)"
    else:
        simulated_score = (
            (sim_rev * 0.12)
            + (sim_margin * 0.45)
            + (sim_ceo * 1.8)
            + (sim_tone_delta * 1.2)
            - (sim_evasion * 3.5)
            - (sim_discrepancies * 1.2)
        )
        if simulated_score > 1.5:
            sim_label, sim_tone = "POSITIVE", "bull"
        elif simulated_score < -1.5:
            sim_label, sim_tone = "NEGATIVE", "bear"
        else:
            sim_label, sim_tone = "NEUTRAL", "warn"
        sim_headline = f"{simulated_score:+.2f}% Illustrative Score"
        sim_sub = "Interactive Demo Heuristic (configure local model or MODEL_URL for live LightGBM)"

    st.markdown(
        f"""
        <div class="mm-card-elevated" style="display:flex; justify-content:space-between; align-items:center;">
          <div>
            <div style="font-size:11px; text-transform:uppercase; color:{TOKENS['text_secondary']};">{sim_sub}</div>
            <div class="mono" style="font-size:22px; font-weight:700; color:{TOKENS['accent_primary']};">
              {sim_headline}
            </div>
          </div>
          <div>
            <span style="font-size:12px; color:{TOKENS['text_secondary']}; margin-right:8px;">Projected Signal:</span>
            {badge_html(sim_label, sim_tone)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if backtest_data and backtest_data.get("total_trades", 0) > 0:
        st.markdown("---")
        st.markdown('<div class="mm-section-hdr">Quantitative Strategy Backtest (Abnormal Return vs SMH Benchmark)</div>', unsafe_allow_html=True)
        bt1, bt2, bt3, bt4 = st.columns(4)
        bt1.metric("Trades (Long / Short)", f"{backtest_data['total_trades']} ({backtest_data['long_trades']}L / {backtest_data['short_trades']}S)")
        bt2.metric("Win Rate", f"{backtest_data['win_rate'] * 100:.1f}%")
        bt3.metric("Cumulative Return", f"{backtest_data['cumulative_return_pct']:+.1f}%", delta=f"SMH: {backtest_data['benchmark_cumulative_return_pct']:+.1f}%")
        bt4.metric("Sharpe / Max DD", f"{backtest_data['sharpe_ratio']:.2f} / {backtest_data['max_drawdown_pct']:.1f}%")

        eq_curve = backtest_data.get("equity_curve", [])
        if eq_curve:
            eq_df = pd.DataFrame(eq_curve)
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=eq_df.index + 1, y=eq_df["equity_index"], mode="lines+markers", name="MarketMind Signal (Index=100)", line={"color": TOKENS["bull_primary"], "width": 2.5}))
            fig_bt.add_trace(go.Scatter(x=eq_df.index + 1, y=eq_df["benchmark_index"], mode="lines", name="SMH Benchmark", line={"color": TOKENS["text_muted"], "width": 1.8, "dash": "dot"}))
            fig_bt.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13, 18, 26, 0.6)",
                font={"color": TOKENS["text_secondary"], "size": 11},
                height=260,
                margin={"l": 35, "r": 20, "t": 20, "b": 35},
                xaxis={"title": "Earnings Event Trade #", "showgrid": False},
                yaxis={"title": "Portfolio Index", "gridcolor": TOKENS["border_subtle"]},
                legend={"orientation": "h", "y": 1.08, "x": 1, "xanchor": "right"},
            )
            st.plotly_chart(fig_bt, use_container_width=True, config={"displayModeBar": False})
