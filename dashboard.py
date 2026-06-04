"""
Financial Econometrics – HW4 Dashboard
Modelling and Forecasting Realized Variance
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HW4 – Realized Variance",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global style ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  html, body, [class*="css"] { font-family: Georgia, serif; }
  h1 { font-size: 1.6rem; font-weight: 700; }
  h2 { font-size: 1.2rem; font-weight: 600; }
  .metric-card {
    background: #f8f9fa; border-radius: 6px;
    padding: 14px 18px; text-align: center;
  }
  .metric-label { font-size: 0.78rem; color: #666; margin-bottom: 4px; }
  .metric-value { font-size: 1.5rem; font-weight: 700; color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

PLOTLY_FONT = dict(family="Georgia, serif", size=12)
MODEL_COLORS = {
    "Random Walk":    "#BDC3C7",
    "AR(1)":          "#85C1E9",
    "HAR":            "#2980B9",
    "ElasticNet":     "#F39C12",
    "Random Forest":  "#27AE60",
    "XGBoost":        "#E74C3C",
    "Grad. Boosting": "#8E44AD",
}
MODEL_ORDER = ["Random Walk","AR(1)","HAR","ElasticNet","Random Forest","XGBoost","Grad. Boosting"]

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    q5   = pd.read_csv("q5_har_parameters.csv")
    q678 = pd.read_csv("q678_forecast_metrics.csv")
    rmse = pd.read_csv("q10_rmse_summary.csv", index_col=0)
    mfe  = pd.read_csv("q10_mfe_summary.csv",  index_col=0)

    # Granger causality hardcoded results
    gc = pd.DataFrame([
        {"Group":"Financials","Direction":"JPM → GS", "F_L1":327.4,"F_L2":97.8, "p_L2":0.000,"Sig":"***"},
        {"Group":"Financials","Direction":"GS → JPM", "F_L1":66.6, "F_L2":17.0, "p_L2":0.000,"Sig":"***"},
        {"Group":"Financials","Direction":"JPM → AXP","F_L1":275.9,"F_L2":79.4, "p_L2":0.000,"Sig":"***"},
        {"Group":"Financials","Direction":"AXP → JPM","F_L1":269.4,"F_L2":83.3, "p_L2":0.000,"Sig":"***"},
        {"Group":"Financials","Direction":"GS → AXP", "F_L1":146.2,"F_L2":46.1, "p_L2":0.000,"Sig":"***"},
        {"Group":"Financials","Direction":"AXP → GS", "F_L1":289.7,"F_L2":85.4, "p_L2":0.000,"Sig":"***"},
        {"Group":"Technology","Direction":"AAPL → MSFT","F_L1":84.5,"F_L2":28.4,"p_L2":0.000,"Sig":"***"},
        {"Group":"Technology","Direction":"MSFT → AAPL","F_L1":37.7,"F_L2":9.8, "p_L2":0.000,"Sig":"***"},
        {"Group":"Technology","Direction":"AAPL → CSCO","F_L1":189.5,"F_L2":70.0,"p_L2":0.000,"Sig":"***"},
        {"Group":"Technology","Direction":"CSCO → AAPL","F_L1":105.7,"F_L2":28.7,"p_L2":0.000,"Sig":"***"},
        {"Group":"Technology","Direction":"MSFT → CSCO","F_L1":163.3,"F_L2":56.4,"p_L2":0.000,"Sig":"***"},
        {"Group":"Technology","Direction":"CSCO → MSFT","F_L1":173.4,"F_L2":47.5,"p_L2":0.000,"Sig":"***"},
        {"Group":"Pharma",    "Direction":"JNJ → MRK",  "F_L1":143.6,"F_L2":55.1,"p_L2":0.000,"Sig":"***"},
        {"Group":"Pharma",    "Direction":"MRK → JNJ",  "F_L1":163.9,"F_L2":50.6,"p_L2":0.000,"Sig":"***"},
        {"Group":"Pharma",    "Direction":"JNJ → AMGN", "F_L1":272.5,"F_L2":87.9,"p_L2":0.000,"Sig":"***"},
        {"Group":"Pharma",    "Direction":"AMGN → JNJ", "F_L1":168.6,"F_L2":50.5,"p_L2":0.000,"Sig":"***"},
        {"Group":"Pharma",    "Direction":"MRK → AMGN", "F_L1":228.0,"F_L2":72.0,"p_L2":0.000,"Sig":"***"},
        {"Group":"Pharma",    "Direction":"AMGN → MRK", "F_L1":150.0,"F_L2":48.0,"p_L2":0.000,"Sig":"***"},
    ])

    var = pd.DataFrame([
        {"Group":"Financials","Ticker":"JPM","AR1":0.555,"HAR":0.512,"RW":0.581,"VAR3":0.521,"vs_HAR_pct":1.76},
        {"Group":"Financials","Ticker":"GS", "AR1":0.530,"HAR":0.494,"RW":0.562,"VAR3":0.496,"vs_HAR_pct":0.46},
        {"Group":"Financials","Ticker":"AXP","AR1":0.588,"HAR":0.537,"RW":0.614,"VAR3":0.553,"vs_HAR_pct":3.15},
        {"Group":"Technology","Ticker":"AAPL","AR1":0.614,"HAR":0.574,"RW":0.646,"VAR3":0.589,"vs_HAR_pct":2.56},
        {"Group":"Technology","Ticker":"MSFT","AR1":0.556,"HAR":0.523,"RW":0.593,"VAR3":0.529,"vs_HAR_pct":1.10},
        {"Group":"Technology","Ticker":"CSCO","AR1":0.528,"HAR":0.490,"RW":0.554,"VAR3":0.498,"vs_HAR_pct":1.51},
        {"Group":"Pharma",    "Ticker":"JNJ", "AR1":0.568,"HAR":0.529,"RW":0.613,"VAR3":0.535,"vs_HAR_pct":1.10},
        {"Group":"Pharma",    "Ticker":"MRK", "AR1":0.562,"HAR":0.521,"RW":0.603,"VAR3":0.533,"vs_HAR_pct":2.40},
        {"Group":"Pharma",    "Ticker":"AMGN","AR1":0.550,"HAR":0.520,"RW":0.597,"VAR3":0.525,"vs_HAR_pct":0.95},
    ])

    return q5, q678, rmse, mfe, gc, var

q5, q678, rmse_df, mfe_df, gc_df, var_df = load_data()

# ── Sidebar navigation ────────────────────────────────────────────────────────
PAGES = [
    "Overview",
    "HAR Model (Q5)",
    "Forecasting: HAR vs AR(1) vs RW (Q6-Q8)",
    "ML vs Linear (Q9-Q10)",
    "Granger Causality and VAR (Q11-Q12)",
]
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<small>Financial Econometrics HW4<br>Yingzhou Fang, Ke Chen,<br>Satya Anirudh Pachipulusu</small>",
    unsafe_allow_html=True,
)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.title("Modelling and Forecasting Realized Variance")
    st.markdown("**Dow Jones Index constituents  |  1998-2017  |  5-minute intraday data**")
    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val in zip(
        [c1,c2,c3,c4,c5],
        ["Stocks","Trading Days","HAR Mean R²","Best Forecaster","HAR avg RMSFE"],
        ["30","~5,040","0.662","HAR","0.519"],
    ):
        col.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Project Structure")
    steps = {
        "Q1 — Data Construction": "5-minute RV from 1-minute intraday OHLCV; 78 intraday returns per day.",
        "Q2-Q3 — Descriptive Analysis": "Raw RV is heavily right-skewed. Log-transform (lnRV) produces near-symmetric series.",
        "Q4 — Stationarity": "ADF tests confirm all 30 lnRV series are stationary (unit root rejected, p < 0.01).",
        "Q5 — HAR Estimation": "Full-sample OLS. Mean R² = 0.662. Persistence sum β₁+β₂+β₃ ≈ 0.938 across all stocks.",
        "Q6-Q8 — Benchmark Forecasting": "Rolling OOS (last 50%). HAR RMSFE = 0.519, beats AR(1) by 7.1% and RW by 12.5%.",
        "Q9 — ML Models": "ElasticNet, Random Forest, XGBoost, Gradient Boosting. None beats HAR on average.",
        "Q10 — Model Comparison": "HAR wins 28/29 stocks. ElasticNet ties on GS, wins JPM by 0.00013.",
        "Q11 — Granger Causality": "All 18 directed pairs in Financials, Technology, Pharma are significant (p < 0.001).",
        "Q12 — VAR Forecasting": "VAR(3) beats AR(1) but not HAR for any of the 9 Granger-causal pairs.",
    }
    for k, v in steps.items():
        with st.expander(k):
            st.write(v)

    st.markdown("---")
    st.subheader("Cross-Stock Average RMSFE: All Models")
    avg_rmse = rmse_df.mean()
    fig = go.Figure(go.Bar(
        x=MODEL_ORDER,
        y=[avg_rmse[m] for m in MODEL_ORDER],
        marker_color=[MODEL_COLORS[m] for m in MODEL_ORDER],
        text=[f"{avg_rmse[m]:.4f}" for m in MODEL_ORDER],
        textposition="outside",
    ))
    har_val = avg_rmse["HAR"]
    fig.add_hline(y=har_val, line_dash="dash", line_color="black",
                  annotation_text=f"HAR = {har_val:.5f}", annotation_position="top right")
    fig.update_layout(
        font=PLOTLY_FONT, yaxis_title="RMSE (lnRV, 1-day ahead)",
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(range=[0.48, 0.65], gridcolor="#eee"),
        showlegend=False, height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 2: HAR MODEL
# ════════════════════════════════════════════════════════════════════════════
elif page == "HAR Model (Q5)":
    st.title("HAR Model Estimation (Q5)")
    st.markdown("Full-sample OLS estimation of lnRVt = β₀ + β₁ lnRVt-1 + β₂ ȳ⁽⁵⁾t-1 + β₃ ȳ⁽²²⁾t-1 + εt")
    st.markdown("---")

    # Summary metrics
    c1,c2,c3,c4,c5 = st.columns(5)
    for col, lbl, v in zip(
        [c1,c2,c3,c4,c5],
        ["Mean β₀","Mean β₁ (Daily)","Mean β₂ (Weekly)","Mean β₃ (Monthly)","Mean R²"],
        [f"{q5.beta0.mean():.3f}",f"{q5.beta1.mean():.3f}",
         f"{q5.beta2.mean():.3f}",f"{q5.beta3.mean():.3f}",f"{q5.R2.mean():.3f}"],
    ):
        col.markdown(f'<div class="metric-card"><div class="metric-label">{lbl}</div>'
                     f'<div class="metric-value">{v}</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Interactive stock detail
    st.subheader("Individual Stock — HAR Coefficients and Significance")
    ticker = st.selectbox("Select stock", sorted(q5["Ticker"].tolist()))
    row = q5[q5["Ticker"] == ticker].iloc[0]

    coef_labels = ["β₀ (Intercept)","β₁ (Daily)","β₂ (Weekly)","β₃ (Monthly)"]
    betas  = [row.beta0, row.beta1, row.beta2, row.beta3]
    ses    = [row.se0,   row.se1,   row.se2,   row.se3]
    tstats = [row.t0,    row.t1,    row.t2,    row.t3]
    colors = ["#2980B9" if abs(t) > 1.96 else "#E74C3C" for t in tstats]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=coef_labels, y=betas,
        error_y=dict(type="data", array=[1.96*s for s in ses], visible=True),
        marker_color=colors,
        text=[f"t={t:.2f}" for t in tstats], textposition="outside",
    ))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(
        title=f"{ticker}  —  HAR coefficients (blue = significant at 5%, red = not)",
        font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#eee"), height=380,
    )
    c1, c2 = st.columns([2, 1])
    c1.plotly_chart(fig, use_container_width=True)
    c2.markdown(f"""
    **{ticker} HAR Summary**

    | Param | Estimate | t-stat |
    |-------|----------|--------|
    | β₀ | {row.beta0:.4f} | {row.t0:.2f} |
    | β₁ | {row.beta1:.4f} | {row.t1:.2f} |
    | β₂ | {row.beta2:.4f} | {row.t2:.2f} |
    | β₃ | {row.beta3:.4f} | {row.t3:.2f} |

    **R² = {row.R2:.4f}**  
    **N = {int(row.n_obs):,} days**

    Persistence sum:  
    β₁+β₂+β₃ = {row.beta1+row.beta2+row.beta3:.4f}
    """)

    st.markdown("---")
    st.subheader("All Stocks — Coefficient and R² Overview")

    coef_choice = st.radio(
        "Coefficient to display",
        ["β₁ (Daily)", "β₂ (Weekly)", "β₃ (Monthly)", "R²"],
        horizontal=True,
    )
    col_map = {"β₁ (Daily)":"beta1","β₂ (Weekly)":"beta2","β₃ (Monthly)":"beta3","R²":"R2"}
    col = col_map[coef_choice]
    mean_val = q5[col].mean()

    fig2 = go.Figure(go.Bar(
        x=q5["Ticker"], y=q5[col],
        marker_color=["#2980B9" if v >= mean_val else "#E74C3C" for v in q5[col]],
        hovertemplate="%{x}: %{y:.4f}<extra></extra>",
    ))
    fig2.add_hline(y=mean_val, line_dash="dot", line_color="navy",
                   annotation_text=f"mean={mean_val:.3f}", annotation_position="top right")
    fig2.update_layout(
        font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#eee"), height=360,
        xaxis=dict(tickangle=-60),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 3: FORECASTING Q6-Q8
# ════════════════════════════════════════════════════════════════════════════
elif page == "Forecasting: HAR vs AR(1) vs RW (Q6-Q8)":
    st.title("Out-of-Sample Forecasting: HAR vs AR(1) vs Random Walk (Q6-Q8)")
    st.markdown("Rolling 1-day-ahead forecasts on the last 50% of each stock's sample (~2,400 obs).")
    st.markdown("---")

    # Summary metrics
    c1,c2,c3 = st.columns(3)
    for col,m,rmsfe,mfe in zip(
        [c1,c2,c3],
        ["HAR","AR(1)","Random Walk"],
        [q678.RMSFE_HAR.mean(), q678.RMSFE_AR1.mean(), q678.RMSFE_RW.mean()],
        [q678.MFE_HAR.mean(),   q678.MFE_AR1.mean(),   q678.MFE_RW.mean()],
    ):
        col.markdown(
            f'<div class="metric-card"><div class="metric-label">{m}</div>'
            f'<div class="metric-value">{rmsfe:.4f}</div>'
            f'<div style="font-size:0.75rem;color:#666">MFE = {mfe:+.4f}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Interactive per-stock view
    st.subheader("Per-Stock RMSFE and MFE")
    ticker2 = st.selectbox("Select stock", sorted(q678["Ticker"].tolist()), key="q678_ticker")
    row2 = q678[q678["Ticker"] == ticker2].iloc[0]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("RMSFE","MFE (bias)"))
    models3 = ["HAR","AR(1)","Random Walk"]
    rmsfe_vals = [row2.RMSFE_HAR, row2.RMSFE_AR1, row2.RMSFE_RW]
    mfe_vals   = [row2.MFE_HAR,   row2.MFE_AR1,   row2.MFE_RW]
    colors3 = [MODEL_COLORS["HAR"], MODEL_COLORS["AR(1)"], MODEL_COLORS["Random Walk"]]

    fig.add_trace(go.Bar(x=models3, y=rmsfe_vals, marker_color=colors3,
                         text=[f"{v:.4f}" for v in rmsfe_vals], textposition="outside",
                         showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=models3, y=mfe_vals, marker_color=colors3,
                         text=[f"{v:+.4f}" for v in mfe_vals], textposition="outside",
                         showlegend=False), row=1, col=2)
    fig.add_hline(y=0, line_color="black", line_width=1, row=1, col=2)
    fig.update_layout(font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
                      height=360, title_text=f"{ticker2} — Forecast Metrics")
    fig.update_yaxes(gridcolor="#eee")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("All Stocks — RMSFE Comparison")

    # Grouped bar: all stocks, 3 models — interactive hover
    fig2 = go.Figure()
    for m, col_name, color in [
        ("HAR","RMSFE_HAR",MODEL_COLORS["HAR"]),
        ("AR(1)","RMSFE_AR1",MODEL_COLORS["AR(1)"]),
        ("Random Walk","RMSFE_RW",MODEL_COLORS["Random Walk"]),
    ]:
        fig2.add_trace(go.Bar(
            name=m, x=q678["Ticker"], y=q678[col_name],
            marker_color=color,
            hovertemplate=f"{m}: %{{y:.4f}}<extra></extra>",
        ))
    fig2.update_layout(
        barmode="group", font=PLOTLY_FONT,
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(title="RMSFE", gridcolor="#eee", range=[0.44, 0.72]),
        xaxis=dict(tickangle=-60), height=400, legend=dict(orientation="h"),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 4: ML VS LINEAR
# ════════════════════════════════════════════════════════════════════════════
elif page == "ML vs Linear (Q9-Q10)":
    st.title("ML vs Linear Models (Q9-Q10)")
    st.markdown("29 DJI stocks (DOW excluded). Rolling OOS forecasts, horizon = 1 day.")
    st.markdown("---")

    # Average RMSE summary
    avg_rmse = rmse_df.mean()[MODEL_ORDER]
    har_avg  = avg_rmse["HAR"]

    st.subheader("Cross-Stock Average RMSE")
    c1, c2 = st.columns([3, 1])
    fig = go.Figure(go.Bar(
        x=MODEL_ORDER, y=[avg_rmse[m] for m in MODEL_ORDER],
        marker_color=[MODEL_COLORS[m] for m in MODEL_ORDER],
        text=[f"{avg_rmse[m]:.4f}" for m in MODEL_ORDER],
        textposition="outside",
        hovertemplate="%{x}: %{y:.5f}<extra></extra>",
    ))
    fig.add_hline(y=har_avg, line_dash="dash", line_color="black",
                  annotation_text=f"HAR = {har_avg:.5f}")
    fig.update_layout(font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
                      yaxis=dict(range=[0.48, 0.64], gridcolor="#eee"), height=360,
                      showlegend=False)
    c1.plotly_chart(fig, use_container_width=True)

    summary_rows = []
    for m in MODEL_ORDER:
        diff = (avg_rmse[m] - har_avg) / har_avg * 100
        summary_rows.append({"Model": m, "Avg RMSE": f"{avg_rmse[m]:.5f}", "vs HAR": f"{diff:+.2f}%"})
    c2.dataframe(pd.DataFrame(summary_rows).set_index("Model"), height=280)

    st.markdown("---")

    # Interactive per-stock RMSE selector
    st.subheader("Per-Stock RMSE — Select Stock")
    ticker3 = st.selectbox("Stock", sorted(rmse_df.index.tolist()), key="ml_ticker")
    row3 = rmse_df.loc[ticker3]
    best = row3[MODEL_ORDER].idxmin()

    fig2 = go.Figure(go.Bar(
        x=MODEL_ORDER,
        y=[row3[m] for m in MODEL_ORDER],
        marker_color=["#2ecc71" if m == best else MODEL_COLORS[m] for m in MODEL_ORDER],
        text=[f"{row3[m]:.4f}" for m in MODEL_ORDER],
        textposition="outside",
        hovertemplate="%{x}: %{y:.5f}<extra></extra>",
    ))
    fig2.update_layout(
        title=f"{ticker3} — RMSE by Model  (green = best)",
        font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#eee"), height=360, showlegend=False,
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("RMSE Heatmap: All Stocks and Models (relative to HAR)")
    st.caption("Each cell shows (model RMSE - HAR RMSE) / HAR RMSE. Green = better than HAR.")

    rel = rmse_df[MODEL_ORDER].div(rmse_df["HAR"], axis=0).subtract(1)
    fig3 = go.Figure(go.Heatmap(
        z=rel.values,
        x=MODEL_ORDER,
        y=rel.index.tolist(),
        colorscale="RdYlGn_r",
        zmin=-0.005, zmax=0.16,
        hovertemplate="Stock: %{y}<br>Model: %{x}<br>Δ vs HAR: %{z:.3%}<extra></extra>",
        colorbar=dict(title="Δ vs HAR"),
    ))
    # Annotate HAR and ElasticNet columns with actual RMSE
    for col_i, col_name in enumerate(MODEL_ORDER):
        if col_name in ["HAR","ElasticNet"]:
            for row_i, ticker_name in enumerate(rel.index):
                fig3.add_annotation(
                    x=col_name, y=ticker_name,
                    text=f"{rmse_df.loc[ticker_name, col_name]:.4f}",
                    showarrow=False, font=dict(size=7.5, color="black"),
                )
    fig3.update_layout(
        font=PLOTLY_FONT, height=780,
        xaxis=dict(side="bottom"), yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig3, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 5: GRANGER + VAR
# ════════════════════════════════════════════════════════════════════════════
elif page == "Granger Causality and VAR (Q11-Q12)":
    st.title("Granger Causality and VAR Forecasting (Q11-Q12)")
    st.markdown("Three sector groups: Financials (JPM, GS, AXP), Technology (AAPL, MSFT, CSCO), Pharma (JNJ, MRK, AMGN).")
    st.markdown("---")

    st.subheader("Q11 — Granger Causality F-Statistics")
    group_filter = st.radio("Group", ["All","Financials","Technology","Pharma"], horizontal=True)
    gc_show = gc_df if group_filter == "All" else gc_df[gc_df["Group"] == group_filter]

    # F-stat at lag 1 as a bubble chart
    fig = go.Figure()
    group_colors = {"Financials":"#2980B9","Technology":"#27AE60","Pharma":"#E74C3C"}
    for grp, sub in gc_show.groupby("Group"):
        fig.add_trace(go.Bar(
            name=grp, x=sub["Direction"], y=sub["F_L1"],
            marker_color=group_colors[grp],
            hovertemplate="<b>%{x}</b><br>F(L=1): %{y:.1f}<br>p < 0.001 ***<extra></extra>",
        ))
    fig.update_layout(
        font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(title="F-statistic at lag 1", gridcolor="#eee"),
        xaxis=dict(tickangle=-40), height=420,
        legend=dict(orientation="h"), barmode="group",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Direction table
    st.caption("All 18 directed pairs reject H₀ at the 1% level across lags 1, 2, and 5.")
    display_gc = gc_show[["Group","Direction","F_L1","F_L2","F_L5","p_L2","Sig"]].copy()
    display_gc.columns = ["Group","Direction","F (lag 1)","F (lag 2)","F (lag 5)","p (lag 2)","Sig"]
    st.dataframe(display_gc.reset_index(drop=True), height=min(50+30*len(display_gc), 580), use_container_width=True)

    st.markdown("---")
    st.subheader("Q12 — VAR(3) vs Univariate Models: Out-of-Sample RMSE")
    st.markdown("Does Granger causality translate into forecasting gains? VAR(3) vs HAR, AR(1), Random Walk.")

    group_filter2 = st.radio("Group", ["All","Financials","Technology","Pharma"],
                              horizontal=True, key="var_group")
    var_show = var_df if group_filter2 == "All" else var_df[var_df["Group"] == group_filter2]

    fig2 = go.Figure()
    for model, col, color in [
        ("AR(1)","AR1","#85C1E9"),
        ("HAR","HAR","#2980B9"),
        ("Random Walk","RW","#BDC3C7"),
        ("VAR(3)","VAR3","#E74C3C"),
    ]:
        fig2.add_trace(go.Bar(
            name=model, x=var_show["Ticker"], y=var_show[col],
            marker_color=color,
            hovertemplate=f"{model}: %{{y:.3f}}<extra></extra>",
        ))
    fig2.update_layout(
        barmode="group", font=PLOTLY_FONT,
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(title="RMSE", gridcolor="#eee", range=[0.44, 0.67]),
        height=400, legend=dict(orientation="h"),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # VAR vs HAR delta
    fig3 = go.Figure(go.Bar(
        x=var_show["Ticker"],
        y=var_show["vs_HAR_pct"],
        marker_color=["#E74C3C" if v > 0 else "#27AE60" for v in var_show["vs_HAR_pct"]],
        text=[f"+{v:.2f}%" for v in var_show["vs_HAR_pct"]],
        textposition="outside",
        hovertemplate="%{x}: VAR is %{y:.2f}% worse than HAR<extra></extra>",
    ))
    fig3.add_hline(y=0, line_color="black", line_width=1)
    fig3.update_layout(
        title="VAR(3) RMSE relative to HAR — positive = VAR is worse",
        font=PLOTLY_FONT, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(title="% above HAR RMSE", gridcolor="#eee"), height=320,
        showlegend=False,
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("VAR(3) does not beat HAR for any of the 9 stocks. Statistical significance in-sample does not guarantee out-of-sample forecasting gains.")
