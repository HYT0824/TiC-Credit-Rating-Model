import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from pathlib import Path

# ==============================================================================
# 1. PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="FINN 6220 | Single-Company Credit Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 14px 18px;
        border-radius: 10px;
    }
    .chart-caption-box {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
        color: #334155;
        margin-top: -6px;
        margin-bottom: 18px;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. LOAD DATA
# ==============================================================================
@st.cache_data
def load_credit_data():
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / 'data' / 'credit rating data.csv',
        base_dir / 'credit rating data.csv'
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            df['Date'] = pd.to_datetime(df['Date'])
            df['Quarter_End'] = pd.to_datetime(df['Quarter_End'])
            return df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
    raise FileNotFoundError("Could not find 'credit rating data.csv' in ./data/ or project root.")


df_all = load_credit_data()


# ==============================================================================
# 3. GLOBAL SIDEBAR FILTERS (SINGLE COMPANY & DATE RANGE)
# ==============================================================================
st.sidebar.header("Dashboard Filters")

tickers = sorted(df_all['Ticker'].unique().tolist())
selected_ticker = st.sidebar.selectbox(
    "Select Company (Overall Filter)",
    options=tickers,
    index=0
)

# Full historical series for the selected company (used for prior-month / prior-year lookups)
df_company_full = df_all[df_all['Ticker'] == selected_ticker].sort_values('Date').reset_index(drop=True)

min_date = df_company_full['Date'].min().date()
max_date = df_company_full['Date'].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_dt = end_dt = pd.to_datetime(date_range[0] if isinstance(date_range, tuple) else date_range)

df_filtered = df_company_full[
    (df_company_full['Date'] >= start_dt) & (df_company_full['Date'] <= end_dt)
].copy().reset_index(drop=True)

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Active Company:** {selected_ticker}\n\n"
    f"**Date Window:** {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}\n\n"
    f"**Trading Days Shown:** {len(df_filtered):,}"
)


# ==============================================================================
# 4. HEADER & SECTION 1: KPI SUMMARY CARDS (FILTERED BY COMPANY & DATE)
# ==============================================================================
st.title(f"Credit Risk & TiC Rating Dashboard — {selected_ticker}")
st.caption("FINN 6220 Structural Credit Risk Modeling | Expectation-Maximization (EM) Merton & Time-Consistent (TiC) Framework")

if df_filtered.empty:
    st.warning("No trading data available for the selected date range. Please expand your date filter.")
    st.stop()

latest = df_filtered.iloc[-1]
prior_year_date = latest['Date'] - pd.DateOffset(years=1)
prior_year_candidates = df_company_full[df_company_full['Date'] <= prior_year_date]
prior_year = prior_year_candidates.iloc[-1] if not prior_year_candidates.empty else None

if prior_year is None:
    yoy_stock_price = yoy_equity = yoy_dd = yoy_tic = "No 1Y data"
    yoy_rating = "No 1Y data"
else:
    yoy_stock_price = f"{latest['Adj_Close'] - prior_year['Adj_Close']:+.2f} vs 1Y"
    yoy_equity = f"{(latest['Equity'] - prior_year['Equity']) / 1e9:+.2f}B vs 1Y"
    yoy_dd = f"{latest['DD'] - prior_year['DD']:+.2f} vs 1Y"
    yoy_tic = f"{latest['TiC_Score'] - prior_year['TiC_Score']:+.2f} vs 1Y"
    yoy_rating = f"1Y: {prior_year['SP_Rating']} | PD {prior_year['TTC_PD']:.2%}"

st.subheader(f"1. Key Credit Risk Metrics (As of {latest['Date'].strftime('%Y-%m-%d')})")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    label="Stock Price (Adj Close)",
    value=f"${latest['Adj_Close']:,.2f}",
    delta=yoy_stock_price,
    delta_color="off"
)
k2.metric(
    label="Market Equity (E)",
    value=f"${latest['Equity'] / 1e9:,.2f}B",
    delta=yoy_equity,
    delta_color="off"
)
k3.metric(
    label="Distance-to-Default (DD)",
    value=f"{latest['DD']:.2f}",
    delta=yoy_dd,
    delta_color="off"
)
k4.metric(
    label="TiC Score (100 × TiC)",
    value=f"{latest['TiC_Score']:.2f}",
    delta=yoy_tic,
    delta_color="off"
)
k5.metric(
    label="S&P TTC Rating & PD",
    value=f"{latest['SP_Rating']}",
    delta=yoy_rating,
    delta_color="off"
)
st.caption("Metric tags compare against the closest available trading date on or before the same date last year.")

st.markdown("""
<div class="chart-caption-box">
<strong>Section 1 Explanation & Data Sources:</strong> Displays the point-in-time snapshot on the end date of your selected filter window.
<strong>Stock Price</strong> and <strong>Market Equity</strong> are derived from Yahoo Finance daily adjusted closing prices and shares outstanding;
<strong>DD</strong> and <strong>EDF (PIT PD)</strong> are solved via the Expectation-Maximization (EM) Merton model;
<strong>TiC Score</strong> and <strong>S&P Through-the-Cycle (TTC) Rating & PD</strong> are mapped from structural asset volatility and leverage cushion.
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ==============================================================================
# 5. SECTION 2 & SECTION 3 (FULL-WIDTH CHARTS IN INDIVIDUAL ROWS)
# ==============================================================================
col_sec2, col_sec3 = st.container(), st.container()

# ------------------------------------------------------------------------------
# SECTION 2: STOCK PRICE HISTORY VS. 5-YEAR TREASURY RATE (LINE CHART)
# ------------------------------------------------------------------------------
with col_sec2:
    st.subheader("2. Stock Price History vs. 5-Year Treasury Rate")
    fig_price_rate = make_subplots(specs=[[{"secondary_y": True}]])

    fig_price_rate.add_trace(
        go.Scatter(
            x=df_filtered['Date'],
            y=df_filtered['Adj_Close'],
            mode='lines',
            name='Adj Close Price ($)',
            line=dict(color='#1d4ed8', width=2.3)
        ),
        secondary_y=False
    )

    fig_price_rate.add_trace(
        go.Scatter(
            x=df_filtered['Date'],
            y=df_filtered['r'] * 100.0,
            mode='lines',
            name='5-Year Treasury Rate (%)',
            line=dict(color='#dc2626', width=1.8, dash='dot')
        ),
        secondary_y=True
    )

    fig_price_rate.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10),
        height=390
    )
    fig_price_rate.update_yaxes(title_text="Adjusted Stock Price ($)", secondary_y=False)
    fig_price_rate.update_yaxes(title_text="5-Year Treasury Yield (%)", secondary_y=True)
    st.plotly_chart(fig_price_rate, use_container_width=True)

    st.markdown("""
    <div class="chart-caption-box">
    <strong>Chart 2 Explanation & Data Sources:</strong> Compares daily equity market performance against the risk-free discount rate used in the Black-Scholes-Merton (BSM) asset valuation equation.<br>
    • <em>Data Sources:</em> Daily Adjusted Close stock prices from <strong>Yahoo Finance</strong>; Daily 5-Year Treasury Constant Maturity Rate (<code>DGS5</code>) from <strong>FRED (Federal Reserve Bank of St. Louis)</strong>.
    </div>
    """, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# SECTION 3: ASSET & DEBT COMPARISON VS. SAME TIME PREVIOUS QUARTER / YEAR
# ------------------------------------------------------------------------------
with col_sec3:
    st.subheader("3. Asset & Debt Comparison (Current vs. Prior Period)")
    compare_basis = st.radio(
        "Select Comparison Benchmark:",
        options=["Same Time Previous Quarter (1Q Ago)", "Same Time Previous Year (1Y Ago)"],
        horizontal=True
    )

    offset = pd.DateOffset(months=3) if "Quarter" in compare_basis else pd.DateOffset(years=1)
    target_prior_date = latest['Date'] - offset

    # Find closest trading date in the full company history on or before target_prior_date
    prior_candidates = df_company_full[df_company_full['Date'] <= target_prior_date]

    if prior_candidates.empty:
        # Fallback to earliest available trading date if the target date predates the dataset
        prior_row = df_company_full.iloc[0]
        prior_label = f"Earliest Available ({prior_row['Date'].strftime('%Y-%m-%d')})"
    else:
        prior_row = prior_candidates.iloc[-1]
        period_tag = "1Q Prior" if "Quarter" in compare_basis else "1Y Prior"
        prior_label = f"{period_tag} ({prior_row['Date'].strftime('%Y-%m-%d')})"

    current_label = f"Selected Date ({latest['Date'].strftime('%Y-%m-%d')})"

    asset_chart, debt_chart = st.columns(2)
    with asset_chart:
        st.markdown("#### Market Value of Assets (A)")
        fig_assets = go.Figure(go.Bar(
            x=[prior_label, current_label],
            y=[prior_row['Asset_Value'] / 1e9, latest['Asset_Value'] / 1e9],
            text=[f"${prior_row['Asset_Value'] / 1e9:,.1f}B", f"${latest['Asset_Value'] / 1e9:,.1f}B"],
            textposition='auto',
            marker_color=['#94a3b8', '#0f172a']
        ))
        fig_assets.update_layout(
            yaxis_title="USD ($ Billions)",
            margin=dict(l=10, r=10, t=20, b=10),
            height=345
        )
        st.plotly_chart(fig_assets, use_container_width=True)

    with debt_chart:
        st.markdown("#### Default Debt Barrier (D)")
        fig_debt = go.Figure(go.Bar(
            x=[prior_label, current_label],
            y=[prior_row['D'] / 1e9, latest['D'] / 1e9],
            text=[f"${prior_row['D'] / 1e9:,.1f}B", f"${latest['D'] / 1e9:,.1f}B"],
            textposition='auto',
            marker_color=['#94a3b8', '#0f172a']
        ))
        fig_debt.update_layout(
            yaxis_title="USD ($ Billions)",
            margin=dict(l=10, r=10, t=20, b=10),
            height=345
        )
        st.plotly_chart(fig_debt, use_container_width=True)

    st.markdown("""
    <div class="chart-caption-box">
    <strong>Chart 3 Explanation & Data Sources:</strong> Side-by-side bar charts compare <strong>Market Value of Assets (A)</strong> and quarterly <strong>Default Barrier (D)</strong> on the selected end date against the same date 1 quarter or 1 year prior (falling back to earliest available date if outside the available history).<br>
    • <em>Data Sources:</em> Quarterly Short-Term & Long-Term Debt from <strong>Yahoo Finance Balance Sheet</strong>; Daily Asset Value derived via the <strong>EM Algorithm</strong>.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")


# ==============================================================================
# 6. SECTION 4 & SECTION 5 (FULL-WIDTH CHARTS IN INDIVIDUAL ROWS)
# ==============================================================================
col_sec4, col_sec5 = st.container(), st.container()

# ------------------------------------------------------------------------------
# SECTION 4: DD HISTORY WITH CORRESPONDING EDF (LINE CHART)
# ------------------------------------------------------------------------------
with col_sec4:
    st.subheader("4. Distance-to-Default (DD) History & Corresponding EDF")
    fig_dd_edf = make_subplots(specs=[[{"secondary_y": True}]])

    fig_dd_edf.add_trace(
        go.Scatter(
            x=df_filtered['Date'],
            y=df_filtered['DD'],
            mode='lines',
            name='Distance-to-Default (DD)',
            line=dict(color='#0284c7', width=2.3)
        ),
        secondary_y=False
    )

    fig_dd_edf.add_trace(
        go.Scatter(
            x=df_filtered['Date'],
            y=df_filtered['EDF_PIT_PD'] * 100.0,
            mode='lines',
            name='EDF / PIT PD (%)',
            line=dict(color='#7c3aed', width=2.0, dash='dash')
        ),
        secondary_y=True
    )

    fig_dd_edf.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10),
        height=390
    )
    fig_dd_edf.update_yaxes(title_text="Distance-to-Default (Std Devs)", secondary_y=False)
    fig_dd_edf.update_yaxes(title_text="EDF / PIT PD (%)", secondary_y=True)
    st.plotly_chart(fig_dd_edf, use_container_width=True)

    st.markdown("""
    <div class="chart-caption-box">
    <strong>Chart 4 Explanation & Data Sources:</strong> Tracks daily <strong>Distance-to-Default (DD)</strong> alongside its corresponding Point-in-Time <strong>Expected Default Frequency (EDF = Φ(-DD))</strong>. As DD rises, default probability falls inversely; because DD incorporates historical asset drift (η<sub>A</sub>), it reacts rapidly to stock market rallies and sell-offs.<br>
    • <em>Data Sources:</em> Computed from EM-estimated Asset Value (A<sub>t</sub>), Asset Volatility (σ<sub>A</sub>), Asset Drift (η<sub>A</sub>), and 3-year horizon (T = 3).
    </div>
    """, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# SECTION 5: TiC HISTORY ALONG WITH CORRESPONDING RATING (LINE CHART)
# ------------------------------------------------------------------------------
with col_sec5:
    st.subheader("5. TiC History & Corresponding S&P Rating")

    # Identify dates where S&P Rating transitions so annotations stay clean and readable
    df_filtered['Rating_Change'] = df_filtered['SP_Rating'] != df_filtered['SP_Rating'].shift(1)
    rating_markers = df_filtered[df_filtered['Rating_Change'] | (df_filtered.index == len(df_filtered) - 1)]

    fig_tic = go.Figure()

    fig_tic.add_trace(
        go.Scatter(
            x=df_filtered['Date'],
            y=df_filtered['TiC_Score'],
            mode='lines',
            name='TiC Score (100 × TiC)',
            line=dict(color='#d97706', width=2.5),
            customdata=df_filtered[['SP_Rating', 'TTC_PD', 'TiC']],
            hovertemplate=(
                "<b>Date:</b> %{x|%Y-%m-%d}<br>"
                "<b>TiC Score:</b> %{y:.2f} (Raw TiC: %{customdata[2]:.5f})<br>"
                "<b>S&P Rating:</b> %{customdata[0]}<br>"
                "<b>S&P TTC PD:</b> %{customdata[1]:.2%}<extra></extra>"
            )
        )
    )

    fig_tic.add_trace(
        go.Scatter(
            x=rating_markers['Date'],
            y=rating_markers['TiC_Score'],
            mode='markers+text',
            name='S&P Rating Regime',
            text=rating_markers['SP_Rating'],
            textposition='top center',
            marker=dict(color='#b45309', size=9, symbol='diamond'),
            showlegend=True
        )
    )

    fig_tic.update_layout(
        yaxis_title="TiC Score (100 × TiC)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10),
        height=390
    )
    st.plotly_chart(fig_tic, use_container_width=True)

    st.markdown("""
    <div class="chart-caption-box">
    <strong>Chart 5 Explanation & Data Sources:</strong> Plots Professor Yimin Yang’s drift-free <strong>Time-Consistent (TiC) Score</strong> over time with diamond markers showing the mapped <strong>S&P Through-the-Cycle (TTC) Rating</strong> regime (hover over any date to inspect exact Rating and TTC PD). Unlike PIT EDF, TiC strips out noisy asset drift to provide a stable institutional credit grade.<br>
    • <em>Data Sources:</em> Structural TiC formula (σ<sub>A</sub><sup>2</sup> / ln<sup>2</sup>(A<sub>t</sub>/D<sub>t</sub>)) mapped via the <strong>FINN 6220 S&P TiC Calibration Table</strong>.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")


# ==============================================================================
# 7. COLLECTED & MODELED DATA TABLE (SINGLE COMPANY)
# ==============================================================================
with st.expander(f"📋 View Filtered Dataset for {selected_ticker} ({len(df_filtered):,} Trading Days)", expanded=False):
    display_cols = [
        'Date', 'Ticker', 'Adj_Close', 'Shares_Outstanding', 'r', 'Quarter_End', 'D',
        'Equity', 'Asset_Value', 'Stock_Volatility', 'Asset_Volatility', 'Return_on_Asset',
        'DD', 'EDF_PIT_PD', 'TiC', 'TiC_Score', 'TTC_PD', 'SP_Rating'
    ]
    st.dataframe(df_filtered[display_cols], use_container_width=True, height=350)
    st.download_button(
        label=f"⬇️ Download {selected_ticker} Data (.CSV)",
        data=df_filtered[display_cols].to_csv(index=False).encode('utf-8'),
        file_name=f"{selected_ticker}_credit_risk_{start_dt.strftime('%Y%m%d')}_{end_dt.strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )


# ==============================================================================
# 8. VARIABLE DEFINITIONS & DATA SOURCES REFERENCE (BOTTOM SECTION)
# ==============================================================================
st.header("Variable Definitions & Data Sources")

var_table = pd.DataFrame([
    {
        "Variable / Metric": "Adj_Close (Stock Price)",
        "Symbol": "P_t",
        "Formula / Definition": "Daily closing stock price adjusted for dividends and stock splits.",
        "Data Source": "Yahoo Finance (Historical Data)"
    },
    {
        "Variable / Metric": "Shares Outstanding",
        "Symbol": "N_shares",
        "Formula / Definition": "Total common shares outstanding used to compute daily market capitalization.",
        "Data Source": "Yahoo Finance (Key Statistics)"
    },
    {
        "Variable / Metric": "Risk-Free Interest Rate",
        "Symbol": "r_t",
        "Formula / Definition": "5-Year U.S. Treasury Constant Maturity Yield (converted from % to decimal).",
        "Data Source": "FRED St. Louis Fed (Series: DGS5)"
    },
    {
        "Variable / Metric": "Default Barrier (Debt)",
        "Symbol": "D_t",
        "Formula / Definition": "Quarterly default point: Short-Term Debt + 0.5 × Long-Term Debt (or Total Debt if components unavailable).",
        "Data Source": "Yahoo Finance (Quarterly Balance Sheet)"
    },
    {
        "Variable / Metric": "Market Value of Equity",
        "Symbol": "E_t",
        "Formula / Definition": "E_t = Adj_Close_t × Shares_Outstanding",
        "Data Source": "Derived (Market Input)"
    },
    {
        "Variable / Metric": "Market Value of Assets",
        "Symbol": "A_t",
        "Formula / Definition": "Unobserved daily firm asset value solved iteratively via Black-Scholes-Merton call option pricing in the EM E-Step.",
        "Data Source": "Derived (EM Algorithm E-Step)"
    },
    {
        "Variable / Metric": "Asset Volatility",
        "Symbol": "σ_A",
        "Formula / Definition": "Annualized standard deviation of daily log asset returns ln(A_t / A_{t-1}) × √250, updated until convergence.",
        "Data Source": "Derived (EM Algorithm M-Step)"
    },
    {
        "Variable / Metric": "Return on Asset (Drift)",
        "Symbol": "η_A",
        "Formula / Definition": "Annualized expected asset growth rate: mean(ln(A_t / A_{t-1})) × 250 + 0.5 × σ_A².",
        "Data Source": "Derived (EM Algorithm M-Step)"
    },
    {
        "Variable / Metric": "Distance-to-Default",
        "Symbol": "DD",
        "Formula / Definition": "DD = [ln(A_t / D_t) + (η_A − 0.5 × σ_A²) × T] / (σ_A × √T), with T = 3.0 years.",
        "Data Source": "Derived (KMV-Merton Model)"
    },
    {
        "Variable / Metric": "Expected Default Frequency (PIT PD)",
        "Symbol": "EDF / PIT PD",
        "Formula / Definition": "Point-in-Time 3-year default probability assuming normal asset returns: EDF = Φ(−DD).",
        "Data Source": "Derived (KMV-Merton Model)"
    },
    {
        "Variable / Metric": "Time-Consistent Metric & Score",
        "Symbol": "TiC / TiC Score",
        "Formula / Definition": "Drift-neutral structural risk ratio: TiC = σ_A² / ln²(A_t / D_t); TiC Score = 100 × TiC.",
        "Data Source": "Derived (Prof. Yimin Yang TiC Model)"
    },
    {
        "Variable / Metric": "S&P Through-the-Cycle Rating & PD",
        "Symbol": "SP_Rating / TTC_PD",
        "Formula / Definition": "Agency-equivalent TTC credit grade (AA+ to D) and calibrated TTC PD mapped from TiC.",
        "Data Source": "FINN 6220 S&P TiC Mapping Table"
    }
])

st.table(var_table)