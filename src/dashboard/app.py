"""
Quantitative Risk Dashboard
ZeTheta Algorithms - Enterprise Risk Monitoring Platform
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.var_engine import VaREngine, generate_sample_portfolio, load_prices_from_yahoo
from engine.greeks import GreeksEngine
from engine.stress import StressTestEngine
from alerts.manager import AlertManager, AlertSeverity

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Quant Risk Dashboard | ZeTheta",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

.main { background: #0a0e1a; }
.block-container { padding: 1rem 2rem; max-width: 100%; }

/* Header */
.dash-header {
    background: linear-gradient(135deg, #0d1226 0%, #111827 50%, #0d1226 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px 24px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.dash-title {
    font-size: 22px;
    font-weight: 700;
    color: #e2f0ff;
    letter-spacing: -0.5px;
    margin: 0;
}
.dash-subtitle {
    font-size: 11px;
    color: #4a7ab5;
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin: 0;
}
.live-badge {
    background: #00ff88;
    color: #000;
    font-size: 10px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 1px;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
}

/* Metric Cards */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #0f1a2e 100%);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #1e90ff, #00c8ff);
}
.metric-card.danger::before { background: linear-gradient(90deg, #ff4444, #ff6b6b); }
.metric-card.warning::before { background: linear-gradient(90deg, #ff9500, #ffb800); }
.metric-card.safe::before { background: linear-gradient(90deg, #00c853, #00ff88); }

.metric-label {
    font-size: 10px;
    color: #4a7ab5;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 4px;
}
.metric-value {
    font-size: 26px;
    font-weight: 700;
    color: #e2f0ff;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.1;
}
.metric-delta {
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 4px;
}
.delta-up { color: #ff4444; }
.delta-down { color: #00c853; }
.metric-limit {
    font-size: 10px;
    color: #4a7ab5;
    margin-top: 4px;
}

/* Alert Cards */
.alert-critical {
    background: linear-gradient(135deg, #1a0505, #200a0a);
    border-left: 3px solid #ff0000;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
}
.alert-high {
    background: linear-gradient(135deg, #1a0d00, #200f00);
    border-left: 3px solid #ff6b00;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
}
.alert-medium {
    background: linear-gradient(135deg, #1a1500, #201b00);
    border-left: 3px solid #ffb800;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
}
.alert-message {
    font-size: 13px;
    color: #e2f0ff;
    font-weight: 500;
}
.alert-time {
    font-size: 10px;
    color: #4a7ab5;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 4px;
}

/* Section Headers */
.section-header {
    font-size: 13px;
    font-weight: 600;
    color: #4a7ab5;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-family: 'JetBrains Mono', monospace;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #080c18 !important;
    border-right: 1px solid #1e3a5f;
}
section[data-testid="stSidebar"] * {
    color: #a0b8d0 !important;
}

/* Plotly dark theme override */
.js-plotly-plot .plotly .main-svg {
    background: transparent !important;
}

/* VaR limit bar */
.limit-bar-container {
    background: #1a2340;
    border-radius: 4px;
    height: 6px;
    margin-top: 8px;
    overflow: hidden;
}
.limit-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.5s ease;
}
</style>
""", unsafe_allow_html=True)

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(10,14,26,0.8)',
        font=dict(family='JetBrains Mono, monospace', color='#a0b8d0', size=11),
        xaxis=dict(gridcolor='#1a2340', linecolor='#1e3a5f', zerolinecolor='#1e3a5f'),
        yaxis=dict(gridcolor='#1a2340', linecolor='#1e3a5f', zerolinecolor='#1e3a5f'),
        margin=dict(l=50, r=20, t=40, b=40),
    )
)


# ─────────────────────────────────────────────────────────────────────────────
# DATA / STATE LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner="📡 Loading market data...")
def load_data():
    portfolio = generate_sample_portfolio()
    tickers = portfolio['instrument_id'].tolist()
    try:
        prices = load_prices_from_yahoo(tickers, period='1y')
        # keep only tickers that loaded successfully
        valid = [t for t in tickers if t in prices.columns]
        portfolio_valid = portfolio[portfolio['instrument_id'].isin(valid)].copy()
        # Update current prices from Yahoo
        for t in valid:
            portfolio_valid.loc[portfolio_valid['instrument_id'] == t, 'current_price'] = float(prices[t].iloc[-1])
        return portfolio_valid, prices[valid]
    except Exception:
        # Fallback: generate synthetic prices
        dates = pd.date_range(end=datetime.now(), periods=252)
        prices = pd.DataFrame(index=dates)
        for _, row in portfolio.iterrows():
            ticker = row['instrument_id']
            daily_ret = np.random.normal(0.0003, 0.015, 252)
            prices[ticker] = row['current_price'] * np.cumprod(1 + daily_ret)
        return portfolio, prices


def generate_pnl_history(portfolio, prices):
    """Generate daily P&L history."""
    returns = prices.pct_change().dropna()
    total_value = (portfolio['quantity'] * portfolio['current_price']).sum()
    weights = {}
    for _, row in portfolio.iterrows():
        if row['instrument_id'] in returns.columns:
            weights[row['instrument_id']] = (row['quantity'] * row['current_price']) / total_value
    port_returns = pd.Series(0.0, index=returns.index)
    for ticker, weight in weights.items():
        port_returns += weight * returns[ticker]
    pnl = port_returns * total_value
    cumulative_pnl = pnl.cumsum()
    return pnl, cumulative_pnl


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("### 📊 Risk Dashboard")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ["🏠 Executive Summary", "📈 Risk Metrics", "🎭 Greeks", "💥 Stress Tests", "🚨 Alerts", "📋 Positions"],
            label_visibility='collapsed'
        )

        st.markdown("---")
        st.markdown("**⚙️ Settings**")

        confidence = st.select_slider(
            "VaR Confidence",
            options=[90, 91, 92, 93, 94, 95, 96, 97, 98, 99],
            value=95,
            format_func=lambda x: f"{x}%"
        )

        var_method = st.selectbox(
            "VaR Method",
            ["historical", "parametric", "monte_carlo"],
            format_func=lambda x: {'historical': '📜 Historical', 'parametric': '📐 Parametric', 'monte_carlo': '🎲 Monte Carlo'}[x]
        )

        horizon = st.selectbox("Horizon", [1, 5, 10], format_func=lambda x: f"{x}D")

        st.markdown("---")
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.markdown("---")
        st.markdown(
            "<div style='font-size:10px;color:#2a4a6b;text-align:center;font-family:monospace;'>ZeTheta Algorithms<br>Risk Management Platform<br>v1.0.0</div>",
            unsafe_allow_html=True
        )

    return page, confidence / 100, var_method, horizon


# ─────────────────────────────────────────────────────────────────────────────
# METRIC CARD HELPER
# ─────────────────────────────────────────────────────────────────────────────
def metric_card(label, value, delta=None, limit=None, limit_pct=None, card_class=""):
    delta_html = ""
    if delta is not None:
        is_bad = (isinstance(delta, str) and delta.startswith('+')) or (isinstance(delta, (int, float)) and delta > 0)
        cls = "delta-up" if is_bad else "delta-down"
        delta_html = f'<div class="metric-delta {cls}">{delta}</div>'

    limit_html = ""
    if limit is not None:
        bar_pct = min(limit_pct or 0, 100)
        bar_color = "#ff4444" if bar_pct >= 100 else "#ffb800" if bar_pct >= 80 else "#00c853"
        limit_html = f"""
        <div class="metric-limit">Limit: {limit} | Used: {bar_pct:.0f}%</div>
        <div class="limit-bar-container">
            <div class="limit-bar-fill" style="width:{bar_pct}%;background:{bar_color};"></div>
        </div>
        """

    st.markdown(f"""
    <div class="metric-card {card_class}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
        {limit_html}
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
def page_executive_summary(portfolio, prices, confidence, var_method, horizon):
    st.markdown('<div class="section-header">📊 Key Risk Indicators</div>', unsafe_allow_html=True)

    engine = VaREngine(portfolio, prices)

    # Calculate VaR
    if var_method == 'historical':
        var_result = engine.calculate_historical_var(confidence, horizon)
    elif var_method == 'parametric':
        var_result = engine.calculate_parametric_var(confidence, horizon)
    else:
        var_result = engine.calculate_monte_carlo_var(confidence, horizon)

    var_abs = var_result['var_absolute']
    es_abs = var_result['expected_shortfall']
    port_val = var_result['portfolio_value']
    var_limit = 1_000_000
    var_pct_used = (var_abs / var_limit) * 100

    pnl_series, cum_pnl = generate_pnl_history(portfolio, prices)
    today_pnl = float(pnl_series.iloc[-1])
    peak_value = port_val + abs(cum_pnl.min())
    max_dd = (cum_pnl.min() / port_val) * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        card_cls = "danger" if var_pct_used >= 100 else "warning" if var_pct_used >= 80 else "safe"
        metric_card(
            f"{int(confidence*100)}% {horizon}D VaR ({var_method[:4].title()})",
            f"${var_abs/1e6:.2f}M",
            delta=f"+{(var_abs/var_limit - 1)*100:.1f}% over limit" if var_abs > var_limit else f"{var_pct_used:.0f}% of limit",
            limit=f"$1.0M",
            limit_pct=var_pct_used,
            card_class=card_cls
        )
    with c2:
        metric_card("Expected Shortfall (CVaR)", f"${es_abs/1e6:.2f}M",
                    delta=f"ES/VaR ratio: {es_abs/var_abs:.2f}x" if var_abs > 0 else "N/A")
    with c3:
        metric_card("Portfolio Value", f"${port_val/1e6:.2f}M")
    with c4:
        pnl_sign = "+" if today_pnl >= 0 else ""
        card_cls2 = "safe" if today_pnl >= 0 else "danger"
        metric_card("Today's P&L", f"{pnl_sign}${today_pnl/1e3:.1f}K",
                    delta=f"{pnl_sign}{today_pnl/port_val*100:.2f}%",
                    card_class=card_cls2)
    with c5:
        metric_card("Max Drawdown (1Y)", f"{max_dd:.1f}%",
                    card_class="warning" if abs(max_dd) > 5 else "safe")

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown('<div class="section-header">📈 Cumulative P&L (1 Year)</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cum_pnl.index, y=cum_pnl.values,
            fill='tozeroy',
            fillcolor='rgba(30,144,255,0.08)',
            line=dict(color='#1e90ff', width=2),
            name='Cumulative P&L',
            hovertemplate='%{x|%b %d}<br>$%{y:,.0f}<extra></extra>'
        ))
        fig.add_hline(y=0, line_dash='dot', line_color='#4a7ab5', line_width=1)
        fig.update_layout(
            **PLOTLY_TEMPLATE['layout'],
            height=280,
            showlegend=False,
            xaxis_title=None,
            yaxis_title="P&L ($)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">🥧 Portfolio Composition</div>', unsafe_allow_html=True)
        portfolio['position_value'] = portfolio['quantity'] * portfolio['current_price']
        sector_grouped = portfolio.groupby('sector')['position_value'].sum().reset_index()

        fig2 = go.Figure(go.Pie(
            labels=sector_grouped['sector'],
            values=sector_grouped['position_value'],
            hole=0.55,
            marker=dict(colors=['#1e90ff','#00c8ff','#00ff88','#ffb800','#ff6b00','#ff4444','#a855f7','#ec4899']),
            textfont=dict(family='JetBrains Mono', size=10),
            hovertemplate='%{label}<br>$%{value:,.0f}<br>%{percent}<extra></extra>'
        ))
        fig2.update_layout(
            **PLOTLY_TEMPLATE['layout'],
            height=280,
            showlegend=True,
            legend=dict(font=dict(size=9), orientation='v', x=1.02, y=0.5)
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Daily Returns Distribution
    st.markdown('<div class="section-header">📊 Daily Returns Distribution</div>', unsafe_allow_html=True)
    port_returns = pd.Series(0.0, index=prices.pct_change().dropna().index)
    total_val = (portfolio['quantity'] * portfolio['current_price']).sum()
    for _, row in portfolio.iterrows():
        if row['instrument_id'] in prices.columns:
            w = (row['quantity'] * row['current_price']) / total_val
            port_returns += w * prices[row['instrument_id']].pct_change()
    port_returns = port_returns.dropna()

    fig3 = go.Figure()
    fig3.add_trace(go.Histogram(
        x=port_returns * 100,
        nbinsx=60,
        marker_color='#1e90ff',
        opacity=0.7,
        name='Returns',
        hovertemplate='Return: %{x:.2f}%<br>Count: %{y}<extra></extra>'
    ))
    # Add VaR line
    var_pct = -var_result['var_percent'] * 100
    fig3.add_vline(x=var_pct, line_dash='dash', line_color='#ff4444',
                   annotation_text=f"VaR ({int(confidence*100)}%)", annotation_font_color='#ff4444')
    fig3.update_layout(
        **PLOTLY_TEMPLATE['layout'],
        height=220,
        xaxis_title="Daily Return (%)",
        yaxis_title="Frequency",
        showlegend=False,
        bargap=0.05
    )
    st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: RISK METRICS
# ─────────────────────────────────────────────────────────────────────────────
def page_risk_metrics(portfolio, prices, confidence, var_method, horizon):
    st.markdown('<div class="section-header">📐 VaR Comparison Across Methods</div>', unsafe_allow_html=True)

    engine = VaREngine(portfolio, prices)
    methods = {
        'Historical': engine.calculate_historical_var(confidence, horizon),
        'Parametric': engine.calculate_parametric_var(confidence, horizon),
        'Monte Carlo': engine.calculate_monte_carlo_var(confidence, horizon),
    }

    cols = st.columns(3)
    for i, (meth, res) in enumerate(methods.items()):
        with cols[i]:
            metric_card(
                f"{meth} VaR ({int(confidence*100)}%)",
                f"${res['var_absolute']/1e3:.0f}K",
                delta=f"ES: ${res['expected_shortfall']/1e3:.0f}K"
            )

    # VaR trending over rolling windows
    st.markdown('<div class="section-header">📈 Rolling 30-Day VaR Trending</div>', unsafe_allow_html=True)
    returns = prices.pct_change().dropna()
    total_val = (portfolio['quantity'] * portfolio['current_price']).sum()
    weights = {}
    for _, row in portfolio.iterrows():
        if row['instrument_id'] in returns.columns:
            weights[row['instrument_id']] = (row['quantity'] * row['current_price']) / total_val
    port_returns = pd.Series(0.0, index=returns.index)
    for t, w in weights.items():
        port_returns += w * returns[t]

    rolling_var = []
    for i in range(30, len(port_returns)):
        window = port_returns.iloc[i-30:i]
        v = abs(np.percentile(window, (1 - confidence) * 100)) * total_val
        rolling_var.append({'date': port_returns.index[i], 'var': v})
    rolling_df = pd.DataFrame(rolling_var)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rolling_df['date'], y=rolling_df['var'],
        mode='lines', name=f'{int(confidence*100)}% VaR',
        line=dict(color='#1e90ff', width=2),
        fill='tozeroy', fillcolor='rgba(30,144,255,0.05)'
    ))
    fig.add_hline(y=1_000_000, line_dash='dash', line_color='#ff4444',
                  annotation_text="VaR Limit $1M", annotation_font_color='#ff4444')
    fig.update_layout(**PLOTLY_TEMPLATE['layout'], height=320, yaxis_title="VaR ($)")
    st.plotly_chart(fig, use_container_width=True)

    # Component VaR
    st.markdown('<div class="section-header">🧩 Component VaR Attribution</div>', unsafe_allow_html=True)
    comp_var = engine.calculate_component_var(confidence)
    comp_var = comp_var.sort_values('component_var', ascending=True)

    fig2 = go.Figure(go.Bar(
        x=comp_var['component_var'],
        y=comp_var['instrument_id'],
        orientation='h',
        marker_color=['#ff4444' if v > 0 else '#00c853' for v in comp_var['component_var']],
        text=[f"${v/1e3:.0f}K ({p:.1f}%)" for v, p in zip(comp_var['component_var'], comp_var['component_var_percent'])],
        textposition='outside',
        textfont=dict(size=10)
    ))
    fig2.update_layout(**PLOTLY_TEMPLATE['layout'], height=300, xaxis_title="Component VaR ($)")
    st.plotly_chart(fig2, use_container_width=True)

    # VaR Backtesting
    st.markdown('<div class="section-header">🔍 VaR Backtesting (Rolling)</div>', unsafe_allow_html=True)
    var_series = rolling_df.set_index('date')['var'] / total_val
    actual_returns = port_returns.loc[var_series.index]

    if len(var_series) > 10 and len(actual_returns) > 10:
        bt = engine.backtest_var(var_series, actual_returns, confidence)
        zone_color = {'Green': '#00c853', 'Yellow': '#ffb800', 'Red': '#ff4444'}.get(bt['zone'], '#fff')
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Total Days Tested", str(bt['total_days']))
        with c2: metric_card("VaR Violations", str(bt['violations']))
        with c3: metric_card("Violation Rate", f"{bt['violation_rate']*100:.1f}%",
                             delta=f"Expected: {bt['expected_rate']*100:.1f}%")
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Basel Zone</div>
                <div class="metric-value" style="color:{zone_color};">{bt['zone']}</div>
                <div class="metric-delta">{'✓ Pass' if bt['pass'] else '✗ Fail'}</div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: GREEKS
# ─────────────────────────────────────────────────────────────────────────────
def page_greeks():
    st.markdown('<div class="section-header">🎭 Options Greeks Dashboard</div>', unsafe_allow_html=True)

    engine = GreeksEngine(risk_free_rate=0.05)
    positions, market_data = engine.generate_sample_options_portfolio()
    portfolio_greeks = engine.calculate_portfolio_greeks(positions, market_data)

    c1, c2, c3, c4, c5 = st.columns(5)
    greeks_display = [
        ("Portfolio Delta", "delta", "$", "Direction risk"),
        ("Portfolio Gamma", "gamma", "", "Convexity risk"),
        ("Portfolio Vega ($)", "vega", "$", "Vol sensitivity"),
        ("Portfolio Theta ($/day)", "theta", "$", "Time decay"),
        ("Portfolio Rho ($)", "rho", "$", "Rate sensitivity"),
    ]
    for col, (label, key, prefix, desc) in zip([c1, c2, c3, c4, c5], greeks_display):
        val = portfolio_greeks.get(key, 0)
        with col:
            metric_card(label, f"{prefix}{val:.2f}" if prefix else f"{val:.4f}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📊 Greeks by Position</div>', unsafe_allow_html=True)

    rows = []
    for _, pos in positions.iterrows():
        mkt = market_data[market_data['instrument_id'] == pos['instrument_id']]
        if len(mkt) == 0:
            continue
        spot = mkt.iloc[0]['spot_price']
        vol = mkt.iloc[0]['volatility']
        expiry_date = pd.to_datetime(pos['expiry'])
        tte = max((expiry_date - pd.Timestamp.now()).days / 365, 0.01)
        greeks = engine.calculate_black_scholes_greeks(spot, pos['strike'], tte, vol, pos['option_type'])
        rows.append({
            'Instrument': pos['instrument_id'],
            'Type': pos['option_type'].upper(),
            'Strike': f"${pos['strike']:.0f}",
            'Spot': f"${spot:.0f}",
            'Qty': pos['quantity'],
            'Price': f"${greeks['price']:.2f}",
            'Delta': f"{greeks['delta']:.3f}",
            'Gamma': f"{greeks['gamma']:.4f}",
            'Vega ($)': f"${greeks['vega']:.2f}",
            'Theta ($/day)': f"${greeks['theta']:.2f}",
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Greek surface: Delta vs Spot
    st.markdown('<div class="section-header">🌊 Delta Sensitivity to Spot Price</div>', unsafe_allow_html=True)
    spot_range = np.linspace(150, 550, 100)
    delta_call = [engine.calculate_black_scholes_greeks(s, 400, 0.5, 0.20, 'call')['delta'] for s in spot_range]
    delta_put = [engine.calculate_black_scholes_greeks(s, 400, 0.5, 0.20, 'put')['delta'] for s in spot_range]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=spot_range, y=delta_call, name='Call Delta', line=dict(color='#00c8ff', width=2)))
    fig.add_trace(go.Scatter(x=spot_range, y=delta_put, name='Put Delta', line=dict(color='#ff6b6b', width=2)))
    fig.add_vline(x=400, line_dash='dash', line_color='#4a7ab5', annotation_text='Strike $400')
    fig.update_layout(**PLOTLY_TEMPLATE['layout'], height=280, xaxis_title='Spot Price', yaxis_title='Delta')
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: STRESS TESTS
# ─────────────────────────────────────────────────────────────────────────────
def page_stress_tests(portfolio):
    st.markdown('<div class="section-header">💥 Stress Test Scenarios</div>', unsafe_allow_html=True)

    engine = StressTestEngine(portfolio)
    results_df = engine.run_all_scenarios()

    # Summary bar chart
    fig = go.Figure(go.Bar(
        x=results_df['pnl_impact'] / 1e3,
        y=results_df['scenario'],
        orientation='h',
        marker=dict(
            color=results_df['pnl_impact'],
            colorscale=[[0, '#ff2222'], [0.5, '#ffb800'], [1, '#00c853']],
        ),
        text=[f"${v/1e3:.0f}K ({p:.1f}%)" for v, p in zip(results_df['pnl_impact'], results_df['pnl_percent'])],
        textposition='outside',
        textfont=dict(size=9)
    ))
    fig.update_layout(**PLOTLY_TEMPLATE['layout'], height=420, xaxis_title="P&L Impact ($K)")
    st.plotly_chart(fig, use_container_width=True)

    # Detailed scenario drill-down
    st.markdown('<div class="section-header">🔍 Scenario Detail</div>', unsafe_allow_html=True)
    selected = st.selectbox("Select scenario to drill down:", list(StressTestEngine.SCENARIOS.keys()))

    if selected:
        result = engine.run_scenario(selected)
        desc = StressTestEngine.SCENARIOS[selected].get('description', '')

        col1, col2, col3, col4 = st.columns(4)
        with col1: metric_card("Base Portfolio", f"${result['base_value']/1e6:.2f}M")
        with col2: metric_card("Stressed Portfolio", f"${result['stressed_value']/1e6:.2f}M")
        with col3:
            pnl = result['pnl_impact']
            metric_card("P&L Impact", f"${pnl/1e3:.0f}K",
                        delta=f"{result['pnl_percent']:.1f}%",
                        card_class="danger" if pnl < 0 else "safe")
        with col4:
            metric_card("Worst Position",
                        result['worst_position']['instrument_id'],
                        delta=f"${result['worst_position']['pnl']/1e3:.0f}K")

        st.markdown(f"<i style='color:#4a7ab5;font-size:12px;'>📌 {desc}</i>", unsafe_allow_html=True)

        # Position-level impact
        pos_pnl = result['position_pnl'].sort_values('pnl')
        fig2 = go.Figure(go.Bar(
            x=pos_pnl['instrument_id'],
            y=pos_pnl['pnl'] / 1e3,
            marker_color=['#ff4444' if v < 0 else '#00c853' for v in pos_pnl['pnl']],
            text=[f"${v/1e3:.1f}K" for v in pos_pnl['pnl']],
            textposition='outside'
        ))
        fig2.update_layout(**PLOTLY_TEMPLATE['layout'], height=260, yaxis_title="P&L ($K)",
                           xaxis_title="Position")
        st.plotly_chart(fig2, use_container_width=True)

    # Reverse stress test
    st.markdown('<div class="section-header">🔄 Reverse Stress Test</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        target_loss = st.number_input("Target Loss ($)", value=100_000, step=10_000, min_value=10_000)
        risk_factor = st.selectbox("Risk Factor", ['equity', 'rates', 'credit_spread', 'volatility'])

    if st.button("🔍 Run Reverse Stress Test", use_container_width=True):
        rst = engine.reverse_stress_test(target_loss, risk_factor)
        with col_b:
            st.markdown(f"""
            <div class="metric-card warning">
                <div class="metric-label">Required {risk_factor.upper()} Shock</div>
                <div class="metric-value">{rst['shock_percent']:.1f}%</div>
                <div class="metric-delta">Actual loss: ${abs(rst['actual_loss'])/1e3:.0f}K</div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ALERTS
# ─────────────────────────────────────────────────────────────────────────────
def page_alerts(portfolio):
    st.markdown('<div class="section-header">🚨 Alert Management Center</div>', unsafe_allow_html=True)

    if 'alert_manager' not in st.session_state:
        am = AlertManager()
        am.generate_demo_alerts('PF001')
        # Generate dynamic alerts from real data
        total_val = (portfolio['quantity'] * portfolio['current_price']).sum()
        portfolio['position_value'] = portfolio['quantity'] * portfolio['current_price']
        conc_alerts = am.check_concentration('PF001', portfolio, total_val)
        st.session_state.alert_manager = am

    am = st.session_state.alert_manager
    active = am.get_active_alerts()

    # Summary counts
    critical_count = sum(1 for a in active if a.severity == AlertSeverity.CRITICAL)
    high_count = sum(1 for a in active if a.severity == AlertSeverity.HIGH)
    medium_count = sum(1 for a in active if a.severity == AlertSeverity.MEDIUM)

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Active Alerts", str(len(active)), card_class="danger" if active else "safe")
    with c2: metric_card("Critical", str(critical_count), card_class="danger" if critical_count else "safe")
    with c3: metric_card("High", str(high_count), card_class="warning" if high_count else "safe")
    with c4: metric_card("Medium", str(medium_count))

    st.markdown("<br>", unsafe_allow_html=True)

    if not active:
        st.success("✅ No active alerts - All risk metrics within limits")
        return

    severity_labels = {
        AlertSeverity.CRITICAL: 'alert-critical',
        AlertSeverity.HIGH: 'alert-high',
        AlertSeverity.MEDIUM: 'alert-medium',
    }

    for alert in active:
        css_class = severity_labels.get(alert.severity, 'alert-medium')
        col_msg, col_btn = st.columns([4, 1])
        with col_msg:
            time_str = alert.created_at.strftime("%H:%M:%S")
            st.markdown(f"""
            <div class="{css_class}">
                <div class="alert-message">{alert.message}</div>
                <div class="alert-time">ID: {alert.alert_id} | Type: {alert.alert_type} | {time_str}</div>
            </div>
            """, unsafe_allow_html=True)
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("✓ Ack", key=f"ack_{alert.alert_id}"):
                am.acknowledge(alert.alert_id, "Risk Manager")
                st.rerun()
            if st.button("✗ Resolve", key=f"res_{alert.alert_id}"):
                am.resolve(alert.alert_id)
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: POSITIONS
# ─────────────────────────────────────────────────────────────────────────────
def page_positions(portfolio, prices):
    st.markdown('<div class="section-header">📋 Position Detail</div>', unsafe_allow_html=True)

    portfolio_display = portfolio.copy()
    portfolio_display['position_value'] = portfolio_display['quantity'] * portfolio_display['current_price']
    total_val = portfolio_display['position_value'].sum()
    portfolio_display['weight_%'] = (portfolio_display['position_value'] / total_val * 100).round(2)

    # 1-day return for each position
    returns = prices.pct_change().dropna()
    portfolio_display['1D_return_%'] = portfolio_display['instrument_id'].apply(
        lambda t: round(float(returns[t].iloc[-1]) * 100, 2) if t in returns.columns else 0.0
    )
    portfolio_display['1D_pnl'] = (portfolio_display['1D_return_%'] / 100 * portfolio_display['position_value']).round(0)

    # Summary
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Total Positions", str(len(portfolio_display)))
    with c2: metric_card("Total Portfolio Value", f"${total_val/1e6:.2f}M")
    with c3:
        total_pnl = portfolio_display['1D_pnl'].sum()
        metric_card("Today's Total P&L", f"${total_pnl/1e3:.1f}K",
                    card_class="safe" if total_pnl >= 0 else "danger")

    st.markdown("<br>", unsafe_allow_html=True)

    # Position table
    display_cols = ['instrument_id', 'sector', 'quantity', 'current_price', 'position_value', 'weight_%', '1D_return_%', '1D_pnl']
    display_df = portfolio_display[display_cols].rename(columns={
        'instrument_id': 'Ticker', 'sector': 'Sector', 'quantity': 'Qty',
        'current_price': 'Price ($)', 'position_value': 'Mkt Value ($)',
        'weight_%': 'Weight %', '1D_return_%': '1D Ret %', '1D_pnl': '1D P&L ($)'
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Treemap
    st.markdown('<div class="section-header">🗺️ Portfolio Treemap</div>', unsafe_allow_html=True)
    portfolio_display['pnl_color'] = portfolio_display['1D_return_%']
    fig = px.treemap(
        portfolio_display,
        path=['sector', 'instrument_id'],
        values='position_value',
        color='1D_return_%',
        color_continuous_scale=['#ff2222', '#111827', '#00c853'],
        color_continuous_midpoint=0,
        custom_data=['weight_%', '1D_return_%', 'quantity']
    )
    fig.update_traces(
        texttemplate='<b>%{label}</b><br>%{customdata[1]:.2f}%',
        hovertemplate='<b>%{label}</b><br>Value: $%{value:,.0f}<br>Weight: %{customdata[0]:.1f}%<br>1D Ret: %{customdata[1]:.2f}%<extra></extra>'
    )
    fig.update_layout(**PLOTLY_TEMPLATE['layout'], height=400, coloraxis_colorbar=dict(title="1D Ret %"))
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # Header
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    st.markdown(f"""
    <div class="dash-header">
        <div>
            <p class="dash-subtitle">ZeTheta Algorithms · Quantitative Risk Platform</p>
            <h1 class="dash-title">📊 Enterprise Risk Dashboard</h1>
        </div>
        <div style="text-align:right;">
            <span class="live-badge">● LIVE</span>
            <p style="color:#2a4a6b;font-size:10px;font-family:monospace;margin-top:6px;">{now}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Load data & sidebar
    portfolio, prices = load_data()
    page, confidence, var_method, horizon = render_sidebar()

    # Route to page
    if "Executive" in page:
        page_executive_summary(portfolio, prices, confidence, var_method, horizon)
    elif "Risk Metrics" in page:
        page_risk_metrics(portfolio, prices, confidence, var_method, horizon)
    elif "Greeks" in page:
        page_greeks()
    elif "Stress" in page:
        page_stress_tests(portfolio)
    elif "Alerts" in page:
        page_alerts(portfolio)
    elif "Positions" in page:
        page_positions(portfolio, prices)


if __name__ == '__main__':
    main()
