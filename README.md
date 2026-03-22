# 📊 Quantitative Risk Dashboard
### ZeTheta Algorithms — Enterprise Risk Monitoring Platform

> **Project by ZeTheta Algorithms Private Limited**  
> Build a production-grade quantitative risk dashboard in 15 days.

---

## 🚀 What This Project Does

A **live, interactive risk dashboard** that calculates and visualizes:

| Feature | Details |
|---|---|
| **VaR Calculation** | Historical, Parametric, Monte Carlo methods |
| **Expected Shortfall (CVaR)** | Tail risk beyond VaR |
| **Component VaR** | Risk attribution by position |
| **Greeks Engine** | Delta, Gamma, Vega, Theta, Rho (Black-Scholes) |
| **Stress Testing** | 10+ historical/hypothetical scenarios |
| **Reverse Stress Test** | Find shock that causes target loss |
| **Alert System** | Threshold-based + anomaly detection |
| **Live Dashboard** | Streamlit + Plotly, dark theme, real-time updates |

---

## 📁 Project Structure

```
risk_dashboard/
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── src/
    ├── engine/
    │   ├── var_engine.py         # VaR (Historical/Parametric/Monte Carlo)
    │   ├── greeks.py             # Black-Scholes Greeks Engine
    │   └── stress.py             # Stress Testing Engine
    ├── alerts/
    │   └── manager.py            # Alert Management System
    └── dashboard/
        └── app.py                # Main Streamlit Dashboard
```

---

## 🛠️ STEP-BY-STEP SETUP

### Step 1: Install Python 3.10+
Download from https://python.org/downloads

Verify:
```bash
python --version   # Should show 3.10 or higher
```

---

### Step 2: Create a Virtual Environment
```bash
# Navigate to project folder
cd risk_dashboard

# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

---

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` — Dashboard framework
- `plotly` — Interactive charts
- `pandas`, `numpy` — Data manipulation
- `scipy` — Statistical calculations
- `scikit-learn` — Machine learning (anomaly detection)
- `yfinance` — Real market data from Yahoo Finance

---

### Step 4: Run the Dashboard
```bash
cd src/dashboard
streamlit run app.py
```

The dashboard opens at: **http://localhost:8501**

---

## 📊 Dashboard Pages Explained

### 🏠 Executive Summary
- Portfolio value, VaR, Expected Shortfall at a glance
- Cumulative P&L chart (1 year)
- Portfolio sector composition (pie chart)
- Daily returns distribution with VaR line

### 📈 Risk Metrics
- VaR comparison across all three methods
- Rolling 30-day VaR trending with limit line
- Component VaR attribution (which positions drive risk)
- Basel backtesting (Green/Yellow/Red zone)

### 🎭 Greeks
- Portfolio-level Delta, Gamma, Vega, Theta, Rho
- Position-level Greeks table
- Delta sensitivity surface plot

### 💥 Stress Tests
- All 10 predefined scenarios (2008 Crisis, COVID, Rate Shock, etc.)
- Drill-down into any scenario for position-level P&L
- Reverse stress testing: "How big does the shock need to be to lose $X?"

### 🚨 Alerts
- Active alerts with severity levels (Critical/High/Medium)
- Acknowledge and resolve alerts
- VaR breach, concentration, drawdown, anomaly alerts

### 📋 Positions
- Full position table with live 1-day returns
- Portfolio treemap (color = today's return)

---

## ⚙️ Customizing the Portfolio

Edit `src/engine/var_engine.py` in the `generate_sample_portfolio()` function:

```python
def generate_sample_portfolio() -> pd.DataFrame:
    return pd.DataFrame([
        {'instrument_id': 'AAPL', 'quantity': 500,  'current_price': 185.50,
         'instrument_type': 'equity', 'sector': 'Technology'},
        # Add your own positions here:
        {'instrument_id': 'TSLA', 'quantity': 200,  'current_price': 250.00,
         'instrument_type': 'equity', 'sector': 'Technology'},
    ])
```

**Any Yahoo Finance ticker works** — the app fetches real price history.

---

## ⚙️ Customizing VaR Limits

Edit `src/alerts/manager.py`:

```python
VAR_LIMITS = {
    'PF001': 1_000_000,   # $1M VaR limit for portfolio PF001
    'PF002': 2_000_000,   # $2M limit for PF002
    'DEFAULT': 500_000,   # Default limit
}
```

---

## 🧪 Running Tests

```bash
# Test VaR Engine
python -c "
from src.engine.var_engine import VaREngine, generate_sample_portfolio, load_prices_from_yahoo
portfolio = generate_sample_portfolio()
prices = load_prices_from_yahoo(portfolio['instrument_id'].tolist(), '6mo')
engine = VaREngine(portfolio, prices)
result = engine.calculate_historical_var(0.95)
print('Historical VaR:', result)
result2 = engine.calculate_parametric_var(0.95)
print('Parametric VaR:', result2)
"
```

```bash
# Test Greeks Engine
python -c "
from src.engine.greeks import GreeksEngine
engine = GreeksEngine(risk_free_rate=0.05)
greeks = engine.calculate_black_scholes_greeks(spot=100, strike=100, time_to_expiry=0.5, volatility=0.20, option_type='call')
print('ATM Call Greeks:', greeks)
"
```

```bash
# Test Stress Testing
python -c "
from src.engine.stress import StressTestEngine
from src.engine.var_engine import generate_sample_portfolio
portfolio = generate_sample_portfolio()
engine = StressTestEngine(portfolio)
results = engine.run_all_scenarios()
print(results[['scenario','pnl_impact','pnl_percent']].to_string())
"
```

---

## 🌐 Deploy to Streamlit Cloud (Free)

1. Push your code to a **private GitHub repo**
2. Go to https://streamlit.io/cloud
3. Click "New app" → Connect your GitHub repo
4. Set **Main file path**: `src/dashboard/app.py`
5. Click **Deploy**

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| Yahoo Finance timeout | Dashboard falls back to synthetic data automatically |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |
| Slow first load | Normal — fetching 1 year of market data (cached after) |

---

## 📚 Core Concepts Summary

### Value at Risk (VaR)
> "With 95% confidence, the portfolio will not lose more than $X in 1 day"

- **Historical**: Uses actual past returns (no distribution assumption)
- **Parametric**: Assumes normal distribution (fast, less accurate for options)
- **Monte Carlo**: Simulates 10,000 future scenarios (most accurate)

### Expected Shortfall (CVaR)
> Average loss *when* VaR is exceeded — answers "how bad is the bad?"

### Greeks
- **Delta**: How much the portfolio moves per $1 change in underlying
- **Gamma**: How much delta changes (convexity risk)
- **Vega**: Sensitivity to implied volatility changes
- **Theta**: Daily time decay (options lose value each day)

---

## 📋 15-Day Project Checklist

**Days 1-3: Foundation**
- [x] VaR Engine (Historical, Parametric, Monte Carlo)
- [x] Greeks Engine (Black-Scholes)
- [x] Basic Streamlit dashboard

**Days 4-6: Risk Features**
- [x] Component VaR attribution
- [x] Stress testing engine (10 scenarios)
- [x] Alert management system

**Days 7-9: Dashboard Polish**
- [x] Executive summary page
- [x] Risk metrics with backtesting
- [x] Greeks visualization

**Days 10-12: Advanced Features**
- [x] Reverse stress testing
- [x] Treemap position visualization
- [x] Anomaly detection alerts

**Days 13-15: Deployment**
- [ ] Deploy to Streamlit Cloud
- [ ] Write user documentation
- [ ] Transfer GitHub repo to @ZethetaIntern
- [ ] Final demo and presentation

---

## ⚠️ Important Notes

1. **Keep repo PRIVATE** (GitHub repository must be private)
2. **No public sharing** of code or implementations
3. **NDA compliance** required throughout
4. **Transfer to @ZethetaIntern on Day 15**

---

*ZeTheta Algorithms Private Limited | CIN: U62012MH2023PTC410415*  
*F2307 Oberoi Splendor JVLR, Mumbai – 400060*
