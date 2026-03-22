"""
VaR Calculation Engine
Supports Historical, Parametric (Variance-Covariance), and Monte Carlo VaR
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import yfinance as yf
from datetime import datetime, timedelta


class VaREngine:
    """
    Multi-methodology Value at Risk calculation engine.
    Supports Historical Simulation, Parametric, and Monte Carlo VaR.
    """

    def __init__(self, portfolio: pd.DataFrame, prices: pd.DataFrame = None):
        """
        Args:
            portfolio: DataFrame with columns [instrument_id, quantity, current_price, instrument_type]
            prices: DataFrame with historical prices (rows=dates, cols=instrument_id)
        """
        self.portfolio = portfolio
        self.prices = prices
        if prices is not None:
            self.returns = prices.pct_change().dropna()
        else:
            self.returns = None

    def calculate_historical_var(
        self,
        confidence: float = 0.95,
        horizon: int = 1
    ) -> Dict[str, float]:
        """Calculate VaR using Historical Simulation."""
        portfolio_returns = self._calculate_portfolio_returns()
        var_percentile = (1 - confidence) * 100
        var = np.percentile(portfolio_returns, var_percentile)
        es = portfolio_returns[portfolio_returns <= var].mean()
        portfolio_value = (self.portfolio['quantity'] * self.portfolio['current_price']).sum()

        scaled_var = var * np.sqrt(horizon)
        scaled_es = es * np.sqrt(horizon)

        return {
            'var_absolute': abs(scaled_var * portfolio_value),
            'var_percent': abs(scaled_var),
            'expected_shortfall': abs(scaled_es * portfolio_value),
            'confidence': confidence,
            'horizon': horizon,
            'method': 'historical',
            'portfolio_value': portfolio_value
        }

    def calculate_parametric_var(
        self,
        confidence: float = 0.95,
        horizon: int = 1
    ) -> Dict[str, float]:
        """Calculate VaR using Variance-Covariance (Parametric) method."""
        from scipy.stats import norm

        portfolio_returns = self._calculate_portfolio_returns()
        mean_return = portfolio_returns.mean()
        std_return = portfolio_returns.std()

        z_score = norm.ppf(1 - confidence)
        var = mean_return * horizon + z_score * std_return * np.sqrt(horizon)
        es = mean_return * horizon - std_return * np.sqrt(horizon) * norm.pdf(norm.ppf(confidence)) / (1 - confidence)

        portfolio_value = (self.portfolio['quantity'] * self.portfolio['current_price']).sum()

        return {
            'var_absolute': abs(var * portfolio_value),
            'var_percent': abs(var),
            'expected_shortfall': abs(es * portfolio_value),
            'confidence': confidence,
            'horizon': horizon,
            'method': 'parametric',
            'portfolio_value': portfolio_value
        }

    def calculate_monte_carlo_var(
        self,
        confidence: float = 0.95,
        horizon: int = 1,
        n_simulations: int = 10000
    ) -> Dict[str, float]:
        """Calculate VaR using Monte Carlo simulation."""
        portfolio_returns = self._calculate_portfolio_returns()
        mean_return = portfolio_returns.mean()
        std_return = portfolio_returns.std()

        np.random.seed(42)
        random_returns = np.random.normal(
            mean_return * horizon,
            std_return * np.sqrt(horizon),
            n_simulations
        )

        var = np.percentile(random_returns, (1 - confidence) * 100)
        es = random_returns[random_returns <= var].mean()

        portfolio_value = (self.portfolio['quantity'] * self.portfolio['current_price']).sum()

        return {
            'var_absolute': abs(var * portfolio_value),
            'var_percent': abs(var),
            'expected_shortfall': abs(es * portfolio_value),
            'confidence': confidence,
            'horizon': horizon,
            'method': 'monte_carlo',
            'n_simulations': n_simulations,
            'portfolio_value': portfolio_value
        }

    def _calculate_portfolio_returns(self) -> pd.Series:
        """Calculate portfolio-level returns based on position weights."""
        if self.returns is None:
            raise ValueError("Price history not loaded. Call load_prices() first.")

        total_value = (self.portfolio['quantity'] * self.portfolio['current_price']).sum()
        weights = {}
        for _, row in self.portfolio.iterrows():
            position_value = row['quantity'] * row['current_price']
            weights[row['instrument_id']] = position_value / total_value

        portfolio_returns = pd.Series(0.0, index=self.returns.index)
        for instrument_id, weight in weights.items():
            if instrument_id in self.returns.columns:
                portfolio_returns += weight * self.returns[instrument_id]

        return portfolio_returns

    def calculate_component_var(
        self,
        confidence: float = 0.95,
        method: str = 'historical'
    ) -> pd.DataFrame:
        """Calculate VaR contribution by each position (Component VaR)."""
        if method == 'historical':
            total_var = self.calculate_historical_var(confidence)['var_absolute']
        else:
            total_var = self.calculate_parametric_var(confidence)['var_absolute']

        component_vars = []
        for _, position in self.portfolio.iterrows():
            instrument_id = position['instrument_id']
            temp_portfolio = self.portfolio[
                self.portfolio['instrument_id'] != instrument_id
            ].copy()

            if len(temp_portfolio) > 0:
                temp_engine = VaREngine(temp_portfolio, self.prices)
                if method == 'historical':
                    marginal_var = temp_engine.calculate_historical_var(confidence)['var_absolute']
                else:
                    marginal_var = temp_engine.calculate_parametric_var(confidence)['var_absolute']
                component_var = total_var - marginal_var
            else:
                component_var = total_var

            component_vars.append({
                'instrument_id': instrument_id,
                'component_var': component_var,
                'component_var_percent': component_var / total_var * 100 if total_var > 0 else 0
            })

        return pd.DataFrame(component_vars)

    def backtest_var(
        self,
        var_series: pd.Series,
        actual_returns: pd.Series,
        confidence: float = 0.95
    ) -> Dict[str, float]:
        """Backtest VaR predictions against actual returns."""
        common_dates = var_series.index.intersection(actual_returns.index)
        var_aligned = var_series.loc[common_dates]
        returns_aligned = actual_returns.loc[common_dates]

        violations = (returns_aligned < -var_aligned).sum()
        total_days = len(returns_aligned)
        violation_rate = violations / total_days
        expected_rate = 1 - confidence

        if violation_rate <= expected_rate * 1.2:
            zone = 'Green'
        elif violation_rate <= expected_rate * 1.5:
            zone = 'Yellow'
        else:
            zone = 'Red'

        return {
            'violations': int(violations),
            'total_days': total_days,
            'violation_rate': violation_rate,
            'expected_rate': expected_rate,
            'zone': zone,
            'pass': zone in ['Green', 'Yellow']
        }


def generate_sample_portfolio() -> pd.DataFrame:
    """Generate a sample portfolio for demonstration."""
    return pd.DataFrame([
        {'instrument_id': 'AAPL', 'quantity': 500,  'current_price': 185.50, 'instrument_type': 'equity', 'sector': 'Technology'},
        {'instrument_id': 'MSFT', 'quantity': 300,  'current_price': 415.20, 'instrument_type': 'equity', 'sector': 'Technology'},
        {'instrument_id': 'JPM',  'quantity': 400,  'current_price': 198.30, 'instrument_type': 'equity', 'sector': 'Financials'},
        {'instrument_id': 'JNJ',  'quantity': 200,  'current_price': 152.40, 'instrument_type': 'equity', 'sector': 'Healthcare'},
        {'instrument_id': 'XOM',  'quantity': 600,  'current_price': 118.70, 'instrument_type': 'equity', 'sector': 'Energy'},
        {'instrument_id': 'GLD',  'quantity': 100,  'current_price': 195.80, 'instrument_type': 'equity', 'sector': 'Commodities'},
        {'instrument_id': 'TLT',  'quantity': 250,  'current_price': 92.10,  'instrument_type': 'bond',   'sector': 'Fixed Income'},
        {'instrument_id': 'QQQ',  'quantity': 150,  'current_price': 445.60, 'instrument_type': 'equity', 'sector': 'Technology'},
    ])


def load_prices_from_yahoo(tickers: list, period: str = '1y') -> pd.DataFrame:
    """Load historical prices from Yahoo Finance."""
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data
    return prices.dropna()
