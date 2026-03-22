"""
Black-Scholes Greeks Calculation Engine
Computes Delta, Gamma, Vega, Theta, Rho for options portfolios
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, Optional
from datetime import datetime


class GreeksEngine:
    """Calculate option Greeks for portfolio positions using Black-Scholes."""

    def __init__(self, risk_free_rate: float = 0.05):
        self.risk_free_rate = risk_free_rate

    def calculate_black_scholes_greeks(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        option_type: str = 'call'
    ) -> Dict[str, float]:
        """
        Calculate all Greeks using Black-Scholes model.

        Args:
            spot: Current underlying price
            strike: Option strike price
            time_to_expiry: Time to expiry in years
            volatility: Implied volatility (e.g., 0.20 for 20%)
            option_type: 'call' or 'put'
        """
        if time_to_expiry <= 0:
            intrinsic = max(spot - strike, 0) if option_type == 'call' else max(strike - spot, 0)
            return {
                'price': intrinsic, 'delta': 1.0 if option_type == 'call' else -1.0,
                'gamma': 0.0, 'vega': 0.0, 'theta': 0.0, 'rho': 0.0
            }

        d1 = (np.log(spot / strike) +
              (self.risk_free_rate + 0.5 * volatility ** 2) * time_to_expiry) / \
             (volatility * np.sqrt(time_to_expiry))
        d2 = d1 - volatility * np.sqrt(time_to_expiry)

        N_d1 = norm.cdf(d1)
        N_d2 = norm.cdf(d2)
        n_d1 = norm.pdf(d1)

        if option_type == 'call':
            price = spot * N_d1 - strike * np.exp(-self.risk_free_rate * time_to_expiry) * N_d2
            delta = N_d1
            rho = strike * time_to_expiry * np.exp(-self.risk_free_rate * time_to_expiry) * N_d2 / 100
        else:
            price = strike * np.exp(-self.risk_free_rate * time_to_expiry) * norm.cdf(-d2) - spot * norm.cdf(-d1)
            delta = N_d1 - 1
            rho = -strike * time_to_expiry * np.exp(-self.risk_free_rate * time_to_expiry) * norm.cdf(-d2) / 100

        gamma = n_d1 / (spot * volatility * np.sqrt(time_to_expiry))
        vega = spot * n_d1 * np.sqrt(time_to_expiry) / 100

        theta_common = -(spot * n_d1 * volatility) / (2 * np.sqrt(time_to_expiry))
        if option_type == 'call':
            theta = (theta_common - self.risk_free_rate * strike *
                     np.exp(-self.risk_free_rate * time_to_expiry) * N_d2) / 365
        else:
            theta = (theta_common + self.risk_free_rate * strike *
                     np.exp(-self.risk_free_rate * time_to_expiry) * norm.cdf(-d2)) / 365

        return {
            'price': price, 'delta': delta, 'gamma': gamma,
            'vega': vega, 'theta': theta, 'rho': rho
        }

    def calculate_portfolio_greeks(
        self,
        positions: pd.DataFrame,
        market_data: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Aggregate Greeks for entire options portfolio.

        Args:
            positions: DataFrame with [instrument_id, quantity, option_type, strike, expiry]
            market_data: DataFrame with [instrument_id, spot_price, volatility]
        """
        portfolio_greeks = {'delta': 0.0, 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0, 'rho': 0.0}

        for _, position in positions.iterrows():
            instrument_id = position['instrument_id']
            quantity = position['quantity']

            market_row = market_data[market_data['instrument_id'] == instrument_id]
            if len(market_row) == 0:
                continue

            spot = market_row.iloc[0]['spot_price']
            volatility = market_row.iloc[0]['volatility']

            expiry_date = pd.to_datetime(position['expiry'])
            today = pd.Timestamp.now()
            time_to_expiry = max((expiry_date - today).days / 365.0, 0)

            if time_to_expiry <= 0:
                continue

            greeks = self.calculate_black_scholes_greeks(
                spot=spot,
                strike=position['strike'],
                time_to_expiry=time_to_expiry,
                volatility=volatility,
                option_type=position['option_type']
            )

            for greek in portfolio_greeks:
                portfolio_greeks[greek] += greeks[greek] * quantity

        return portfolio_greeks

    def generate_sample_options_portfolio(self) -> tuple:
        """Generate sample options positions and market data."""
        positions = pd.DataFrame([
            {'instrument_id': 'SPY_C_500', 'quantity': 100, 'option_type': 'call', 'strike': 500, 'expiry': '2025-06-20'},
            {'instrument_id': 'SPY_P_480', 'quantity': -50, 'option_type': 'put',  'strike': 480, 'expiry': '2025-06-20'},
            {'instrument_id': 'QQQ_C_450', 'quantity': 80,  'option_type': 'call', 'strike': 450, 'expiry': '2025-09-19'},
            {'instrument_id': 'QQQ_P_420', 'quantity': -30, 'option_type': 'put',  'strike': 420, 'expiry': '2025-09-19'},
            {'instrument_id': 'AAPL_C_200','quantity': 200, 'option_type': 'call', 'strike': 200, 'expiry': '2025-07-18'},
        ])

        market_data = pd.DataFrame([
            {'instrument_id': 'SPY_C_500',  'spot_price': 495, 'volatility': 0.18},
            {'instrument_id': 'SPY_P_480',  'spot_price': 495, 'volatility': 0.20},
            {'instrument_id': 'QQQ_C_450',  'spot_price': 445, 'volatility': 0.22},
            {'instrument_id': 'QQQ_P_420',  'spot_price': 445, 'volatility': 0.24},
            {'instrument_id': 'AAPL_C_200', 'spot_price': 185, 'volatility': 0.25},
        ])

        return positions, market_data
