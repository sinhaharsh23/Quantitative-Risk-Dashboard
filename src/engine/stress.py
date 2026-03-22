"""
Stress Testing Engine
Runs predefined and custom scenario analysis on the portfolio
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class StressTestEngine:
    """Stress testing and scenario analysis for portfolio risk assessment."""

    SCENARIOS = {
        '2008 Financial Crisis': {
            'equity': -0.40, 'rates': -0.02, 'credit_spread': 0.03,
            'fx_usd': 0.05, 'volatility': 0.25,
            'description': 'Lehman Brothers collapse - global credit freeze'
        },
        'COVID-19 Crash (2020)': {
            'equity': -0.30, 'rates': -0.015, 'credit_spread': 0.025,
            'volatility': 0.35,
            'description': 'Pandemic-induced market selloff'
        },
        'Dotcom Bubble (2000)': {
            'equity': -0.35, 'rates': -0.01, 'credit_spread': 0.02,
            'volatility': 0.20,
            'description': 'Technology bubble burst'
        },
        'Rate Shock +200bps': {
            'rates': 0.02, 'equity': -0.10, 'credit_spread': 0.01,
            'description': 'Fed raises rates unexpectedly 200bps'
        },
        'Equity Crash -25%': {
            'equity': -0.25, 'volatility': 0.20,
            'description': 'Sudden equity market correction'
        },
        'Volatility Spike': {
            'volatility': 0.30, 'equity': -0.10,
            'description': 'VIX spikes to 40+'
        },
        'Credit Crisis': {
            'credit_spread': 0.05, 'equity': -0.20, 'rates': -0.01,
            'description': 'Credit spreads blow out'
        },
        'EM Currency Crisis': {
            'equity': -0.30, 'fx_usd': 0.10, 'credit_spread': 0.04,
            'description': 'Emerging market contagion'
        },
        'Inflation Shock': {
            'rates': 0.03, 'equity': -0.15, 'credit_spread': 0.02,
            'description': 'Inflation surges, rates spike'
        },
        'Russia-Ukraine Type': {
            'equity': -0.12, 'rates': 0.005, 'credit_spread': 0.015,
            'volatility': 0.15,
            'description': 'Geopolitical conflict - commodity shock'
        },
    }

    def __init__(self, portfolio: pd.DataFrame):
        self.portfolio = portfolio

    def run_scenario(self, scenario_name: str) -> Dict:
        """Run a named predefined scenario."""
        if scenario_name not in self.SCENARIOS:
            raise ValueError(f"Scenario '{scenario_name}' not found. Available: {list(self.SCENARIOS.keys())}")
        scenario = self.SCENARIOS[scenario_name]
        return self._apply_scenario(scenario, scenario_name)

    def run_custom_scenario(self, shocks: Dict[str, float], name: str = 'Custom') -> Dict:
        """Run a custom scenario with user-defined shocks."""
        return self._apply_scenario(shocks, name)

    def _apply_scenario(self, scenario: Dict[str, float], scenario_name: str) -> Dict:
        """Apply scenario shocks to portfolio and calculate P&L impact."""
        base_value = (self.portfolio['quantity'] * self.portfolio['current_price']).sum()
        stressed_portfolio = self.portfolio.copy()
        stressed_pnl = []

        for idx, position in stressed_portfolio.iterrows():
            inst_type = position.get('instrument_type', 'equity')
            current_price = position['current_price']

            if inst_type == 'equity' and 'equity' in scenario:
                stressed_price = current_price * (1 + scenario['equity'])
            elif inst_type == 'bond' and 'rates' in scenario:
                duration = position.get('duration', 7)
                stressed_price = current_price * (1 - duration * scenario['rates'])
            elif inst_type == 'fx' and 'fx_usd' in scenario:
                stressed_price = current_price * (1 + scenario['fx_usd'])
            elif inst_type == 'commodity' and 'commodity' in scenario:
                stressed_price = current_price * (1 + scenario['commodity'])
            else:
                stressed_price = current_price

            pnl = position['quantity'] * (stressed_price - current_price)
            stressed_pnl.append({
                'instrument_id': position['instrument_id'],
                'current_price': current_price,
                'stressed_price': stressed_price,
                'pnl': pnl,
                'sector': position.get('sector', 'Unknown')
            })

        stressed_df = pd.DataFrame(stressed_pnl)
        total_pnl = stressed_df['pnl'].sum()
        stressed_value = base_value + total_pnl

        worst_position = stressed_df.loc[stressed_df['pnl'].idxmin()]

        return {
            'scenario_name': scenario_name,
            'description': scenario.get('description', ''),
            'base_value': base_value,
            'stressed_value': stressed_value,
            'pnl_impact': total_pnl,
            'pnl_percent': (total_pnl / base_value) * 100,
            'position_pnl': stressed_df,
            'worst_position': {
                'instrument_id': worst_position['instrument_id'],
                'pnl': worst_position['pnl'],
                'pnl_pct': (worst_position['pnl'] / base_value) * 100
            }
        }

    def run_all_scenarios(self) -> pd.DataFrame:
        """Run all predefined scenarios and return summary DataFrame."""
        results = []
        for scenario_name in self.SCENARIOS:
            result = self.run_scenario(scenario_name)
            results.append({
                'scenario': result['scenario_name'],
                'description': result['description'],
                'pnl_impact': result['pnl_impact'],
                'pnl_percent': result['pnl_percent'],
                'stressed_value': result['stressed_value'],
                'worst_position': result['worst_position']['instrument_id']
            })
        return pd.DataFrame(results).sort_values('pnl_impact')

    def reverse_stress_test(
        self,
        target_loss: float,
        risk_factor: str = 'equity',
        max_iterations: int = 100
    ) -> Dict:
        """
        Find the shock that causes a specific target loss (binary search).
        Args:
            target_loss: Target loss in dollar terms (positive number = loss)
            risk_factor: Which factor to shock ('equity', 'rates', etc.)
        """
        base_value = (self.portfolio['quantity'] * self.portfolio['current_price']).sum()
        target = -abs(target_loss)

        low, high = -0.99, 0.0
        best = None

        for _ in range(max_iterations):
            mid = (low + high) / 2
            result = self._apply_scenario({risk_factor: mid}, 'reverse_stress')
            actual_pnl = result['pnl_impact']

            if abs(actual_pnl - target) < abs(base_value) * 0.001:
                best = mid
                break

            if actual_pnl > target:
                low = mid
            else:
                high = mid

        best = best or mid
        final = self._apply_scenario({risk_factor: best}, 'reverse_stress')

        return {
            'risk_factor': risk_factor,
            'shock_required': best,
            'shock_percent': best * 100,
            'target_loss': target,
            'actual_loss': final['pnl_impact'],
            'target_hit': abs(final['pnl_impact'] - target) < abs(base_value) * 0.01
        }
