"""
Alert Management System
Threshold-based and anomaly-detection alerts for risk metrics
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
from enum import Enum
import pandas as pd
import numpy as np


class AlertSeverity(Enum):
    CRITICAL = 'critical'
    HIGH = 'high'
    MEDIUM = 'medium'
    LOW = 'low'
    INFO = 'info'


class AlertStatus(Enum):
    ACTIVE = 'active'
    ACKNOWLEDGED = 'acknowledged'
    RESOLVED = 'resolved'


SEVERITY_COLORS = {
    AlertSeverity.CRITICAL: '#FF0000',
    AlertSeverity.HIGH: '#FF6B00',
    AlertSeverity.MEDIUM: '#FFB800',
    AlertSeverity.LOW: '#00C853',
    AlertSeverity.INFO: '#2196F3',
}

SEVERITY_EMOJI = {
    AlertSeverity.CRITICAL: '🔴',
    AlertSeverity.HIGH: '🟠',
    AlertSeverity.MEDIUM: '🟡',
    AlertSeverity.LOW: '🟢',
    AlertSeverity.INFO: '🔵',
}


@dataclass
class Alert:
    alert_id: int
    alert_type: str
    severity: AlertSeverity
    portfolio_id: str
    message: str
    details: Dict
    status: AlertStatus
    created_at: datetime
    acknowledged_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    resolved_at: Optional[datetime] = None


class AlertManager:
    """Manage risk alerts: generation, storage, acknowledgment, and routing."""

    THRESHOLDS = {
        'var_1d_95': {'warning': 0.80, 'breach': 1.00, 'critical': 1.20},
        'var_10d_99': {'warning': 0.80, 'breach': 1.00, 'critical': 1.20},
        'delta':      {'warning': 0.85, 'breach': 1.00},
        'concentration': {'warning': 0.15, 'breach': 0.20},
        'drawdown':   {'warning': 0.05, 'breach': 0.10, 'critical': 0.20},
    }

    VAR_LIMITS = {
        'PF001': 1_000_000,
        'PF002': 2_000_000,
        'DEFAULT': 500_000,
    }

    def __init__(self):
        self._alerts: List[Alert] = []
        self._alert_counter = 1

    def check_var_breach(
        self,
        portfolio_id: str,
        var_value: float,
        metric_type: str = 'var_1d_95'
    ) -> Optional[Alert]:
        """Check VaR against limits and generate alert if needed."""
        var_limit = self.VAR_LIMITS.get(portfolio_id, self.VAR_LIMITS['DEFAULT'])
        threshold_cfg = self.THRESHOLDS.get(metric_type, self.THRESHOLDS['var_1d_95'])
        utilization = var_value / var_limit

        if utilization >= threshold_cfg.get('critical', 999):
            severity = AlertSeverity.CRITICAL
            message = f"🚨 CRITICAL: VaR at {utilization:.1%} of limit (${var_value:,.0f} vs ${var_limit:,.0f})"
        elif utilization >= threshold_cfg['breach']:
            severity = AlertSeverity.HIGH
            message = f"⚠️ BREACH: VaR exceeded limit at {utilization:.1%} (${var_value:,.0f} vs ${var_limit:,.0f})"
        elif utilization >= threshold_cfg['warning']:
            severity = AlertSeverity.MEDIUM
            message = f"⚡ WARNING: VaR approaching limit at {utilization:.1%} of ${var_limit:,.0f}"
        else:
            return None

        return self._create_alert(
            alert_type='var_breach',
            severity=severity,
            portfolio_id=portfolio_id,
            message=message,
            details={
                'metric_type': metric_type,
                'var_value': var_value,
                'var_limit': var_limit,
                'utilization_pct': utilization * 100,
            }
        )

    def check_concentration(
        self,
        portfolio_id: str,
        positions: pd.DataFrame,
        total_value: float
    ) -> List[Alert]:
        """Check for excessive position concentration."""
        alerts = []
        threshold_cfg = self.THRESHOLDS['concentration']

        for _, position in positions.iterrows():
            concentration = position['position_value'] / total_value if total_value > 0 else 0

            if concentration >= threshold_cfg['breach']:
                severity = AlertSeverity.HIGH
                msg = f"⚠️ Concentration BREACH: {position['instrument_id']} at {concentration:.1%} of portfolio"
            elif concentration >= threshold_cfg['warning']:
                severity = AlertSeverity.MEDIUM
                msg = f"⚡ Concentration WARNING: {position['instrument_id']} at {concentration:.1%} of portfolio"
            else:
                continue

            alert = self._create_alert(
                alert_type='concentration',
                severity=severity,
                portfolio_id=portfolio_id,
                message=msg,
                details={
                    'instrument_id': position['instrument_id'],
                    'concentration_pct': concentration * 100,
                    'position_value': position['position_value'],
                    'limit_pct': threshold_cfg['breach'] * 100,
                }
            )
            alerts.append(alert)

        return alerts

    def check_drawdown(
        self,
        portfolio_id: str,
        current_value: float,
        peak_value: float
    ) -> Optional[Alert]:
        """Check for excessive drawdown from peak."""
        if peak_value <= 0:
            return None

        drawdown = (peak_value - current_value) / peak_value
        threshold_cfg = self.THRESHOLDS['drawdown']

        if drawdown >= threshold_cfg.get('critical', 999):
            severity = AlertSeverity.CRITICAL
            msg = f"🚨 CRITICAL DRAWDOWN: Portfolio down {drawdown:.1%} from peak"
        elif drawdown >= threshold_cfg['breach']:
            severity = AlertSeverity.HIGH
            msg = f"⚠️ DRAWDOWN BREACH: Portfolio down {drawdown:.1%} from peak"
        elif drawdown >= threshold_cfg['warning']:
            severity = AlertSeverity.MEDIUM
            msg = f"⚡ DRAWDOWN WARNING: Portfolio down {drawdown:.1%} from peak"
        else:
            return None

        return self._create_alert(
            alert_type='drawdown',
            severity=severity,
            portfolio_id=portfolio_id,
            message=msg,
            details={
                'current_value': current_value,
                'peak_value': peak_value,
                'drawdown_pct': drawdown * 100,
            }
        )

    def check_anomaly(
        self,
        portfolio_id: str,
        metric_name: str,
        current_value: float,
        history: pd.Series,
        z_threshold: float = 3.0
    ) -> Optional[Alert]:
        """Detect statistical anomalies using z-score."""
        mean = history.mean()
        std = history.std()
        if std == 0:
            return None

        z_score = abs((current_value - mean) / std)
        if z_score < z_threshold:
            return None

        severity = AlertSeverity.HIGH if z_score >= 4.0 else AlertSeverity.MEDIUM
        return self._create_alert(
            alert_type='anomaly',
            severity=severity,
            portfolio_id=portfolio_id,
            message=f"🔍 ANOMALY: {metric_name} is {z_score:.1f}σ from historical mean",
            details={
                'metric': metric_name,
                'current_value': current_value,
                'historical_mean': mean,
                'historical_std': std,
                'z_score': z_score,
            }
        )

    def _create_alert(self, **kwargs) -> Alert:
        alert = Alert(
            alert_id=self._alert_counter,
            status=AlertStatus.ACTIVE,
            created_at=datetime.now(),
            **kwargs
        )
        self._alert_counter += 1
        self._alerts.append(alert)
        return alert

    def acknowledge(self, alert_id: int, user: str = 'System') -> bool:
        for a in self._alerts:
            if a.alert_id == alert_id:
                a.status = AlertStatus.ACKNOWLEDGED
                a.acknowledged_at = datetime.now()
                a.acknowledged_by = user
                return True
        return False

    def resolve(self, alert_id: int) -> bool:
        for a in self._alerts:
            if a.alert_id == alert_id:
                a.status = AlertStatus.RESOLVED
                a.resolved_at = datetime.now()
                return True
        return False

    def get_active_alerts(self, portfolio_id: str = None) -> List[Alert]:
        alerts = [a for a in self._alerts if a.status == AlertStatus.ACTIVE]
        if portfolio_id:
            alerts = [a for a in alerts if a.portfolio_id == portfolio_id]
        return sorted(alerts, key=lambda a: list(AlertSeverity).index(a.severity))

    def get_all_alerts(self) -> List[Alert]:
        return self._alerts

    def generate_demo_alerts(self, portfolio_id: str = 'PF001'):
        """Populate with demo alerts for UI testing."""
        self._create_alert(
            alert_type='var_breach', severity=AlertSeverity.HIGH, portfolio_id=portfolio_id,
            message="⚠️ BREACH: VaR exceeded limit at 105% ($1,050,000 vs $1,000,000)",
            details={'var_value': 1_050_000, 'var_limit': 1_000_000, 'utilization_pct': 105}
        )
        self._create_alert(
            alert_type='concentration', severity=AlertSeverity.MEDIUM, portfolio_id=portfolio_id,
            message="⚡ Concentration WARNING: MSFT at 16.2% of portfolio",
            details={'instrument_id': 'MSFT', 'concentration_pct': 16.2, 'limit_pct': 20}
        )
        self._create_alert(
            alert_type='anomaly', severity=AlertSeverity.MEDIUM, portfolio_id=portfolio_id,
            message="🔍 ANOMALY: Daily P&L is 3.4σ from historical mean",
            details={'metric': 'Daily P&L', 'z_score': 3.4, 'current_value': -85000}
        )
