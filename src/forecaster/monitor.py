"""Is the system healthy? Read from the ledger alone, so it works while the exchange is down."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from forecaster.ledger import Ledger
from forecaster.pipeline import Settings
from forecaster.risk import account

GRACE = timedelta(hours=2)  # how late a scheduled run may start


def status(ledger: Ledger, fee_rate: float, settings: Settings, now: datetime) -> dict[str, Any]:
    state = account(ledger, fee_rate, now)
    silence = settings.interval + GRACE
    runs = ledger.of("run")
    last = runs[-1] if runs else None
    alerts = []
    if last is None or now - datetime.fromisoformat(last["time"]) > silence:
        alerts.append(f"no run in the last {silence.total_seconds() / 3600:g} hours")
    elif last["failures"]:
        alerts.append(f"the last run had {last['failures']} failures")
    if (reason := ledger.halt_reason()) is not None:
        alerts.append(f"trading is halted: {reason}")
    if state.exposure > settings.account.max_open_exposure * settings.bankroll + 1e-6:
        alerts.append("open exposure is above its limit")
    orders = ledger.orders.values()
    scored = ledger.of("settlement")
    return {
        "healthy": not alerts,
        "alerts": alerts,
        "last_run": last["time"] if last else None,
        "open_orders": len(ledger.open_orders()),
        "orders_sent": len(orders),
        "orders_filled": sum(o["filled"] > 0 for o in orders),
        "contracts_filled": round(sum(o["filled"] for o in orders), 2),
        "exposure": round(state.exposure, 2),
        "realised_pnl": round(state.realised, 2),
        "drawdown": round(state.drawdown, 2),
        "forecasts_scored": len(scored),
        "brier_home": round(sum(s["brier"]["home"] for s in scored) / len(scored), 4)
        if scored
        else None,
    }


def markdown(report: dict[str, Any]) -> str:
    title = "healthy" if report["healthy"] else "needs attention"
    alerts = "".join(f"- {alert}\n" for alert in report["alerts"])
    rows = "".join(
        f"| {key.replace('_', ' ')} | {value} |\n"
        for key, value in report.items()
        if key not in ("healthy", "alerts")
    )
    return f"### Forecaster: {title}\n\n{alerts}\n| | |\n|---|---|\n{rows}"
