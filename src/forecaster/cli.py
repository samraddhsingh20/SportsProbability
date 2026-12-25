"""Command line entry point: forecaster run | settle | status | halt | resume | price."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from forecaster.calibrate import HISTORICAL_RHO, calibrate
from forecaster.contracts import RiskLimits, fair_values
from forecaster.devig import power, power_exponent
from forecaster.goals import goal_volatility
from forecaster.kalshi import SERIES, KalshiVenue
from forecaster.ledger import Ledger
from forecaster.monitor import markdown, status
from forecaster.odds_api import OddsClient
from forecaster.pipeline import Pipeline, Settings
from forecaster.venues import PaperVenue, Venue

VENUES = ("paper", "kalshi-demo", "kalshi-live")
# The edge earned the most at closing prices in the replay of August to November 2025.
# Orders are small and spread over many matches. If the schedule stops, they expire by themselves.
EXCHANGE = Settings(
    sports=tuple(SERIES),
    interval=timedelta(minutes=15),
    order_lifetime=timedelta(hours=2),
    limits=RiskLimits(min_edge=0.005, max_per_order=0.005, max_per_match=0.02, max_per_run=0.30),
)


def make_venue(name: str) -> Venue:
    if name == "paper":
        return PaperVenue()
    environment: Literal["demo", "live"] = "live" if name == "kalshi-live" else "demo"
    prefix = f"KALSHI_{environment.upper()}"
    return KalshiVenue(
        os.environ.get(f"{prefix}_KEY_ID", ""),
        os.environ.get(f"{prefix}_PRIVATE_KEY", ""),
        environment,
        env=os.environ,
    )


def price(args: argparse.Namespace) -> None:
    """Price one match from typed odds. Needs no network and no key."""
    p = power(args.h2h).tolist()
    fit = calibrate(p, float(power(args.totals)[1]), rho=None if args.implied_rho else args.rho)
    model = fit.model
    print(
        json.dumps(
            {
                "power_k": power_exponent(args.h2h),
                "p_home_draw_away": p,
                "lam": model.lam,
                "mu": model.mu,
                "rho": model.rho,
                "goal_volatility": goal_volatility(fit.grid),
                "draw_residual": fit.draw_residual,
                "fair_values": fair_values(fit.grid),
            },
            indent=2,
        )
    )


def show_status(args: argparse.Namespace, settings: Settings) -> int:
    report = status(
        Ledger(args.ledger),
        0.0 if args.venue == "paper" else KalshiVenue.fee_rate,
        settings,
        datetime.now(UTC),
    )
    print(markdown(report) if args.markdown else json.dumps(report, indent=2))
    return 0 if report["healthy"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forecaster", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("run", "one pass: reconcile, forecast, trade"),
        ("settle", "score finished matches and pay finished orders"),
        ("status", "health report; exits 1 if something needs attention"),
        ("halt", "kill switch: cancel resting orders and stop trading until resumed"),
        ("resume", "release the kill switch"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--ledger", type=Path, help="default: ledger/VENUE.jsonl")
        sub.add_argument("--venue", choices=VENUES, default="paper")
        if name == "status":
            sub.add_argument("--markdown", action="store_true")
        if name in ("halt", "resume"):
            sub.add_argument("--reason", required=True)
    single = commands.add_parser("price", help="price one match from decimal odds")
    single.add_argument("--h2h", nargs=3, type=float, required=True, metavar=("H", "D", "A"))
    single.add_argument("--totals", nargs=2, type=float, required=True, metavar=("OVER", "UNDER"))
    single.add_argument("--rho", type=float, default=HISTORICAL_RHO)
    single.add_argument("--implied-rho", action="store_true", help="solve rho from the draw price")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "price":
        price(args)
        return 0
    # One ledger per venue: reconciliation compares it with that venue's own books.
    args.ledger = args.ledger or Path("ledger") / f"{args.venue}.jsonl"
    settings = Settings() if args.venue == "paper" else EXCHANGE
    if args.command == "status":
        return show_status(args, settings)
    if args.command == "resume":
        Ledger(args.ledger).set_halt(False, args.reason, datetime.now(UTC))
        return 0

    # The kill switch must not depend on the odds feed, so only run and settle need its key.
    needs_odds = args.command in ("run", "settle")
    key = os.environ.get("THE_ODDS_API_KEY", "").strip()
    odds = OddsClient(key if needs_odds else "unused")
    pipeline = Pipeline(odds, make_venue(args.venue), Ledger(args.ledger), settings)
    if args.command == "halt":
        pipeline.ledger.set_halt(True, args.reason, datetime.now(UTC))
        return 1 if pipeline.cancel_all(datetime.now(UTC)) else 0
    if args.command == "settle":
        print(f"settled {pipeline.settle()} matches")
        return 0
    halted = os.environ.get("TRADING_HALTED", "").lower() in {"1", "true", "yes"}
    return 1 if pipeline.run(trading=not halted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
