"""Command line entry point: forecaster run | settle | price."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from forecaster.calibrate import HISTORICAL_RHO, calibrate
from forecaster.contracts import fair_values
from forecaster.devig import power, power_exponent
from forecaster.goals import goal_volatility
from forecaster.odds_api import OddsClient
from forecaster.pipeline import Ledger, Pipeline
from forecaster.venues import KalshiDemoVenue, PaperVenue, Venue


def make_venue(name: str) -> Venue:
    if name == "paper":
        return PaperVenue()
    return KalshiDemoVenue(os.environ["KALSHI_DEMO_KEY_ID"], os.environ["KALSHI_DEMO_PRIVATE_KEY"])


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forecaster", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "settle"):
        sub = commands.add_parser(name)
        sub.add_argument("--ledger", type=Path, default=Path("ledger/ledger.jsonl"))
        sub.add_argument("--venue", choices=("paper", "kalshi-demo"), default="paper")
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
    client = OddsClient(os.environ.get("THE_ODDS_API_KEY", "").strip())
    pipeline = Pipeline(client, make_venue(args.venue), Ledger(args.ledger))
    if args.command == "settle":
        print(f"settled {pipeline.settle()} matches")
        return 0
    halted = os.environ.get("TRADING_HALTED", "").lower() in {"1", "true", "yes"}
    return 1 if pipeline.run(trading=not halted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
