"""The system's only memory: an append-only JSON Lines file, committed to git after each run.

Nothing is ever edited. An order that changes state gets a new line with its full current
state, so the latest line for an order id is the truth and the earlier ones are its history.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

Record = dict[str, Any]

# An order is `pending` from before it is sent until the exchange answers, and `unknown` if the
# answer never came. Both are assumed to be live until reconciliation proves otherwise.
OPEN = frozenset({"pending", "unknown", "resting"})
_NEXT = {
    None: {"pending"},
    "pending": {"unknown", "resting", "done", "rejected"},
    "unknown": {"unknown", "resting", "done", "rejected"},
    "resting": {"resting", "done"},
}


class LedgerError(RuntimeError):
    """An impossible order history. Trading on top of it would be guessing."""


class Ledger:
    def __init__(self, path: Path | None) -> None:
        """With no path the ledger lives in memory only, which the replay uses."""
        self.path = path
        self._by_kind: dict[str, list[Record]] = {}
        self.orders: dict[str, Record] = {}
        self.payouts: dict[str, Record] = {}
        self.unscored: dict[str, Record] = {}  # the latest forecast of each unsettled match
        self.realised = self.peak = 0.0  # profit so far, and the most it has ever been
        self._earned: dict[date, float] = {}  # by UTC day
        self._live: dict[str, Record] = {}  # the unsettled ones among self.orders
        self._live_in: dict[str, dict[str, None]] = {}  # their ids by match, in order
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    self._index(json.loads(line))

    def _index(self, record: Record) -> None:
        kind = record["kind"]
        if kind == "order":
            self._check_transition(record)
            self.orders[record["order_id"]] = record
            if record["status"] in OPEN or record["filled"] > 0:
                self._live[record["order_id"]] = record
                self._live_in.setdefault(record["event_id"], {})[record["order_id"]] = None
            else:
                self._forget(record["order_id"])
        elif kind == "payout":
            self.payouts[record["order_id"]] = record
            self._forget(record["order_id"])
            day = datetime.fromisoformat(record["time"]).date()
            self._earned[day] = self.earned_on(day) + record["pnl"]
            self.realised += record["pnl"]
            self.peak = max(self.peak, self.realised)
        elif kind == "forecast":
            self.unscored[record["event_id"]] = record
        elif kind == "settlement":
            self.unscored.pop(record["event_id"], None)
        self._by_kind.setdefault(kind, []).append(record)

    def _forget(self, order_id: str) -> None:
        if (order := self._live.pop(order_id, None)) is not None:
            del self._live_in[order["event_id"]][order_id]

    def _check_transition(self, new: Record) -> None:
        old = self.orders.get(new["order_id"])
        before = old["status"] if old else None
        if new["status"] not in _NEXT.get(before, set()):
            raise LedgerError(f"order {new['order_id']}: {before} -> {new['status']}")
        if not (old["filled"] if old else 0.0) <= new["filled"] <= new["count"]:
            raise LedgerError(f"order {new['order_id']}: impossible fill {new['filled']}")

    def append(self, record: Record) -> None:
        self._index(record)  # refuses an impossible record before it reaches the file
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def earned_on(self, day: date) -> float:
        return self._earned.get(day, 0.0)

    def of(self, kind: str) -> list[Record]:
        return self._by_kind.get(kind, [])

    def update_order(self, order_id: str, now: datetime, **changes: Any) -> Record:
        """Append the order's new state, or nothing if the state has not changed."""
        old = self.orders[order_id]
        if all(old.get(key) == value for key, value in changes.items()):
            return old
        self.append(old | changes | {"time": now.isoformat()})
        return self.orders[order_id]

    def open_orders(self) -> list[Record]:
        return [o for o in self._live.values() if o["status"] in OPEN]

    def unsettled(self) -> list[Record]:
        """Orders that still hold, or may still get, a position."""
        return list(self._live.values())

    def unsettled_in(self, event_id: str) -> list[Record]:
        return [self._live[i] for i in self._live_in.get(event_id, ())]

    def positions(self) -> dict[str, float]:
        """Net contracts per market. Positive is YES and negative is NO, as Kalshi reports it."""
        net: dict[str, float] = {}
        for o in self.unsettled():
            if o["filled"] > 0:
                sign = 1.0 if o["side"] == "yes" else -1.0
                net[o["market"]] = net.get(o["market"], 0.0) + sign * o["filled"]
        return {market: count for market, count in net.items() if count}

    # Kill switch. It latches: a halt stays until someone writes a resume.

    def halt_reason(self) -> str | None:
        switches = self.of("switch")
        return switches[-1]["reason"] if switches and switches[-1]["halted"] else None

    def set_halt(self, halted: bool, reason: str, now: datetime) -> None:
        self.append({"kind": "switch", "time": now.isoformat(), "halted": halted, "reason": reason})
