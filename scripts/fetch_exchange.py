"""Download the recorded football trades of two exchanges into data/raw/.

Kalshi:     https://huggingface.co/datasets/TrevorJS/kalshi-trades (CC-BY-4.0)
Polymarket: https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data (MIT)

Both are pinned to one version. The first replay used Polymarket's v2026-12-23, which the site no
longer has. The Polymarket file is far too large to download, so only the
row groups that can hold football trades from August 2025 to January 2026 are read, over HTTP.
Takes about 15 minutes. Files that are already there are kept. Then run pair_exchanges.py.
"""

import io
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HUB = "https://huggingface.co/datasets"
KALSHI = f"{HUB}/TrevorJS/kalshi-trades/resolve/5c622baffd0c8eeac8001ba05525803f544e4953"
POLYMARKET = f"{HUB}/SII-WANGZJ/Polymarket_data/resolve/v2026-12-24/2026-12-24"
RAW = Path("data/raw")
FIRST = datetime(2025, 8, 1, tzinfo=UTC).timestamp()
LAST = datetime(2026, 2, 2, tzinfo=UTC).timestamp()

KALSHI_SERIES = (
    "^KX(EPL|LALIGA|SERIEA|BUNDESLIGA|LIGUE1|UCL|UEL|UECL|MLS|EFLCHAMPIONSHIP|BRASILEIRO|"
    "LIGAPORTUGAL|EREDIVISIE|SAUDIPL|SUPERLIG|ALEAGUE|SCOTTISHPREM|LIGAMX|AFCON|ARGPREMDIV|FACUP|"
    "EFLCUP|COPADELREY|COUPEDEFRANCE|COPPAITALIA|DFBPOKAL|JLEAGUE|KLEAGUE|FIFA|BELGIANPL)"
    "(GAME|TOTAL|BTTS)-"
)
KALSHI_PARTS = {
    "markets": (4, "ticker, event_ticker, yes_sub_title, result, close_time"),
    "trades": (16, "ticker, count, yes_price, taker_side, created_time"),
}
# Match markets are called league-home-away-date, then -home, -draw, -away, -btts or -total-2pt5.
_LEAGUES = (
    "epl lal sea bun fl1 elc por ere tur spl ucl itc uel mex bra mls scop col aus arg acn dfb "
    "efl cdr fif efa cof jap kor bel1"
)
DATE = "-20[0-9]{2}-[0-9]{2}-[0-9]{2}"
COLUMNS = [
    "timestamp", "block_number", "log_index", "market_id", "price", "token_amount",
    "taker_direction", "nonusdc_side",
]  # fmt: skip


def fetch_kalshi(out: Path = RAW / "kalshi", series: str = KALSHI_SERIES) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (shards, columns) in KALSHI_PARTS.items():
        for i in range(shards):
            target = out / f"{name}-{i}.parquet"
            if target.exists():
                continue
            with tempfile.TemporaryDirectory() as folder:
                full = Path(folder) / "full.parquet"
                urllib.request.urlretrieve(f"{KALSHI}/{name}-{i:04d}.parquet", full)
                duckdb.execute(
                    f"COPY (SELECT {columns} FROM '{full}' WHERE regexp_matches(ticker, "
                    f"'{series}')) TO '{folder}/part.parquet'"
                )
                (Path(folder) / "part.parquet").replace(target)
            print(f"kalshi {name} {i + 1}/{shards}", flush=True)


class RemoteFile(io.RawIOBase):
    """A file on a web server, read with range requests."""

    def __init__(self, url: str) -> None:
        self.url, self.position = url, 0
        with self._open(0, 0) as answer:
            self.size = int(answer.headers["Content-Range"].split("/")[1])

    def _open(self, first: int, last: int):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        return urllib.request.urlopen(request, timeout=120)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        size = self.size - self.position if size < 0 else size
        for attempt in range(8):
            try:
                with self._open(self.position, self.position + size - 1) as answer:
                    data = answer.read()
                if len(data) == size:
                    self.position += size
                    return data
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.5 * 2**attempt)
        raise OSError(f"could not read {self.url}")


MATCH_MARKETS = f"""regexp_matches(event_slug, '^({_LEAGUES.replace(" ", "|")})-.*{DATE}')
    AND regexp_matches(slug, '({DATE}-[a-z0-9]+|-total-[1-4]pt5|-btts)$')
    AND NOT regexp_matches(slug, 'spread|half|first|exact|corner')"""


def fetch_polymarket(out: Path = RAW / "polymarket", wanted: str = MATCH_MARKETS) -> None:
    """Every market that meets the SQL condition ``wanted``, with its trades."""
    (out / "trades").mkdir(parents=True, exist_ok=True)
    markets = out / "markets.parquet"
    if not markets.exists():
        with tempfile.TemporaryDirectory() as folder:
            full = Path(folder) / "full.parquet"
            urllib.request.urlretrieve(f"{POLYMARKET}/markets.parquet", full)
            duckdb.execute(
                f"""COPY (
                SELECT id, slug, event_slug, event_title, answer1, answer2, outcome_prices, end_date
                FROM '{full}' WHERE {wanted}) TO '{markets}'"""
            )
    ids = pq.read_table(markets, columns=["id"])["id"].combine_chunks()
    url = f"{POLYMARKET}/trades.parquet"
    metadata = pq.read_metadata(pa.PythonFile(RemoteFile(url)))
    names = [metadata.schema.column(i).name for i in range(metadata.num_columns)]
    clock = names.index("timestamp")
    spans = [metadata.row_group(g).column(clock).statistics for g in range(metadata.num_row_groups)]
    groups = [g for g, s in enumerate(spans) if s.max >= FIRST and s.min < LAST]
    local = threading.local()

    def fetch(group: int) -> None:
        target = out / "trades" / f"{group}.parquet"
        if target.exists():
            return
        if not hasattr(local, "file"):
            local.file = pq.ParquetFile(pa.PythonFile(RemoteFile(url)), metadata=metadata)
        keep = pc.is_in(local.file.read_row_group(group, columns=["market_id"])["market_id"], ids)
        if pc.any(keep).as_py():
            table = local.file.read_row_group(group, columns=COLUMNS).filter(keep)
            pq.write_table(table, target.with_suffix(".part"))
            target.with_suffix(".part").replace(target)

    with ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(fetch, groups), 1):
            if i % 100 == 0:
                print(f"polymarket trades {i}/{len(groups)}", flush=True)


if __name__ == "__main__":
    fetch_kalshi()
    fetch_polymarket()
