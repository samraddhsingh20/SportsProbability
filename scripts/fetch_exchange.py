"""Download every recorded Kalshi trade in the five leagues, as data/kalshi/*.parquet.

Source: https://huggingface.co/datasets/TrevorJS/kalshi-trades (CC-BY-4.0), pinned to one
revision. The full dataset is 5.7 GB; each file is filtered and deleted before the next one.
"""

import tempfile
import urllib.request
from pathlib import Path

import duckdb

REVISION = "5c622baffd0c8eeac8001ba05525803f544e4953"
SOURCE = f"https://huggingface.co/datasets/TrevorJS/kalshi-trades/resolve/{REVISION}"
SERIES = "^KX(EPL|LALIGA|SERIEA|BUNDESLIGA|LIGUE1)(GAME|TOTAL|BTTS)-"
PARTS = {
    "markets": (4, "ticker, event_ticker, title, yes_sub_title, result, open_time, close_time"),
    "trades": (16, "ticker, count, yes_price, taker_side, created_time"),
}


def main() -> None:
    out = Path("data/kalshi")
    out.mkdir(parents=True, exist_ok=True)
    for name, (shards, columns) in PARTS.items():
        with tempfile.TemporaryDirectory() as folder:
            for i in range(shards):
                full = Path(folder) / "full.parquet"
                urllib.request.urlretrieve(f"{SOURCE}/{name}-{i:04d}.parquet", full)
                duckdb.execute(
                    f"COPY (SELECT {columns} FROM '{full}' WHERE regexp_matches(ticker, "
                    f"'{SERIES}')) TO '{folder}/part-{i}.parquet'"
                )
                full.unlink()
                print(f"{name} {i + 1}/{shards}")
            order = "ticker" if name == "markets" else "ticker, created_time"
            duckdb.execute(
                f"COPY (SELECT * FROM '{folder}/part-*.parquet' ORDER BY {order}) "
                f"TO '{out}/{name}.parquet'"
            )


if __name__ == "__main__":
    main()
