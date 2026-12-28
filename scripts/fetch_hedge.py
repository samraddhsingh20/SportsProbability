"""Download the recorded trades that the hedged replay needs, and write data/hedge/.

Same two sources as fetch_exchange.py, but for two-team sports, point spreads and totals. Run
fetch_exchange.py and pair_exchanges.py first: their football matches are used as well. Takes about
15 minutes. Files that are already there are kept.

Matches are paired by sport, date and team, and spreads and totals by match and line. Results are
used for one check: contracts on which the exchanges disagree are dropped, and counted. The last
column of contracts.parquet, ``seen``, is False for what was kept for the test.
"""

import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import duckdb
import pandas as pd
from fetch_exchange import DATE, RAW, fetch_kalshi, fetch_polymarket
from pair_exchanges import OUT as FOOTBALL
from pair_exchanges import pair, similarity

from forecaster.hedged import SPLIT

HEDGE, OUT = RAW / "hedge", FOOTBALL.parent / "hedge"
SPORTS = {
    "KXNBA": "nba", "KXNFL": "nfl", "KXNHL": "nhl", "KXMLB": "mlb", "KXNCAAF": "cfb",
    "KXNCAAMB": "cbb",
}  # fmt: skip
FOOTBALL_LINES = "epl|ucl|lal|sea|bun|fl1|mls|uel|elc|por|ere|itc|efa|efl|cdr|acn"
US = "|".join(SPORTS.values())
PERIOD = "end_date BETWEEN '2025-07-31' AND '2026-02-10'"
WANTED = f"""{PERIOD} AND (
    (slug = event_slug AND regexp_matches(slug, '^({US})-[a-z0-9]+-[a-z0-9]+{DATE}$'))
    OR (regexp_matches(event_slug, '^({US}|{FOOTBALL_LINES})-.*{DATE}')
        AND regexp_matches(slug, '{DATE}-(spread-(home|away)|total)-[0-9]+pt5$')))"""
KALSHI_WANTED = "^KX((NBA|NFL|NHL|MLB|NCAAF|NCAAMB)GAME|[A-Z0-9]+(SPREAD|TOTAL))-"

# Kalshi and Polymarket shorten some team names differently.
SHORT = {
    "nba": {"sa": "sas", "gs": "gsw", "ny": "nyk", "no": "nop", "pho": "phx", "wsh": "was",
            "bk": "bkn"},
    "nfl": {"jac": "jax", "lar": "la", "wsh": "was"},
    "nhl": {"lak": "la", "sjs": "sj", "njd": "nj", "tbl": "tb", "las": "vgk", "veg": "vgk",
            "mon": "mtl", "was": "wsh", "utah": "uta", "cal": "cgy", "anh": "ana", "nas": "nsh",
            "clb": "cbj"},
    "mlb": {"az": "ari", "chw": "cws", "was": "wsh", "ath": "oak", "sfg": "sf", "sdp": "sd",
            "tbr": "tb", "kcr": "kc"},
}  # fmt: skip
# "Iowa" must not match "Iowa State Cyclones" as surely as "Iowa Hawkeyes".
MORE_NAME = {
    "state", "tech", "southern", "northern", "eastern", "western", "am", "a", "christian", "ohio",
    "central", "arlington", "san", "valley", "pine",
}  # fmt: skip
# Minutes between the start of a match and Kalshi closing its market. If the recorded start does not
# fit, it is a placeholder, and trades during the match would pass for earlier ones.
LENGTH = {
    "nfl": (150, 330), "cfb": (150, 360), "nba": (110, 270), "cbb": (90, 270), "nhl": (120, 270),
    "mlb": (110, 420),
}  # fmt: skip


def words(name: str) -> list[str]:
    name = re.sub(r"[().\-]", " ", name.lower().replace("'", "").replace("&", "and"))
    name = re.sub(r" st $", " state ", " " + " ".join(name.split()) + " ")
    return name.replace(" miami oh ", " miami ohio ").replace(" miami fl ", " miami ").split()


def college(kalshi: str, polymarket: str) -> float:
    """Kalshi names the college, Polymarket adds the nickname. 0 if they do not match."""
    a, b = words(kalshi), words(polymarket)
    if a == b:
        return 2.0
    if b[: len(a)] != a:
        return 0.0
    return 1.0 if b[len(a)] in MORE_NAME else 1.5


def start_of(recorded: datetime, closed: datetime, sport: str) -> datetime | None:
    shortest, longest = LENGTH[sport]
    for days in (0, 7):  # some recorded dates are one week late
        start = recorded - timedelta(days=days)
        if shortest <= (closed - start).total_seconds() / 60 <= longest:
            return start
    return None


def winners(kalshi: pd.DataFrame, polymarket: pd.DataFrame, dropped: Counter) -> list[dict]:
    listed = defaultdict(list)
    for row in polymarket[polymarket["slug"] == polymarket["event_slug"]].itertuples():
        sport, first, second, date = re.match(
            r"(\w+?)-(.+)-(.+)-(\d{4}-\d\d-\d\d)$", row.slug
        ).groups()
        listed[sport, date].append((row, first, second))
    games = kalshi[kalshi["series"].isin([f"{base}GAME" for base in SPORTS])]
    found = []
    for event, legs in games.groupby("event_ticker"):
        series, suffix = event.split("-", 1)
        sport = SPORTS[series.removesuffix("GAME")]
        date = datetime.strptime(suffix[:7].title(), "%y%b%d").strftime("%Y-%m-%d")
        if len(legs) != 2 or legs["result"].nunique() != 2:
            dropped["not two teams with one winner"] += 1
            continue
        a, b = legs.itertuples()
        short = SHORT.get(sport, {})
        scored = []
        for row, *codes in listed[sport, date]:
            for x, y in ((a, b), (b, a)):
                if sport in SHORT:
                    ours = [t.ticker.split("-")[-1].lower() for t in (x, y)]
                    score = float(
                        [short.get(c, c) for c in ours] == [short.get(c, c) for c in codes]
                    )
                else:
                    score = min(college(x.title, row.answer1), college(y.title, row.answer2))
                if score > 0.0:
                    scored.append((score, row, x, y))
        scored.sort(key=lambda s: -s[0])
        if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
            dropped["no sure match"] += 1
            continue
        _, row, x, y = scored[0]
        start = start_of(row.end_date, a.close_time, sport)
        if start is None:
            dropped["start unknown"] += 1
            continue
        found.append(
            {"name": event, "base": series.removesuffix("GAME"), "suffix": suffix, "slug": row.slug,
             "sport": sport, "kind": "winner", "start": start, "id": row.id, "yes": x.ticker,
             "no": y.ticker, "result": x.result == "yes", "outcome": row.outcome_prices,
             "teams": {row.answer1: x.title, row.answer2: y.title}}
        )  # fmt: skip
    return found


def lines(
    games: list[dict], kalshi: pd.DataFrame, polymarket: pd.DataFrame, dropped: Counter
) -> list[dict]:
    """Spreads and totals of the matches in ``games`` that both exchanges listed at one line."""
    parts = polymarket["slug"].str.extract(
        f"^(.*{DATE})-(spread|total)(?:-(?:home|away))?-([0-9]+)pt5$"
    )
    markets = polymarket.assign(game=parts[0], kind=parts[1], line=parts[2].astype(float) + 0.5)
    by_game = {k: v for k, v in markets.dropna(subset="game").groupby("game")}
    offers = kalshi[kalshi["series"].str.contains("(?:SPREAD|TOTAL)$")]
    parts = offers["series"].str.extract("^(.*)(SPREAD|TOTAL)$")
    offers = offers.assign(
        base=parts[0],
        kind=parts[1].str.lower(),
        line=offers["title"].str.extract(r"(?i)over (\d+\.5)")[0].astype(float),
        team=offers["title"].str.extract("^(.*?) wins by")[0],
    ).dropna(subset="line")
    by_match = {k: v for k, v in offers.groupby(["base", "suffix"])}
    found = []
    for game in games:
        ours = by_match.get((game["base"], game["suffix"]))
        theirs = by_game.get(game["slug"])
        if ours is None or theirs is None:
            continue
        football = game["sport"] == "football"
        for x in ours.itertuples():
            if football and x.kind == "total" and x.line in (2.5, 3.5):
                continue  # in data/exchange already
            same = theirs[(theirs["kind"] == x.kind) & (theirs["line"] == x.line)]
            if x.kind == "total":
                match = [m for m in same.itertuples() if m.answer1 == "Over" and len(same) == 1]
            elif football:
                match = [
                    m
                    for m in same.itertuples()
                    if similarity(x.team, m.answer1) > 0.5
                    and similarity(x.team, m.answer1) - similarity(x.team, m.answer2) > 0.3
                ]
            else:
                match = [m for m in same.itertuples() if game["teams"].get(m.answer1) == x.team]
            if len(match) != 1:
                dropped["no sure line"] += 1
                continue
            found.append(
                game | {"name": x.ticker, "kind": x.kind, "id": match[0].id, "yes": x.ticker,
                        "no": None, "result": x.result == "yes",
                        "outcome": match[0].outcome_prices}
            )  # fmt: skip
    return found


def contracts() -> pd.DataFrame:
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    kalshi = db.execute(
        f"""SELECT ticker, event_ticker, split_part(ticker, '-', 1) AS series,
                   split_part(ticker, '-', 2) AS suffix, yes_sub_title AS title, result, close_time
            FROM '{HEDGE}/kalshi/markets-*.parquet' WHERE result IN ('yes', 'no')
              AND close_time BETWEEN '2025-08-01' AND '2026-02-10' ORDER BY ticker"""
    ).df()
    polymarket = db.execute(
        f"SELECT * FROM '{HEDGE}/polymarket/markets.parquet' ORDER BY slug"
    ).df()
    dropped: Counter = Counter()
    games = winners(kalshi, polymarket, dropped)
    fixtures = pd.read_parquet(FOOTBALL / "fixtures.parquet").set_index("event_id")["commence"]
    football = [
        {"base": f"KX{competition}", "suffix": suffix, "slug": slug, "sport": "football",
         "start": fixtures[event]}
        for event, _, _, _, _, slug, competition, suffix in pair()
        if event in fixtures.index
    ]  # fmt: skip
    table = pd.DataFrame(games + lines(games + football, kalshi, polymarket, dropped))
    outcome = table["outcome"].fillna("")
    wrong = outcome.str.contains("'1', '0'", regex=False) & ~table["result"]
    wrong |= outcome.str.contains("'0', '1'", regex=False) & table["result"]
    dropped["exchanges disagree on the result"] = int(wrong.sum())
    twice = table["id"].duplicated(keep=False)
    dropped["paired twice"] = int(twice.sum())
    print(dict(dropped))
    table = table[~wrong & ~twice]
    return table.assign(
        match=table["suffix"],
        group=table["sport"] + " " + table["kind"],
        start=pd.to_datetime(table["start"], utc=True),
        result=table["result"].astype(float),
    )[["name", "match", "group", "start", "result", "id", "yes", "no"]]


def write(table: pd.DataFrame) -> None:
    """Trades of the last three days before each match, as prices of the first outcome."""
    OUT.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    db.register("paired", table)
    recent = "BETWEEN c.start - INTERVAL 3 DAY AND c.start"
    db.execute(
        f"""CREATE TABLE markets AS
        SELECT m.*, f.commence AS start, m.event_id || '|' || m.contract AS name
        FROM '{FOOTBALL}/markets.parquet' m JOIN '{FOOTBALL}/fixtures.parquet' f USING (event_id)
        SEMI JOIN '{FOOTBALL}/reference.parquet' USING (event_id, contract)"""
    )
    db.execute(
        f"""COPY (
        SELECT name, match, "group", epoch(start) AS start, result, start < '{SPLIT}' AS seen
        FROM paired UNION ALL
        SELECT name, split_part(event_id, ':', 2),
               'football ' || CASE WHEN contract LIKE 'over%' THEN 'total' ELSE 'winner' END,
               epoch(start), result, true
        FROM markets ORDER BY start, name) TO '{OUT}/contracts.parquet'"""
    )
    db.execute(
        f"""COPY (
        SELECT c.name, book, epoch(t.created_time) AS time,
               (CASE book WHEN 1 THEN 100 - yes_price ELSE yes_price END) / 100.0::DOUBLE AS price,
               count::DOUBLE AS count, (taker_side = 'yes') = (book = 0) AS buy
        FROM '{HEDGE}/kalshi/trades-*.parquet' t
        JOIN (SELECT name, start, yes AS ticker, 0 AS book FROM paired UNION ALL
              SELECT name, start, no, 1 FROM paired WHERE no IS NOT NULL) c
          ON t.ticker = c.ticker AND t.created_time {recent}
        UNION ALL
        SELECT name, 0, epoch(time), price, count, taker_yes
        FROM '{FOOTBALL}/trades.parquet' JOIN markets USING (ticker)
        ORDER BY name, book, time, buy, price, count) TO '{OUT}/kalshi.parquet'"""
    )
    db.execute(
        f"""COPY (
        SELECT name, time, price, count, buy FROM (
            SELECT c.name, t.timestamp::DOUBLE AS time, block_number, log_index,
                   (CASE nonusdc_side WHEN 'token1' THEN price ELSE 1 - price END)::DOUBLE AS price,
                   token_amount::DOUBLE AS count,
                   (taker_direction = 'BUY') = (nonusdc_side = 'token1') AS buy
            FROM (SELECT DISTINCT * FROM '{HEDGE}/polymarket/trades/*.parquet') t
            JOIN paired c ON c.id = t.market_id AND to_timestamp(t.timestamp) {recent}
            UNION ALL
            SELECT event_id || '|' || contract, epoch(time), row_number() OVER (), 0, price, count,
                   taker_yes
            FROM '{FOOTBALL}/reference.parquet')
        ORDER BY name, time, block_number, log_index, buy, price, count
        ) TO '{OUT}/polymarket.parquet'"""
    )


if __name__ == "__main__":
    fetch_kalshi(HEDGE / "kalshi", KALSHI_WANTED)
    fetch_polymarket(HEDGE / "polymarket", WANTED)
    write(contracts())
