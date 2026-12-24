"""Find the matches that both exchanges listed and write data/exchange/ for the replay.

Matches are paired by competition, date and team names only. Results are used for one thing: a
match on which the exchanges disagree about who won was paired wrongly, and is dropped.
"""

import re
from datetime import datetime
from pathlib import Path

import duckdb

from forecaster.kalshi import SERIES
from forecaster.teams import fold

RAW, OUT = Path("data/raw"), Path("data/exchange")

# Kalshi series, and the prefix of the same competition on Polymarket.
COMPETITIONS = {
    "EPL": "epl", "LALIGA": "lal", "SERIEA": "sea", "BUNDESLIGA": "bun", "LIGUE1": "fl1",
    "UCL": "ucl", "UEL": "uel", "UECL": "col", "MLS": "mls", "EFLCHAMPIONSHIP": "elc",
    "BRASILEIRO": "bra", "LIGAPORTUGAL": "por", "EREDIVISIE": "ere", "SAUDIPL": "spl",
    "SUPERLIG": "tur", "ALEAGUE": "aus", "SCOTTISHPREM": "scop", "LIGAMX": "mex", "AFCON": "acn",
    "ARGPREMDIV": "arg", "FACUP": "efa", "EFLCUP": "efl", "COPADELREY": "cdr",
    "COUPEDEFRANCE": "cof", "COPPAITALIA": "itc", "DFBPOKAL": "dfb", "JLEAGUE": "jap",
    "KLEAGUE": "kor", "FIFA": "fif", "BELGIANPL": "bel1",
}  # fmt: skip
SPORTS = {series.removeprefix("KX"): sport for sport, series in SERIES.items()}

# Words that many clubs share. They only break ties.
_COMMON = (
    "fc afc cf sc ac as ss ssc us cd ca ud rc rcd sv vfb vfl tsg bv fk sk if bk aj ogc osc club de "
    "la le the calcio united city real sporting sd ec cr se fr al jk kv krc rsc clube futebol "
    "esporte atletico athletic deportivo deportes 1 04 05 09 1899 1846 1907 1909 1910 1913 1901 "
    "hsc saudi"
)
COMMON = set(_COMMON.split())
# Names that share no telling word: Kalshi's, then Polymarket's, folded.
SAME = {
    ("wolverhampton", "wolves"),
    ("bilbao", "athletic"),
    ("bilbao", "athletic bilbao"),
    ("atletico", "atletico madrid"),
    ("atletico", "de atletico madrid"),
    ("atletico", "atletico de madrid"),
    ("m gladbach", "borussia monchengladbach"),
    ("stade rennes", "stade rennais"),
    ("stade rennes", "stade rennais 1901"),
    ("psg", "paris saint germain"),
    ("kairat", "qairat fk"),
    ("kairat", "kairat almaty"),
    ("olympiacos", "olympiakos sfp"),
    ("sporting lisbon", "sporting cp"),
    ("sporting", "sporting cp"),
    ("sl benfica", "sport lisboa e benfica"),
    ("benfica", "sport lisboa e benfica"),
    ("guimaraes", "vitoria sc"),
    ("nijmegen", "nec"),
    ("nijmegen", "nec nijmegen"),
    ("enschede", "twente"),
    ("alkmaar", "az"),
    ("al akhdoud", "al okhdood sc"),
    ("al ittifaq", "al ettifaq saudi"),
    ("al ittifaq", "al ettifaq"),
}
SURE, MARGIN = 0.5, 0.15


def similarity(a: str, b: str) -> float:
    """Share of the shorter name's letters found in the other. Prefixes count for a little less."""
    a, b = fold(a), fold(b)
    if (a, b) in SAME or a == b:
        return 1.0
    all_a, all_b = set(a.split()), set(b.split())
    own_a, own_b = all_a - COMMON or all_a, all_b - COMMON or all_b
    hits = 0.0
    for x in own_a:
        hits += max(
            len(x)
            if x == y
            else 0.8 * min(len(x), len(y))
            if min(len(x), len(y)) >= 4 and (x.startswith(y) or y.startswith(x))
            else 0.0
            for y in own_b
        )
    shorter = min(sum(map(len, own_a)), sum(map(len, own_b)))
    return min(1.0, hits / max(1, shorter)) + 0.1 * len(all_a & all_b & COMMON)


def pair() -> list[tuple]:
    """(event id, sport, home, away, kick-off, Polymarket event) for every sure match."""
    polymarket: dict[str, list[tuple]] = {}
    for slug, title, end in duckdb.execute(
        f"""SELECT DISTINCT event_slug, replace(event_title, ' vs ', ' vs. '),
                   end_date AT TIME ZONE 'UTC'
            FROM '{RAW}/polymarket/markets.parquet'
            WHERE slug LIKE '%-draw' AND end_date IS NOT NULL ORDER BY 1"""
    ).fetchall():
        teams = title.split(" vs. ")
        if len(teams) == 2:
            polymarket.setdefault(slug.split("-")[0], []).append((slug, teams, end))
    kalshi = duckdb.execute(
        f"""SELECT event_ticker, list(yes_sub_title ORDER BY ticker),
                   max(close_time) AT TIME ZONE 'UTC'
            FROM '{RAW}/kalshi/markets-*.parquet' WHERE contains(ticker, 'GAME-')
            GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    found = []
    for ticker, titles, closed in kalshi:
        series, suffix = ticker.split("-", 1)
        competition = series.removeprefix("KX").removesuffix("GAME")
        teams = [title for title in titles if title != "Tie"]
        date = re.match(r"\d\d[A-Z]{3}\d\d", suffix)
        if len(teams) != 2 or date is None:
            continue
        played = datetime.strptime(date[0].title(), "%y%b%d")
        scored = []
        for slug, (home, away), end in polymarket.get(COMPETITIONS[competition], []):
            if abs((end - played).total_seconds()) > 2.3 * 86400:
                continue
            for a, b in (teams, teams[::-1]):
                scored.append(
                    (min(similarity(a, home), similarity(b, away)), a, b, slug, end),
                )
        scored.sort(key=lambda s: -s[0])
        # The runner-up may be the same match the other way round, as in a derby.
        if not scored or scored[0][0] < SURE:
            continue
        if len(scored) > 1 and scored[1][0] > scored[0][0] - MARGIN:
            continue
        _, home, away, slug, end = scored[0]
        # Kalshi closes a market when the match ends, so a recorded kick-off less than 100 minutes
        # before that is wrong, and in-play prices would pass for earlier ones.
        if (closed - end).total_seconds() < 100 * 60:
            continue
        sport = SPORTS.get(competition, f"soccer_{competition.lower()}")
        found.append((f"{sport}:{suffix}", sport, home, away, end, slug, competition, suffix))
    slugs = [row[5] for row in found]
    return [row for row in found if slugs.count(row[5]) == 1]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    db.execute(
        "CREATE TABLE fixtures (event_id TEXT, sport TEXT, home TEXT, away TEXT, "
        "commence TIMESTAMP, slug TEXT, competition TEXT, suffix TEXT)"
    )
    db.executemany("INSERT INTO fixtures VALUES (?, ?, ?, ?, ?, ?, ?, ?)", pair())
    db.execute(
        f"""CREATE TABLE kalshi AS
        SELECT ticker, event_id, result, CASE
            WHEN contains(ticker, 'BTTS-') THEN 'btts'
            WHEN contains(ticker, 'TOTAL-')
                THEN 'over_' || regexp_extract(yes_sub_title, 'Over (\\d+\\.5) goals', 1)
            WHEN yes_sub_title = 'Tie' THEN 'draw'
            WHEN yes_sub_title = home THEN 'home'
            WHEN yes_sub_title = away THEN 'away' END AS contract
        FROM '{RAW}/kalshi/markets-*.parquet' JOIN fixtures
          ON split_part(ticker, '-', 2) = suffix
         AND split_part(ticker, '-', 1) IN
             ('KX' || competition || 'GAME', 'KX' || competition || 'TOTAL',
              'KX' || competition || 'BTTS')"""
    )
    db.execute(
        f"""CREATE TABLE polymarket AS
        SELECT id, event_id, regexp_extract(outcome_prices, '([0-9.]+)', 1) AS paid, CASE
            WHEN m.slug LIKE '%-draw' THEN 'draw'
            WHEN m.slug LIKE '%-btts' THEN 'btts'
            WHEN m.slug LIKE '%-total-%'
                THEN 'over_' || regexp_extract(m.slug, '-total-(\\d)pt5', 1) || '.5'
            WHEN m.slug = f.slug || '-' || split_part(f.slug, '-', 2) THEN 'home'
            WHEN m.slug = f.slug || '-' || split_part(f.slug, '-', 3) THEN 'away' END AS contract
        FROM (SELECT DISTINCT * FROM '{RAW}/polymarket/markets.parquet') m JOIN fixtures f
          ON m.event_slug IN (f.slug, f.slug || '-more-markets')
        WHERE answer1 IN ('Yes', 'Over')"""
    )
    # Some markets were recorded before they settled. Then the other exchange's result stands in.
    db.execute(
        """CREATE TABLE markets AS
        SELECT ticker, event_id, contract,
               CASE result WHEN 'yes' THEN 1.0 WHEN 'no' THEN 0.0 END::DOUBLE AS here,
               CASE WHEN paid::DOUBLE IN (0, 1) THEN paid::DOUBLE END AS there
        FROM kalshi LEFT JOIN polymarket USING (event_id, contract)
        WHERE contract IN ('home', 'draw', 'away', 'btts', 'over_1.5', 'over_2.5', 'over_3.5')"""
    )
    wrong = db.execute("SELECT DISTINCT event_id FROM markets WHERE here <> there").fetchall()
    print("paired with different results, so dropped:", [event_id for (event_id,) in wrong])
    db.executemany("DELETE FROM fixtures WHERE event_id = ?", wrong or [("",)])
    tables = {
        "fixtures": """SELECT event_id, sport, home, away, commence::TIMESTAMPTZ AS commence
            FROM fixtures ORDER BY commence, event_id""",
        "markets": """SELECT ticker, event_id, contract, coalesce(here, there) AS result
            FROM markets SEMI JOIN fixtures USING (event_id)
            WHERE coalesce(here, there) IS NOT NULL ORDER BY ticker""",
        "trades": f"""SELECT ticker, created_time AS time, yes_price / 100.0::DOUBLE AS price,
                count::DOUBLE AS count, taker_side = 'yes' AS taker_yes
            FROM '{RAW}/kalshi/trades-*.parquet' JOIN markets USING (ticker)
            JOIN fixtures USING (event_id) WHERE created_time < commence::TIMESTAMPTZ
            ORDER BY ticker, created_time, price, count""",
        # A price of the second token, NO or Under, is turned into one of the first.
        "reference": f"""SELECT event_id, contract, to_timestamp(timestamp) AS time,
                (CASE nonusdc_side WHEN 'token1' THEN price ELSE 1 - price END)::DOUBLE AS price,
                token_amount::DOUBLE AS count,
                (taker_direction = 'BUY') = (nonusdc_side = 'token1') AS taker_yes
            FROM (SELECT DISTINCT * FROM '{RAW}/polymarket/trades/*.parquet') t
            JOIN polymarket p ON t.market_id = p.id JOIN fixtures USING (event_id)
            WHERE contract IN ('home', 'draw', 'away', 'over_2.5', 'over_3.5')
              AND to_timestamp(timestamp) < commence::TIMESTAMPTZ
            ORDER BY event_id, contract, block_number, log_index""",
    }
    for name, query in tables.items():
        db.execute(f"COPY ({query}) TO '{OUT}/{name}.parquet'")
        count = db.execute(f"SELECT count(*) FROM '{OUT}/{name}.parquet'").fetchone()
        print(f"{name}: {count[0]:,}")


if __name__ == "__main__":
    main()
