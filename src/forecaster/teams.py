"""One name per club, whatever the bookmaker feed or the exchange calls it."""

from __future__ import annotations

import unicodedata

# Every spelling seen in Kalshi's market titles, football-data's files and The Odds API's team
# list for the five leagues traded, folded by `fold`. A spelling that is missing here leaves the
# fixture unmatched and untraded, which is the safe failure.
_ALIASES = {
    "bournemouth": ("afc bournemouth",),
    "brighton": ("brighton and hove albion",),
    "leeds": ("leeds united",),
    "manchester united": ("man utd", "manchester utd", "man united"),
    "manchester city": ("man city",),
    "newcastle": ("newcastle united", "newcastle utd"),
    "nottingham": ("nottingham forest", "nott m forest"),
    "tottenham": ("tottenham hotspur",),
    "west ham": ("west ham united",),
    "wolverhampton": ("wolves", "wolverhampton wanderers"),
    "bilbao": ("athletic", "athletic bilbao", "ath bilbao"),
    "atletico": ("atletico madrid", "ath madrid"),
    "celta": ("celta vigo",),
    "osasuna": ("ca osasuna",),
    "oviedo": ("real oviedo",),
    "betis": ("real betis",),
    "real sociedad": ("sociedad",),
    "espanyol": ("espanol",),
    "vallecano": ("rayo vallecano",),
    "atalanta": ("atalanta bc",),
    "inter": ("inter milan",),
    "milan": ("ac milan",),
    "parma": ("parma calcio",),
    "roma": ("as roma",),
    "verona": ("hellas verona",),
    "koln": ("cologne", "1 cologne", "1 koln"),
    "bayern": ("bayern munich",),
    "bremen": ("werder bremen",),
    "dortmund": ("borussia dortmund",),
    "frankfurt": ("eintracht frankfurt", "ein frankfurt"),
    "freiburg": ("sc freiburg",),
    "gladbach": ("m gladbach", "borussia monchengladbach"),
    "hamburg": ("hamburger sv",),
    "heidenheim": ("1 heidenheim",),
    "hoffenheim": ("tsg hoffenheim",),
    "leipzig": ("rb leipzig",),
    "leverkusen": ("bayer leverkusen",),
    "mainz": ("mainz 05", "fsv mainz 05"),
    "st pauli": ("fc st pauli",),
    "stuttgart": ("vfb stuttgart",),
    "wolfsburg": ("vfl wolfsburg",),
    "brest": ("stade brest 29", "stade brestois 29"),
    "lens": ("rc lens",),
    "monaco": ("as monaco",),
    "paris saint germain": ("psg", "paris sg"),
    "rennes": ("stade rennais", "stade rennes"),
    "strasbourg": ("strasbourg alsace", "rc strasbourg alsace"),
}


def fold(name: str) -> str:
    """Fold case, accents and punctuation, and drop club-type words that carry no identity."""
    text = name.replace("´", " ").replace("ß", "ss")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    words = "".join(c if c.isalnum() else " " for c in text).split()
    return " ".join(w for w in words if w not in {"fc", "afc", "cf", "club"})


_CANONICAL = {fold(alias): name for name, aliases in _ALIASES.items() for alias in aliases}


def canonical(name: str) -> str:
    folded = fold(name)
    return _CANONICAL.get(folded, folded)
