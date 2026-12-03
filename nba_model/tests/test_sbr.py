"""SportsbookReviewsOnline archive parser (synthetic HTML; no network)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from src.core.rawstore import OfflineCacheMiss, RawStore
from src.core.seasons import Season
from src.ingest import sbr

HEADER = ["Date", "Rot", "VH", "Team", "1st", "2nd", "3rd", "4th", "Final", "Open", "Close", "ML", "2H"]


def page(rows: list[list[str]]) -> str:
    """A season page shaped like the archive: one table, header in the first row."""
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in [HEADER, *rows])
    return f"<html><body><p>NBA odds</p><table>{body}</table></body></html>"


ROWS = [
    # home favourite: home row carries the spread (7 -> 6.5 close), visitor row the total
    ["1018", "501", "V", "Philadelphia", "30", "30", "30", "27", "117", "229", "216", "135", "110"],
    ["1018", "502", "H", "Boston", "30", "30", "30", "36", "126", "7", "6.5", "-155", "112"],
    # visitor favourite, pick'em at open, multi-word name variant
    ["1231", "503", "V", "GoldenState", "25", "25", "25", "25", "100", "pk", "2", "-130", "105"],
    ["1231", "504", "H", "LALakers", "25", "25", "25", "30", "105", "221.5", "223", "110", "108"],
    # January -> year rolls over; neutral site; missing close total
    ["105", "505", "N", "NewYork", "20", "20", "20", "20", "80", "210", "", "-200", "100"],
    ["105", "506", "N", "SanAntonio", "25", "25", "25", "25", "100", "4.5", "4", "170", "101"],
]


def test_split_line():
    assert sbr.split_line(229.0, 7.0) == (229.0, -7.0)        # home favoured
    assert sbr.split_line(2.0, 223.0) == (223.0, 2.0)         # visitor favoured
    assert sbr.split_line(0.0, 221.5) == (221.5, 0.0)         # pick'em
    t, s = sbr.split_line(float("nan"), 4.0)
    assert math.isnan(t) and math.isnan(s)


def test_parse_season():
    df = sbr.parse_season(page(ROWS), Season.parse("2022-23"))
    assert len(df) == 3
    a, b, c = df.to_dict("records")
    assert (a["game_date"], a["home"], a["away"]) == (date(2022, 10, 18), "BOS", "PHI")
    assert (a["spread_open_home"], a["spread_close_home"], a["total_open"], a["total_close"]) == (-7, -6.5, 229, 216)
    assert (a["ml_home"], a["ml_away"], a["home_final"], a["away_final"]) == (-155, 135, 126, 117)
    assert (b["home"], b["away"], b["spread_open_home"], b["spread_close_home"]) == ("LAL", "GSW", 0.0, 2.0)
    assert b["total_close"] == 223 and not b["neutral"]
    assert c["game_date"] == date(2023, 1, 5) and c["neutral"]
    assert math.isnan(c["total_close"]) and math.isnan(c["spread_close_home"])


def test_parse_rejects_odd_row_count():
    with pytest.raises(ValueError):
        sbr.parse_season(page(ROWS[:3]), Season.parse("2022-23"))


def test_implied_probabilities():
    df = sbr.implied_probabilities(sbr.parse_season(page(ROWS), Season.parse("2022-23")), "multiplicative")
    r = df.iloc[0]
    assert r["p_home_raw"] == pytest.approx(155 / 255)
    assert r["p_home_novig"] + r["p_away_novig"] == pytest.approx(1.0)
    assert r["overround"] == pytest.approx(155 / 255 + 100 / 235 - 1)
    assert (df["vig_method"] == "multiplicative").all()


class _Resp:
    def __init__(self, content: bytes):
        self.content = content


class _Http:
    def __init__(self, content: bytes):
        self.content, self.urls = content, []

    def get(self, url):
        self.urls.append(url)
        return _Resp(self.content)


def test_download_and_load_only_covered_seasons(cfg):
    store = RawStore(cfg.path("raw"))
    http = _Http(page(ROWS).encode())
    seasons = [Season.parse("2022-23"), Season.parse("2023-24")]   # archive ends with 2022-23
    paths = sbr.download(cfg, seasons, store, http)
    assert list(paths) == [Season.parse("2022-23")]
    assert http.urls == ["https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba-odds-2022-23/"]
    sbr.download(cfg, seasons, store, http)                          # cached -> no new request
    assert len(http.urls) == 1
    lines = sbr.load(cfg, seasons, store)
    assert len(lines) == 3 and "p_home_novig" in lines.columns


def test_offline_download_needs_cache(cfg):
    with pytest.raises(OfflineCacheMiss):
        sbr.download(cfg, [Season.parse("2021-22")], RawStore(cfg.path("raw")), None, offline=True)
