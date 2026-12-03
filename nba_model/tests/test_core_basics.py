"""Seasons, teams and config."""

from __future__ import annotations

from datetime import date

import pytest

from src.core.config import load_config
from src.core.seasons import Season, season_flag, season_for_date, season_range
from src.core import teams


def test_season_parse_and_label():
    s = Season.parse("2024-25")
    assert s.end_year == 2025 and s.start_year == 2024 and s.label == "2024-25"
    assert Season.parse(2025) == s
    assert Season.parse("1999-00").end_year == 2000
    for bad in ("2024-26", "2024", "24-25", "abcd-ef"):
        with pytest.raises(ValueError):
            Season.parse(bad)


def test_season_range_and_dates():
    r = season_range("2020-21", "2022-23")
    assert [s.label for s in r] == ["2020-21", "2021-22", "2022-23"]
    with pytest.raises(ValueError):
        season_range("2022-23", "2020-21")
    assert season_for_date(date(2024, 10, 22)).label == "2024-25"
    assert season_for_date(date(2025, 6, 20)).label == "2024-25"
    assert Season.parse("2026-27").is_open(date(2026, 12, 3))
    assert not Season.parse("2025-26").is_open(date(2026, 12, 3))


def test_season_flags():
    flags = load_config()["season_flags"]
    s1920 = Season.parse("2019-20")
    assert season_flag(s1920, date(2020, 3, 1), flags) == "normal"
    assert season_flag(s1920, date(2020, 7, 30), flags) == "bubble"
    assert season_flag(s1920, date(2020, 10, 11), flags) == "bubble"
    assert season_flag(Season.parse("2020-21"), date(2021, 1, 5), flags) == "limited_fans"
    assert season_flag(Season.parse("2023-24"), date(2024, 1, 5), flags) == "normal"


def test_team_reference_is_consistent():
    assert len(teams.TEAMS) == 30
    for attr in ("tricode", "espn_id", "espn_abbr", "nba_id"):
        assert len({getattr(t, attr) for t in teams.TEAMS}) == 30, attr
    assert teams.tricode_from_espn_id(9) == "GSW"
    assert teams.tricode_from_espn_id("26") == "UTA"
    assert teams.tricode_from_espn_id(31) is None          # All-Star "EAST"
    assert teams.tricode_from_espn_id(None) is None
    assert teams.tricode_from_nba_id(1610612759) == "SAS"
    assert teams.tricode_from_nba_id(123) is None


def test_config_loads_and_validates(tmp_path):
    cfg = load_config()
    assert cfg.path("raw").name == "raw"
    assert cfg["ingest"]["source"] in {"sdv", "nba_api"}
    bad = tmp_path / "bad.yaml"
    bad.write_text("paths: {}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)
