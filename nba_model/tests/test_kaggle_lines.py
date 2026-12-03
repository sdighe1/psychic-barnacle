"""Kaggle betting-lines dataset: parsing, spread -> probability fit, download caching (no network)."""

from __future__ import annotations

import io
import json
import math
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.core.http import HttpError
from src.core.rawstore import RawStore
from src.core.seasons import Season
from src.ingest import kaggle_lines as kl

ERAS = {"espn": "2023-01-17", "sbr_median": "2025-10-21"}
CSV_COLUMNS = ["season", "date", "regular", "playoffs", "away", "home", "score_away", "score_home",
               "whos_favored", "spread", "total", "moneyline_away", "moneyline_home"]


def row(d: str, away: str, home: str, sa: int, sh: int, fav: str, spread: float, total: float,
        ml_a: float | None = None, ml_h: float | None = None, playoffs: bool = False) -> dict:
    """One dataset CSV row (only the columns the parser reads)."""
    y = date.fromisoformat(d)
    return {"season": y.year + 1 if y.month >= 7 else y.year, "date": d, "regular": not playoffs,
            "playoffs": playoffs, "away": away, "home": home, "score_away": sa, "score_home": sh,
            "whos_favored": fav, "spread": spread, "total": total,
            "moneyline_away": ml_a, "moneyline_home": ml_h}


def fit_rows(n: int = 60, sigma: float = 12.0) -> list[dict]:
    """Old-season rows with moneylines consistent with ``Phi(-spread/sigma)`` plus ~4% vig."""
    rows = []
    for i, s_home in enumerate(np.linspace(-14, 14, n)):
        p = float(norm.cdf(-s_home / sigma))

        def ml(q: float) -> float:
            q = min(q * 1.02, 0.99)
            return round(-100 * q / (1 - q)) if q >= 0.5 else round(100 * (1 - q) / q)

        fav = "home" if s_home <= 0 else "away"
        rows.append(row(f"2010-01-{1 + i % 28:02d}", "bos", "lal", 100, 101 + i, fav, abs(round(s_home, 1)),
                        210.0, ml(1 - p), ml(p)))
    return rows


def zip_bytes(rows: list[dict], name: str = "nba_2008-2026.csv") -> bytes:
    """The dataset zip as the Kaggle API serves it."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(index=False))
    return buf.getvalue()


ROWS = [
    row("2022-10-18", "phi", "bos", 117, 126, "home", 6.5, 216.0, 135, -155),       # SBR era, with ML
    row("2023-02-01", "gs", "utah", 120, 110, "away", 3.5, 230.5),                # ESPN era, away favoured
    row("2024-04-20", "wsh", "no", 100, 101, "home", 0.0, 220.0, playoffs=True),  # pick'em
    row("2025-11-01", "ny", "sa", 99, 98, "home", 2.0, 225.5),                    # SBR-median era
]


def test_normalize_maps_teams_signs_and_eras():
    df = kl.normalize(pd.DataFrame(ROWS), ERAS)
    a, b, c, d = df.to_dict("records")
    assert (a["home"], a["away"], a["season"], a["era"]) == ("BOS", "PHI", "2022-23", "sbr")
    assert a["spread_close_home"] == -6.5 and a["ml_home"] == -155 and a["ml_away"] == 135
    assert (b["home"], b["away"], b["era"]) == ("UTA", "GSW", "espn")
    assert b["spread_close_home"] == 3.5 and math.isnan(b["ml_home"])
    assert (c["home"], c["away"], c["spread_close_home"], c["playoffs"]) == ("NOP", "WAS", 0.0, True)
    assert (d["home"], d["away"], d["era"], d["season"]) == ("SAS", "NYK", "sbr_median", "2025-26")
    assert d["home_final"] == 98 and d["total_close"] == 225.5


def test_normalize_drops_bad_or_one_sided_moneylines_and_keeps_unknown_codes():
    bad = [row("2010-01-02", "xyz", "bos", 90, 100, "home", 4.0, 200.0, 0, -180),
           row("2010-01-03", "bos", "chi", 90, 100, "home", 4.0, 200.0, None, -180)]
    df = kl.normalize(pd.DataFrame(bad), ERAS)
    assert df["ml_home"].isna().all() and df["ml_away"].isna().all()
    assert df.loc[0, "away"] == "XYZ"                     # matcher will call it non_nba_team


def test_spread_prob():
    assert kl.spread_prob(0.0, 11.5) == pytest.approx(0.5)
    assert kl.spread_prob(-11.5, 11.5) == pytest.approx(norm.cdf(1.0))
    assert kl.spread_prob(np.array([-3.0, 3.0]), 12.0).sum() == pytest.approx(1.0)


def test_fit_spread_sigma_recovers_sigma():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.uniform(-15, 15, 500))
    p = pd.Series(norm.cdf(-s / 12.0) + rng.normal(0, 0.005, 500))
    fit = kl.fit_spread_sigma(s, p)
    assert fit["sigma"] == pytest.approx(12.0, abs=0.15) and fit["n"] == 500 and fit["rmse"] < 0.01
    with pytest.raises(ValueError):
        kl.fit_spread_sigma(s[:10], p[:10])


class _Resp:
    def __init__(self, content: bytes):
        self.content = content


class _Http:
    def __init__(self, content: bytes | None = None, error: Exception | None = None):
        self.content, self.error, self.urls = content, error, []

    def get(self, url):
        self.urls.append(url)
        if self.error:
            raise self.error
        return _Resp(self.content)


def test_download_caches_pinned_version_and_load(cfg):
    store = RawStore(cfg.path("raw"))
    http = _Http(zip_bytes(ROWS + fit_rows()))
    p = kl.download(cfg, store, http)
    assert p is not None and p.name.endswith("_v4.zip")
    assert http.urls == ["https://www.kaggle.com/api/v1/datasets/download/"
                         "cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024?datasetVersionNumber=4"]
    kl.download(cfg, store, http)                                    # pinned version: cached forever
    assert len(http.urls) == 1
    lines, fit = kl.load(cfg, [Season.parse("2022-23"), Season.parse("2023-24")], store)
    assert sorted(lines["season"]) == ["2022-23", "2022-23", "2023-24"]
    assert {"p_home_novig", "era", "playoffs"} <= set(lines.columns)
    assert fit is not None and fit["n"] == 61 and 10 < fit["sigma"] < 14   # all seasons' moneyline rows


def test_download_refused_returns_none_and_load_is_empty(cfg):
    store = RawStore(cfg.path("raw"))
    http = _Http(error=HttpError("https://www.kaggle.com/x", 401, "request failed"))
    assert kl.download(cfg, store, http) is None
    lines, fit = kl.load(cfg, [Season.parse("2024-25")], store)
    assert lines.empty and fit is None and "spread_close_home" in lines.columns


def test_disabled(cfg):
    cfg.data["markets"]["kaggle"]["enabled"] = False
    http = _Http(zip_bytes(ROWS))
    assert kl.download(cfg, RawStore(cfg.path("raw")), http) is None and http.urls == []


def test_local_credentials(tmp_path):
    assert kl.local_credentials({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, tmp_path) == ("u", "k")
    assert kl.local_credentials({}, tmp_path) is None
    (tmp_path / ".kaggle").mkdir()
    (tmp_path / ".kaggle" / "kaggle.json").write_text(json.dumps({"username": "a", "key": "b"}))
    assert kl.local_credentials({}, tmp_path) == ("a", "b")
    other = tmp_path / "cfgdir"
    other.mkdir()
    (other / "kaggle.json").write_text(json.dumps({"username": "c", "key": "d"}))
    assert kl.local_credentials({"KAGGLE_CONFIG_DIR": str(other)}, tmp_path) == ("c", "d")
