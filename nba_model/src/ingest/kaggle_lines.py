"""Kaggle "NBA Betting Data" (user ``cviaxmiwnptr``): sportsbook closing lines after the SBR archive ends.

Dataset: https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024
(title "NBA Betting Data | October 2007 to June 2026", licence CC0 public domain). It is one CSV with one
row per game: date, home/away (lower-case ESPN abbreviations), final score, the favourite, the point spread
(always positive, for the favourite), the total, and the American moneylines when known.

Eras, from the dataset's description (checked Dec 2026):

* ``sbr``: Oct 2007 to Jan 16, 2023. Scraped from SportsbookReviewsOnline. On our 2020-21 to Jan 2023
  overlap, the spread and total equal SBR's **closing** values on 99.9% of games and the moneylines on 100%.
* ``espn``: Jan 17, 2023 to Jun 22, 2025. From ESPN game pages. **Spread and total only, no moneyline.**
* ``sbr_median``: from Oct 21, 2025. Median odds listed on sportsbookreview.com. Spread and total only.

Where there is no moneyline, the win probability comes from the spread: ``p_home = Phi(-spread_home / sigma)``.
``sigma`` is fitted by least squares so that this matches the no-vig moneyline probability on games that
have both. The fit is market-to-market and never uses game results; see :func:`fit_spread_sigma`.

Download: Kaggle API ``GET {api_base}/datasets/download/{owner}/{slug}?datasetVersionNumber=N`` returns a
zip file. The version is pinned in ``config.yaml``, so the raw file never changes and is cached forever.

Credentials: the Kaggle API needs a Kaggle account's API key. In the cloud environment the network proxy
adds it to requests for ``www.kaggle.com``, so no key is stored in this repository or in a variable.
Elsewhere, set ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` or put ``kaggle.json`` in ``~/.kaggle`` (or
``$KAGGLE_CONFIG_DIR``). Without credentials, the download is skipped with a warning and the market stage
continues without this source.
"""

from __future__ import annotations

import json
import logging
import os
import zipfile
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from ..core.config import Config
from ..core.http import HttpError, PoliteSession
from ..core.rawstore import RawStore
from ..core.seasons import Season
from ..core.teams import TEAMS
from .sbr import LINE_COLUMNS, implied_probabilities

log = logging.getLogger(__name__)

SOURCE = "kaggle"
ERA_SBR, ERA_ESPN, ERA_SBR_MEDIAN = "sbr", "espn", "sbr_median"
CODE_TO_TRICODE: dict[str, str] = {t.espn_abbr.lower(): t.tricode for t in TEAMS}
KAGGLE_COLUMNS: dict[str, str] = {**LINE_COLUMNS, "era": "string", "playoffs": "bool"}


def _kcfg(cfg: Config) -> dict[str, Any]:
    return cfg["markets"]["kaggle"]


def raw_name(kcfg: Mapping[str, Any]) -> str:
    """Cache file name for the pinned dataset version, e.g. ``owner__slug_v4.zip``."""
    owner, slug = str(kcfg["dataset"]).split("/")
    return f"{owner}__{slug}_v{int(kcfg['version'])}.zip"


def download_url(kcfg: Mapping[str, Any]) -> str:
    """Kaggle API URL of the pinned dataset version's zip file."""
    base = str(kcfg["api_base"]).rstrip("/")
    return f"{base}/datasets/download/{kcfg['dataset']}?datasetVersionNumber={int(kcfg['version'])}"


def local_credentials(env: Mapping[str, str] | None = None, home: Path | None = None) -> tuple[str, str] | None:
    """Kaggle ``(username, key)`` from ``KAGGLE_USERNAME``/``KAGGLE_KEY`` or ``kaggle.json``, if present.

    Returns ``None`` when there are none (e.g. in the cloud environment, where the proxy adds them).
    """
    env = os.environ if env is None else env
    user, key = env.get("KAGGLE_USERNAME"), env.get("KAGGLE_KEY")
    if user and key:
        return user, key
    cfg_dir = Path(env["KAGGLE_CONFIG_DIR"]) if env.get("KAGGLE_CONFIG_DIR") else (home or Path.home()) / ".kaggle"
    f = cfg_dir / "kaggle.json"
    if f.is_file():
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("username") and j.get("key"):
            return str(j["username"]), str(j["key"])
    return None


def session(cfg: Config) -> PoliteSession:
    """Polite HTTP session, with Basic auth only if local Kaggle credentials exist.

    ``requests`` drops the Authorization header when Kaggle redirects to the signed storage URL.
    """
    http = PoliteSession.from_config(cfg["ingest"]["http"])
    creds = local_credentials()
    if creds:
        http.session.auth = creds
    return http


def download(cfg: Config, store: RawStore, http: PoliteSession | None, offline: bool = False,
             refresh: bool = False) -> Path | None:
    """Cache the pinned dataset zip. Returns ``None`` (with a warning) if disabled or the API refuses."""
    k = _kcfg(cfg)
    if not k.get("enabled", True):
        return None
    try:
        return store.fetch(SOURCE, raw_name(k), download_url(k), http, max_age=None,
                           offline=offline, refresh=refresh)
    except HttpError as exc:
        log.warning("kaggle download skipped (%s). Credentials are needed: see src/ingest/kaggle_lines.py", exc)
        return None


def read_zip(path: Path, member: str | None = None) -> pd.DataFrame:
    """The dataset's CSV from the zip (the only ``.csv`` unless ``member`` is given)."""
    with zipfile.ZipFile(path) as z:
        names = [member] if member else [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one CSV in {path.name}, found {names}")
        with z.open(names[0]) as fh:
            return pd.read_csv(fh)


def era_of(d: date, era_starts: Mapping[str, str]) -> str:
    """Which source era a game date belongs to (``era_starts``: era -> first date)."""
    espn = date.fromisoformat(str(era_starts[ERA_ESPN]))
    median = date.fromisoformat(str(era_starts[ERA_SBR_MEDIAN]))
    if d >= median:
        return ERA_SBR_MEDIAN
    return ERA_ESPN if d >= espn else ERA_SBR


def _moneyline(s: pd.Series) -> pd.Series:
    """American odds; values that are not valid odds (|o| < 100) become NaN."""
    x = pd.to_numeric(s, errors="coerce").astype(float)
    return x.where(x.abs() >= 100)


def normalize(raw: pd.DataFrame, era_starts: Mapping[str, str]) -> pd.DataFrame:
    """Dataset CSV -> the common lines schema (``sbr.LINE_COLUMNS``) plus ``era`` and ``playoffs``.

    ``spread_close_home`` is negative when the home team is favoured. Unknown team codes are kept
    upper-cased so the matcher reports them as ``non_nba_team``.
    """
    def team(s: pd.Series) -> pd.Series:
        low = s.astype(str).str.strip().str.lower()
        return low.map(CODE_TO_TRICODE).fillna(low.str.upper())

    spread = pd.to_numeric(raw["spread"], errors="coerce").astype(float).abs()
    fav = raw["whos_favored"].astype("string").str.strip().str.lower()
    home_spread = np.where(fav.eq("home").fillna(False), -spread,
                           np.where(fav.eq("away").fillna(False), spread, np.nan))
    home_spread = np.where(spread == 0, 0.0, home_spread)
    gdate = pd.to_datetime(raw["date"]).dt.date
    out = pd.DataFrame({
        "source": SOURCE,
        "season": raw["season"].map(lambda y: Season.parse(int(y)).label),
        "game_date": gdate,
        "home": team(raw["home"]), "away": team(raw["away"]),
        "neutral": False,
        "home_final": pd.to_numeric(raw["score_home"], errors="coerce"),
        "away_final": pd.to_numeric(raw["score_away"], errors="coerce"),
        "ml_home": _moneyline(raw["moneyline_home"]), "ml_away": _moneyline(raw["moneyline_away"]),
        "spread_open_home": np.nan, "spread_close_home": home_spread,
        "total_open": np.nan, "total_close": pd.to_numeric(raw["total"], errors="coerce").astype(float),
        "rot_home": pd.NA,
        "era": gdate.map(lambda d: era_of(d, era_starts)),
        "playoffs": raw["playoffs"].astype(bool),
    })
    # a moneyline is only usable as a pair
    one_side = out["ml_home"].isna() | out["ml_away"].isna()
    out.loc[one_side, ["ml_home", "ml_away"]] = np.nan
    return out.astype(KAGGLE_COLUMNS)


def spread_prob(spread_home: pd.Series | np.ndarray | float, sigma: float) -> np.ndarray:
    """Home win probability implied by the home spread: ``Phi(-spread_home / sigma)``."""
    return norm.cdf(-np.asarray(spread_home, dtype=float) / float(sigma))


def fit_spread_sigma(spread_home: pd.Series, p_home_novig: pd.Series,
                     bounds: tuple[float, float] = (4.0, 30.0)) -> dict[str, float]:
    """Least-squares ``sigma`` so that ``Phi(-spread/sigma)`` matches the no-vig moneyline probability.

    Uses only market prices (no game results). Returns ``sigma``, the number of games ``n`` and the RMSE
    in probability units.
    """
    s = np.asarray(spread_home, dtype=float)
    p = np.asarray(p_home_novig, dtype=float)
    ok = np.isfinite(s) & np.isfinite(p)
    s, p = s[ok], p[ok]
    if len(s) < 50:
        raise ValueError(f"too few games with both a spread and a moneyline to fit sigma ({len(s)})")
    res = minimize_scalar(lambda sig: float(np.mean((norm.cdf(-s / sig) - p) ** 2)),
                          bounds=bounds, method="bounded", options={"xatol": 1e-4})
    return {"sigma": float(res.x), "n": int(len(s)), "rmse": float(np.sqrt(res.fun))}


def load(cfg: Config, seasons: list[Season], store: RawStore) -> tuple[pd.DataFrame, dict[str, float] | None]:
    """Cached dataset -> (lines for ``seasons`` with moneyline probabilities, spread-sigma fit).

    ``sigma`` is fitted on **every** dataset row with both a spread and a moneyline (all of them are from
    before Jan 17, 2023, i.e. before the rows it is applied to). Returns an empty frame and ``None`` when
    the dataset is not cached or disabled.
    """
    k = _kcfg(cfg)
    empty = pd.DataFrame({c: pd.Series(dtype=t) for c, t in KAGGLE_COLUMNS.items()})
    if not k.get("enabled", True):
        return empty, None
    p = store.path_for(SOURCE, raw_name(k))
    if not p.exists():
        return empty, None
    allrows = implied_probabilities(normalize(read_zip(p, k.get("csv_member")), k["era_starts"]),
                                    cfg["markets"]["vig_method"])
    fit = None
    try:
        fit = fit_spread_sigma(allrows["spread_close_home"], allrows["p_home_novig"])
    except ValueError as exc:
        log.warning("kaggle: %s", exc)
    labels = {s.label for s in seasons}
    return allrows[allrows["season"].isin(labels)].reset_index(drop=True), fit
