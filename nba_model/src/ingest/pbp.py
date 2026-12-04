"""Play-by-play -> **stints**: stretches of a game with the same ten players on the court.

Source: the sportsdataverse mirror of ESPN play-by-play (``ingest.sdv.files.play_by_play``), cached like
the other raw files. ESPN logs substitutions (``athlete_id_1`` enters for ``athlete_id_2``) but not who
is on the court when a period starts, so:

* **period 1** starts with the box score's starters;
* **later periods**: a player who appears in an event of the period before being subbed in was on the
  court at its start. Technical fouls, ejections and coach's challenges are ignored for this (bench
  players and coaches appear in them). If fewer than five are found, players on the court at the end of
  the previous period who are not seen being subbed in fill the gap (they played the period without
  an event). A period whose start can't be resolved to exactly 5 + 5 is dropped.

Events are ordered by period, then game clock, then ``sequence_number`` (the sequence alone is not always
chronological: corrections are appended). A stint ends at every substitution and at the end of each period. Its points are the change in the
running score; its length is game-clock seconds. It also counts each side's 3-point and free-throw
attempts and makes (``h_fg3a`` ... ``a_ftm``; the shooter's side; ``points_attempted`` 3 or 1, or, where that
field is empty (most games before 2024-25), a shooting play of type "Free Throw ..." or one :func:`_is_three`
reads as a three: made threes are exact, missed ones are inferred from the text and the shot location, which
puts a game's 3-point attempts within 2 of the box score in about 9 games in 10). From 2025-26 the box score books end-of-quarter heaves as team attempts, so the play-by-play
counts about one more 3-point attempt per game than the players' box scores. Zero-length stints (several substitutions at one
stoppage) carry no weight later. Player ids are ESPN athlete ids as strings, as in ``player_games``.
QA per game: share of game time with a valid 5 + 5 lineup and the mean absolute difference between each
player's stint minutes and his box-score minutes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..core.config import Config
from ..core.http import PoliteSession
from ..core.rawstore import OfflineCacheMiss, RawStore
from ..core.seasons import Season
from . import sdv

log = logging.getLogger(__name__)

KIND = "play_by_play"
COLUMNS = ["game_id", "period_number", "sequence_number", "type_text", "clock_minutes", "clock_seconds",
           "home_score", "away_score", "athlete_id_1", "athlete_id_2", "athlete_id_3", "points_attempted",
           "scoring_play", "shooting_play", "text", "score_value", "coordinate_x_raw", "coordinate_y_raw"]
SHOTS = ("fg3a", "fg3m", "fta", "ftm")
IGNORE_FOR_LINEUP = ("Technical Foul", "Double Technical Foul", "Ejection", "Delay Technical",
                     "Hanging Technical Foul", "Excess Timeout Technical", "Too Many Players Technical")
SIDES = ("home", "away")
STINT_COLUMNS = ["game_id", "period", "start_s", "end_s", "seconds", "home_pts", "away_pts",
                 *[f"h{i}" for i in range(1, 6)], *[f"a{i}" for i in range(1, 6)],
                 *[f"h_{x}" for x in SHOTS], *[f"a_{x}" for x in SHOTS]]


def period_length(p: int) -> float:
    """Seconds in period ``p`` (12-minute quarters, 5-minute overtimes)."""
    return 720.0 if p <= 4 else 300.0


def period_start(p: int) -> float:
    """Game seconds elapsed when period ``p`` starts."""
    return sum(period_length(k) for k in range(1, p))


def download(cfg: Config, seasons: list[Season], store: RawStore, http: PoliteSession | None, today: date,
             offline: bool = False, refresh: bool = False) -> dict[Season, Path]:
    """Cache the play-by-play file of each season (open seasons refreshed like the other sdv files).

    Play-by-play is optional: offline, a season without a cached file is skipped with a warning.
    """
    if KIND not in cfg["ingest"]["sdv"]["files"]:
        return {}
    max_age_open = timedelta(hours=float(cfg["ingest"].get("open_season_max_age_hours", 12)))
    out = {}
    for season in seasons:
        try:
            out[season] = store.fetch(sdv.SOURCE, sdv.raw_name(KIND, season), sdv.raw_url(cfg, KIND, season), http,
                                      max_age=max_age_open if season.is_open(today) else None,
                                      offline=offline, refresh=refresh)
        except OfflineCacheMiss:
            log.warning("no cached play-by-play for %s (offline): player ratings will skip it", season.label)
    return out


def _ids(col: pd.Series) -> list[str | None]:
    v = pd.to_numeric(col, errors="coerce").astype("Int64")
    return [None if x is pd.NA else str(x) for x in v.tolist()]


def _prepare(ev: pd.DataFrame) -> pd.DataFrame:
    """String ids, clock seconds remaining, and chronological order (game, period, clock, sequence).

    ``sequence_number`` is not always chronological (late corrections are appended), so the clock leads.
    """
    ev = ev.copy()
    ev["game_id"] = ev["game_id"].astype(str)
    ev["type_text"] = ev["type_text"].fillna("").astype(str)
    for i in (1, 2, 3):
        ev[f"_a{i}"] = _ids(ev[f"athlete_id_{i}"])
    ev["_seq"] = pd.to_numeric(ev["sequence_number"], errors="coerce")
    pa = pd.to_numeric(ev["points_attempted"], errors="coerce") if "points_attempted" in ev.columns \
        else pd.Series(np.nan, index=ev.index)
    if "shooting_play" in ev.columns:
        # before 2024-25 ``points_attempted`` is mostly empty: read the shot type from the event instead
        shooting = ev["shooting_play"].fillna(False).astype(bool)
        guess = np.where(ev["type_text"].str.startswith("Free Throw"), 1, np.where(_is_three(ev), 3, 2))
        pa = pa.fillna(pd.Series(np.where(shooting, guess, 0), index=ev.index))
    ev["_pa"] = pa.fillna(0).astype(int)
    ev["_made"] = ev["scoring_play"].fillna(False).astype(bool) if "scoring_play" in ev.columns else False
    ev["_rem"] = ev["clock_minutes"].astype(float) * 60 + ev["clock_seconds"].astype(float)
    return ev.sort_values(["game_id", "period_number", "_rem", "_seq"], ascending=[True, True, False, True],
                          kind="stable")


def _infer_start(ev: list[tuple], side: dict[str, str], prev_on: dict[str, list[str]]) -> dict[str, list[str]] | None:
    """Who was on the court when a period started (see module docstring); ``None`` if unresolved."""
    start: dict[str, list[str]] = {"home": [], "away": []}
    seen: set[str] = set()
    for typ, a1, a2, a3 in ev:
        if typ == "Substitution":
            a_in, a_out = a1, a2
            if a_out in side and a_out not in seen:
                start[side[a_out]].append(a_out)
            for a in (a_in, a_out):
                if a is not None:
                    seen.add(a)
            continue
        if typ in IGNORE_FOR_LINEUP or typ.startswith("Coach's Challenge"):
            continue
        for a in (a1, a2, a3):
            if a in side and a not in seen:
                start[side[a]].append(a)
                seen.add(a)
    for s in SIDES:
        for a in prev_on[s]:
            if len(start[s]) >= 5:
                break
            if a not in seen:
                start[s].append(a)
        if len(start[s]) != 5:
            return None
    return start


def _is_three(ev: pd.DataFrame) -> np.ndarray:
    """Field-goal attempt from beyond the arc, for events without ``points_attempted``.

    A made three scores 3 (``score_value``; exact). A miss: the text says "three point", or its distance
    ("26-foot") is at least 24 feet, or, with no distance in the text, the shot location (``coordinate_*_raw``,
    feet; basket at x = 25, y = 5.25) is at least 23.5 feet out or in the corner (|x - 25| >= 22, y <= 14).
    """
    n = len(ev)
    col = lambda c: ev[c] if c in ev.columns else pd.Series(np.nan, index=ev.index)    # noqa: E731
    txt = col("text").fillna("").astype(str)
    feet = pd.to_numeric(txt.str.extract(r"(\d+)-foot")[0], errors="coerce")
    x = pd.to_numeric(col("coordinate_x_raw"), errors="coerce")
    y = pd.to_numeric(col("coordinate_y_raw"), errors="coerce")
    far = (np.hypot(x - 25.0, y - 5.25) >= 23.5) | (((x - 25.0).abs() >= 22.0) & (y <= 14.0))
    three = (txt.str.contains("three point", case=False) | pd.to_numeric(col("score_value"), errors="coerce").eq(3)
             | feet.ge(24) | (feet.isna() & far.fillna(False)))
    return three.to_numpy(bool) if n else np.zeros(0, bool)


def parse_game(ev: pd.DataFrame, side: dict[str, str], starters: dict[str, list[str]], game_id: str
               ) -> list[dict[str, Any]]:
    """Stints of one game. ``ev``: its play-by-play rows; ``side``: player -> home/away; ``starters`` per side."""
    if "_rem" not in ev.columns:
        ev = _prepare(ev)
    rows: list[dict[str, Any]] = []
    on: dict[str, list[str]] = {s: list(starters.get(s, [])) for s in SIDES}
    score = (0.0, 0.0)
    shots = {s: dict.fromkeys(SHOTS, 0) for s in SIDES}          # running counts per side
    for p, evp in ev.groupby("period_number", sort=True):
        p = int(p)
        t0, plen = period_start(p), period_length(p)
        recs = list(zip(evp["type_text"].tolist(), evp["_a1"].tolist(), evp["_a2"].tolist(), evp["_a3"].tolist()))
        pas, made = evp["_pa"].to_numpy(int), evp["_made"].to_numpy(bool)
        remaining = evp["_rem"].to_numpy(float)
        hs, as_ = evp["home_score"].to_numpy(float), evp["away_score"].to_numpy(float)
        if p > 1:
            start = _infer_start(recs, side, on)
        else:
            start = on if all(len(on[s]) == 5 for s in SIDES) else _infer_start(recs, side, {s: [] for s in SIDES})
        valid = start is not None
        on = {s: list(start[s]) for s in SIDES} if valid else {s: [] for s in SIDES}
        st_t, st_score = t0, score
        st_shots = {s: dict(shots[s]) for s in SIDES}

        def close(t_end: float, sc: tuple[float, float]) -> None:
            if valid and all(len(on[s]) == 5 for s in SIDES):
                rows.append({"game_id": game_id, "period": p, "start_s": st_t, "end_s": t_end,
                             "seconds": max(t_end - st_t, 0.0), "home_pts": sc[0] - st_score[0],
                             "away_pts": sc[1] - st_score[1],
                             **{f"h{i + 1}": x for i, x in enumerate(sorted(on["home"]))},
                             **{f"a{i + 1}": x for i, x in enumerate(sorted(on["away"]))},
                             **{f"{s[0]}_{x}": shots[s][x] - st_shots[s][x] for s in SIDES for x in SHOTS}})

        for k, (typ, a1, a2, _a3) in enumerate(recs):
            sc = (hs[k], as_[k]) if np.isfinite(hs[k]) and np.isfinite(as_[k]) else score
            if pas[k] in (1, 3) and a1 in side:
                kind = "fg3" if pas[k] == 3 else "ft"
                shots[side[a1]][f"{kind}a"] += 1
                shots[side[a1]][f"{kind}m"] += int(made[k])
            if typ == "Substitution" and a1 in side and a2 in side and side[a1] == side[a2]:
                t = max(t0 + plen - remaining[k], st_t) if np.isfinite(remaining[k]) else st_t
                close(t, sc)
                s = side[a1]
                if a2 in on[s]:
                    on[s].remove(a2)
                else:
                    valid = False                  # lineup lost track: drop the rest of the period
                if a1 not in on[s]:
                    on[s].append(a1)
                st_t, st_score = t, sc
                st_shots = {s: dict(shots[s]) for s in SIDES}
            score = sc
        close(t0 + plen, score)
    return rows


def build_stints(pbp: pd.DataFrame, player_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stints for every game in ``pbp`` that has player rows, plus per-game QA."""
    pg = player_games.assign(player_id=player_games["player_id"].astype(str), game_id=player_games["game_id"].astype(str))
    side_of = {gid: dict(zip(g["player_id"], np.where(g["is_home"].astype(bool), "home", "away")))
               for gid, g in pg.groupby("game_id", sort=False)}
    starters = {gid: {s: g.loc[g["starter"].fillna(False).astype(bool) & (g["is_home"].astype(bool) == (s == "home")),
                               "player_id"].tolist() for s in SIDES}
                for gid, g in pg.groupby("game_id", sort=False)}
    box_min = pg.set_index(["game_id", "player_id"])["minutes"].astype(float)
    box_shots = (pg.assign(**{c: pd.to_numeric(pg[c], errors="coerce") if c in pg.columns else np.nan
                              for c in ("fg3a", "fta")}).groupby("game_id")[["fg3a", "fta"]].sum(min_count=1))
    ev = _prepare(pbp[[c for c in COLUMNS if c in pbp.columns]])
    out, qa = [], []
    for gid, g in ev.groupby("game_id", sort=False):
        if gid not in side_of:
            continue
        rows = parse_game(g, side_of[gid], starters[gid], gid)
        out.extend(rows)
        total = sum(period_length(int(p)) for p in g["period_number"].unique())
        valid = sum(r["seconds"] for r in rows)
        mins: dict[str, float] = {}
        for r in rows:
            for c in (*[f"h{i}" for i in range(1, 6)], *[f"a{i}" for i in range(1, 6)]):
                mins[r[c]] = mins.get(r[c], 0.0) + r["seconds"] / 60.0
        bm = box_min.loc[gid].dropna() if gid in box_min.index.get_level_values(0) else pd.Series(dtype=float)
        bm = bm[bm > 0]
        diff = float(np.mean([abs(mins.get(p, 0.0) - m) for p, m in bm.items()])) if len(bm) else np.nan
        gaps = {}
        for x in ("fg3a", "fta"):
            box = box_shots[x].get(gid, np.nan) if gid in box_shots.index else np.nan
            gaps[f"{x}_gap"] = abs(sum(r[f"h_{x}"] + r[f"a_{x}"] for r in rows) - box) if np.isfinite(box) else np.nan
        qa.append({"game_id": gid, "stints": len(rows), "game_seconds": total, "valid_seconds": valid,
                   "valid_share": valid / total if total else np.nan, "minutes_mae": diff, **gaps})
    return pd.DataFrame(out, columns=STINT_COLUMNS), pd.DataFrame(qa)


PARSER_VERSION = 5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_stints(cfg: Config, seasons: list[Season], store: RawStore, player_games: pd.DataFrame,
                cache_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stints + QA for every cached season (seasons without a play-by-play file are skipped).

    With ``cache_dir``, each season's result is kept as ``stints_<year>.parquet`` / ``stints_qa_<year>.parquet``
    and rebuilt only when the raw file, the season's player rows or :data:`PARSER_VERSION` change.
    """
    parts, qas = [], []
    for season in seasons:
        path = store.path_for(sdv.SOURCE, sdv.raw_name(KIND, season))
        if not path.exists():
            log.warning("no play-by-play for %s: skipped", season.label)
            continue
        pgs = player_games[player_games["season"].astype(str).eq(season.label)]
        key = {"raw_sha256": _sha256(path), "parser": PARSER_VERSION,
               "player_rows": int(len(pgs)), "player_minutes": round(float(pgs["minutes"].fillna(0).sum()), 3)}
        st = qa = None
        if cache_dir is not None:
            cs, cq, ck = (cache_dir / f"stints_{season.end_year}.parquet",
                          cache_dir / f"stints_qa_{season.end_year}.parquet", cache_dir / f"stints_{season.end_year}.json")
            if cs.exists() and cq.exists() and ck.exists() and json.loads(ck.read_text()) == key:
                st, qa = pd.read_parquet(cs), pd.read_parquet(cq)
        if st is None:
            have = set(pq.read_schema(path).names)          # older files may lack the shot columns
            st, qa = build_stints(pd.read_parquet(path, columns=[c for c in COLUMNS if c in have]), pgs)
            qa = qa.assign(season=season.label)
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                st.to_parquet(cs, index=False)
                qa.to_parquet(cq, index=False)
                ck.write_text(json.dumps(key))
        parts.append(st)
        qas.append(qa)
    if not parts:
        return pd.DataFrame(columns=STINT_COLUMNS), pd.DataFrame()
    return pd.concat(parts, ignore_index=True), pd.concat(qas, ignore_index=True)


def qa_summary(qa: pd.DataFrame) -> dict[str, Any]:
    """Per-season and overall QA: games, share of game time with a valid lineup, minutes error."""
    if qa.empty:
        return {}

    def one(d: pd.DataFrame) -> dict[str, float]:
        full = d[d["valid_share"] >= 1 - 1e-9]
        out = {"games": int(len(d)), "stints": int(d["stints"].sum()),
               "valid_share": round(float(d["valid_seconds"].sum() / d["game_seconds"].sum()), 4),
               "games_valid_below_95pct": int((d["valid_share"] < 0.95).sum()),
               "minutes_mae_median": round(float(d["minutes_mae"].median()), 3)}
        for x in ("fg3a", "fta"):                 # fully tracked games: stint attempts = box-score attempts
            if f"{x}_gap" in d.columns and len(full):
                out[f"{x}_match_full_games"] = round(float((full[f"{x}_gap"] == 0).mean()), 4)
                out[f"{x}_within2_full_games"] = round(float((full[f"{x}_gap"] <= 2).mean()), 4)
        return out

    return {"overall": one(qa), "by_season": {str(k): one(d) for k, d in qa.groupby("season", sort=True)}}
