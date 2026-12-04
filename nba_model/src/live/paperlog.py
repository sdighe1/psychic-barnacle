"""The persistent paper-trading log (SQLite), append-only.

Tables (one SQLite file, ``live.log_path``):

* ``runs``         - one row per run of :mod:`src.live.daily`: when, the as-of time, how fresh the game data
  was, the code and config versions, the model's training seasons and the strategy settings.
* ``predictions``  - per run and upcoming game: the model's margin, total, home win probability, ``sigma``
  and ``total_sd``, and hours to tip-off.
* ``quotes``       - per run and contract: the Kalshi bid / ask / mid / last price / volume / open interest.
* ``decisions``    - **one per game and market** (``UNIQUE(game_id, market)``): the best side at the first
  run inside the decision window, its edge, and whether it is a paper bet (``bet = 1``: edge >= threshold).
  Later runs never change a decision.
* ``settlements``  - one per decision once the game is over: closing quote, result (and where it came
  from), win, profit, CLV.
* ``outcomes``     - final scores as they reach the games table.

Rows are only ever inserted (``INSERT OR IGNORE`` on the keys above); nothing is updated or deleted.
Every table can be exported to CSV (:func:`export_csv`) and a missing database restored from that export
(:func:`restore_csv`), so the log can live in git when the machine running it is not persistent.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# table -> (columns with types, table constraints)
SCHEMA: dict[str, tuple[tuple[tuple[str, str], ...], str]] = {
    "runs": ((("run_id", "TEXT PRIMARY KEY"), ("started_utc", "TEXT NOT NULL"), ("finished_utc", "TEXT"),
              ("as_of_utc", "TEXT NOT NULL"), ("data_through_utc", "TEXT"), ("data_lag_hours", "REAL"),
              ("git_sha", "TEXT"), ("config_sha256", "TEXT"), ("fit_on", "TEXT"), ("lookback", "INTEGER"),
              ("thresholds", "TEXT"), ("decision_window", "TEXT"), ("offline", "INTEGER"), ("notes", "TEXT")), ""),
    "predictions": ((("run_id", "TEXT NOT NULL"), ("game_id", "TEXT NOT NULL"), ("game_date", "TEXT"),
                     ("tipoff_utc", "TEXT"), ("home_team", "TEXT"), ("away_team", "TEXT"), ("hours_to_tip", "REAL"),
                     ("pred_margin", "REAL"), ("pred_total", "REAL"), ("p_home_win", "REAL"), ("sigma", "REAL"),
                     ("total_sd", "REAL"), ("base_pred_margin", "REAL"), ("base_pred_total", "REAL"),
                     ("rapm_diff", "REAL"), ("rapm_total_sum", "REAL"), ("rapm_known", "INTEGER"),
                     ("players_home", "INTEGER"), ("players_away", "INTEGER")),
                    "PRIMARY KEY (run_id, game_id)"),
    "quotes": ((("run_id", "TEXT NOT NULL"), ("game_id", "TEXT NOT NULL"), ("kind", "TEXT"), ("role", "TEXT"),
                ("ticker", "TEXT NOT NULL"), ("event_ticker", "TEXT"), ("strike", "REAL"), ("bid", "REAL"),
                ("ask", "REAL"), ("mid", "REAL"), ("last_price", "REAL"), ("volume", "REAL"),
                ("volume_24h", "REAL"), ("open_interest", "REAL"), ("obs_utc", "TEXT"), ("occurrence_utc", "TEXT")),
               "PRIMARY KEY (run_id, ticker)"),
    "decisions": ((("decision_id", "INTEGER PRIMARY KEY"), ("run_id", "TEXT NOT NULL"),
                   ("decided_utc", "TEXT NOT NULL"), ("game_id", "TEXT NOT NULL"), ("market", "TEXT NOT NULL"),
                   ("ticker", "TEXT"), ("strike", "REAL"), ("side", "TEXT"), ("p_model", "REAL"), ("price", "REAL"),
                   ("fee", "REAL"), ("edge", "REAL"), ("entry_mid", "REAL"), ("spread", "REAL"),
                   ("threshold", "REAL"), ("bet", "INTEGER NOT NULL"), ("contracts", "REAL"), ("stake", "REAL"),
                   ("tipoff_utc", "TEXT"), ("hours_to_tip", "REAL")),
                  "UNIQUE (game_id, market)"),
    "settlements": ((("decision_id", "INTEGER PRIMARY KEY REFERENCES decisions(decision_id)"),
                     ("run_id", "TEXT NOT NULL"), ("settled_utc", "TEXT NOT NULL"), ("result_source", "TEXT"),
                     ("yes_result", "REAL"), ("void", "INTEGER"), ("win", "REAL"), ("profit", "REAL"),
                     ("close_mid", "REAL"), ("close_obs_utc", "TEXT"), ("clv", "REAL"), ("clv_net", "REAL"),
                     ("move", "REAL")), ""),
    "outcomes": ((("game_id", "TEXT PRIMARY KEY"), ("run_id", "TEXT NOT NULL"), ("recorded_utc", "TEXT NOT NULL"),
                  ("home_pts", "REAL"), ("away_pts", "REAL"), ("margin", "REAL"), ("total", "REAL"),
                  ("home_win", "REAL"), ("source", "TEXT")), ""),
}
TABLES = tuple(SCHEMA)
COLUMNS: dict[str, list[str]] = {t: [c for c, _ in cols] for t, (cols, _) in SCHEMA.items()}


def connect(path: Path) -> sqlite3.Connection:
    """Open (and create if needed) the log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    for t, (cols, extra) in SCHEMA.items():
        body = ", ".join(f"{c} {typ}" for c, typ in cols) + (f", {extra}" if extra else "")
        con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({body})")
    con.commit()
    return con


def _value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, pd.Timestamp):
        return None if pd.isna(v) else v.tz_convert("UTC").isoformat() if v.tzinfo else v.isoformat()
    if isinstance(v, (np.bool_, bool)):
        return int(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if v is pd.NA or v is pd.NaT:
        return None
    return v if isinstance(v, (int, str)) else str(v)


def insert(con: sqlite3.Connection, table: str, rows: Iterable[Mapping[str, Any]]) -> int:
    """``INSERT OR IGNORE`` rows (unknown keys are an error). Returns the number of rows added."""
    cols = COLUMNS[table]
    n0 = con.total_changes
    for r in rows:
        bad = set(r) - set(cols)
        if bad:
            raise KeyError(f"unknown columns for {table}: {sorted(bad)}")
        keys = [c for c in cols if c in r]
        con.execute(f"INSERT OR IGNORE INTO {table} ({', '.join(keys)}) VALUES ({', '.join('?' * len(keys))})",
                    [_value(r[k]) for k in keys])
    con.commit()
    return con.total_changes - n0


def insert_frame(con: sqlite3.Connection, table: str, df: pd.DataFrame, **const: Any) -> int:
    """:func:`insert` the rows of ``df`` (only the table's columns), with ``const`` added to every row."""
    keep = [c for c in df.columns if c in COLUMNS[table]]
    return insert(con, table, ({**{k: r[k] for k in keep}, **const} for r in df[keep].to_dict("records")))


def read(con: sqlite3.Connection, table: str) -> pd.DataFrame:
    """Whole table as a DataFrame."""
    return pd.read_sql_query(f"SELECT * FROM {table}", con)


def export_csv(con: sqlite3.Connection, folder: Path) -> dict[str, Path]:
    """Every table to ``<folder>/<table>.csv`` (sorted, so the files diff cleanly)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in TABLES:
        d = read(con, t)
        d = d.sort_values(list(d.columns[:2])).reset_index(drop=True) if len(d) else d
        p = folder / f"{t}.csv"
        d.to_csv(p, index=False)
        out[t] = p
    return out


def restore_csv(path: Path, folder: Path) -> bool:
    """Create the log at ``path`` from a CSV export (only if ``path`` does not exist). True if restored."""
    if path.exists() or not (folder / "runs.csv").exists():
        return False
    con = connect(path)
    for t in TABLES:
        p = folder / f"{t}.csv"
        if p.exists() and p.stat().st_size:
            d = pd.read_csv(p, dtype={"game_id": str, "run_id": str})
            insert(con, t, ({k: (None if pd.isna(v) else v) for k, v in r.items()} for r in d.to_dict("records")))
    con.close()
    return True
