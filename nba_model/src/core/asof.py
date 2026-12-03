"""Point-in-time ("as-of") access to the processed tables.

Every feature in this project must be computed from an :class:`AsOfView`,
never from the full tables. A view at time ``t`` exposes:

* the **schedule** (who plays whom, when, where) for all games - this is
  pre-game, public information - but with every post-game column (scores,
  overtime, attendance, possessions, ...) masked unless the game's result was
  public strictly before ``t``;
* **results** (games, team box scores, player rows) only for games whose
  ``result_available_utc`` is strictly before ``t``.

To predict a game, take the view at its ``tipoff_utc`` (or earlier, e.g. the
time a market price was observed). The game itself is never visible because
``result_available_utc > tipoff_utc`` is enforced when the tables are built.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..ingest.schema import POSTGAME_GAME_COLUMNS


def to_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    """Coerce to an aware UTC timestamp; naive inputs are rejected to avoid tz bugs."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        raise ValueError(f"as-of timestamp must be timezone-aware, got {ts!r}")
    return t.tz_convert("UTC")


@dataclass(frozen=True)
class Tables:
    """The processed tables the as-of layer reads from."""

    games: pd.DataFrame
    team_games: pd.DataFrame
    player_games: pd.DataFrame

    def at(self, as_of: pd.Timestamp | str) -> "AsOfView":
        """Point-in-time view of these tables."""
        return AsOfView(self, to_utc(as_of))


class AsOfView:
    """Read-only, lookahead-free view of :class:`Tables` at one instant.

    All accessors return copies, so callers cannot mutate shared data.
    """

    def __init__(self, tables: Tables, as_of: pd.Timestamp) -> None:
        self._t = tables
        self.as_of = as_of

    def _known(self, df: pd.DataFrame) -> pd.Series:
        return df["result_available_utc"] < self.as_of

    def results(self) -> pd.DataFrame:
        """Completed games whose result was public before ``as_of``."""
        g = self._t.games
        return g[self._known(g) & g["status"].eq("final")].copy()

    def team_games(self) -> pd.DataFrame:
        """Team box-score rows for games whose result was public before ``as_of``."""
        tg = self._t.team_games
        return tg[self._known(tg)].copy()

    def player_games(self) -> pd.DataFrame:
        """Player rows (incl. DNPs) for games whose result was public before ``as_of``."""
        pg = self._t.player_games
        return pg[self._known(pg)].copy()

    def schedule(self) -> pd.DataFrame:
        """All games with post-game columns masked unless the result was public.

        Games whose result is not yet public get ``status = "scheduled"``.
        """
        g = self._t.games.copy()
        hidden = ~self._known(g)
        for col in POSTGAME_GAME_COLUMNS:
            if col in g.columns:
                g[col] = g[col].mask(hidden)
        g.loc[hidden, "status"] = "scheduled"
        return g

    def upcoming(self, until: pd.Timestamp | str | None = None) -> pd.DataFrame:
        """Scheduled games tipping off at or after ``as_of`` (optionally before ``until``)."""
        s = self.schedule()
        mask = s["tipoff_utc"] >= self.as_of
        if until is not None:
            mask &= s["tipoff_utc"] < to_utc(until)
        return s[mask]
