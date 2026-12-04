"""Phase 6 daily paper log: availability projection, live quotes, the log, decisions, settlement, read-only."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest import strategy as S
from src.core.rawstore import RawStore
from src.ingest import kalshi as K
from src.live import availability as AV
from src.live import daily as D
from src.live import paperlog as L
from src.live import quotes as Q

from simleague import simulate, simulate_players, simulate_stints, simulate_team_box

T = pd.Timestamp("2026-12-04 23:00", tz="UTC")


# ------------------------------------------------------------- availability --
def _sched(n: int, teams=("AAA", "BBB"), gap_h: float = 24.0, delay_h: float = 3.0) -> pd.DataFrame:
    tips = [T + pd.Timedelta(hours=gap_h * i) for i in range(n)]
    return pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "tipoff_utc": tips,
                         "result_available_utc": [t + pd.Timedelta(hours=delay_h) for t in tips],
                         "status": "final", "home_team": teams[0], "away_team": teams[1],
                         "game_date": [x.date() for x in tips]})


def _rows(gid: str, team: str, players: list[str]) -> list[dict]:
    return [{"game_id": gid, "team": team, "player_id": p, "minutes": 20.0} for p in players]


def test_projection_uses_last_public_games_only():
    g = _sched(4)
    pg = pd.DataFrame(_rows("g0", "AAA", ["a1", "a2"]) + _rows("g1", "AAA", ["a1", "a3"])
                      + _rows("g2", "AAA", ["a4"]) + _rows("g3", "AAA", ["a5"])
                      + [r for i in range(4) for r in _rows(f"g{i}", "BBB", ["b1"])])
    p1 = AV.projected_appearances(g, pg, lookback=1)
    p2 = AV.projected_appearances(g, pg, lookback=2)
    assert "g0" not in p1                                   # nothing public before the first game
    assert p1["g1"]["AAA"] == {"a1", "a2"} and p1["g2"]["AAA"] == {"a1", "a3"}
    assert p2["g2"]["AAA"] == {"a1", "a2", "a3"} and p2["g3"]["AAA"] == {"a1", "a3", "a4"}
    # who plays in a game (or later) never changes that game's projection
    pg2 = pg.copy()
    pg2.loc[pg2["game_id"].isin(["g2", "g3"]), "player_id"] = "zzz"
    assert AV.projected_appearances(g, pg2, lookback=2)["g2"] == p2["g2"]
    # a result published after tip-off of the next game is not used for it
    late = g.copy()
    late.loc[late["game_id"].eq("g1"), "result_available_utc"] = T + pd.Timedelta(days=5)
    assert AV.projected_appearances(late, pg, lookback=1)["g2"]["AAA"] == {"a1", "a2"}


def test_projection_drops_players_who_moved_and_compare():
    g = pd.concat([_sched(2), _sched(1, teams=("CCC", "BBB"), gap_h=0).assign(
        game_id="c0", tipoff_utc=T + pd.Timedelta(hours=12), result_available_utc=T + pd.Timedelta(hours=15))])
    pg = pd.DataFrame(_rows("g0", "AAA", ["a1", "a2"]) + _rows("c0", "CCC", ["a2", "c1"])
                      + _rows("g1", "AAA", ["a1"]) + _rows("g0", "BBB", ["b1"]) + _rows("c0", "BBB", ["b1"]))
    p = AV.projected_appearances(g, pg, lookback=1)
    assert p["g1"]["AAA"] == {"a1"}                         # a2 has since played for CCC
    m = AV.compare_to_actual(p, {"g1": {"AAA": frozenset({"a1", "a9"})}})
    assert m == {"team_games": 1, "projected_not_played": 0.0, "played_not_projected": 1.0, "exact_share": 0.0}
    with pytest.raises(ValueError):
        AV.projected_appearances(g, pg, lookback=0)


# ------------------------------------------------------------------- quotes --
def _mk(ticker, event, created, bid="0.4500", ask="0.4700", strike=None, occ="2026-12-05T00:00:00Z"):
    m = {"ticker": ticker, "event_ticker": event, "created_time": created, "open_time": created,
         "close_time": "2026-12-08T00:00:00Z", "status": "active", "result": "", "yes_bid_dollars": bid,
         "yes_ask_dollars": ask, "last_price_dollars": "0.4600", "volume_fp": "100.00", "volume_24h_fp": "50.00",
         "open_interest_fp": "80.00", "occurrence_datetime": occ}
    if strike is not None:
        m["floor_strike"] = strike
    return m


def _raw_markets():
    c0 = "2026-12-01T03:00:00Z"
    win = [_mk("KXNBAGAME-26DEC04BBBAAA-AAA", "KXNBAGAME-26DEC04BBBAAA", c0, "0.6000", "0.6200"),
           _mk("KXNBAGAME-26DEC04BBBAAA-BBB", "KXNBAGAME-26DEC04BBBAAA", c0, "0.3800", "0.4000"),
           _mk("KXNBAGAME-26DEC03BBBAAA-AAA", "KXNBAGAME-26DEC03BBBAAA", c0)]           # yesterday: no game
    tot = [_mk(f"KXNBATOTAL-26DEC04BBBAAA-{k}", "KXNBATOTAL-26DEC04BBBAAA", c0, strike=float(k))
           for k in (211.5, 214.5, 217.5, 220.5, 223.5)]
    tot.append(_mk("KXNBATOTAL-26DEC04BBBAAA-240", "KXNBATOTAL-26DEC04BBBAAA", "2026-12-04T20:00:00Z",
                   strike=240.5))                                                       # added later: never picked
    return {"KXNBAGAME": win, "KXNBATOTAL": tot}


def _games_today():
    return pd.DataFrame({"game_id": ["G1"], "season": ["2026-27"], "game_date": [pd.Timestamp("2026-12-04").date()],
                         "tipoff_utc": [pd.Timestamp("2026-12-05 00:00", tz="UTC")], "home_team": ["AAA"],
                         "away_team": ["BBB"], "status": ["scheduled"], "season_type": ["regular"]})


def test_live_quotes_pick_the_backtest_contracts():
    q = Q.live_quotes(_raw_markets(), {"KXNBAGAME": "winner", "KXNBATOTAL": "total"}, _games_today(), T)
    w = q[q["kind"].eq("winner")]
    assert w["ticker"].tolist() == ["KXNBAGAME-26DEC04BBBAAA-AAA"] and w["role"].tolist() == ["home_win"]
    assert w["bid"].iloc[0] == pytest.approx(0.60) and w["mid"].iloc[0] == pytest.approx(0.61)
    assert sorted(q.loc[q["kind"].eq("total"), "strike"]) == [214.5, 217.5, 220.5]
    assert (q["game_id"] == "G1").all() and (q["age_min"] == 0).all() and q["volume"].eq(100).all()
    # once the game has tipped off there is nothing to quote
    assert Q.live_quotes(_raw_markets(), {"KXNBAGAME": "winner", "KXNBATOTAL": "total"}, _games_today(),
                         pd.Timestamp("2026-12-05 00:01", tz="UTC")).empty


class _Resp:
    def __init__(self, body: dict) -> None:
        self.content = json.dumps(body).encode()


class _Http:
    """Records GET urls; there is no other method."""

    def __init__(self, pages: list[dict]) -> None:
        self.pages, self.urls, self.request_count = pages, [], 0

    def get(self, url: str) -> _Resp:
        self.urls.append(url)
        self.request_count += 1
        return _Resp(self.pages[len(self.urls) - 1])


def test_open_markets_paged_stored_raw_and_replayed_offline(tmp_path):
    store = RawStore(tmp_path)
    cfg = {"base_url": "https://example.test/v2"}
    http = _Http([{"markets": [{"ticker": "A"}], "cursor": "c1"}, {"markets": [{"ticker": "B"}], "cursor": ""}])
    got = Q.fetch_open_markets(K.KalshiClient(cfg, store, http), "KXNBAGAME", T)
    assert [m["ticker"] for m in got] == ["A", "B"]
    assert "status=open" in http.urls[0] and "cursor=c1" in http.urls[1]
    off = K.KalshiClient(cfg, store, None, offline=True)
    assert [m["ticker"] for m in Q.fetch_open_markets(off, "KXNBAGAME", T + pd.Timedelta(hours=1))] == ["A", "B"]
    assert Q.fetch_open_markets(off, "KXNBAGAME", T - pd.Timedelta(hours=1)) == []   # nothing stored yet then


def test_market_result_cached_only_once_final(tmp_path):
    store = RawStore(tmp_path)
    cfg = {"base_url": "https://example.test/v2"}
    http = _Http([{"market": {"ticker": "A", "status": "active", "result": ""}},
                  {"market": {"ticker": "A", "status": "finalized", "result": "yes"}}])
    c = K.KalshiClient(cfg, store, http)
    assert D.kalshi_yes_result(Q.fetch_market(c, "A")) == (None, False)
    assert D.kalshi_yes_result(Q.fetch_market(c, "A")) == (1.0, False)
    assert D.kalshi_yes_result(Q.fetch_market(c, "A")) == (1.0, False) and len(http.urls) == 2   # cached now
    assert D.kalshi_yes_result({"status": "finalized", "result": ""}) == (None, True)          # void


# ---------------------------------------------------------------------- log --
def test_log_is_insert_only_with_one_decision_per_game_and_market(tmp_path):
    con = L.connect(tmp_path / "log.sqlite")
    d = {"run_id": "r1", "decided_utc": "x", "game_id": "G1", "market": "winner", "bet": 1, "price": 0.4}
    assert L.insert(con, "decisions", [d]) == 1
    assert L.insert(con, "decisions", [{**d, "run_id": "r2", "price": 0.9}]) == 0     # first decision stands
    assert L.read(con, "decisions")["price"].tolist() == [0.4]
    with pytest.raises(KeyError):
        L.insert(con, "decisions", [{**d, "market": "total", "nonsense": 1}])
    L.insert(con, "runs", [{"run_id": "r1", "started_utc": "s", "as_of_utc": "a", "data_lag_hours": np.nan}])
    L.export_csv(con, tmp_path / "exp")
    con.close()
    assert L.restore_csv(tmp_path / "new.sqlite", tmp_path / "exp")
    assert not L.restore_csv(tmp_path / "new.sqlite", tmp_path / "exp")              # never overwrites
    c2 = L.connect(tmp_path / "new.sqlite")
    assert L.read(c2, "decisions")[["game_id", "market", "price"]].values.tolist() == [["G1", "winner", 0.4]]
    assert L.read(c2, "runs")["data_lag_hours"].isna().all()


# ---------------------------------------------------------------- decisions --
P = S.StrategyParams(contracts=100, max_spread=0.05, max_quote_age_minutes=30, min_price=0.05, max_price=0.95,
                     bootstrap_reps=500, seed=1)


def _pred(hours: list[float]) -> pd.DataFrame:
    n = len(hours)
    return pd.DataFrame({"game_id": [f"G{i}" for i in range(n)], "p_home_win": [0.70] * n,
                         "pred_total": [220.0] * n, "total_sd": [18.0] * n,
                         "tipoff_utc": [T + pd.Timedelta(hours=h) for h in hours]})


def _quotes(n: int, bid: float = 0.55, ask: float = 0.56) -> pd.DataFrame:
    return pd.DataFrame({"game_id": [f"G{i}" for i in range(n)], "kind": "winner", "role": "home_win",
                         "ticker": [f"W{i}" for i in range(n)], "strike": np.nan, "bid": bid, "ask": ask,
                         "mid": (bid + ask) / 2, "age_min": 0.0})


def test_decide_window_threshold_and_first_decision_only():
    lp = D.LiveParams(thresholds={"winner": 0.10, "total": None}, decision_window_hours=(0.1, 12.0))
    pred = _pred([2.0, 20.0, 0.05, 3.0])
    out = D.decide(pred, _quotes(4), {("G3", "winner")}, lp, P, T)
    assert out["game_id"].tolist() == ["G0"]                 # G1 too early, G2 too late, G3 already decided
    r = out.iloc[0]
    assert r["side"] == "yes" and r["price"] == pytest.approx(0.56) and bool(r["bet"])
    assert r["edge"] == pytest.approx(0.70 - 0.56 - r["fee"]) and r["hours_to_tip"] == pytest.approx(2.0)
    assert r["stake"] == pytest.approx(100 * (0.56 + r["fee"]))
    high = D.decide(pred, _quotes(4), set(), D.LiveParams(thresholds={"winner": 0.5}), P, T)
    assert not high["bet"].any() and high["stake"].isna().all()       # decision recorded, no bet
    none = D.decide(pred, _quotes(4), set(), D.LiveParams(thresholds={}), P, T)
    assert not none["bet"].any()
    assert D.decide(pred, _quotes(4, 0.40, 0.50), set(), lp, P, T).empty     # spread too wide: no decision


def test_settlement_math():
    bet = {"side": "no", "price": 0.40, "fee": 0.02, "entry_mid": 0.41, "bet": 1, "contracts": 100.0, "stake": 42.0}
    r = D.settle_row(bet, 0.0, False, 0.55)                    # YES lost -> NO wins; closing YES mid 0.55
    assert r["win"] == 1.0 and r["profit"] == pytest.approx(58.0)
    assert r["close_mid"] == pytest.approx(0.45) and r["clv"] == pytest.approx(0.05)
    assert r["clv_net"] == pytest.approx(0.03) and r["move"] == pytest.approx(0.04)
    r = D.settle_row(bet, 1.0, False, np.nan)
    assert r["profit"] == pytest.approx(-42.0) and "clv" not in r
    assert D.settle_row(bet, None, True, np.nan)["profit"] == 0.0        # void: stake back
    nob = {**bet, "bet": 0, "contracts": np.nan, "stake": np.nan}
    assert D.settle_row(nob, 1.0, False, 0.5)["profit"] is None
    g = {"status": "final", "home_pts": 110, "away_pts": 100}
    assert D.games_yes_result({"market": "winner"}, g) == 1.0
    assert D.games_yes_result({"market": "total", "strike": 210.5}, g) == 0.0
    assert D.games_yes_result({"market": "total", "strike": 205.5}, g) == 1.0
    assert D.games_yes_result({"market": "winner"}, {"status": "scheduled", "home_pts": np.nan}) is None


# -------------------------------------------------------------------- as of --
def test_as_of_hides_results_published_later():
    g = _sched(3).assign(home_pts=[100.0, 101.0, 102.0], away_pts=90.0, margin=[10.0, 11, 12], total=200.0,
                         home_win=True)
    pg = pd.DataFrame(_rows("g0", "AAA", ["a"]) + _rows("g2", "AAA", ["a"]))
    now = T + pd.Timedelta(hours=30)                         # g0 public (T+3h); g1 public at T+27h; g2 not yet
    g2, pg2 = D.as_of(g, now, pg)
    assert g2["status"].tolist() == ["final", "final", "scheduled"]
    assert np.isnan(g2.loc[2, "home_pts"]) and g2.loc[1, "home_pts"] == 101.0
    assert set(pg2["game_id"]) == {"g0"}
    f = D.data_freshness(g2, now)
    assert f["data_through_utc"] == T + pd.Timedelta(hours=27) and f["data_lag_hours"] == pytest.approx(3.0)


def test_live_params_validation():
    assert D.LiveParams.from_config({"thresholds": {"winner": None, "total": 0.05}}).thresholds == \
        {"winner": None, "total": 0.05}
    with pytest.raises(ValueError):
        D.LiveParams.from_config({"bogus": 1})
    with pytest.raises(ValueError):
        D.LiveParams.from_config({"decision_window_hours": [5, 1]})


# --------------------------------------------------------------- read-only --
def test_no_code_can_send_orders():
    """Nothing in ``src`` makes a non-GET request or names a trading endpoint."""
    src = Path(__file__).resolve().parents[1] / "src"
    bad = re.compile(r"\.(post|put|patch|delete)\(|requests\.(post|put|patch|delete|request)\b|method\s*=\s*['\"]"
                     r"(POST|PUT|PATCH|DELETE)|/portfolio|/orders|create_order|cancel_order|amend_order",
                     re.IGNORECASE)
    hits = [f"{p.relative_to(src)}:{i}" for p in src.rglob("*.py")
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if bad.search(line)]
    assert hits == []
    from src.core.http import PoliteSession
    assert not any(hasattr(PoliteSession, m) for m in ("post", "put", "patch", "delete", "request"))


# -------------------------------------------------------------- end to end --
SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26")


@pytest.fixture()
def lcfg(cfg):
    cfg.data["model"]["splits"] = {"burn_in": ["2020-21"], "tune": ["2021-22", "2022-23"], "validate": ["2023-24"],
                                   "market_validate": ["2024-25"], "holdout": ["2025-26"]}
    cfg.data["backtest"] = {**cfg.data.get("backtest", {}), "bootstrap_reps": 200}
    cfg.data["live"] = {**cfg.data["live"], "thresholds": {"winner": -1.0, "total": -1.0}}   # bet everything
    return cfg


def _write_live_snapshot(store: RawStore, day: pd.DataFrame, at: pd.Timestamp) -> None:
    """Kalshi open markets for ``day``'s games: a 50/50 market and a ladder around 216."""
    win, tot = [], []
    for r in day.itertuples(index=False):
        d = pd.Timestamp(r.tipoff_utc).tz_convert("America/New_York")
        ev = f"{d:%y}{d:%b}{d:%d}".upper() + f"{r.away_team}{r.home_team}"
        c0 = (at - pd.Timedelta(days=2)).isoformat()
        for team in (r.home_team, r.away_team):
            win.append(_mk(f"KXNBAGAME-{ev}-{team}", f"KXNBAGAME-{ev}", c0, "0.4900", "0.5100",
                           occ=pd.Timestamp(r.tipoff_utc).isoformat()))
        for k in (210.5, 213.5, 216.5, 219.5, 222.5):
            tot.append(_mk(f"KXNBATOTAL-{ev}-{k}", f"KXNBATOTAL-{ev}", c0, "0.4900", "0.5100", strike=k))
    for series, ms in (("KXNBAGAME", win), ("KXNBATOTAL", tot)):
        body = {"series": series, "observed_utc": at.isoformat(), "pages": [{"markets": ms, "cursor": ""}]}
        store.write(Q.SOURCE, f"{series}/{at:%Y%m%dT%H%M%SZ}.json.gz", "test",
                    gzip.compress(json.dumps(body).encode(), mtime=0))


def test_daily_run_end_to_end_is_idempotent_and_settles(lcfg, monkeypatch):
    lg = simulate(seasons=SEASONS, days=30, seed=8)
    g, pg, tg = lg.games, simulate_players(lg.games, seed=3), simulate_team_box(lg.games, seed=4)
    rng = np.random.default_rng(2)
    st = simulate_stints(g, pg, {p: float(rng.normal(0, 3)) for p in sorted(pg["player_id"].unique())}, seed=6)
    processed = lcfg.path("processed")
    processed.mkdir(parents=True, exist_ok=True)
    st.to_parquet(processed / "stints.parquet", index=False)
    monkeypatch.setattr(D.tables, "read_tables", lambda _p: {"games": g, "player_games": pg, "team_games": tg})
    last = g[g["season"].eq(SEASONS[-1])]
    t0 = pd.Timestamp(f"{last['tipoff_utc'].min():%Y-%m-%d} 23:00", tz="UTC") + pd.Timedelta(days=10)
    day = last[last["tipoff_utc"].between(t0, t0 + pd.Timedelta(hours=4))]        # one evening's slate
    now = t0 - pd.Timedelta(hours=1)
    store = RawStore(lcfg.path("raw"))
    _write_live_snapshot(store, day, now - pd.Timedelta(minutes=1))

    out = D.run(lcfg, now=now, offline=True, update=False)
    assert out["run"]["games_predicted"] >= len(day) and out["run"]["new_decisions"] == 2 * len(day)
    assert out["run"]["fit_on"] == "2021-22, 2022-23, 2023-24, 2024-25"
    log_path = lcfg.root / lcfg["live"]["log_path"]
    con = L.connect(log_path)
    dec = L.read(con, "decisions")
    assert set(dec["game_id"]) == set(day["game_id"]) and dec["bet"].eq(1).all()
    assert len(L.read(con, "quotes")) == 4 * len(day)
    con.close()
    # predictions made at ``now`` use only results public then: later results do not change them
    g_late = g.copy()
    hide = g_late["tipoff_utc"] > now
    g_late.loc[hide, ["home_pts", "away_pts"]] = g_late.loc[hide, ["away_pts", "home_pts"]].to_numpy()
    lp = D.LiveParams.from_config(lcfg["live"])
    a = D.live_predictions(lcfg, lp, *D.as_of(g, now, pg, tg, st))
    b = D.live_predictions(lcfg, lp, *D.as_of(g_late, now, pg, tg, st))
    ids = day["game_id"]
    pd.testing.assert_frame_equal(a[a["game_id"].isin(ids)].reset_index(drop=True),
                                  b[b["game_id"].isin(ids)].reset_index(drop=True))

    # a second run an hour later: quotes logged again, decisions unchanged
    out2 = D.run(lcfg, now=now + pd.Timedelta(minutes=30), offline=True, update=False)
    assert out2["run"]["new_decisions"] == 0
    with pytest.raises(SystemExit):
        D.run(lcfg, now=now + pd.Timedelta(minutes=30), offline=True, update=False)   # same run twice

    # the next day: games are final in the data -> settled from the games table (Kalshi not cached offline)
    out3 = D.run(lcfg, now=now + pd.Timedelta(days=1), offline=True, update=False)
    assert out3["run"]["settled_now"] == 2 * len(day)
    con = L.connect(log_path)
    sett = L.read(con, "settlements")
    assert (sett["result_source"] == "games table").all() and sett["profit"].notna().all()
    assert set(L.read(con, "outcomes")["game_id"]) >= set(day["game_id"])
    summ = out3["summary"]["by_market"]["all"]
    assert summ["bets"] == 2 * len(day) and summ["settled_bets"] == 2 * len(day)
    assert summ["profit"] == pytest.approx(sett["profit"].sum())
    con.close()
    reports = lcfg.path("reports")
    assert (reports / "paper_log.md").exists() and (reports / "paper_trades.csv").exists()
    assert (lcfg.root / lcfg["live"]["export_dir"] / "decisions.csv").exists()
    # the database can be rebuilt from the CSV export
    log_path.unlink()
    out4 = D.run(lcfg, now=now + pd.Timedelta(days=1, hours=1), offline=True, update=False)
    assert out4["summary"]["by_market"]["all"]["settled_bets"] == 2 * len(day)
