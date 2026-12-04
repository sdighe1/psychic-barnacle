"""Phase 4 adjustments: fitting, one-group-at-a-time selection, and holdout isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model import adjusted as A

from simleague import simulate, simulate_players, simulate_stints, simulate_team_box

ALL_FEATURES = sorted({c for g in A.GROUPS.values() for part in g for c in part})


def test_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3))
    y = X @ np.array([1.5, -2.0, 0.0]) + rng.normal(0, 1, 5000)
    b, se = A._ols(X, y)
    np.testing.assert_allclose(b, [1.5, -2.0, 0.0], atol=0.05)
    assert (se > 0).all() and (se < 0.03).all()
    assert A._ols(np.zeros((10, 0)), np.zeros(10))[0].size == 0


def _synthetic(seed: int = 0, n: int = 1500) -> pd.DataFrame:
    """Baseline predictions plus features; only ``rest_diff`` truly moves the margin."""
    rng = np.random.default_rng(seed)
    parts = []
    for season, split in (("2021-22", "tune"), ("2022-23", "tune"), ("2023-24", "tune"), ("2024-25", "validate")):
        d = pd.DataFrame({c: rng.normal(size=n) for c in ALL_FEATURES})
        d["rest_diff"] = rng.integers(-3, 4, n).astype(float)
        d["pred_margin"] = rng.normal(0, 6, n)
        d["rating_diff_pts"] = d["pred_margin"]
        d["pred_total"] = 225 + rng.normal(0, 5, n)
        d["margin"] = d["pred_margin"] + 3.0 * d["rest_diff"] + rng.normal(0, 12, n)
        d["total"] = d["pred_total"] + rng.normal(0, 18, n)
        d["home_win"] = (d["margin"] > 0).astype(float)
        d["season"], d["split"] = season, split
        parts.append(d)
    f = pd.concat(parts, ignore_index=True)
    f["game_id"] = [f"g{i}" for i in range(len(f))]
    return f


def test_fit_recovers_effect_and_predicts():
    f = _synthetic()
    m = A.fit(f[f["split"].eq("tune")], ("rest_diff", "b2b_home"), ("b2b_sum",))
    coef = {r["feature"]: r["coef"] for r in m.coefficients() if r["target"] == "margin"}
    assert coef["rest_diff"] == pytest.approx(3.0, abs=0.3) and abs(coef["b2b_home"]) < 0.6
    p = m.predict(f.head(3))
    np.testing.assert_allclose(p["pred_margin"], f.head(3)["pred_margin"] + p["adj_margin"])
    assert ((p["p_home_win"] > 0) & (p["p_home_win"] < 1)).all() and 8 < m.sigma < 20


def test_selection_keeps_real_effects_and_drops_noise():
    sel = A.select(_synthetic(), A.DEFAULT_ORDER)
    assert sel.kept_groups == ["rest (margin only)"]
    assert sel.margin_features == ("rest_diff", "b2b_home", "b2b_away") and sel.total_features == ()
    steps = pd.DataFrame(sel.steps)
    assert set(steps["step"]) == {"baseline", *A.DEFAULT_ORDER}
    assert (steps.loc[steps["step"].eq("players"), "note"] == "variant not chosen").sum() == 2
    assert (steps.loc[steps["step"].eq("player_ratings"), "note"] == "variant not chosen").sum() == 1
    base, rest = steps.iloc[0], steps[steps["step"].eq("rest")].iloc[0]
    assert rest["cv_logloss"] < base["cv_logloss"] and rest["validate_logloss"] < base["validate_logloss"]


@pytest.fixture()
def acfg(cfg):
    cfg.data["model"]["splits"] = {"burn_in": ["2020-21"], "tune": ["2021-22", "2022-23"],
                                   "validate": ["2023-24"], "holdout": ["2024-25"]}
    return cfg


def test_run_end_to_end_and_holdout_is_never_read(acfg):
    lg = simulate(seasons=("2020-21", "2021-22", "2022-23", "2023-24", "2024-25"), days=40, seed=5)
    g, pg, tg = lg.games, simulate_players(lg.games, seed=2), simulate_team_box(lg.games, seed=3)
    rng = np.random.default_rng(1)
    st = simulate_stints(g, pg, {p: float(rng.normal(0, 3)) for p in sorted(pg["player_id"].unique())}, seed=4)
    res = A.run(acfg, g, pg, team_games=tg, stints=st)
    assert res.predictions["luck_margin_shift"].abs().sum() > 0
    assert res.predictions["rapm_diff"].abs().sum() > 0
    assert len(res.predictions) == len(g)
    assert not {"margin", "total", "home_win"} & set(res.predictions.columns)
    ev = A.evaluate(res, g)
    assert set(ev["by_split"]) == {"tune", "validate"}
    # change every holdout outcome: the selection, the fit and the evaluation are identical
    g2 = g.copy()
    hold = g2["season"].eq("2024-25")
    g2.loc[hold, ["home_pts", "margin"]] = [250, 150]
    g2.loc[hold, "home_win"] = True
    st2 = st.copy()
    st2.loc[st2["game_id"].isin(g2.loc[hold, "game_id"]), "home_pts"] = 99.0   # holdout play-by-play too
    res2 = A.run(acfg, g2, pg, team_games=tg, stints=st2)
    assert res2.selection.steps == res.selection.steps
    np.testing.assert_array_equal(res2.model.beta, res.model.beta)
    assert A.evaluate(res2, g2)["by_split"] == ev["by_split"]
    paths = A.write_report(ev, acfg.path("reports"))
    assert "Steps" in paths["md"].read_text()
