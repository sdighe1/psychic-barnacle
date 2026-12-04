"""Phase 5 report: ``reports/backtest.md`` with static PNG charts in ``reports/figures/``.

Charts use a fixed light palette (model = blue, Kalshi = orange, sportsbook = aqua; at most three
series per chart) and every chart's numbers are also in a table in the report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..model import baseline as B  # noqa: E402

SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
MODEL, KALSHI, BOOK = "#257de0", "#f47230", "#00b894"
DPI = 150


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.label.set_color(TEXT2)
    ax.xaxis.label.set_color(TEXT2)
    ax.title.set_color(TEXT)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _fig(w: float, h: float, ncols: int = 1) -> tuple[plt.Figure, Any]:
    fig, ax = plt.subplots(1, ncols, figsize=(w, h), dpi=DPI, facecolor=SURFACE)
    return fig, ax


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- charts ----
def chart_calibration(mk: pd.DataFrame, bins: int, path: Path) -> pd.DataFrame:
    """Reliability diagram on the market-validate games: model vs Kalshi 1h. Returns the table."""
    d = mk.dropna(subset=["home_win", "p_home_win", "p_home_mid_t1h"])
    tm = B.calibration_table(d["p_home_win"], d["home_win"], bins).assign(source="model")
    tk = B.calibration_table(d["p_home_mid_t1h"], d["home_win"], bins).assign(source="Kalshi 1h")
    fig, ax = _fig(5.2, 4.6)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)), label="perfect calibration")
    for t, c, lab, off in ((tm, MODEL, "Model", -0.006), (tk, KALSHI, "Kalshi, 1h before", 0.006)):
        ax.errorbar(t["predicted"] + off, t["actual"], yerr=1.96 * t["se"], color=c, linewidth=1.5,
                    marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1, capsize=0,
                    elinewidth=1, label=lab)
    ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Predicted home win probability"), ax.set_ylabel("Actual home win rate")
    ax.set_title(f"Calibration, 2025-26 games with Kalshi prices (n={len(d):,})", fontsize=9, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, loc="upper left")
    for txt in leg.get_texts():
        txt.set_color(TEXT)
    _save(fig, path)
    return pd.concat([tm, tk], ignore_index=True)


def chart_scatter(mk: pd.DataFrame, path: Path) -> None:
    """Model probability vs Kalshi's 1h price, one dot per game."""
    d = mk.dropna(subset=["p_home_win", "p_home_mid_t1h"])
    fig, ax = _fig(4.8, 4.6)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.scatter(d["p_home_mid_t1h"], d["p_home_win"], s=9, color=MODEL, alpha=0.45, linewidths=0)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Kalshi home win price, 1h before tip-off"), ax.set_ylabel("Model home win probability")
    ax.set_title(f"Model vs market, 2025-26 (n={len(d):,})", fontsize=9, loc="left")
    _save(fig, path)


def chart_roi(strategy: dict[str, Any], split: str, path: Path) -> None:
    """ROI with 95% bootstrap interval by edge threshold, one panel per market."""
    markets = list(strategy)
    fig, axes = _fig(4.2 * len(markets), 3.6, ncols=len(markets))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, markets):
        _style(ax)
        t = pd.DataFrame(strategy[m]["by_threshold"].get(split, []))
        t = t[t.get("bets", pd.Series(dtype=float)).fillna(0) > 1] if len(t) else t
        ax.axhline(0, color=TEXT2, linewidth=1)
        if len(t):
            x = 100 * t["threshold"]
            ax.errorbar(x, 100 * t["roi"], yerr=[100 * (t["roi"] - t["roi_lo"]), 100 * (t["roi_hi"] - t["roi"])],
                        color=MODEL, marker="o", markersize=5, markeredgecolor=SURFACE, linewidth=1.5,
                        elinewidth=1, capsize=0)
            for xi, yi, n in zip(x, 100 * t["roi_hi"], t["bets"]):
                ax.annotate(f"{int(n)}", (xi, yi), textcoords="offset points", xytext=(0, 4), ha="center",
                            fontsize=7, color=TEXT2)
        ax.margins(y=0.12)
        ax.set_xlabel("Minimum edge (cents per $1 contract, after fees)")
        ax.set_ylabel("ROI, % of stake")
        ax.set_title(f"{m.capitalize()} markets, 2025-26: ROI and 95% CI (labels: bets)", fontsize=9, loc="left")
    _save(fig, path)


def chart_cumulative(bets: pd.DataFrame, strategy: dict[str, Any], split: str, path: Path) -> None:
    """Cumulative profit through the season: every positive-edge bet vs the chosen threshold."""
    markets = list(strategy)
    fig, axes = _fig(4.2 * len(markets), 3.4, ncols=len(markets))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, markets):
        _style(ax)
        d = bets[bets["market"].eq(m) & bets["split"].eq(split)]
        chosen = strategy[m].get("chosen_threshold")
        series = [(0.0, MODEL, "edge >= 0")]
        if chosen is not None and chosen != 0.0:
            series.append((chosen, KALSHI, f"edge >= {100 * chosen:g}c (chosen)"))
        ax.axhline(0, color=TEXT2, linewidth=1)
        for thr, color, lab in series:
            s = d[d["edge"] >= thr].sort_values(["game_date", "game_id"])
            if s.empty:
                continue
            ax.plot(pd.to_datetime(s["game_date"]), s["profit"].cumsum(), color=color, linewidth=1.5, label=lab)
        ax.set_ylabel("Cumulative profit, $ (100 contracts per bet)")
        ax.set_title(f"{m.capitalize()} markets, 2025-26", fontsize=9, loc="left")
        ax.tick_params(axis="x", rotation=30)
        leg = ax.legend(frameon=True, facecolor=SURFACE, edgecolor=SURFACE, framealpha=0.9, fontsize=8, loc="best")
        for txt in leg.get_texts():
            txt.set_color(TEXT)
    _save(fig, path)


# ---------------------------------------------------------------- report ----
def _t(rows: list[dict[str, Any]] | pd.DataFrame, cols: list[str] | None = None, fmt: str = "{:.4g}") -> str:
    d = pd.DataFrame(rows)
    if cols:
        d = d[[c for c in cols if c in d.columns]]
    return B._md(d, fmt)


def write_report(res: Any, reports: Path, tag: str = "") -> Path:
    """Write the markdown report and its charts; returns the markdown path."""
    r = res.report
    fig_dir = reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mv = "market_validate"
    mk_mv = res.market[res.market["split"].eq(mv)]
    bets = res.bets.merge(res.predictions[["game_id", "game_date"]], on="game_id", how="left")
    p = r["strategy"]

    calib = chart_calibration(mk_mv, p["calibration_bins"], fig_dir / f"backtest{tag}_calibration.png")
    chart_scatter(mk_mv, fig_dir / f"backtest{tag}_model_vs_kalshi.png")
    chart_roi(r["strategy_results"], mv, fig_dir / f"backtest{tag}_roi_by_threshold.png")
    chart_cumulative(bets, r["strategy_results"], mv, fig_dir / f"backtest{tag}_cumulative_profit.png")

    roles = pd.DataFrame([{"season": s, "role": k} for s, k in sorted(r["season_roles"].items())])
    md = ["# Phase 5: backtest against the market" + (" (FINAL, holdout scored)" if r["final"] else ""), "",
          "Generated by `python -m src.build --stage backtest" + (" --final" if r["final"] else "") + "`. "
          "**Research only: paper bets computed from stored prices; nothing places orders.**", "",
          "## Setup", "",
          "Season roles (`model.splits`). The ratings and adjustment coefficients are fitted on **tune**; which "
          "adjustments to keep was decided on **validate**; the strategy threshold is chosen on "
          "**market_validate**; the **holdout** is " + ("scored here, once." if r["final"] else
                                                       "not read (`--final` scores it, once, at the end)."), "",
          _t(roles),
          "Predictions are walk-forward: each season after the tune seasons uses adjustment coefficients and "
          "sigma refitted on all earlier non-holdout seasons.", "",
          _t([{"split": s, "coefficients fitted on": "; ".join(v)} for s, v in r["fit_on"].items()]),
          f"**Strategy.** At the `{p['snapshot']}` snapshot, for each game and market, the side with the largest "
          "edge = model probability - price - taker fee per contract (buy YES at the ask, NO at 1 - bid) is bet "
          f"if edge >= threshold; {p['contracts']:g} contracts per bet, one bet per game per market. Quotes must "
          f"be two-sided, at most {p['max_spread']:g} wide, at most {p['max_quote_age_minutes']:g} min old, priced "
          f"{p['min_price']:g}-{p['max_price']:g}. Fee = {p['fees']['taker_coef']:g} x C x P x (1-P) rounded up "
          f"({p['fees']['rounding']}). Totals use P(total > k) from a normal with the model's total and the training "
          "RMSE. Bets settle on the final score (overtime included).", "",
          "**CLV** = closing mid - price paid (cents per contract) = market move toward the bet (`move`) minus the "
          "half-spread; `clv_net` also subtracts the fee. **ROI** = profit / (price + fee) staked; the 95% interval "
          f"resamples bets ({p['bootstrap_reps']:,} draws).", "",
          "## 1. Model accuracy", "",
          _t([{"split": s, **v} for s, v in r["accuracy"].items()],
             ["split", "games", "logloss", "brier", "accuracy", "margin_mae", "margin_rmse", "margin_slope",
              "total_mae", "total_bias"]),
          "**Overfitting check** (the same adjusted model, scored in-sample, cross-validated and on later seasons):", "",
          _t(r["overfitting"]),
          "## 2. Model vs Kalshi (home win)", "",
          f"![Calibration](figures/backtest{tag}_calibration.png)", "",
          f"![Model vs Kalshi](figures/backtest{tag}_model_vs_kalshi.png)", "",
          "Log loss on the games Kalshi priced (lower is better):", "",
          _t([{"split": s, **v} for s, v in r["winner_vs_market"].items() if v.get("games")],
             ["split", "games", "logloss_model", "logloss_kalshi_t24h", "logloss_kalshi_t6h", "logloss_kalshi_t1h",
              "logloss_kalshi_close", "brier_model", "brier_kalshi_t1h", "mean_abs_diff_t1h", "corr_t1h"]),
          "Same games, also priced by the sportsbook closing line:", "",
          _t([{"split": s, **v} for s, v in r["winner_vs_market"].items() if v.get("book_games")],
             ["split", "book_games", "logloss_model_same_as_book", "logloss_book_close_same",
              "logloss_kalshi_close_same_as_book"]),
          "**Does the model add information to the market?** Logistic regression of the result on "
          "logit(market price) and logit(model). A model coefficient near 0 means that, once the price is known, "
          "the model's view does not help predict the result.", "",
          _t([{"split": s, "price": k[5:], **v[k]} for s, v in r["winner_vs_market"].items()
              for k in ("info_t1h", "info_close") if k in v],
             ["split", "price", "games", "market_coef", "model_coef", "model_coef_se", "lr_stat", "p_value"]),
          "**Where do late price moves come from?** Regression of the move from the 1h price to the close on "
          "(a) the part of the model's probability that comes from player availability and (b) the rest of the "
          "model's disagreement with the 1h price. Availability is inferred from who actually played, so a "
          "positive `b_players` means the market is still learning late injury news that the backtest handed "
          "the model in advance: an advantage the model would not have live. `b_rest` mixes the model's own "
          "information with whatever part of an absence the 1h price had already priced; the cleaner test of the "
          "model's own information is `b_quiet`: the move on the model's whole disagreement in games where "
          "availability changes the model's margin by less than 1 point.", "",
          _t([{"split": s, **v} for s, v in r["late_move"].items() if v.get("games", 0) >= 50]),
          "Calibration table (2025-26, same games as the chart):", "",
          _t(calib, ["source", "bucket", "games", "predicted", "actual", "se"]),
          "## 3. Totals", "",
          "Mean absolute error of the total line vs the actual total (Kalshi line from its ladder):", "",
          _t([{"split": s, **v} for s, v in r["totals_vs_market"].items() if v.get("games")]),
          "Probability of the total going over each stored ladder strike (log loss, lower is better):", "",
          _t([{"split": s, **v} for s, v in r["ladder"].items() if v.get("contracts")]),
          "## 4. Threshold strategy", "",
          f"![ROI by threshold](figures/backtest{tag}_roi_by_threshold.png)", "",
          f"![Cumulative profit](figures/backtest{tag}_cumulative_profit.png)", ""]
    cols = ["threshold", "bets", "roi", "roi_lo", "roi_hi", "profit", "win_rate", "avg_price", "avg_edge",
            "avg_fee_cents", "avg_clv_cents", "avg_move_cents", "avg_clv_net_cents", "clv_positive"]
    for m, v in r["strategy_results"].items():
        md += [f"### {m.capitalize()} markets", ""]
        for s, rows in v["by_threshold"].items():
            if any(x.get("bets", 0) for x in rows):
                md += [f"**{s}**:", "", _t(rows, cols)]
        ch = v["chosen_threshold"]
        md += [f"Chosen threshold (best ROI on market_validate with >= {p['min_bets']} bets, and only if that ROI "
               f"is positive): **{'none (no bets)' if ch is None else f'{100 * ch:g} cents'}**.", "",
               "Selection check: choose the threshold on one half of 2025-26 (same rule, half the minimum bets) and "
               "score it on the other half. The gap between `roi_in` and `roi_out` is the optimism of picking the "
               "best-looking threshold.", "", _t(v["selection_check"])]
        if "holdout_at_chosen" in v:
            md += ["**Holdout at the chosen threshold:**", "", _t([v["holdout_at_chosen"]], cols[1:])]
        elif res.report.get("final") and ch is None:
            md += ["**Holdout:** the rule chose no threshold, so the strategy fixed in advance places **no bets** on "
                   "the holdout; its rows in the table above are for information only.", ""]
    md += ["## Reading this report", "",
           "* A real edge should show up as **positive CLV** (prices moving toward the bets) before it shows up "
           "reliably in ROI; ROI over a few hundred bets is dominated by noise (see the intervals).",
           "* The best-ROI threshold is chosen *after* looking at 2025-26, so its ROI there is optimistic; the "
           "selection check and, at the end, the holdout show how much.",
           "* Missing-player features use who actually played (a stand-in for injury reports known at tip-off), "
           "which the 1h price would not always know; this favours the model.", ""]
    path = reports / f"backtest{tag}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
