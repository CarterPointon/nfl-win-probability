"""Static figures for the README (reports/figures/*.png)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

# Validated categorical order (blue, orange, aqua) + neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

SERIES = {
    "v4_final": ("My model", BLUE),
    "market_only": ("Betting market", ORANGE),
}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def season_log_loss(by_season: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for key, (label, color) in SERIES.items():
        d = by_season[by_season["model"] == key].sort_values("season")
        ax.plot(d["season"], d["log_loss"], color=color, lw=2, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xlim(by_season["season"].min() - 0.3, by_season["season"].max() + 0.3)
    ax.set_xticks(sorted(by_season["season"].unique()))
    ax.set_ylabel("Log loss (lower is better)", color=INK2)
    ax.set_title("Out-of-sample log loss by season (2026 = through week 13)",
                 loc="left", color=INK, fontsize=12)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration(bt: pd.DataFrame, path, bins=10):
    d = bt[bt["model"] == "v4_final"].copy()
    d["bin"] = pd.qcut(d["prob"], bins, duplicates="drop")
    c = d.groupby("bin", observed=True).agg(pred=("prob", "mean"), actual=("home_win", "mean"),
                                            n=("home_win", "size"))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    ax.text(0.06, 0.12, "perfect calibration", ha="left", fontsize=8.5, color=INK2, rotation=45)
    ax.plot(c["pred"], c["actual"], color=BLUE, lw=2, marker="o", ms=7,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted home win probability", color=INK2)
    ax.set_ylabel("Actual home win rate", color=INK2)
    ax.set_title(f"Calibration, my model ({len(d):,} out-of-sample games)",
                 loc="left", color=INK, fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def coefficients(coef: dict, path):
    rows = pd.DataFrame(coef["coefficients"]).T
    # Scale by each feature's standard deviation so effects are comparable:
    # "points of home margin for a 1-SD difference in this feature".
    sd = rows["sd"].astype(float)
    rows = rows.assign(**{c: rows[c].astype(float) * sd for c in ["coef", "ci_low", "ci_high"]})
    rows = rows.iloc[np.argsort(rows["coef"].abs().to_numpy())]
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    y = np.arange(len(rows))
    ax.barh(y, rows["coef"], color=BLUE, height=0.5)
    ax.errorbar(rows["coef"], y, xerr=[rows["coef"] - rows["ci_low"], rows["ci_high"] - rows["coef"]],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, rows["label"], color=INK, fontsize=9.5)
    # Direction labels and caption, all centred on the zero line.
    below = dict(xy=(0, 0), xycoords=("data", "axes fraction"), textcoords="offset points", va="top")
    for text, ha in (("← helps the away team ", "right"), (" helps the home team →", "left")):
        ax.annotate(text, xytext=(0, -24), ha=ha, fontsize=9.5, color=INK, **below)
    ax.annotate("Points of predicted home margin, per 1 SD gap (95% CI)", xytext=(0, -42),
                ha="center", fontsize=9.5, color=INK2, **below)
    ax.set_title(f"What drives the model (fit on {coef['n_games']:,} games)", loc="left",
                 color=INK, fontsize=11)
    _style(ax)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(bt, by_season, coef):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    season_log_loss(by_season, config.FIGURES_DIR / "log_loss_by_season.png")
    calibration(bt, config.FIGURES_DIR / "calibration.png")
    coefficients(coef, config.FIGURES_DIR / "coefficients.png")
