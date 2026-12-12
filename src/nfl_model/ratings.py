"""Opponent-adjusted team ratings, re-solved before every week.

A rating system in the Massey / power-rating family: for every game already
played,

    home_value - away_value = r_home - r_away + hfa * (not neutral) + noise

solved by weighted ridge regression, so each team's rating is adjusted for
the opponents it faced. Recent games count more (exponential decay in weeks,
plus an extra penalty for crossing an offseason), and the ridge penalty
pulls teams with little data toward average.

Two targets are used:
    * the final point margin  -> a points-based power rating
    * the closing point spread -> a "market rating": how the betting market
      rated each team *in earlier weeks*. Only lines from games before the
      week being predicted are used, so this is public information at kickoff,
      never the line for the game itself.

Ratings for (season, week) use only games from earlier weeks, so the output
is leakage-safe by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _solve(home_idx, away_idx, neutral, y, w, n_teams, ridge):
    """Weighted ridge solve for team ratings + home-field term."""
    n = len(y)
    X = np.zeros((n, n_teams + 1))
    X[np.arange(n), home_idx] = 1.0
    X[np.arange(n), away_idx] = -1.0
    X[:, -1] = 1.0 - neutral
    sw = np.sqrt(w)
    A = X * sw[:, None]
    b = y * sw
    # Ridge on team ratings only (not on home-field advantage).
    pen = np.sqrt(ridge) * np.eye(n_teams + 1)[:-1]
    A = np.vstack([A, pen])
    b = np.concatenate([b, np.zeros(n_teams)])
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    return coef[:-1], coef[-1]


def weekly_ratings(sched: pd.DataFrame, target: str, halflife_weeks: float = 10.0,
                   offseason_weeks: float = 10.0, ridge: float = 2.0,
                   max_seasons_back: int = 3) -> pd.DataFrame:
    """Pre-game rating difference (home minus away) for every scheduled game.

    target: "margin" (home_score - away_score) or "spread" (spread_line,
    positive = home favoured). Returns a frame indexed by game_id with
    columns rating_diff and hfa.
    """
    s = sched.copy()
    s["neutral"] = (s["location"] == "Neutral").astype(float)
    if target == "margin":
        s["y"] = s["home_score"] - s["away_score"]
    elif target == "spread":
        s["y"] = s["spread_line"]
    else:
        raise ValueError(target)

    teams = sorted(set(s["home_team"]) | set(s["away_team"]))
    tidx = {t: i for i, t in enumerate(teams)}
    s["hi"] = s["home_team"].map(tidx)
    s["ai"] = s["away_team"].map(tidx)

    # Ordinal week index across seasons (playoff weeks included as data).
    slots = s[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).reset_index(drop=True)
    slots["k"] = np.arange(len(slots))
    s = s.merge(slots, on=["season", "week"])

    known = s[s["y"].notna()]
    if target == "margin":
        known = known[known["home_score"].notna()]

    out = []
    for _, slot in slots.iterrows():
        season, k = slot["season"], slot["k"]
        hist = known[(known["k"] < k) & (known["season"] >= season - max_seasons_back)]
        games_now = s[s["k"] == k]
        if len(hist) < 50:
            out.append(pd.DataFrame({"game_id": games_now["game_id"], "rating_diff": np.nan, "hfa": np.nan}))
            continue
        age = (k - hist["k"]).to_numpy(float) + offseason_weeks * (season - hist["season"]).to_numpy(float)
        w = 0.5 ** (age / halflife_weeks)
        r, hfa = _solve(hist["hi"].to_numpy(), hist["ai"].to_numpy(), hist["neutral"].to_numpy(),
                        hist["y"].to_numpy(float), w, len(teams), ridge)
        out.append(pd.DataFrame({
            "game_id": games_now["game_id"],
            "rating_diff": r[games_now["hi"].to_numpy()] - r[games_now["ai"].to_numpy()],
            "hfa": hfa,
        }))
    return pd.concat(out, ignore_index=True).set_index("game_id")
