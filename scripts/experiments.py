"""Model-selection experiments. All selection uses 2018-2025 only.

    python scripts/experiments.py round1   # feature settings sweep -> reports/experiments_round1.csv
    python scripts/experiments.py round2   # feature sets x model types -> reports/experiments_round2.csv
    python scripts/experiments.py round3   # every remaining nflverse signal -> reports/experiments_round3.csv

Round 1 tuned how features are built (recency half-life, QB prior, garbage
time) with a once-per-season refit. Round 2 compares feature sets and model
types (logistic vs. margin regression) with weekly refits, which is how the
production model is actually used.
"""

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from nfl_model import config, data, features, model  # noqa: E402

REPORTS = config.ROOT / "reports"
LAST_SELECTION_SEASON = 2025


# -----------------------------------------------------------------------------
# Round 1: feature construction settings
# -----------------------------------------------------------------------------
ROUND1_SETS = {
    "v1_original": model.FEATURE_SETS["v1_original"],
    "all_features": model.FEATURE_SETS["all_features"],
    "ewm_core": ["net_epa_play_ewm_diff", "qb_value_diff", "new_coach_diff", "is_normal_starter_diff"],
    "ewm_core+pd": ["net_epa_play_ewm_diff", "point_diff_ewm_diff", "qb_value_diff",
                    "new_coach_diff", "is_normal_starter_diff"],
    "ewm_core+sr": ["net_epa_play_ewm_diff", "net_success_ewm_diff", "qb_value_diff",
                    "new_coach_diff", "is_normal_starter_diff"],
    "ewm_core+pd+sr": ["net_epa_play_ewm_diff", "point_diff_ewm_diff", "net_success_ewm_diff",
                       "qb_value_diff", "new_coach_diff", "is_normal_starter_diff"],
    "ewm_split+pd": ["off_epa_play_ewm_diff", "def_epa_play_allowed_ewm_diff", "point_diff_ewm_diff",
                     "qb_value_diff", "new_coach_diff", "is_normal_starter_diff"],
}
ROUND1_GRID = {
    "EWM_HALFLIFE_GAMES": [4, 6, 8, 12, 16],
    "QB_PRIOR_SEASON_WEIGHTS": [(1.0,), (1.0, 0.5, 0.25)],
    "EXCLUDE_GARBAGE_TIME_QB": [False, True],
}


def round1(raw):
    _use_v3_qb_settings()
    rows = []
    for values in itertools.product(*ROUND1_GRID.values()):
        settings = dict(zip(ROUND1_GRID.keys(), values))
        for k, v in settings.items():
            setattr(config, k, v)
        _, games = features.build_all(raw)
        games = games[games["season"] <= LAST_SELECTION_SEASON]
        for name, feats in ROUND1_SETS.items():
            wf = model.walk_forward(games, model.Spec(name, feats), weekly=False)
            rows.append({**settings, "feature_set": name, **model.score(wf).to_dict()})
        print(settings, "done", flush=True)
    out = pd.DataFrame(rows).sort_values("log_loss")
    out["QB_PRIOR_SEASON_WEIGHTS"] = out["QB_PRIOR_SEASON_WEIGHTS"].astype(str)
    return out


# -----------------------------------------------------------------------------
# Round 2: feature sets x model types (weekly refits)
# -----------------------------------------------------------------------------
CORE = ["qb_value_diff", "new_coach_diff", "is_normal_starter_diff"]
EWM = ["net_epa_play_ewm_diff", "net_success_ewm_diff"]
ADJ = ["net_epa_play_adj_ewm_diff", "net_success_adj_ewm_diff"]
INJ = ["off_injury_load_diff", "def_injury_load_diff"]
ALL11 = model.FEATURE_SETS["all_features"]

ROUND2_SETS = {
    "v1_original": model.FEATURE_SETS["v1_original"],
    "v2": EWM + CORE,
    "all11": ALL11,
    "all11+ewm": ALL11 + EWM,
    "v2_adj": ADJ + CORE,
    "v2+inj": EWM + CORE + INJ,
    "v2_adj+inj": ADJ + CORE + INJ,
    "all11+adj+inj": ALL11 + ADJ + INJ,
}
ROUND2_MODELS = [
    ("logit", {"C": 1.0}), ("logit", {"C": 0.1}), ("logit", {"C": 0.01}),
    ("margin", {"alpha": 1.0}), ("margin", {"alpha": 30.0}), ("margin", {"alpha": 300.0}),
]


def round2(raw):
    _use_v3_qb_settings()
    _, games = features.build_all(raw)
    games = games[games["season"] <= LAST_SELECTION_SEASON]
    rows, preds = [], {}
    for (set_name, feats), (kind, params) in itertools.product(ROUND2_SETS.items(), ROUND2_MODELS):
        name = f"{set_name} | {kind} {params}"
        wf = model.walk_forward(games, model.Spec(name, feats, kind=kind, params=params))
        preds[name] = wf.set_index("game_id")
        rows.append({"feature_set": set_name, "model_type": kind, "params": str(params),
                     "n_features": len(feats), **model.score(wf).to_dict()})
        print(f"{name:55s} {rows[-1]['log_loss']:.4f}", flush=True)
    out = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)

    # Paired comparison of every candidate against v1 (same games): mean
    # per-game log-loss improvement and its standard error.
    def per_game_ll(d):
        y, p = d["home_win"], d["prob"].clip(1e-9, 1 - 1e-9)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    base = per_game_ll(preds["v1_original | logit {'C': 1.0}"])
    gains = []
    for _, r in out.iterrows():
        d = base - per_game_ll(preds[f"{r.feature_set} | {r.model_type} {r.params}"]).loc[base.index]
        gains.append((d.mean(), d.std() / np.sqrt(len(d))))
    out["gain_vs_v1"], out["gain_se"] = zip(*gains)
    return out


# -----------------------------------------------------------------------------
# Round 3: every remaining nflverse signal, added to v3 one group at a time,
# then greedy forward selection. Paired per-game comparison against v3.
# -----------------------------------------------------------------------------
V3 = model.V3_FEATURES
V3_QB = {"QB_SHRINKAGE_PLAYS": 100, "QB_PRIOR_SEASON_WEIGHTS": (1.0, 0.5, 0.25)}


def _use_v3_qb_settings():
    """Rounds 1-2 ran before round 3 changed the QB settings; reproduce them as run."""
    for k, v in V3_QB.items():
        setattr(config, k, v)
ROUND3_GROUPS = {
    "neutral_site": ["neutral"],
    "power_rating": ["power_rating_diff"],
    "special_teams": ["st_net_epa_ewm_diff"],
    "pass_rush_split": ["net_pass_epa_ewm_diff", "net_rush_epa_ewm_diff"],
    "early_down": ["net_early_epa_ewm_diff"],
    "sack_rate": ["net_sack_rate_ewm_diff"],
    "rest_flags": ["off_bye_diff", "short_week_diff"],
    "travel": ["tz_travel", "tz_travel_abs", "west_team_early"],
    "division": ["div_game"],
    "point_diff_ewm": ["point_diff_ewm_diff"],
    "opp_adjusted": ["net_epa_play_adj_ewm_diff", "net_success_adj_ewm_diff"],
    "off_def_split": ["off_epa_play_ewm_diff", "def_epa_play_allowed_ewm_diff"],
}
INJ_GROUPS = ["inj_ol_diff", "inj_wr_te_diff", "inj_rb_diff", "inj_dl_diff", "inj_lb_diff", "inj_db_diff"]
MARKET_RATING = ["market_rating_diff"]


def _per_game_ll(d):
    y, p = d["home_win"], d["prob"].clip(1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def round3(raw):
    # Start from v3 exactly as it was (its QB settings), not the current config.
    final_qb = {k: getattr(config, k) for k in V3_QB}
    for k, v in V3_QB.items():
        setattr(config, k, v)
    _, games = features.build_all(raw)
    games = games[games["season"] <= LAST_SELECTION_SEASON]
    cache = {}

    def run(name, feats, **params):
        key = (tuple(feats), tuple(sorted(params.items())))
        if key not in cache:
            wf = model.walk_forward(games, model.Spec(name, feats, kind="margin",
                                                      params={"alpha": 1.0, **params}))
            cache[key] = wf.set_index("game_id")
        return cache[key]

    base = run("v3", V3)
    base_ll = _per_game_ll(base)
    by_season_base = base_ll.groupby(base["season"]).mean()
    rows = []

    def record(stage, name, feats, **params):
        wf = run(name, feats, **params)
        ll = _per_game_ll(wf).loc[base_ll.index]
        d = base_ll - ll
        seasons_better = int((ll.groupby(wf["season"]).mean() < by_season_base).sum())
        rows.append({"stage": stage, "candidate": name, "n_features": len(feats),
                     "params": str(params) if params else "", "log_loss": ll.mean(),
                     "gain_vs_v3": d.mean(), "gain_se": d.std() / np.sqrt(len(d)),
                     "seasons_better_of_8": seasons_better})
        r = rows[-1]
        print(f"{stage:8s} {name:45s} {r['log_loss']:.4f}  gain {r['gain_vs_v3']:+.4f} "
              f"± {r['gain_se']:.4f}  better in {seasons_better}/8", flush=True)
        return r

    record("base", "v3", V3)
    # 1. Add one group at a time.
    for g, cols in ROUND3_GROUPS.items():
        record("add_one", f"v3 + {g}", V3 + cols)
    record("add_one", "v3, injuries by position", [f for f in V3 if "injury_load" not in f] + INJ_GROUPS)
    for hl in (3, 6, 12):
        record("weights", f"v3, season half-life {hl}", V3, season_halflife=hl)
    for a in (10.0, 100.0):
        record("ridge", f"v3, ridge alpha {a:g}", V3, alpha=a)

    # 2. Greedy forward selection over the groups (football data only).
    chosen, current = [], V3
    best = _per_game_ll(run("v3", V3)).mean()
    pool = dict(ROUND3_GROUPS)
    while pool:
        trials = {g: _per_game_ll(run(g, current + cols)).loc[base_ll.index].mean() for g, cols in pool.items()}
        g, ll = min(trials.items(), key=lambda kv: kv[1])
        if ll > best - 0.0002:          # stop when the best addition gains < 0.0002
            break
        best, current = ll, current + pool.pop(g)
        chosen.append(g)
        record("forward", "v3 + " + " + ".join(chosen), current)

    # 3. The selected set with the market rating from *earlier weeks'* lines.
    record("market", "forward set + market rating", current + MARKET_RATING)
    record("market", "v3 + market rating", V3 + MARKET_RATING)
    selected = current

    # 4. Market-rating recency settings (reported, not adopted: v4 stays
    #    independent of the betting market).
    from nfl_model import ratings
    for hl in (2, 4, 6, 10):
        r = ratings.weekly_ratings(raw["schedules"], "spread", halflife_weeks=hl, offseason_weeks=0)
        games["market_rating_tuned"] = games["game_id"].map(r["rating_diff"])
        cache.clear()
        record("market", f"forward set + market rating (half-life {hl} wk)", selected + ["market_rating_tuned"])

    # 5. QB rating memory, rebuilding features for each setting.
    qb_grid = [{"QB_SHRINKAGE_PLAYS": k} for k in (50, 200, 400)] + [
        {"QB_SHRINKAGE_PLAYS": k, "QB_PRIOR_SEASON_WEIGHTS": (1.0, 0.7, 0.5, 0.3)} for k in (200, 400)]
    for settings in qb_grid:
        for k, v in {**V3_QB, **settings}.items():
            setattr(config, k, v)
        _, games = features.build_all(raw)
        games = games[games["season"] <= LAST_SELECTION_SEASON]
        cache.clear()
        record("qb", f"forward set, QB {settings}", selected)
    for k, v in final_qb.items():
        setattr(config, k, v)

    print("\nSelected:", selected)
    return pd.DataFrame(rows)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "round3"
    raw = data.load_all()
    out = {"round1": round1, "round2": round2, "round3": round3}[which](raw)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS / f"experiments_{which}.csv", index=False)
    print(out.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
