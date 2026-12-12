"""Model definitions, walk-forward backtest, and the final fitted model.

Evaluation is strictly walk-forward by season: to score season S, a model is
trained only on seasons before S. Every number in the README comes from this
procedure, so no game is ever scored by a model that saw it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .odds import american_to_decimal


FEATURE_LABELS = {
    "net_epa_play_blended_diff": "Team efficiency (blended net EPA/play)",
    "net_epa_play_ewm_diff": "Team efficiency (recency-weighted net EPA/play)",
    "net_success_ewm_diff": "Success rate (recency-weighted, net)",
    "point_diff_ewm_diff": "Point differential (recency-weighted)",
    "off_epa_play_ewm_diff": "Offense EPA/play (recency-weighted)",
    "def_epa_play_allowed_ewm_diff": "Defense EPA/play allowed (recency-weighted)",
    "qb_value_diff": "Starting QB EPA/play (shrunk)",
    "new_coach_diff": "New head coach",
    "is_normal_starter_diff": "Usual starting QB playing",
    "turnover_diff_blended_diff": "Turnover differential",
    "point_diff_last5_diff": "Point differential, last 5",
    "rest_days_diff": "Rest days",
    "sos_so_far_diff": "Strength of schedule so far",
    "wins_last_season_diff": "Wins last season",
    "made_playoffs_last_season_diff": "Made playoffs last season",
    "new_qb_offseason_diff": "New QB this offseason",
    "off_injury_load_diff": "Offensive starters out (injury report)",
    "def_injury_load_diff": "Defensive starters out (injury report)",
    "tz_travel": "Time zones the away team travelled east",
    "tz_travel_abs": "Time zones crossed by the away team",
    "west_team_early": "West-coast away team, 1 pm ET kickoff",
    "div_game": "Division game",
    "market_logit": "Market (de-vigged moneyline)",
}

FEATURE_SETS = {
    # The 4-feature model from the original notebook (Stage 10).
    "v1_original": ["net_epa_play_blended_diff", "qb_value_diff",
                    "new_coach_diff", "is_normal_starter_diff"],
    # All 11 hand-built features.
    "all_features": ["net_epa_play_blended_diff", "turnover_diff_blended_diff",
                     "point_diff_last5_diff", "rest_days_diff", "sos_so_far_diff",
                     "wins_last_season_diff", "made_playoffs_last_season_diff",
                     "qb_value_diff", "new_coach_diff", "is_normal_starter_diff",
                     "new_qb_offseason_diff"],
    # v2: recency-weighted ratings that carry across seasons instead of the
    # linear prior->current ramp, plus success rate (round 1 of experiments).
    "v2_recency": ["net_epa_play_ewm_diff", "net_success_ewm_diff", "qb_value_diff",
                   "new_coach_diff", "is_normal_starter_diff"],
}


class MarginModel:
    """Predict the home team's point margin with ridge regression, then turn
    it into a win probability: P(win) = Phi(predicted margin / sigma), where
    sigma is the spread of the training residuals (~13 points in the NFL).
    Training on margins uses more information than win/loss alone: a 24-point
    win says more about two teams than a 1-point win.
    """

    def __init__(self, alpha: float = 1.0):
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, margin, sample_weight=None):
        self.reg.fit(X, margin, ridge__sample_weight=sample_weight)
        resid = margin - self.reg.predict(X)
        self.sigma_ = float(np.sqrt(np.average(resid ** 2, weights=sample_weight)))
        return self

    def predict_margin(self, X):
        return self.reg.predict(X)

    def predict_proba(self, X):
        p = norm.cdf(self.predict_margin(X) / self.sigma_)
        return np.column_stack([1 - p, p])


@dataclass
class Spec:
    name: str
    features: list[str]
    kind: str = "logit"          # "logit" | "margin" | "gbm" | "market"
    params: dict = field(default_factory=dict)

    def make(self):
        if self.kind == "gbm":
            return HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                random_state=0, **self.params)
        if self.kind == "margin":
            return MarginModel(alpha=self.params.get("alpha", 1.0))
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.params.get("C", 1.0)))

    def fit(self, train: pd.DataFrame):
        target = train["home_margin"] if self.kind == "margin" else train["home_win"]
        hl = self.params.get("season_halflife")
        if self.kind == "margin" and hl:
            # Recent seasons count more: weight halves every `hl` seasons.
            w = 0.5 ** ((train["season"].max() - train["season"]) / hl)
            return self.make().fit(train[self.features], target, sample_weight=w.to_numpy())
        return self.make().fit(train[self.features], target)


def add_market_logit(games: pd.DataFrame) -> pd.DataFrame:
    p = games["market_home_prob"].clip(0.01, 0.99)
    return games.assign(market_logit=np.log(p / (1 - p)))


# v3: all 11 original features + the two recency-weighted ratings + injury
# loads, fit as a point-margin regression (round 2 of experiments).
V3_FEATURES = FEATURE_SETS["all_features"] + [
    "net_epa_play_ewm_diff", "net_success_ewm_diff",
    "off_injury_load_diff", "def_injury_load_diff",
]
# v4 (final): v3 + travel and division-game terms (round 3), together with a
# longer-memory QB rating (config.QB_SHRINKAGE_PLAYS / QB_PRIOR_SEASON_WEIGHTS).
FINAL_NAME = "v4_final"
FINAL_FEATURES = V3_FEATURES + ["tz_travel", "tz_travel_abs", "west_team_early", "div_game"]


def model_specs() -> list[Spec]:
    specs = [Spec(name, feats) for name, feats in FEATURE_SETS.items()]
    specs.append(Spec(FINAL_NAME, FINAL_FEATURES, kind="margin", params={"alpha": 1.0}))
    specs.append(Spec("gradient_boosting", FINAL_FEATURES, kind="gbm"))
    specs.append(Spec("market_only", ["market_logit"], kind="market"))
    specs.append(Spec("market_plus_v4", ["market_logit"] + FINAL_FEATURES))
    return specs


def trainable(games: pd.DataFrame) -> pd.DataFrame:
    return games[games["home_win"].notna() & (games["game_type"] == "REG")]


def walk_forward(games: pd.DataFrame, spec: Spec,
                 first_season: int = config.FIRST_BACKTEST_SEASON,
                 weekly: bool = True) -> pd.DataFrame:
    """Out-of-sample probabilities for every completed REG game from first_season on.

    weekly=True (default) mirrors production: week W of season S is predicted
    by a model refit on every game before it, including earlier weeks of S.
    weekly=False refits once per season (trained on seasons < S only).
    """
    games = add_market_logit(games)
    data = trainable(games).dropna(subset=spec.features)
    cols = ["game_id", "season", "week", "home_win", "market_home_prob",
            "home_moneyline", "away_moneyline"]
    out = []
    for season in sorted(data["season"].unique()):
        if season < first_season:
            continue
        test_season = data[data["season"] == season]
        blocks = ([(w, test_season[test_season["week"] == w]) for w in sorted(test_season["week"].unique())]
                  if weekly else [(None, test_season)])
        for week, test in blocks:
            before = data["season"] < season
            if week is not None:
                before |= (data["season"] == season) & (data["week"] < week)
            model = spec.fit(data[before])
            out.append(test[cols].assign(model=spec.name,
                                         prob=model.predict_proba(test[spec.features])[:, 1]))
    return pd.concat(out, ignore_index=True)


def score(df: pd.DataFrame) -> pd.Series:
    y, p = df["home_win"], df["prob"]
    return pd.Series({
        "games": len(df),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "accuracy": ((p >= 0.5) == y).mean(),
    })


def betting_backtest(df: pd.DataFrame, edge_threshold: float = 0.03) -> pd.DataFrame:
    """Flat 1-unit moneyline bets wherever model prob beats the de-vigged market by
    >= edge_threshold on either side. Uses the *actual* (vigged) odds for payouts.
    """
    d = df.dropna(subset=["market_home_prob", "home_moneyline", "away_moneyline"]).copy()
    edge_home = d["prob"] - d["market_home_prob"]
    bet_home = edge_home >= edge_threshold
    bet_away = -edge_home >= edge_threshold
    d = d[bet_home | bet_away].assign(side=np.where(bet_home[bet_home | bet_away], "home", "away"))
    odds = np.where(d["side"] == "home", d["home_moneyline"], d["away_moneyline"])
    won = np.where(d["side"] == "home", d["home_win"] == 1, d["home_win"] == 0)
    d["profit"] = np.where(won, american_to_decimal(odds) - 1, -1.0)
    return d


# -----------------------------------------------------------------------------
# Final model: statsmodels OLS on the home point margin (for coefficients in
# points, standard errors and p-values), turned into a win probability with
# the normal CDF of predicted margin / residual standard deviation.
# -----------------------------------------------------------------------------
def fit_final(games: pd.DataFrame, features=FINAL_FEATURES):
    data = trainable(games)
    X = sm.add_constant(data[features])
    res = sm.OLS(data["home_margin"], X).fit()
    res.sigma_ = float(np.sqrt(res.mse_resid))
    return res


def predict_margin(results, games: pd.DataFrame, features=FINAL_FEATURES) -> np.ndarray:
    X = sm.add_constant(games[features], has_constant="add")
    return results.predict(X).to_numpy()


def predict(results, games: pd.DataFrame, features=FINAL_FEATURES) -> np.ndarray:
    return norm.cdf(predict_margin(results, games, features) / results.sigma_)


def contributions(results, games: pd.DataFrame, features=FINAL_FEATURES) -> pd.DataFrame:
    """Each feature's contribution to the predicted home margin, in points (coef * value)."""
    return pd.DataFrame({f: results.params[f] * games[f] for f in features}, index=games.index)


def coefficients_json(results, features=FINAL_FEATURES) -> dict:
    ci = results.conf_int()
    sds = results.model.exog[:, 1:].std(axis=0)
    return {
        "type": "margin_ols",
        "units": "points of home margin",
        "features": features,
        "intercept": float(results.params["const"]),
        "sigma": results.sigma_,
        "coefficients": {
            f: {"label": FEATURE_LABELS.get(f, f), "coef": float(results.params[f]),
                "std_err": float(results.bse[f]), "p_value": float(results.pvalues[f]),
                "ci_low": float(ci.loc[f, 0]), "ci_high": float(ci.loc[f, 1]),
                "sd": float(sd)}
            for f, sd in zip(features, sds)
        },
        "n_games": int(results.nobs),
        "r2": float(results.rsquared),
    }


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
