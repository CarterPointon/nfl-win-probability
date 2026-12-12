"""End-to-end pipeline: data -> features -> backtest -> final model -> predictions.

    python scripts/run_pipeline.py              # use cached raw data
    python scripts/run_pipeline.py --refresh    # re-download the current season first
    python scripts/run_pipeline.py --week 15    # predict a specific week

Writes small, committed outputs to artifacts/ (read by the app) and charts
to reports/figures/ (used in the README).
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from nfl_model import config, data, features, model, odds, overrides, report  # noqa: E402


def next_week(games: pd.DataFrame) -> int:
    cur = games[(games["season"] == config.CURRENT_SEASON) & (games["game_type"] == "REG")]
    unplayed = cur[cur["home_win"].isna() & cur["home_score"].isna()]
    return int(unplayed["week"].min()) if len(unplayed) else int(cur["week"].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download the current season")
    ap.add_argument("--week", type=int, default=None, help="week of CURRENT_SEASON to predict")
    args = ap.parse_args()

    print("1/5 loading raw data ...")
    raw = data.load_all(refresh_current=args.refresh)
    raw["schedules"] = overrides.apply_qb_overrides(raw["schedules"], raw["rosters"])

    print("2/5 building features ...")
    team_feats, games = features.build_all(raw)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    team_feats.to_parquet(config.PROCESSED_DIR / "team_features.parquet", index=False)
    games.to_parquet(config.PROCESSED_DIR / "games.parquet", index=False)

    print("3/5 walk-forward backtest ...")
    bt = pd.concat([model.walk_forward(games, s) for s in model.model_specs()], ignore_index=True)
    bt = bt[bt["market_home_prob"].notna()]
    bt["period"] = (bt["season"] == config.CURRENT_SEASON).map({True: "holdout_2026", False: "backtest_2018_25"})
    summary = bt.groupby(["model", "period"]).apply(model.score, include_groups=False).reset_index()
    by_season = bt.groupby(["model", "season"]).apply(model.score, include_groups=False).reset_index()

    bets = model.betting_backtest(bt[bt["model"] == model.FINAL_NAME])
    bet_summary = bets.groupby("period").agg(bets=("profit", "size"), units=("profit", "sum")).reset_index()
    bet_summary["roi"] = bet_summary["units"] / bet_summary["bets"]

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bt.to_parquet(config.ARTIFACTS_DIR / "backtest_predictions.parquet", index=False)
    summary.to_csv(config.ARTIFACTS_DIR / "backtest_summary.csv", index=False)
    by_season.to_csv(config.ARTIFACTS_DIR / "backtest_by_season.csv", index=False)
    bet_summary.to_csv(config.ARTIFACTS_DIR / "betting_backtest.csv", index=False)
    print(summary.pivot(index="model", columns="period", values="log_loss").round(4).to_string())
    print(bet_summary.round(3).to_string(index=False))

    print("4/5 fitting final model on every completed game ...")
    week = args.week or next_week(games)
    history = games[(games["season"] < config.CURRENT_SEASON)
                    | (games["week"] < week)]
    final = model.fit_final(history)
    coef = model.coefficients_json(final)
    print(final.summary2().tables[1].round(4).to_string())

    print(f"5/5 predicting {config.CURRENT_SEASON} week {week} ...")
    slate = games[(games["season"] == config.CURRENT_SEASON) & (games["week"] == week)].copy()
    slate["model_home_margin"] = model.predict_margin(final, slate)
    slate["model_home_prob"] = model.predict(final, slate)
    contrib = model.contributions(final, slate).add_prefix("contrib_")
    slate = pd.concat([slate, contrib], axis=1)
    slate["edge_home"] = slate["model_home_prob"] - slate["market_home_prob"]
    slate["fair_home_odds"] = odds.prob_to_american(slate["model_home_prob"])
    slate["fair_away_odds"] = odds.prob_to_american(1 - slate["model_home_prob"])
    slate.to_parquet(config.ARTIFACTS_DIR / "predictions_current_week.parquet", index=False)

    # Season-to-date: every 2026 game scored by a model trained only on earlier
    # games (the walk-forward predictions), for the app's "track record" view.
    season_games = games[games["season"] == config.CURRENT_SEASON]
    track = bt[(bt["model"] == model.FINAL_NAME) & (bt["season"] == config.CURRENT_SEASON)]
    track = track[["game_id", "prob"]].rename(columns={"prob": "model_prob"})
    track = season_games[["game_id", "week", "home_team", "away_team", "home_score", "away_score",
                          "home_win", "market_home_prob"]].merge(track, on="game_id")
    track.to_parquet(config.ARTIFACTS_DIR / "season_track_record.parquet", index=False)

    meta = {
        "season": config.CURRENT_SEASON, "week": week,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "trained_through": f"{config.CURRENT_SEASON} week {week - 1}",
        "model": coef,
        "settings": {k: getattr(config, k) for k in [
            "EWM_HALFLIFE_GAMES", "QB_SHRINKAGE_PLAYS", "QB_MIN_PLAYS", "QB_PRIOR_SEASON_WEIGHTS",
            "EXCLUDE_GARBAGE_TIME_QB", "NEW_COACH_WINDOW", "FIRST_MODEL_SEASON"]},
    }
    (config.ARTIFACTS_DIR / "model.json").write_text(json.dumps(meta, indent=2))

    report.make_figures(bt, by_season, coef)
    print("done ->", config.ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
