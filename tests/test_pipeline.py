"""Tests for the two things that would silently ruin the model: look-ahead
leakage and wrong odds math.

Run:  pytest -q        (needs the raw data cache; run the pipeline once first)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nfl_model import config, data, features, odds  # noqa: E402

FEATURE_COLS = [f"{f}_diff" for f in features.TEAM_FEATURES]


def test_american_odds_round_trip():
    for p in [0.2, 0.35, 0.5, 0.65, 0.9]:
        o = odds.prob_to_american(p)
        assert abs(float(odds.american_to_prob(o)) - p) < 0.005


def test_devig_sums_to_one():
    home = pd.Series([-150, 120, -110])
    away = pd.Series([130, -140, -110])
    ph = odds.devig_two_way(home, away)
    pa = odds.devig_two_way(away, home)
    assert np.allclose(ph + pa, 1.0)
    assert ph.iloc[2] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def raw():
    if not any(config.RAW_DIR.glob("pbp_*.parquet")):
        pytest.skip("raw data not downloaded; run scripts/run_pipeline.py first")
    return data.load_all()


def test_no_lookahead_leakage(raw):
    """Features for week W must be identical whether or not later games exist.

    Rebuild everything with every game after (2023, week 10) erased -- no
    play-by-play, scores, injury reports or snap counts -- and check week-10
    features don't move.
    """
    season, week = 2023, 10
    sched, pbp = raw["schedules"], raw["pbp"]

    later_sched = (sched["season"] > season) | ((sched["season"] == season) & (sched["week"] > week))
    truncated_sched = sched.copy()
    truncated_sched.loc[later_sched, ["home_score", "away_score", "result"]] = np.nan
    later_pbp = (pbp["season"] > season) | ((pbp["season"] == season) & (pbp["week"] > week))
    inj, snaps = raw["injuries"], raw["snap_counts"]
    later_inj = (inj["season"] > season) | ((inj["season"] == season) & (inj["week"] > week))
    # A game's snap counts only exist after kickoff, so week W's own snaps go too.
    later_snaps = (snaps["season"] > season) | ((snaps["season"] == season) & (snaps["week"] >= week))
    truncated = {"schedules": truncated_sched, "pbp": pbp[~later_pbp], "rosters": raw["rosters"],
                 "injuries": inj[~later_inj], "snap_counts": snaps[~later_snaps]}

    _, full = features.build_all(raw)
    _, trunc = features.build_all(truncated)

    pick = lambda g: g[(g["season"] == season) & (g["week"] == week)].set_index("game_id")[FEATURE_COLS]
    a, b = pick(full), pick(trunc)
    assert len(a) > 10
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_exact=False, atol=1e-9)


def test_every_completed_game_has_features(raw):
    _, games = features.build_all(raw)
    done = games[games["home_win"].notna()]
    assert done[FEATURE_COLS].isna().sum().sum() == 0
    assert done["home_win"].isin([0, 1]).all()


def test_qb_override_only_touches_unplayed_games():
    from nfl_model import overrides

    sched = pd.DataFrame({
        "season": [2026, 2026], "week": [5, 6],
        "home_team": ["BAL", "BAL"], "away_team": ["TB", "PIT"],
        "home_score": [20.0, np.nan], "away_score": [17.0, np.nan],
        "home_qb_id": ["A", "A"], "home_qb_name": ["Backup", "Backup"],
        "away_qb_id": ["X", "Y"], "away_qb_name": ["X", "Y"],
    })
    rosters = pd.DataFrame({"season": [2026], "position": ["QB"], "team": ["BAL"],
                            "gsis_id": ["00-0034796"], "full_name": ["Lamar Jackson"]})
    ov = pd.DataFrame({"season": [2026, 2026], "week": [5, 6], "team": ["BAL", "BAL"],
                       "qb": ["Lamar Jackson", "lamar jackson"], "note": ["", ""]})
    out = overrides.apply_qb_overrides(sched, rosters, ov)
    assert out.loc[0, "home_qb_id"] == "A" and not out.loc[0, "home_qb_overridden"]   # played: untouched
    assert out.loc[1, "home_qb_id"] == "00-0034796" and out.loc[1, "home_qb_overridden"]
    assert out.loc[1, "home_qb_name"] == "Lamar Jackson"
