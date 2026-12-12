"""Download and cache raw nflverse data (via nflreadpy).

Raw files are cached per season under data/raw/ so a weekly refresh only
re-downloads the current season. Nothing in data/ is committed to git:
running `python scripts/run_pipeline.py` rebuilds it from scratch.
"""

from __future__ import annotations

import pandas as pd
import nflreadpy as nfl

from . import config


def _cache_path(kind: str, season: int):
    return config.RAW_DIR / f"{kind}_{season}.parquet"


def _load_season(kind: str, season: int, refresh: bool) -> pd.DataFrame:
    path = _cache_path(kind, season)
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        # A cache written before PBP_COLUMNS grew is re-downloaded.
        if kind != "pbp" or set(config.PBP_COLUMNS) <= set(df.columns):
            return df

    if kind == "pbp":
        df = nfl.load_pbp([season]).select(config.PBP_COLUMNS).to_pandas()
    elif kind == "schedules":
        df = nfl.load_schedules([season]).to_pandas()
    elif kind == "rosters":
        df = nfl.load_rosters([season]).to_pandas()
    elif kind == "injuries":
        df = nfl.load_injuries([season]).to_pandas()
    elif kind == "snap_counts":
        if season < 2013:                      # nflverse snap counts start in 2013
            return pd.DataFrame()
        df = nfl.load_snap_counts([season]).to_pandas()
    else:
        raise ValueError(kind)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def load(kind: str, seasons=None, refresh_current: bool = False) -> pd.DataFrame:
    """Load one raw table for a range of seasons, downloading what's missing.

    refresh_current=True re-downloads the in-progress season so new weeks
    (and updated lines / projected starters) are picked up.
    """
    if seasons is None:
        seasons = range(config.FIRST_DATA_SEASON, config.CURRENT_SEASON + 1)
    frames = [
        _load_season(kind, s, refresh=refresh_current and s == config.CURRENT_SEASON)
        for s in seasons
    ]
    return pd.concat(frames, ignore_index=True)


def load_all(refresh_current: bool = False) -> dict[str, pd.DataFrame]:
    sched = load("schedules", refresh_current=refresh_current)
    # nflverse uses legacy abbreviations in older schedules for a few teams;
    # play-by-play already uses the current ones, so normalise to match.
    sched = normalise_team_codes(sched, ["home_team", "away_team"])
    pbp = load("pbp", refresh_current=refresh_current)
    pbp = normalise_team_codes(pbp, ["home_team", "away_team", "posteam", "defteam"])
    rosters = load("rosters", refresh_current=refresh_current)
    injuries = normalise_team_codes(load("injuries", refresh_current=refresh_current), ["team"])
    snaps = normalise_team_codes(load("snap_counts", refresh_current=refresh_current), ["team", "opponent"])
    return {"schedules": sched, "pbp": pbp, "rosters": rosters,
            "injuries": injuries, "snap_counts": snaps}


# Relocations: map old codes to the current franchise code so a team's
# history stays continuous (prior-season ratings, coach tenure, etc.).
TEAM_CODE_MAP = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def normalise_team_codes(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(TEAM_CODE_MAP)
    return df
