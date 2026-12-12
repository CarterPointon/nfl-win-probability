"""Manual starting-QB overrides (overrides/qb_overrides.csv).

nflverse's schedule lists a *projected* starter for each upcoming game. When
late news makes that wrong (injury, benching), add a row to the override file
and re-run the pipeline. Overrides only ever apply to games that haven't been
played -- once a game is final, nflverse's recorded starter is the truth.
"""

from __future__ import annotations


import pandas as pd

from . import config

OVERRIDE_FILE = config.ROOT / "overrides" / "qb_overrides.csv"
COLUMNS = ["season", "week", "team", "qb", "note"]


def read_overrides(path=OVERRIDE_FILE) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, comment="#", dtype=str, skipinitialspace=True).dropna(how="all")
    missing = set(COLUMNS[:4]) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df["season"] = df["season"].astype(int)
    df["week"] = df["week"].astype(int)
    df["team"] = df["team"].str.strip().str.upper()
    df["qb"] = df["qb"].str.strip()
    return df


def _resolve_qb(qb: str, team: str, season: int, rosters: pd.DataFrame):
    """Return (gsis_id, full_name) for a QB given as a full name or a gsis id."""
    qbs = rosters[(rosters["season"] == season) & (rosters["position"] == "QB")]
    qbs = qbs.drop_duplicates("gsis_id")
    by_id = qbs[qbs["gsis_id"] == qb]
    if len(by_id):
        return by_id.iloc[0]["gsis_id"], by_id.iloc[0]["full_name"]
    by_name = qbs[qbs["full_name"].str.lower() == qb.lower()]
    on_team = by_name[by_name["team"] == team]
    match = on_team if len(on_team) else by_name
    if len(match) == 1:
        return match.iloc[0]["gsis_id"], match.iloc[0]["full_name"]
    raise LookupError(f"{len(match)} {season} roster QBs match {qb!r}; use the gsis id instead")


def apply_qb_overrides(sched: pd.DataFrame, rosters: pd.DataFrame,
                       overrides: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a copy of the schedule with overridden starters and
    home_qb_overridden / away_qb_overridden flags."""
    overrides = read_overrides() if overrides is None else overrides
    sched = sched.copy()
    sched["home_qb_overridden"] = False
    sched["away_qb_overridden"] = False

    for row in overrides.itertuples(index=False):
        game = sched[(sched["season"] == row.season) & (sched["week"] == row.week)
                     & ((sched["home_team"] == row.team) | (sched["away_team"] == row.team))]
        label = f"{row.season} week {row.week} {row.team} -> {row.qb}"
        if game.empty:
            print(f"  QB override SKIPPED, no such game: {label}")
            continue
        idx = game.index[0]
        if pd.notna(sched.at[idx, "home_score"]):
            print(f"  QB override SKIPPED, game already played: {label}")
            continue
        try:
            qb_id, qb_name = _resolve_qb(row.qb, row.team, row.season, rosters)
        except LookupError as e:
            print(f"  QB override SKIPPED ({label}): {e}")
            continue
        side = "home" if sched.at[idx, "home_team"] == row.team else "away"
        old = sched.at[idx, f"{side}_qb_name"]
        sched.at[idx, f"{side}_qb_id"] = qb_id
        sched.at[idx, f"{side}_qb_name"] = qb_name
        sched.at[idx, f"{side}_qb_overridden"] = True
        print(f"  QB override applied: {label} (was {old})")
    return sched
