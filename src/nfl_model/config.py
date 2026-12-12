"""Project-wide settings. Every tunable number in the pipeline lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"   # small, committed outputs the app reads
FIGURES_DIR = ROOT / "reports" / "figures"

# Seasons ----------------------------------------------------------------------
# Features for season S lean on season S-1 (prior-year blends, last season's
# wins, offseason QB/coach changes), so we download one "burn-in" season that
# is never used as a training row.
FIRST_DATA_SEASON = 2011
FIRST_MODEL_SEASON = 2012
CURRENT_SEASON = 2026

# First season evaluated out-of-sample in the walk-forward backtest.
FIRST_BACKTEST_SEASON = 2018

# Feature construction ----------------------------------------------------------
RAMP_GAMES = 8              # games until a team's rating is fully current-season
NEW_COACH_WINDOW = 10       # a coach counts as "new" for his first N games with a team
QB_SHRINKAGE_PLAYS = 400    # k in  k / (k + plays)  shrinkage toward the prior/anchor
QB_MIN_PLAYS = 50           # samples at or below this get zero weight (hard floor)
QB_PRIOR_SEASON_WEIGHTS = (1.0, 0.7, 0.5, 0.3)  # weight on seasons S-1, S-2, ... in the QB prior
EXCLUDE_GARBAGE_TIME_QB = True   # drop plays with offense win prob < 5% or > 95%
GARBAGE_TIME_WP = (0.05, 0.95)
POINT_DIFF_WINDOW = 5
EWM_HALFLIFE_GAMES = 6      # recency-weighted team rating
INJURY_STATUS_WEIGHTS = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.25}
INJURY_SNAP_WINDOW = 6      # a player's importance = avg snap share over his last N games

# Columns we keep from play-by-play (the full file has ~370 columns).
PBP_COLUMNS = [
    "game_id", "season", "week", "season_type", "home_team", "away_team",
    "posteam", "defteam", "play_type", "epa", "success", "wp",
    "pass", "rush", "qb_dropback", "qb_scramble", "qb_kneel",
    "interception", "fumble_lost",
    "passer_player_id", "passer_player_name",
    "rusher_player_id", "rusher_player_name",
    "down", "sack", "cpoe", "yards_gained",
]
