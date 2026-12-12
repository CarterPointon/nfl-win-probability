"""Feature engineering: raw nflverse tables -> one modelling row per game.

The core rule everywhere: a feature for a game may only use information
available *before kickoff*. Every rolling/expanding statistic is therefore
shifted by one game within the team's own chronological sequence.

The base table is built from the *schedule* (not play-by-play), so games
that haven't been played yet get feature rows too. That's what lets the
same code produce both training data and next week's predictions.

Pipeline:
    team_games()          one row per (game, team) from the schedule
    team_game_stats()     per-game EPA / turnovers from play-by-play
    qb_game_values()      each starting QB's shrunk, pre-game EPA/play
    build_team_features() all team-level features, leakage-safe
    build_game_table()    home-minus-away differences + target + market line
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, ratings
from .odds import devig_two_way


# -----------------------------------------------------------------------------
# 1. Schedule -> team-game rows
# -----------------------------------------------------------------------------
def team_games(sched: pd.DataFrame) -> pd.DataFrame:
    """Reshape the one-row-per-game schedule into one row per team per game."""
    sides = []
    for side, opp in (("home", "away"), ("away", "home")):
        s = sched[[
            "game_id", "season", "week", "game_type", "gameday",
            f"{side}_team", f"{opp}_team", f"{side}_score", f"{opp}_score",
            f"{side}_rest", f"{side}_coach", f"{side}_qb_id", f"{side}_qb_name",
        ]].rename(columns={
            f"{side}_team": "team", f"{opp}_team": "opponent",
            f"{side}_score": "points_for", f"{opp}_score": "points_against",
            f"{side}_rest": "rest_days", f"{side}_coach": "coach",
            f"{side}_qb_id": "qb_id", f"{side}_qb_name": "qb_name",
        })
        s["is_home"] = int(side == "home")
        sides.append(s)

    tg = pd.concat(sides, ignore_index=True)
    tg["gameday"] = pd.to_datetime(tg["gameday"])
    tg["played"] = tg["points_for"].notna() & tg["points_against"].notna()
    tg["point_diff"] = tg["points_for"] - tg["points_against"]
    return tg.sort_values(["team", "gameday", "week"]).reset_index(drop=True)


# -----------------------------------------------------------------------------
# 2. Play-by-play -> per team-game efficiency
# -----------------------------------------------------------------------------
def _meaningful_plays(pbp: pd.DataFrame) -> pd.DataFrame:
    """Pass and run plays, excluding QB kneels (clock-killing, not performance)."""
    p = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()]
    return p[p["qb_kneel"].fillna(0) != 1].copy()


def team_game_stats(pbp: pd.DataFrame) -> pd.DataFrame:
    p = _meaningful_plays(pbp)
    p["turnover"] = p["interception"].fillna(0) + p["fumble_lost"].fillna(0)

    off = p.groupby(["game_id", "posteam"]).agg(
        off_epa_play=("epa", "mean"), off_success=("success", "mean"),
        turnovers_committed=("turnover", "sum"),
    ).rename_axis(["game_id", "team"])
    deff = p.groupby(["game_id", "defteam"]).agg(
        def_epa_play_allowed=("epa", "mean"), def_success_allowed=("success", "mean"),
        turnovers_forced=("turnover", "sum"),
    ).rename_axis(["game_id", "team"])

    stats = off.join(deff, how="outer").reset_index()
    stats["net_epa_play"] = stats["off_epa_play"] - stats["def_epa_play_allowed"]
    stats["turnover_diff"] = stats["turnovers_forced"] - stats["turnovers_committed"]
    stats["net_success"] = stats["off_success"] - stats["def_success_allowed"]

    # Splits: passing vs. designed runs, early downs (1st/2nd), sack rates.
    def net_split(mask, name):
        sub = p[mask]
        o = sub.groupby(["game_id", "posteam"])["epa"].mean().rename_axis(["game_id", "team"])
        d = sub.groupby(["game_id", "defteam"])["epa"].mean().rename_axis(["game_id", "team"])
        return (o - d).rename(name)
    has = lambda c: c in p.columns
    splits = [net_split(p["pass"] == 1, "net_pass_epa"),
              net_split((p["rush"] == 1) & (p["qb_scramble"] != 1), "net_rush_epa")]
    if has("down"):
        splits.append(net_split(p["down"].isin([1, 2]), "net_early_epa"))
    if has("sack"):
        db = p[p["qb_dropback"] == 1]
        taken = db.groupby(["game_id", "posteam"])["sack"].mean().rename_axis(["game_id", "team"])
        made = db.groupby(["game_id", "defteam"])["sack"].mean().rename_axis(["game_id", "team"])
        splits.append((made - taken).rename("net_sack_rate"))

    # Special teams: total EPA on kicks and punts, for minus against
    # (on kickoffs/punts nflfastR's posteam is the receiving team).
    st = pbp[pbp["play_type"].isin(["field_goal", "punt", "kickoff", "extra_point"]) & pbp["epa"].notna()]
    st_for = st.groupby(["game_id", "posteam"])["epa"].sum().rename_axis(["game_id", "team"])
    st_against = st.groupby(["game_id", "defteam"])["epa"].sum().rename_axis(["game_id", "team"])
    splits.append(st_for.sub(st_against, fill_value=0).rename("st_net_epa"))

    extra = pd.concat(splits, axis=1).reset_index()
    return stats.merge(extra, on=["game_id", "team"], how="left")


# -----------------------------------------------------------------------------
# 3. Quarterback pre-game value
# -----------------------------------------------------------------------------
def _draft_bucket(pick) -> str:
    if pd.isna(pick):
        return "UDFA"
    if pick <= 32:
        return "R1"
    if pick <= 96:
        return "R2-3"
    return "R4-7"


def qb_play_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """Per (season, week, player) QB totals: dropbacks + scrambles.

    nflfastR credits scrambles to rusher_player_id, not passer_player_id, so
    the two subsets are keyed separately and then unioned. Grouping is by
    player_id only (names are spelled inconsistently across weeks).
    """
    p = pbp[pbp["epa"].notna()]
    if config.EXCLUDE_GARBAGE_TIME_QB:
        home = p["posteam"] == p["home_team"]
        pos_wp = np.where(home, p["wp"], 1 - p["wp"])
        lo, hi = config.GARBAGE_TIME_WP
        p = p[(pos_wp >= lo) & (pos_wp <= hi)]

    passes = p[(p["qb_dropback"] == 1) & (p["qb_scramble"] != 1) & p["passer_player_id"].notna()]
    passes = passes[["season", "week", "passer_player_id", "epa"]].rename(
        columns={"passer_player_id": "player_id"})
    scrambles = p[(p["qb_scramble"] == 1) & p["rusher_player_id"].notna()]
    scrambles = scrambles[["season", "week", "rusher_player_id", "epa"]].rename(
        columns={"rusher_player_id": "player_id"})

    plays = pd.concat([passes, scrambles], ignore_index=True)
    return (plays.groupby(["season", "week", "player_id"])
            .agg(epa_sum=("epa", "sum"), plays=("epa", "size"))
            .reset_index())


def qb_game_values(tg: pd.DataFrame, pbp: pd.DataFrame, rosters: pd.DataFrame) -> pd.Series:
    """Shrunk EPA/play for each row's starting QB, using only prior games.

    value = w * prior_value + (1 - w) * this_season_rate
        w           = k / (k + plays_this_season_so_far)
        prior_value = last season's rate shrunk toward an anchor:
                      (n_prev * rate_prev + k * anchor) / (n_prev + k)
        anchor      = draft-round rookie average for true rookies, else league average
    Samples of <= QB_MIN_PLAYS plays get zero weight (pure anchor).

    The anchors (league average, rookie bucket averages) are computed from
    *previous seasons only*, so they don't leak future information.
    """
    k, floor = config.QB_SHRINKAGE_PLAYS, config.QB_MIN_PLAYS
    qw = qb_play_table(pbp)

    # --- this season so far: cumulative totals through the previous week ---
    qw = qw.sort_values(["week"])
    qw["cum_epa"] = qw.groupby(["player_id", "season"])["epa_sum"].cumsum()
    qw["cum_plays"] = qw.groupby(["player_id", "season"])["plays"].cumsum()

    q = tg[["season", "week", "qb_id"]].reset_index().rename(columns={"qb_id": "player_id"})
    q = q.sort_values("week")
    q = pd.merge_asof(
        q, qw[["season", "week", "player_id", "cum_epa", "cum_plays"]].sort_values("week"),
        on="week", by=["player_id", "season"], allow_exact_matches=False, direction="backward",
    )

    # --- last season's totals ---
    # Prior seasons, weighted by recency (config.QB_PRIOR_SEASON_WEIGHTS:
    # weight on S-1, S-2, ...). Weighted totals keep the "rate x volume" logic.
    season_tot = qw.groupby(["player_id", "season"]).agg(
        epa=("epa_sum", "sum"), n=("plays", "sum")).reset_index()
    prev_parts = []
    for lag, wt in enumerate(config.QB_PRIOR_SEASON_WEIGHTS, start=1):
        part = season_tot.assign(season=season_tot["season"] + lag,
                                 prev_epa=season_tot["epa"] * wt, prev_plays=season_tot["n"] * wt)
        prev_parts.append(part[["player_id", "season", "prev_epa", "prev_plays"]])
    prev = pd.concat(prev_parts).groupby(["player_id", "season"]).sum().reset_index()
    q = q.merge(prev, on=["player_id", "season"], how="left")

    # --- anchors from prior seasons only ---
    league_by_season = qw.groupby("season")[["epa_sum", "plays"]].sum()
    cum = league_by_season.cumsum().shift(1)
    league_prior = (cum["epa_sum"] / cum["plays"]).fillna(
        league_by_season["epa_sum"] / league_by_season["plays"])
    q["league_avg"] = q["season"].map(league_prior)

    qbs = rosters[rosters["position"] == "QB"].copy()
    qbs["rookie_year"] = qbs["rookie_year"].fillna(qbs["entry_year"])
    qbs = (qbs.sort_values("season")
           .groupby("gsis_id")
           .agg(rookie_year=("rookie_year", "first"), draft_number=("draft_number", "first"))
           .reset_index().rename(columns={"gsis_id": "player_id"}))
    qbs["draft_number"] = pd.to_numeric(qbs["draft_number"], errors="coerce")
    qbs["rookie_year"] = pd.to_numeric(qbs["rookie_year"], errors="coerce")
    qbs["draft_bucket"] = qbs["draft_number"].apply(_draft_bucket)
    q = q.merge(qbs[["player_id", "rookie_year", "draft_bucket"]], on="player_id", how="left")

    rookie_rows = qw.merge(qbs, on="player_id")
    rookie_rows = rookie_rows[rookie_rows["season"] == rookie_rows["rookie_year"]]
    bucket_season = rookie_rows.groupby(["draft_bucket", "season"])[["epa_sum", "plays"]].sum()
    bucket_avgs = {}
    for season in sorted(q["season"].unique()):
        prev = bucket_season[bucket_season.index.get_level_values("season") < season]
        tot = prev.groupby(level="draft_bucket").sum()
        bucket_avgs[season] = (tot["epa_sum"] / tot["plays"]).where(tot["plays"] >= 500).to_dict()
    q["bucket_avg"] = [
        bucket_avgs.get(s, {}).get(b, np.nan) for s, b in zip(q["season"], q["draft_bucket"])
    ]

    is_rookie = q["season"] == q["rookie_year"]
    q["anchor"] = np.where(is_rookie & q["bucket_avg"].notna(), q["bucket_avg"], q["league_avg"])

    prev_n = q["prev_plays"].fillna(0)
    prev_n = prev_n.where(prev_n > floor, 0)
    prev_rate = (q["prev_epa"] / q["prev_plays"]).fillna(0)
    prior_value = (prev_n * prev_rate + k * q["anchor"]) / (prev_n + k)

    cur_n = q["cum_plays"].fillna(0)
    cur_n = cur_n.where(cur_n > floor, 0)
    cur_rate = (q["cum_epa"] / q["cum_plays"]).fillna(prior_value)
    w = k / (k + cur_n)
    q["qb_value"] = w * prior_value + (1 - w) * cur_rate

    # Missing starter id (rare) -> league average.
    q["qb_value"] = q["qb_value"].fillna(q["league_avg"])
    return q.set_index("index")["qb_value"].sort_index()


# -----------------------------------------------------------------------------
# 3b. Injuries: how much of the lineup is listed out, weighted by snap share
# -----------------------------------------------------------------------------
def injury_impact(tg: pd.DataFrame, injuries: pd.DataFrame, snaps: pd.DataFrame,
                  rosters: pd.DataFrame) -> pd.DataFrame:
    """Offensive / defensive "starter-equivalents" missing for each team-game.

    Each non-QB player on the game-week injury report contributes
        status weight (Out 1, Doubtful 0.75, Questionable 0.25)
        x his average snap share over his previous 6 appearances
    so a full-time starter ruled out counts as ~1.0. Snap shares come only
    from games before this one; the final injury report is published before
    kickoff. QBs are excluded (the starting-QB features handle them).
    """
    cols = ["off_injury_load", "def_injury_load"] + [f"inj_{g}" for g in INJURY_GROUPS]
    out = pd.DataFrame(0.0, columns=cols, index=tg.index)
    if injuries is None or snaps is None or injuries.empty or snaps.empty:
        return out

    sc = snaps[["season", "week", "pfr_player_id", "offense_pct", "defense_pct"]].copy()
    sc["t"] = sc["season"].astype(int) * 100 + sc["week"].astype(int)
    sc = sc.sort_values(["pfr_player_id", "t"])
    grp = sc.groupby("pfr_player_id")
    for side in ("offense", "defense"):
        sc[f"{side}_imp"] = grp[f"{side}_pct"].transform(
            lambda x: x.rolling(config.INJURY_SNAP_WINDOW, min_periods=1).mean())
    sc = sc.rename(columns={"t": "t_last"}).sort_values("t_last")

    ids = rosters[["gsis_id", "pfr_id"]].dropna().drop_duplicates("gsis_id")
    inj = injuries[injuries["report_status"].isin(config.INJURY_STATUS_WEIGHTS)
                   & (injuries["position"] != "QB")].copy()
    inj = inj.merge(ids, on="gsis_id", how="inner").rename(columns={"pfr_id": "pfr_player_id"})
    inj["w"] = inj["report_status"].map(config.INJURY_STATUS_WEIGHTS)
    inj["t"] = inj["season"].astype(int) * 100 + inj["week"].astype(int)
    inj = pd.merge_asof(inj.sort_values("t"), sc[["t_last", "pfr_player_id", "offense_imp", "defense_imp"]],
                        left_on="t", right_on="t_last", by="pfr_player_id",
                        allow_exact_matches=False, direction="backward")
    # Ignore players who haven't played since before last season.
    stale = inj["t_last"] < (inj["season"].astype(int) - 1) * 100
    inj.loc[stale, ["offense_imp", "defense_imp"]] = 0
    inj["off_injury_load"] = inj["w"] * inj["offense_imp"].fillna(0)
    inj["def_injury_load"] = inj["w"] * inj["defense_imp"].fillna(0)
    group = inj["position"].map(POSITION_GROUP)
    for g, side in INJURY_GROUPS.items():
        inj[f"inj_{g}"] = np.where(group == g, inj[f"{side}_injury_load"], 0.0)
    agg = inj.groupby(["season", "week", "team"])[cols].sum().reset_index()
    agg[["season", "week"]] = agg[["season", "week"]].astype(int)

    keyed = tg[["season", "week", "team"]].reset_index().merge(agg, on=["season", "week", "team"], how="left")
    return keyed.set_index("index")[cols].fillna(0).sort_index()


# Position groups for the injury split (side = which snap share counts).
POSITION_GROUP = {
    "T": "ol", "G": "ol", "C": "ol", "OL": "ol", "OT": "ol", "OG": "ol",
    "WR": "wr_te", "TE": "wr_te", "RB": "rb", "FB": "rb", "HB": "rb",
    "DT": "dl", "DE": "dl", "DL": "dl", "NT": "dl",
    "LB": "lb", "OLB": "lb", "ILB": "lb", "MLB": "lb",
    "CB": "db", "S": "db", "SS": "db", "FS": "db", "DB": "db",
}
INJURY_GROUPS = {"ol": "off", "wr_te": "off", "rb": "off", "dl": "def", "lb": "def", "db": "def"}


# -----------------------------------------------------------------------------
# 4. Team features (all leakage-safe)
# -----------------------------------------------------------------------------
def _prior_mean(s: pd.Series) -> pd.Series:
    """Mean of all *earlier* non-missing values in the group (excludes current row)."""
    prev = s.shift(1)
    return prev.expanding().sum() / prev.notna().cumsum().replace(0, np.nan)


def build_team_features(sched, pbp, rosters, injuries=None, snaps=None) -> pd.DataFrame:
    tg = team_games(sched)
    tg = tg.merge(team_game_stats(pbp), on=["game_id", "team"], how="left")
    g = tg.groupby(["team", "season"], sort=False)

    # Games played so far this season (only games that have actually happened).
    tg["games_played_this_season"] = g["played"].transform(lambda s: s.shift(1, fill_value=False).cumsum())

    # --- Blended team rating: prior season -> current season over RAMP_GAMES ---
    season_avg = (tg[tg["played"]].groupby(["team", "season"])[["net_epa_play", "turnover_diff"]]
                  .mean().add_suffix("_prioryr").reset_index())
    season_avg["season"] += 1
    tg = tg.merge(season_avg, on=["team", "season"], how="left")
    g = tg.groupby(["team", "season"], sort=False)

    w_prior = (1 - tg["games_played_this_season"] / config.RAMP_GAMES).clip(lower=0)
    w_prior = w_prior.where(tg["net_epa_play_prioryr"].notna(), 0)
    tg["weight_prior"] = w_prior
    for col in ["net_epa_play", "turnover_diff"]:
        cur = g[col].transform(_prior_mean)
        tg[f"{col}_cur_avg"] = cur
        tg[f"{col}_blended"] = w_prior * tg[f"{col}_prioryr"].fillna(0) + (1 - w_prior) * cur.fillna(0)

    # --- Recency-weighted rating across seasons (exponential decay) ---
    by_team = tg.groupby("team", sort=False)
    for col in ["net_epa_play", "off_epa_play", "def_epa_play_allowed", "net_success", "point_diff",
                "net_pass_epa", "net_rush_epa", "net_early_epa", "net_sack_rate", "st_net_epa"]:
        if col not in tg.columns:
            continue
        tg[f"{col}_ewm"] = by_team[col].transform(
            lambda s: s.shift(1).ewm(halflife=config.EWM_HALFLIFE_GAMES, ignore_na=True).mean())

    # --- Opponent-adjusted ratings ---
    # Net EPA is roughly zero-sum, so a game's performance against an opponent
    # rated +x (pre-game) is credited with +x: holding a strong team even is
    # worth more than holding a weak one even. One pass of adjustment.
    opp_pre = tg[["game_id", "team", "net_epa_play_ewm", "net_success_ewm"]].rename(columns={
        "team": "opponent", "net_epa_play_ewm": "opp_net_epa_ewm", "net_success_ewm": "opp_net_success_ewm"})
    tg = tg.merge(opp_pre, on=["game_id", "opponent"], how="left")
    tg["net_epa_play_adj"] = tg["net_epa_play"] + tg["opp_net_epa_ewm"].fillna(0)
    tg["net_success_adj"] = tg["net_success"] + tg["opp_net_success_ewm"].fillna(0)
    by_team = tg.groupby("team", sort=False)
    for col in ["net_epa_play_adj", "net_success_adj"]:
        tg[f"{col}_ewm"] = by_team[col].transform(
            lambda s: s.shift(1).ewm(halflife=config.EWM_HALFLIFE_GAMES, ignore_na=True).mean())

    # --- Rolling point differential, crossing season boundaries ---
    tg["point_diff_last5"] = by_team["point_diff"].transform(
        lambda s: s.shift(1).rolling(config.POINT_DIFF_WINDOW, min_periods=1).mean()).fillna(0)

    # --- Last season's wins / playoffs ---
    reg = tg[(tg["game_type"] == "REG") & tg["played"]]
    standings = reg.assign(win=(reg["point_diff"] > 0).astype(int)).groupby(["team", "season"])["win"].sum()
    standings = standings.rename("wins_last_season").reset_index()
    playoff = tg[(tg["game_type"] != "REG") & tg["played"]][["team", "season"]].drop_duplicates()
    playoff["made_playoffs_last_season"] = 1
    standings = standings.merge(playoff, on=["team", "season"], how="left").fillna({"made_playoffs_last_season": 0})
    standings["season"] += 1
    tg = tg.merge(standings, on=["team", "season"], how="left")
    tg["wins_last_season"] = tg["wins_last_season"].fillna(8)
    tg["made_playoffs_last_season"] = tg["made_playoffs_last_season"].fillna(0)

    # --- Strength of schedule so far: opponents' blended rating at the time we played them ---
    opp_rating = tg[["game_id", "team", "net_epa_play_blended"]].rename(
        columns={"team": "opponent", "net_epa_play_blended": "opp_rating"})
    tg = tg.merge(opp_rating, on=["game_id", "opponent"], how="left")
    tg["sos_so_far"] = tg.groupby(["team", "season"], sort=False)["opp_rating"].transform(_prior_mean).fillna(0)

    # --- Coach tenure: "new" for the first NEW_COACH_WINDOW games with the team ---
    tg = tg.sort_values(["team", "gameday", "week"]).reset_index(drop=True)
    changed = tg.groupby("team")["coach"].transform(lambda s: s != s.shift(1))
    stint = changed.astype(int).groupby(tg["team"]).cumsum()
    tg["games_with_coach"] = tg.groupby([tg["team"], stint]).cumcount()
    tg["new_coach"] = (tg["games_with_coach"] < config.NEW_COACH_WINDOW).astype(int)

    # --- Starting QB: is this week's starter the team's usual guy? ---
    # (plurality starter so far this season; rows are sorted team -> date, so
    # iterating the groups in order yields flags in row order)
    flags = []
    for _, grp in tg.groupby(["team", "season"], sort=False):
        counts: dict = {}
        for qb, played in zip(grp["qb_id"], grp["played"]):
            flags.append(1 if not counts else int(qb == max(counts, key=counts.get)))
            if played:
                counts[qb] = counts.get(qb, 0) + 1
    tg["is_normal_starter"] = flags

    # --- New starting QB this offseason (opening starter vs last season's primary) ---
    played = tg[tg["played"] & tg["qb_id"].notna()]
    opening = tg.dropna(subset=["qb_id"]).groupby(["team", "season"])["qb_id"].first().rename("opening_qb")
    primary = played.groupby(["team", "season"])["qb_id"].agg(lambda s: s.value_counts().idxmax())
    primary = primary.rename("prev_primary_qb").reset_index()
    primary["season"] += 1
    qbs = opening.reset_index().merge(primary, on=["team", "season"], how="left")
    qbs["new_qb_offseason"] = (qbs["prev_primary_qb"].notna() & (qbs["opening_qb"] != qbs["prev_primary_qb"])).astype(int)
    tg = tg.merge(qbs[["team", "season", "new_qb_offseason"]], on=["team", "season"], how="left")
    tg["new_qb_offseason"] = tg["new_qb_offseason"].fillna(0)

    # --- Starting QB's pre-game value ---
    tg["qb_value"] = qb_game_values(tg, pbp, rosters)

    inj = injury_impact(tg, injuries, snaps, rosters)
    tg[inj.columns] = inj

    tg["rest_days"] = tg["rest_days"].fillna(7)
    tg["off_bye"] = (tg["rest_days"] >= 13).astype(int)
    tg["short_week"] = (tg["rest_days"] <= 5).astype(int)
    tg["home_tz"] = tg["team"].map(TEAM_TZ)
    return tg


# Standard-time offset from Eastern, by home stadium (used for travel features).
TEAM_TZ = {
    "ARI": -2, "ATL": 0, "BAL": 0, "BUF": 0, "CAR": 0, "CHI": -1, "CIN": 0, "CLE": 0,
    "DAL": -1, "DEN": -2, "DET": 0, "GB": -1, "HOU": -1, "IND": 0, "JAX": 0, "KC": -1,
    "LA": -3, "LAC": -3, "LV": -3, "MIA": 0, "MIN": -1, "NE": 0, "NO": -1, "NYG": 0,
    "NYJ": 0, "PHI": 0, "PIT": 0, "SEA": -3, "SF": -3, "TB": 0, "TEN": -1, "WAS": 0,
}


# -----------------------------------------------------------------------------
# 5. Game table: home minus away
# -----------------------------------------------------------------------------
TEAM_FEATURES = [
    "net_epa_play_blended", "turnover_diff_blended", "point_diff_last5", "rest_days",
    "sos_so_far", "wins_last_season", "made_playoffs_last_season", "qb_value",
    "new_coach", "is_normal_starter", "new_qb_offseason",
    "net_epa_play_ewm", "off_epa_play_ewm", "def_epa_play_allowed_ewm",
    "net_success_ewm", "point_diff_ewm",
    "net_epa_play_adj_ewm", "net_success_adj_ewm",
    "off_injury_load", "def_injury_load",
    # Round 3 candidates
    "net_pass_epa_ewm", "net_rush_epa_ewm", "net_early_epa_ewm", "net_sack_rate_ewm", "st_net_epa_ewm",
    "inj_ol", "inj_wr_te", "inj_rb", "inj_dl", "inj_lb", "inj_db",
    "off_bye", "short_week",
]


def build_game_table(tf: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    keep = ["game_id", "team", "qb_name", "coach", "home_tz"] + [f for f in TEAM_FEATURES if f in tf.columns]
    home = tf[tf["is_home"] == 1][keep].add_prefix("home_").rename(columns={"home_game_id": "game_id"})
    away = tf[tf["is_home"] == 0][keep].add_prefix("away_").rename(columns={"away_game_id": "game_id"})

    games = sched[[
        "game_id", "season", "week", "game_type", "gameday", "gametime",
        "home_team", "away_team", "home_score", "away_score", "div_game", "location",
        "home_moneyline", "away_moneyline", "spread_line",
    ] + [c for c in ("home_qb_overridden", "away_qb_overridden") if c in sched.columns]].merge(home.drop(columns="home_team"), on="game_id").merge(away.drop(columns="away_team"), on="game_id")

    diffs = {f"{f}_diff": games[f"home_{f}"] - games[f"away_{f}"]
             for f in TEAM_FEATURES if f"home_{f}" in games.columns}
    games = pd.concat([games, pd.DataFrame(diffs)], axis=1)

    # Venue: neutral-site games get no home-field advantage; travel across
    # time zones (hours the away team moved; positive = travelled east), and
    # West-coast teams playing a 1 pm Eastern kickoff.
    games["neutral"] = (games["location"] == "Neutral").astype(int)
    games["tz_travel"] = (games["home_home_tz"] - games["away_home_tz"]).where(games["neutral"] == 0, 0).fillna(0)
    games["tz_travel_abs"] = games["tz_travel"].abs()
    early = games["gametime"].fillna("13:00") < "14:00"
    games["west_team_early"] = ((games["away_home_tz"] <= -2) & early & (games["neutral"] == 0)).astype(int)

    # Opponent-adjusted ratings re-solved each week (see ratings.py).
    for target, name in (("margin", "power_rating_diff"), ("spread", "market_rating_diff")):
        r = ratings.weekly_ratings(sched, target)
        games[name] = games["game_id"].map(r["rating_diff"])

    played = games["home_score"].notna() & games["away_score"].notna()
    games["home_margin"] = games["home_score"] - games["away_score"]
    games["home_win"] = np.where(
        ~played | (games["home_score"] == games["away_score"]), np.nan,
        (games["home_score"] > games["away_score"]).astype(float))

    games["market_home_prob"] = devig_two_way(games["home_moneyline"], games["away_moneyline"])
    return games.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)


def build_all(raw: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    sched = raw["schedules"]
    tf = build_team_features(sched, raw["pbp"], raw["rosters"],
                             raw.get("injuries"), raw.get("snap_counts"))
    games = build_game_table(tf, sched)
    games = games[games["season"] >= config.FIRST_MODEL_SEASON].reset_index(drop=True)
    return tf, games
