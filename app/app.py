"""NFL Win Probability -- model vs. market (Shiny for Python).

Reads only the small files in artifacts/ written by scripts/run_pipeline.py,
so it starts instantly and needs no raw data.

    shiny run app/app.py --reload
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import App, reactive, render, ui

def _find_artifacts() -> Path:
    """artifacts/ sits at the repo root, next to app/. ARTIFACTS_DIR overrides."""
    if os.environ.get("ARTIFACTS_DIR"):
        return Path(os.environ["ARTIFACTS_DIR"])
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "artifacts", here / "artifacts", Path.cwd() / "artifacts"):
        if (cand / "model.json").exists():
            return cand
    raise FileNotFoundError("Could not find artifacts/ (run scripts/run_pipeline.py first)")


ARTIFACTS = _find_artifacts()

META = json.loads((ARTIFACTS / "model.json").read_text())
SLATE = pd.read_parquet(ARTIFACTS / "predictions_current_week.parquet")
TRACK = pd.read_parquet(ARTIFACTS / "season_track_record.parquet")
SUMMARY = pd.read_csv(ARTIFACTS / "backtest_summary.csv")
BETS = pd.read_csv(ARTIFACTS / "betting_backtest.csv")
BACKTEST = pd.read_parquet(ARTIFACTS / "backtest_predictions.parquet")

SEASON, WEEK = META["season"], META["week"]
COEF = META["model"]["coefficients"]
FEATURES = META["model"]["features"]

# Validated categorical pair + neutral inks
MODEL_C, MARKET_C = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
FONT = dict(family="Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif", color=INK, size=13)

GITHUB_URL = "https://github.com/CarterPointon/nfl-win-probability"

# The app compares just three things; earlier versions and every other
# candidate are documented in the GitHub README and reports/.
MODEL_KEY, MARKET_KEY, COMBINED_KEY = "v4_final", "market_only", "market_plus_v4"
MODEL_NAMES = {
    MARKET_KEY: "Betting market alone (de-vigged moneyline)",
    MODEL_KEY: "My model alone",
    COMBINED_KEY: "My model + market line",
}


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------
def american_to_prob(o: float) -> float:
    if o is None or abs(o) < 100:
        return float("nan")
    return -o / (-o + 100) if o < 0 else 100 / (o + 100)


def fmt_odds(o) -> str:
    if o is None or pd.isna(o):
        return "—"
    o = int(round(o))
    return f"+{o}" if o > 0 else str(o)


def pct(p) -> str:
    return "—" if p is None or pd.isna(p) else f"{p * 100:.0f}%"


PLOTLY_JS = ui.tags.script(src="https://cdn.plot.ly/plotly-2.35.2.min.js")

# The host shows the app inside a frame, and sites like GitHub refuse to load
# in someone else's frame. Open every outside link in a new tab instead.
EXTERNAL_LINKS_JS = ui.tags.script("""
document.addEventListener("click", function (e) {
  var a = e.target.closest && e.target.closest("a[href^='http']");
  if (a && a.host !== location.host) { a.target = "_blank"; a.rel = "noopener noreferrer"; }
}, true);
""")


def plot_html(fig: go.Figure) -> ui.HTML:
    """Render a Plotly figure as HTML (plotly.js is loaded once in the page head)."""
    return ui.HTML(fig.to_html(full_html=False, include_plotlyjs=False,
                               config={"displayModeBar": False, "responsive": True}))


def base_layout(fig: go.Figure, height=320, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=30, b=40), font=FONT,
        paper_bgcolor="white", plot_bgcolor="white", hoverlabel=dict(font=FONT, bgcolor="white"),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK2)), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#c2c2c2", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#c2c2c2", tickfont=dict(color=INK2))
    return fig


SLATE["label"] = SLATE["away_team"] + " @ " + SLATE["home_team"]
SLATE["played"] = SLATE["home_score"].notna()
GAME_CHOICES = dict(zip(SLATE["game_id"], SLATE["label"]))
_upcoming = SLATE[~SLATE["played"]] if (~SLATE["played"]).any() else SLATE
DEFAULT_GAME = _upcoming.loc[_upcoming["edge_home"].abs().idxmax(), "game_id"]

SHORT_LABELS = {
    "net_epa_play_blended_diff": "Team efficiency (season blend)",
    "net_epa_play_ewm_diff": "Team efficiency (recent)",
    "net_success_ewm_diff": "Success rate (recent)",
    "qb_value_diff": "Starting QB (EPA/play)",
    "new_coach_diff": "New head coach",
    "is_normal_starter_diff": "Usual starter playing",
    "turnover_diff_blended_diff": "Turnover differential",
    "point_diff_last5_diff": "Point diff, last 5",
    "rest_days_diff": "Rest days",
    "sos_so_far_diff": "Schedule strength",
    "wins_last_season_diff": "Wins last season",
    "made_playoffs_last_season_diff": "Made playoffs last season",
    "new_qb_offseason_diff": "New QB this offseason",
    "off_injury_load_diff": "Offensive starters out",
    "def_injury_load_diff": "Defensive starters out",
    "tz_travel": "Away team travelled east",
    "tz_travel_abs": "Time zones crossed",
    "west_team_early": "West team, 1 pm ET start",
    "div_game": "Division game",
}


def _coef_example() -> str:
    f = "off_injury_load_diff"
    if f not in COEF:
        return "Each bar is the change in the home team's predicted margin, in points."
    c = COEF[f]
    return (f"How to read it: each bar is how many points the home team's predicted margin moves when the "
            f"home team is higher than the away team by one typical gap (1 standard deviation) on that "
            f"feature. For example, a home team with {c['sd']:.1f} more offensive starters out has its "
            f"predicted margin cut by {abs(c['coef'] * c['sd']):.1f} points.")


COEF_EXAMPLE = _coef_example()


def side_by(margin, home, away):
    """'DET by 7.5' style text for a home-perspective margin."""
    if margin is None or pd.isna(margin):
        return "—"
    if abs(margin) < 0.25:
        return "pick'em"
    return f"{home if margin > 0 else away} by {abs(margin):.1f}"

played = TRACK.dropna(subset=["home_win"])
MODEL_ACC = ((played["model_prob"] >= 0.5) == played["home_win"]).mean()
MARKET_ACC = ((played["market_home_prob"] >= 0.5) == played["home_win"]).mean()


def qb_label(g, side):
    """QB name, marked when it was set by a manual override rather than nflverse."""
    name = g[f"{side}_qb_name"]
    if bool(g.get(f"{side}_qb_overridden", False)):
        return ui.span(name, ui.tags.sup("†"), title="Starter set manually (overrides/qb_overrides.csv)")
    return name


def slate_table() -> ui.Tag:
    rows = []
    for _, g in SLATE.sort_values(["gameday", "gametime", "game_id"]).iterrows():
        gap = g["edge_home"] * 100
        fav_home = g["model_home_prob"] >= 0.5
        pick = g["home_team"] if fav_home else g["away_team"]
        pick_p = g["model_home_prob"] if fav_home else 1 - g["model_home_prob"]
        if g["played"]:
            result = f"{g['away_team']} {g['away_score']:.0f} – {g['home_team']} {g['home_score']:.0f}"
            winner = g["home_team"] if g["home_score"] > g["away_score"] else g["away_team"]
            result_cls = "hit" if winner == pick else "miss"
        else:
            result, result_cls = pd.to_datetime(g["gameday"]).strftime("%a %b %-d") if os.name != "nt" \
                else pd.to_datetime(g["gameday"]).strftime("%a %b %d"), "upcoming"
        bar_w = g["model_home_prob"] * 100
        mkt_x = (1 - g["market_home_prob"]) * 100 if pd.notna(g["market_home_prob"]) else None
        rows.append(ui.tags.tr(
            ui.tags.td(ui.div(ui.tags.b(g["away_team"]), " @ ", ui.tags.b(g["home_team"])),
                       ui.div(qb_label(g, "away"), " vs ", qb_label(g, "home"), class_="sub")),
            ui.tags.td(ui.div(
                ui.div(class_="bar-fill", style=f"width:{bar_w:.1f}%"),
                ui.div(class_="bar-mkt", style=f"left:{mkt_x:.1f}%") if mkt_x is not None else None,
                class_="bar", title=f"Model {pct(g['model_home_prob'])} · Market {pct(g['market_home_prob'])} (home)"),
                ui.div(ui.span(f"{g['away_team']} {pct(1 - g['model_home_prob'])}"),
                       ui.span(f"{g['home_team']} {pct(g['model_home_prob'])}"), class_="bar-labels")),
            ui.tags.td(pct(g["market_home_prob"]), class_="num"),
            ui.tags.td(ui.span(f"{gap:+.0f}", class_="gap " + ("big" if abs(gap) >= 5 else "")), class_="num"),
            ui.tags.td(ui.tags.b(pick), f" {pct(pick_p)}"),
            ui.tags.td(result, class_=result_cls),
        ))
    head = ui.tags.thead(ui.tags.tr(*[ui.tags.th(h) for h in [
        "Matchup", "Win probability: away ◂ ▸ home (│ = market)", "Market (home)", "Gap (pts)", "Model pick", "Result"]]))
    return ui.tags.table(head, ui.tags.tbody(*rows), class_="slate")


# -----------------------------------------------------------------------------
# UI
# -----------------------------------------------------------------------------
CSS = """
:root { --bs-body-font-family: Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; }
body { background:#f9f9f9; color:#191919; }
.navbar { background:#ffffff !important; border-bottom:1px solid #e7e7e7; }
.card { border:1px solid #e7e7e7; border-radius:12px; box-shadow:none; }
.hero { padding: 8px 4px 4px; }
.hero h1 { font-size: 28px; font-weight: 700; margin: 0; }
.hero p { color:#666; margin: 4px 0 0; }
.slate { width:100%; border-collapse:collapse; font-size:14px; }
.slate th { color:#666; font-weight:500; font-size:12px; text-transform:uppercase; letter-spacing:.03em;
            border-bottom:1px solid #e7e7e7; padding:8px 10px; text-align:left; }
.slate td { border-bottom:1px solid #f0f0f0; padding:10px; vertical-align:middle; }
.slate .sub { color:#666; font-size:12px; }
.slate .num { text-align:right; font-variant-numeric: tabular-nums; }
.bar { position:relative; height:10px; background:#cce3fd; border-radius:5px; min-width:180px; }
.bar-fill { position:absolute; right:0; top:0; bottom:0; background:#257de0; border-radius:0 5px 5px 0; }
.bar-mkt { position:absolute; top:-4px; bottom:-4px; width:3px; background:#f47230; border-radius:2px;
           box-shadow:0 0 0 2px #fff; }
.bar-labels { display:flex; justify-content:space-between; font-size:12px; color:#666; margin-top:4px; }
.gap { padding:2px 8px; border-radius:10px; background:#f3f3f3; }
.gap.big { background:#fde3d6; font-weight:600; }
td.hit::before { content:"✓ "; color:#006c10; font-weight:700; }
td.miss::before { content:"✗ "; color:#c0392b; font-weight:700; }
td.upcoming { color:#666; }
.legend-dot { display:inline-block; width:10px; height:10px; border-radius:2px; margin:0 4px 0 12px; }
.note { color:#666; font-size:13px; }
.kpi { font-size:30px; font-weight:700; line-height:1.1; }
.kpi-sub { color:#666; font-size:13px; }
.explain p { max-width: 760px; }
.explain table { margin-bottom: 1.6rem; }
"""


def kpi(title, value, sub):
    return ui.card(ui.div(title, class_="kpi-sub"), ui.div(value, class_="kpi"), ui.div(sub, class_="kpi-sub"))


week_tab = ui.nav_panel(
    f"Week {WEEK}",
    ui.div(
        ui.h1(f"{SEASON} NFL · Week {WEEK}: model vs. market"),
        ui.p(f"Win probabilities from a point-margin regression trained on every game "
             f"from 2012 through {META['trained_through']}. Updated {META['generated_utc']}."),
        class_="hero"),
    ui.layout_columns(
        kpi("Games this week", f"{len(SLATE)}", f"{int(SLATE['played'].sum())} already played"),
        kpi("Big disagreements", f"{int((SLATE['edge_home'].abs() >= 0.05).sum())}",
            "games where model and market differ by 5+ pts"),
        kpi(f"{SEASON} pick accuracy", f"{MODEL_ACC:.1%}", f"vs. market favorite {MARKET_ACC:.1%} ({len(played)} games)"),
        col_widths=[4, 4, 4]),
    ui.card(
        ui.card_header(ui.span("This week's slate"),
                       ui.span(ui.span(class_="legend-dot", style="background:#257de0"), "model",
                               ui.span(class_="legend-dot", style="background:#f47230"), "market",
                               class_="note", style="float:right")),
        slate_table(),
        ui.p("Starting QBs are nflverse's projected starters as of the last update; † marks a "
             "manual override. Market = the moneyline in nflverse's schedule data, de-vigged.",
             class_="note", style="margin-top:10px")),
    ui.layout_columns(
        ui.card(
            ui.card_header("Matchup breakdown"),
            ui.input_select("game", None, choices=GAME_CHOICES, selected=DEFAULT_GAME, width="100%"),
            ui.output_ui("matchup_summary"),
            ui.input_numeric("home_odds", "Home moneyline (edit to compare with your book):", value=-110, step=5),
            ui.output_ui("edge_box"),
        ),
        ui.card(
            ui.card_header("Why the model leans the way it does"),
            ui.output_ui("contrib_plot"),
            ui.p("Each bar is a factor's push on the predicted margin, in points (coefficient × "
                 "home-minus-away difference). They add up, with home-field advantage, to the model's "
                 "predicted margin, which becomes a win probability.", class_="note"),
        ),
        col_widths=[5, 7]),
)

track_tab = ui.nav_panel(
    f"{SEASON} track record",
    ui.div(ui.h1(f"How the model has done in {SEASON}"),
           ui.p(f"Every {SEASON} game below was predicted by a model refit only on games played "
                "before that week: an out-of-sample test."), class_="hero"),
    ui.layout_columns(
        ui.card(ui.card_header("Pick accuracy by week"), ui.output_ui("weekly_plot")),
        ui.card(ui.card_header("Season to date"), ui.output_ui("season_kpis")),
        col_widths=[8, 4]),
    ui.card(ui.card_header("Every game"), ui.output_data_frame("track_table")),
)

model_tab = ui.nav_panel(
    "Model & backtest",
    ui.div(ui.h1("Walk-forward backtest, 2018–2026"),
           ui.p("Each week is predicted by a model refit on every game before that week, exactly as it "
                "runs live. Log loss rewards confident correct predictions and punishes confident wrong "
                "ones; lower is better."),
           class_="hero"),
    ui.layout_columns(
        ui.card(ui.card_header("Out-of-sample log loss by season"), ui.output_ui("season_plot")),
        ui.card(ui.card_header("Calibration (my model)"), ui.output_ui("calib_plot")),
        col_widths=[7, 5]),
    ui.card(ui.card_header("Model comparison"), ui.output_data_frame("summary_table"),
            ui.p("The market wins. \"My model + market line\" feeds the market's probability and the "
                 "model's features into one regression; it scores slightly worse than the market alone, "
                 "so the market already prices in everything these public stats know. Earlier model "
                 "versions and every feature tested are documented in the project's GitHub README "
                 "(linked on the How it works tab).",
                 class_="note")),
    ui.layout_columns(
        ui.card(ui.card_header("What drives the model"), ui.output_ui("coef_plot"),
                ui.p(COEF_EXAMPLE + " Lines show 95% confidence intervals. Several features overlap "
                     "(three measure team strength), so individual bars matter less than the total.",
                     class_="note")),
        ui.card(ui.card_header("Would it have made money?"), ui.output_ui("betting_box")),
        col_widths=[7, 5]),
)

about_tab = ui.nav_panel(
    "How it works",
    ui.div(ui.h1("How the model works"), class_="hero"),
    ui.card(ui.div(ui.markdown(f"""
**Code and full write-up:** [{GITHUB_URL.removeprefix("https://")}]({GITHUB_URL})

**Data.** Play-by-play, schedules, betting lines and rosters from [nflverse](https://github.com/nflverse)
(via `nflreadpy`), 2011–present. A pipeline rebuilds everything from scratch with one command.

**Features** (all home-minus-away, using only information available before kickoff). The main ones:

| Feature | What it captures |
|---|---|
| Team efficiency | Net EPA per play (offense minus defense allowed): a season blend and a recency-weighted version (6-game half-life) |
| Success rate | Net share of plays that gain expected points, recency-weighted |
| Starting QB | QB's EPA per dropback/scramble this season, shrunk toward a 4-season prior and, for rookies, a draft-round average; garbage time excluded |
| Usual starter | Is this week's QB the team's most frequent starter so far? Catches injuries and benchings |
| Starters out | Players listed Out / Doubtful / Questionable on the injury report, weighted by their recent snap share |
| Travel | Time zones the away team crossed, and West-coast teams playing a 1 pm Eastern kickoff |
| Context | Rest, recent point differential, last season's record and playoffs, new coach, new QB, schedule strength, division game |

**Model.** A regression predicts the home team's **point margin**. The win probability is the
chance that margin is above zero, using the spread of past prediction errors (about 13 points).
Training on margins rather than wins uses more information: a 24-point win says more than a 1-point
win. It beat logistic regression and gradient boosting out of sample, and its coefficients are in points.

**What I learned.** Margins, injury reports, weekly refitting, a longer-memory QB rating and travel
closed about a third of the gap to the betting market (log loss 0.631 → 0.623 vs. the market's 0.609).
I also tested special teams, pass/run splits, early downs, sack rates, opponent-adjusted power ratings,
injuries by position, rest flags and recency-weighted training: none helped, because they repeat what the
model already knows. The market is still better, and betting every 3+ point "edge" would have lost money. The model is a transparent baseline for spotting where
public data and the market disagree. It is not a money machine, and this app is not betting advice.
"""), class_="explain")),
)

app_ui = ui.page_navbar(
    week_tab, track_tab, model_tab, about_tab,
    title=ui.span("🏈 NFL Win Probability", style="font-weight:700"),
    header=ui.TagList(ui.tags.style(CSS), PLOTLY_JS, EXTERNAL_LINKS_JS),
    fillable=False,
    window_title="NFL Win Probability Model",
)


# -----------------------------------------------------------------------------
# server
# -----------------------------------------------------------------------------
def server(input, output, session):

    @reactive.calc
    def game():
        return SLATE[SLATE["game_id"] == input.game()].iloc[0]

    @reactive.effect
    @reactive.event(input.game)
    def _fill_odds():
        g = game()
        ui.update_numeric("home_odds", value=int(g["home_moneyline"]) if pd.notna(g["home_moneyline"]) else -110)

    @render.ui
    def matchup_summary():
        g = game()
        p = g["model_home_prob"]
        def side(team, qb, prob, fair):
            return ui.div(ui.div(team, style="font-size:22px;font-weight:700"),
                          ui.div(qb, class_="note"),
                          ui.div(pct(prob), style=f"font-size:34px;font-weight:700;color:{MODEL_C}"),
                          ui.div(f"fair odds {fmt_odds(fair)}", class_="note"),
                          style="flex:1;text-align:center")
        return ui.TagList(
            ui.div(
                side(g["away_team"], g["away_qb_name"], 1 - p, g["fair_away_odds"]),
                ui.div("@", style="align-self:center;color:#666;font-size:18px"),
                side(g["home_team"], g["home_qb_name"], p, g["fair_home_odds"]),
                style="display:flex;gap:8px;margin:8px 0 8px"),
            ui.div(f"Model margin: {side_by(g['model_home_margin'], g['home_team'], g['away_team'])}"
                   f"  ·  Market spread: {side_by(g['spread_line'], g['home_team'], g['away_team'])}",
                   class_="note", style="text-align:center;margin-bottom:14px"))

    @render.ui
    def edge_box():
        g = game()
        mkt = american_to_prob(input.home_odds())
        if np.isnan(mkt):
            return ui.p("Enter American odds such as -150 or +130.", class_="note")
        gap = (g["model_home_prob"] - mkt) * 100
        if abs(gap) < 3:
            msg, bg = f"Model and market roughly agree (within {abs(gap):.1f} pts).", "#eef5fd"
        else:
            team = g["home_team"] if gap > 0 else g["away_team"]
            msg, bg = f"The model likes {team} {abs(gap):.1f} pts more than these odds imply.", "#fdeee6"
        return ui.div(ui.div(f"Odds imply {g['home_team']} {mkt * 100:.0f}% (incl. vig)", class_="note"),
                      ui.div(msg, style="font-weight:600;margin-top:4px"),
                      style=f"background:{bg};border-radius:10px;padding:12px 14px")

    @render.ui
    def contrib_plot():
        g = game()
        items = [(SHORT_LABELS.get(f, COEF[f]["label"]), g[f"contrib_{f}"], g[f]) for f in FEATURES]
        items.sort(key=lambda t: abs(t[1]), reverse=True)
        top, rest = items[:7], items[7:]
        rows = [("Home-field advantage", META["model"]["intercept"], None)] + top
        if rest:
            rows.append((f"{len(rest)} other factors", sum(v for _, v, _ in rest), None))
        rows.sort(key=lambda t: abs(t[1]))
        names = [n for n, _, _ in rows]; vals = [v for _, v, _ in rows]; raw = [r for _, _, r in rows]
        hover = [f"{n}<br>{v:+.1f} points" + ("" if r is None else f"<br>home − away: {r:+.3f}")
                 for n, v, r in rows]
        fig = go.Figure(go.Bar(
            x=vals, y=names, orientation="h", hovertext=hover, hoverinfo="text",
            marker=dict(color=[MODEL_C if v >= 0 else "#9c9c9c" for v in vals], line=dict(width=0)),
            width=0.55))
        fig.add_vline(x=0, line_color="#c2c2c2")
        span = max(3.0, max(abs(v) for v in vals) * 1.15)
        base_layout(fig, height=300, showlegend=False)
        fig.update_xaxes(range=[-span, span], title=dict(
            text=f"← points toward {g['away_team']}        points toward {g['home_team']} →",
            font=dict(color=INK2, size=12)))
        return plot_html(fig)

    @render.ui
    def weekly_plot():
        d = played.assign(model_hit=(played["model_prob"] >= 0.5) == played["home_win"],
                          market_hit=(played["market_home_prob"] >= 0.5) == played["home_win"])
        w = d.groupby("week")[["model_hit", "market_hit"]].mean().reset_index()
        fig = go.Figure()
        for col, name, color in [("model_hit", "Model", MODEL_C), ("market_hit", "Market favorite", MARKET_C)]:
            fig.add_bar(x=w["week"], y=w[col], name=name, marker_color=color, marker_line_width=0,
                        hovertemplate=f"Week %{{x}}<br>{name}: %{{y:.0%}}<extra></extra>")
        base_layout(fig, height=300, bargap=0.25, bargroupgap=0.08)
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        fig.update_xaxes(title="Week", dtick=1)
        return plot_html(fig)

    @render.ui
    def season_kpis():
        y = played["home_win"]
        def ll(p):
            p = p.clip(1e-6, 1 - 1e-6)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        return ui.div(
            ui.div("Model accuracy", class_="kpi-sub"), ui.div(f"{MODEL_ACC:.1%}", class_="kpi"),
            ui.div(f"Market favorite: {MARKET_ACC:.1%}", class_="kpi-sub"), ui.hr(),
            ui.div("Log loss (lower = better)", class_="kpi-sub"),
            ui.div(f"{ll(played['model_prob']):.3f}", class_="kpi"),
            ui.div(f"Market: {ll(played['market_home_prob']):.3f}", class_="kpi-sub"), ui.hr(),
            ui.div(f"{len(played)} completed games through week {int(played['week'].max())}", class_="kpi-sub"))

    @render.data_frame
    def track_table():
        d = TRACK.sort_values(["week", "game_id"], ascending=[False, True])
        out = pd.DataFrame({
            "Week": d["week"],
            "Matchup": d["away_team"] + " @ " + d["home_team"],
            "Score": d.apply(lambda r: f"{r.away_score:.0f}–{r.home_score:.0f}" if pd.notna(r.home_score) else "", axis=1),
            "Model (home)": (d["model_prob"] * 100).round(0).astype(int).astype(str) + "%",
            "Market (home)": (d["market_home_prob"] * 100).round(0).astype(int).astype(str) + "%",
            "Model right?": np.where(d["home_win"].isna(), "", np.where((d["model_prob"] >= 0.5) == d["home_win"], "✓", "✗")),
        })
        return render.DataGrid(out, height="420px", width="100%")

    @render.ui
    def season_plot():
        bs = pd.read_csv(ARTIFACTS / "backtest_by_season.csv")
        fig = go.Figure()
        for key, name, color in [(MODEL_KEY, "My model", MODEL_C), (MARKET_KEY, "Betting market", MARKET_C)]:
            d = bs[bs["model"] == key]
            fig.add_scatter(x=d["season"], y=d["log_loss"], name=name, mode="lines+markers",
                            line=dict(color=color, width=2),
                            marker=dict(size=8, line=dict(color="white", width=2)),
                            hovertemplate=f"{name}<br>%{{x}}: %{{y:.4f}}<extra></extra>")
        base_layout(fig, height=320, hovermode="x unified")
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(title="log loss")
        return plot_html(fig)

    @render.ui
    def calib_plot():
        d = BACKTEST[BACKTEST["model"] == MODEL_KEY].copy()
        d["bin"] = pd.qcut(d["prob"], 10, duplicates="drop")
        c = d.groupby("bin", observed=True).agg(pred=("prob", "mean"), actual=("home_win", "mean"),
                                                n=("home_win", "size")).reset_index()
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#c2c2c2", dash="dash", width=1),
                        hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=c["pred"], y=c["actual"], mode="lines+markers", showlegend=False,
                        line=dict(color=MODEL_C, width=2), marker=dict(size=9, line=dict(color="white", width=2)),
                        customdata=c["n"],
                        hovertemplate="predicted %{x:.0%}<br>actual %{y:.0%}<br>%{customdata} games<extra></extra>")
        base_layout(fig, height=320)
        fig.update_xaxes(title="predicted home win prob", tickformat=".0%", range=[0, 1])
        fig.update_yaxes(title="actual home win rate", tickformat=".0%", range=[0, 1])
        return plot_html(fig)

    @render.data_frame
    def summary_table():
        s = SUMMARY[SUMMARY["model"].isin(MODEL_NAMES)].pivot(
            index="model", columns="period", values=["log_loss", "accuracy"])
        s.columns = [f"{m} {p}" for m, p in s.columns]
        out = pd.DataFrame({
            "Model": [MODEL_NAMES.get(m, m) for m in s.index],
            "Log loss 2018–25": s["log_loss backtest_2018_25"].round(4).to_numpy(),
            f"Log loss {SEASON}": s[f"log_loss holdout_{SEASON}"].round(4).to_numpy(),
            "Accuracy 2018–25": (s["accuracy backtest_2018_25"] * 100).round(1).astype(str).to_numpy() + "%",
        }).sort_values("Log loss 2018–25")
        return render.DataGrid(out, width="100%")

    @render.ui
    def coef_plot():
        rows = sorted(FEATURES, key=lambda f: abs(COEF[f]["coef"] * COEF[f]["sd"]))
        x = [COEF[f]["coef"] * COEF[f]["sd"] for f in rows]
        lo = [(COEF[f]["coef"] - COEF[f]["ci_low"]) * COEF[f]["sd"] for f in rows]
        hi = [(COEF[f]["ci_high"] - COEF[f]["coef"]) * COEF[f]["sd"] for f in rows]
        fig = go.Figure(go.Bar(
            x=x, y=[SHORT_LABELS.get(f, COEF[f]["label"]) for f in rows], orientation="h", width=0.5,
            marker=dict(color=MODEL_C, line=dict(width=0)),
            error_x=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=INK2, thickness=1),
            customdata=[COEF[f]["p_value"] for f in rows],
            hovertemplate="%{y}<br>%{x:+.2f} points of home margin per 1 SD<br>p = %{customdata:.3g}"
                          "<extra></extra>"))
        fig.add_vline(x=0, line_color="#c2c2c2")
        base_layout(fig, height=500, showlegend=False)
        fig.update_layout(margin=dict(b=105))
        # Arrows and caption are both centred on the zero line, so they line up.
        for text, anchor in (("← helps the away team ", "right"), (" helps the home team →", "left")):
            fig.add_annotation(text=text, x=0, xref="x", xanchor=anchor, y=-0.065, yref="paper",
                               yanchor="top", showarrow=False, font=dict(color=INK, size=12))
        fig.add_annotation(text="Points of predicted home margin, per 1 SD gap", x=0, xref="x",
                           xanchor="center", y=-0.125, yref="paper", yanchor="top", showarrow=False,
                           font=dict(color=INK2, size=12))
        return plot_html(fig)

    @render.ui
    def betting_box():
        b = BETS.set_index("period")
        def line(period, label):
            r = b.loc[period]
            return ui.tags.li(f"{label}: {int(r['bets'])} bets, {r['units']:+.1f} units, ROI {r['roi']:+.1%}")
        return ui.div(
            ui.p("Strategy: bet 1 unit on whichever side the model rates at least 3 percentage points higher "
                 "than the de-vigged market, paid at the real moneyline."),
            ui.tags.ul(line("backtest_2018_25", "2018–2025"), line(f"holdout_{SEASON}", f"{SEASON} so far")),
            ui.p("It loses about the bookmaker's ~4-5% margin. That's the honest result: the "
                 "model's disagreements with the market are mostly noise, not edge.", class_="note"))


app = App(app_ui, server)
