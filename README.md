# NFL Win Probability: Model vs. Market

A reproducible pipeline that predicts the home team's win probability for every NFL game from
public play-by-play data, then measures that model honestly against the betting market.

**[▶ Live app](https://carterpointon-nfl-win-probability.share.connect.posit.cloud)**: this week's
slate, a matchup-level breakdown of why the model leans the way it does, and the model's
season-to-date track record.

![Out-of-sample log loss by season](reports/figures/log_loss_by_season.png)

## Results

Every number below is **out-of-sample**. Each week is predicted by a model refit on every game played
before that week, exactly as it runs live (walk-forward validation). Features and settings were chosen
on 2018–25 scores only. 2026 (weeks 1–13) results were visible during development, so treat that column
as a check rather than a pristine holdout.

| | Log loss 2018–25 | Log loss 2026 | Accuracy 2018–25 |
|---|---|---|---|
| Betting market alone (de-vigged moneyline) | **0.609** | **0.611** | **66.6%** |
| My model + market line | 0.610 | 0.621 | 65.7% |
| **My model alone** | 0.623 | 0.625 | 64.8% |

*2,119 games (2018–25) and 193 games (2026). Lower log loss is better; always picking the home team
scores about 0.69. "My model + market line" feeds the market's probability and the model's features
into one regression.*

**What this shows:**

- **The market is better.** Adding the model to the market line slightly *worsens* log loss, so the
  market already knows what these public stats know. The remaining gap comes from information that
  isn't in play-by-play (practice reports, weather, late-season motivation, sharp money), not from
  better summaries of past games: see [How the model evolved](#how-the-model-evolved).
- **The model is well calibrated.** When it says 70%, the home team wins about 70% of the time (below).
- **It would not have made money.** Betting 1 unit wherever the model beat the de-vigged market by 3+
  points: 1,461 bets in 2018–25 returned **−4.3%**, and 126 bets in 2026 returned −8.1%. That is about
  the bookmaker's margin, which means the disagreements are mostly noise.

| Calibration | What drives the model |
|---|---|
| ![Calibration](reports/figures/calibration.png) | ![Coefficients](reports/figures/coefficients.png) |

## How the model evolved

The current model is version 4. Each version was scored the same way (walk-forward, 2018–25), and
every candidate I tried is saved in `reports/experiments_round1.csv`, `_round2.csv` and `_round3.csv`.

| Version | Log loss 2018–25 | Log loss 2026 | Accuracy 2018–25 |
|---|---|---|---|
| **v4: + longer-memory QB rating, travel, division games (current)** | **0.623** | **0.625** | 64.8% |
| v3: margin regression + injury reports | 0.625 | 0.628 | 64.7% |
| All 11 original features (logistic) | 0.628 | 0.629 | 64.7% |
| v2: recency-weighted ratings, 5 features | 0.629 | 0.635 | 64.8% |
| v1: original notebook, 4 features | 0.630 | 0.635 | 63.9% |
| Gradient boosting (v4 features) | 0.637 | 0.649 | 64.7% |

*v3 is shown as it was built; the other rows use the current QB rating, so v1 and v2 score slightly
better here than they did originally (0.631 for v1).*

- **v4 is a real improvement over v1.** It beats v1 and the 11-feature model in all 9 seasons
  (2018–2026). The average gain over v1 on 2018–25 is 0.0066 log loss, about 2.8 standard errors, and it
  closes about a third of v1's gap to the market (0.631 → 0.623, against 0.609).
- **What helped:** predicting the point margin instead of win/loss (more signal per game), non-QB
  injuries weighted by snap share, refitting every week, a longer-memory QB rating, and travel across
  time zones.
- **What didn't, and why that matters:** special teams, pass/run splits, early-down EPA, sack rates,
  opponent-adjusted EPA and an opponent-adjusted points rating, injuries split by position, bye-week and
  short-week flags, recency-weighted training, gradient boosting and stronger regularization. Most of
  these correlate 0.95+ with what the model already has.
- **A market-informed variant was tested and left out.** Team ratings built from *earlier weeks'*
  point spreads (leak-free, nflverse data) would lower log loss to about 0.621. I kept the model
  independent of betting lines so the model-vs-market comparison stays clean.
- **"New head coach" faded.** On 2018–23 alone it looked significant (p = 0.002). With 2012–2026 data it
  is borderline (p = 0.04), a reminder of how fragile small-sample significance is.

## How it works

**Data.** Play-by-play, schedules (with moneylines, starting QBs and coaches) and rosters from
[nflverse](https://github.com/nflverse) via [`nflreadpy`](https://github.com/nflverse/nflreadpy),
2011–present. 2011 is a burn-in season so that 2012 games have "last season" features.

**Features.** Every feature is home minus away, and every feature uses only information available
before kickoff. Rolling stats are shifted one game, and the QB and rookie anchors use past seasons only.
`tests/test_pipeline.py` checks this directly: it deletes every game after a given week, rebuilds,
and asserts that week's features don't change.

The current model (v4) uses 19 features:

| Feature | Definition |
|---|---|
| Team efficiency | Net EPA/play (offense − defense allowed): a season blend that ramps from last season to this one over 8 games, plus an exponentially weighted version (6-game half-life, carries across seasons) |
| Success rate | Net success rate, exponentially weighted |
| Turnovers | Turnover margin per game, season blend |
| Recent form | Point differential over the last 5 games |
| Last season | Wins, and whether the team made the playoffs |
| Schedule | Rest days; average opponent strength so far |
| Starting QB | EPA per dropback + scramble (garbage time excluded) this season, shrunk toward a recency-weighted 4-season prior (it takes ~400 plays before this season counts as much as the prior); rookies are anchored to their draft-round average, and samples ≤ 50 plays get zero weight |
| Usual starter | Is this week's QB the team's most frequent starter so far this season? |
| New QB | Did the team change its primary QB over the offseason? |
| New head coach | First 10 games of a coach's tenure, including mid-season interim changes |
| Injuries (offense / defense) | Each non-QB player on the injury report, weighted by status (Out 1, Doubtful 0.75, Questionable 0.25) × his share of snaps over his previous 6 games |
| Travel | Time zones the away team crossed (signed and absolute), and West-coast teams playing a 1 pm Eastern kickoff |
| Division game | Both teams in the same division |

**Model.** A linear regression on the home team's final point margin (statsmodels OLS, for standard
errors and p-values), fit on every completed regular-season game since 2012. The predicted margin
becomes a win probability through a normal distribution: P(home win) = Φ(margin / σ), where σ ≈ 13.1
points is the spread of past results around the model's predictions. Each week it is refit on
everything played so far and applied to the upcoming slate, using the schedule's projected starting QBs.
Because the model is linear, the app can show each feature's push on the margin in points.

**How the model was chosen.** `scripts/experiments.py` runs three rounds, all scored on 2018–25 only.
Round 1 sweeps the recency half-life, the QB prior, the garbage-time filter and 7 feature sets
(`reports/experiments_round1.csv`). Round 2 crosses 8 feature sets with logistic vs. margin models and
3 regularization strengths, refitting weekly (`reports/experiments_round2.csv`). Round 3 adds every
remaining nflverse signal to v3 one group at a time, runs greedy forward selection, and tunes the QB
rating's memory (`reports/experiments_round3.csv`). Each candidate is compared with v3 game by game,
with a standard error and the number of seasons it improved.

## Data sources

Everything comes from [nflverse](https://github.com/nflverse), downloaded with
[`nflreadpy`](https://github.com/nflverse/nflreadpy). No odds or rosters are typed in by hand.

| What | nflverse table | Used for |
|---|---|---|
| Play-by-play (EPA, success, win probability) | `load_pbp` | Team efficiency, QB value |
| Schedule and results | `load_schedules` | Games, scores, rest, head coaches, neutral sites, kickoff times, division games |
| Moneylines (`home_moneyline`, `away_moneyline`) | `load_schedules` | The market benchmark, after removing the vig |
| Starting QBs (`home_qb_id`, `away_qb_id`) | `load_schedules` | The actual starter for played games; the *projected* starter for upcoming ones |
| Rosters (draft position, rookie year) | `load_rosters` | Rookie QB anchors, matching names for overrides |
| Injury reports (2012+) | `load_injuries` | Injury load features |
| Snap counts (2013+) | `load_snap_counts` | Weighting injured players by how much they play |

**Caveats.**

- nflverse keeps one moneyline per game and doesn't document which sportsbook it comes from or when it
  was captured. For past games it appears to be the last line recorded, probably close to the closing
  line, which makes the market a demanding benchmark.
- For upcoming games, the lines and projected starters are a snapshot from the last pipeline run.
- Injury reports are final on Friday (Saturday for some weeks), so injury features for Sunday games
  are only complete after the Sunday-morning update. Snap counts start in 2013, so 2012 injury loads are 0.

**Overriding a projected starter.** If late news makes nflverse's projected QB wrong, add a row to
[`overrides/qb_overrides.csv`](overrides/qb_overrides.csv) and re-run the pipeline:

```csv
season,week,team,qb,note
2026,14,BAL,Lamar Jackson,Jackson cleared to play Friday
```

Overrides only apply to games not yet played, and every applied or skipped override is printed in the
run log. Overridden QBs are marked † in the app.

## Automatic updates

A GitHub Actions workflow ([`.github/workflows/update-predictions.yml`](.github/workflows/update-predictions.yml))
runs the whole pipeline on a schedule during the season (September–February):

| When (Eastern) | Why |
|---|---|
| Tuesday 9:00 am | Monday night's play-by-play is in, so the new week's slate is ready |
| Thursday 2:00 pm | Before Thursday Night Football |
| Sunday 10:30 am | Final injury news, latest lines and projected starters |

*(These times hold in Eastern Standard Time. During daylight time, Sept–Oct, each run is an hour
earlier because GitHub's cron runs on UTC. GitHub can also start scheduled runs some minutes late.)*

Each run re-downloads the current season and rebuilds the features, backtest and predictions. It then
runs the tests and commits the updated `artifacts/` and figures (the commit is made by
`github-actions[bot]`). The app is hosted on [Posit Connect Cloud](https://connect.posit.cloud), which
republishes it automatically whenever the repo changes, so that commit is also the deploy. If the tests
fail, nothing is committed. It can also be started by hand from the repo's **Actions** tab.

## Project structure

```
├── src/nfl_model/
│   ├── config.py        # every tunable setting
│   ├── data.py          # download + cache nflverse data (per season)
│   ├── features.py      # leakage-safe feature engineering
│   ├── model.py         # candidate models, walk-forward backtest, final fit
│   ├── odds.py          # American odds <-> probability, de-vig
│   ├── overrides.py     # manual starting-QB overrides
│   ├── ratings.py       # weekly opponent-adjusted ratings (tested in round 3)
│   └── report.py        # README figures
├── scripts/
│   ├── run_pipeline.py  # data -> features -> backtest -> model -> predictions
│   └── experiments.py   # model-selection sweep (2018–25 only)
├── app/                 # Shiny for Python app (reads artifacts/ only) + its requirements.txt
├── overrides/           # qb_overrides.csv
├── .github/workflows/   # scheduled update
├── artifacts/           # small committed outputs the app reads
├── reports/             # figures + experiment results
└── tests/               # leakage, odds and override tests
```

## Reproduce it

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_pipeline.py     # downloads the data, builds everything (~2 min)
pytest -q                          # leakage + odds tests
shiny run app/app.py               # http://127.0.0.1:8000
```

**Manual update** (the scheduled workflow normally does this). It re-downloads only the current
season, then predicts the next unplayed week:

```bash
python scripts/run_pipeline.py --refresh
git add artifacts reports/figures && git commit -m "Update predictions" && git push
```

Pushing is the deploy: Connect Cloud republishes the app from the repo.

## Limitations and next steps

- Injuries are counted by snap share, not by how good the player is (a backup's snaps and a star's
  count the same). Weather, roster moves and late-season motivation (teams resting starters) aren't
  modelled. That is a large part of the market's edge.
- Projected starting QBs come from nflverse's schedule and can be wrong before kickoff. The override
  file fixes this by hand, not automatically.
- nflverse stores one moneyline per game. A sharper test would use opening vs. closing lines to see
  whether the model predicts *line movement*.
- Only regular-season games are predicted, and `CURRENT_SEASON` in `config.py` must be bumped each
  September.

## History

The project started as a single exploratory notebook in September 2026. It produced the original
4-feature model and was used to predict Week 1. In December 2026 I rebuilt it as this pipeline:

- extended the training data back to 2012
- removed look-ahead leakage in the QB anchors
- replaced hard-coded schedules, QBs and odds with automatic data
- added walk-forward evaluation against the market
- built model v3: margin regression plus injury features, refit every week
- built model v4 after testing every remaining nflverse signal: longer-memory QB rating, travel, division games

*Data © nflverse contributors. This project is for analysis and learning, not betting advice.*
