# NFL Game Edge Model (anchored totals + teasers), v2.3

A static web app (GitHub Pages) plus a free scheduled data job (GitHub Actions). Each week it:
1. Rebuilds opponent-adjusted team ratings from nflverse play-by-play: EPA, special teams, pace, pressure.
2. Projects each game's total anchored to the market line (the market moved by part of the model's disagreement), plus a factor projection used for teaser legs.
3. Shops every US sportsbook for the best price and scores each side by gap (points) and expected value (EV).
4. Sizes plays at 1u / 1.5u, sends new plays to Discord, tracks every flagged play automatically, and grades your saved bets.

## New in v2.2: model-filtered teasers

A **Teasers** tab finds 6-point, 2-team teaser legs that pass both checks:
1. **The line is in a Wong range:** favorites −7.5 to −8.5 teased to −1.5 to −2.5, or underdogs +1.5 to +2.5 teased to +7.5 to +8.5. These cross both 3 and 7, the most common winning margins.
2. **The model agrees:** the pure model is at least **1.0 pt** better than the line, and the game total is **51 or less**.

Each week the best legs (highest model edge) are paired into 2-team teasers, never two legs from the same game.

| Backtest (out-of-sample, closing lines) | Teasers | W-L | ROI at −120 | ROI at −130 |
|---|---|---|---|---|
| 2015–17 | 31 | 19-11-1 | +15.6% | +11.7% |
| 2018–21 | 27 | 21-6 | +42.6% | +37.6% |
| 2022–25 | 54 | 34-20 | +15.4% | +11.4% |
| 2026 to date | 9 | 6-3 | +22.2% | +17.9% |
| **2018–now** | **90** | **61-29** | **+24.3%** | **+19.9%** |

- **Legs won:** 78.5% in 2018–now (break-even is 73.9% at −120). Underdog legs won 79.1%, favorite legs 76.4%.
- **Since 2022, plain Wong teasers (no model filter) only break even.** The model filter is what makes the difference.
- **Robustness:** every filter tested (edge 0.5–2.0, total cap 49–53) was profitable in every period.
- **Volume is low:** about **0.5 teasers a week** (8 a season). Many weeks have none.
- **Price:** bet at **DraftKings or FanDuel (−120)**, and avoid −130 or worse.
- **Sample size:** it's still small (90 teasers). The live Teaser tracker grades every suggested teaser automatically.
- **On the site:** each suggested teaser has **Save teaser** and **Skip** buttons, and teasers are graded in the Bet log. Discord alerts send new teasers as 🟣 lines.
- **Settings:** total cap, edge, price and units are adjustable under Settings → Teaser rules.

## What changed in v2

| Area | Change |
|---|---|
| Ratings | **Score-based Elo** blended in; **special-teams EPA**; **fumble luck removed** (every fumble counts as an average fumble); neutral-situation **seconds per play**; **sack + QB-hit** rates; separate shrinkage for offense and defense |
| QB | Ratings **opponent-adjusted**; rookies and backups start from a prior based on **draft slot** |
| Totals | **Pass rate over expected** and **neutral pace** added. Referee and rain are tested and kept only if they help |
| Injuries | **Starters (60%+ snaps)** from snap counts × injury report. Out/Doubtful pre-ticked; you decide on Questionable (optional) |
| Selection | Rating settings tuned on real out-of-sample accuracy; factors chosen by forward selection on 2015–19 |
| Edge rules | **Rule set B**: spreads 4+ pts (pure); totals pure 4–7 pts with calibrated EV ≥ 0 or anchored EV ≥ 5%; 1.5u when both agree or anchored EV ≥ 8%; moneylines off. Alerts show **line movement** |
| Tracking | **Play tracker** = the model's record: every play and teaser **sent to you on Discord** is logged automatically, whether or not you bet it. It's graded at the alerted price and at the last pre-kickoff price, and tagged with the rule set in force |
| Your input | **Skip** button with a reason, so you can see how skipped plays would have done |
| Odds timing | Pulls before each kickoff window, **Sunday 7:00 AM Central** year-round, plus an on-demand **↻ Refresh odds** button |
| Upkeep | **Monthly automatic refit** (1st of each month) |

## What's automated vs. what you do

| Item | Source | When |
|---|---|---|
| Team ratings, Elo, QB ratings, injuries, rest, schedule, referee | nflverse | Every run |
| Kickoff weather (wind, temp, rain/snow) | Open-Meteo (free) | Every run |
| Odds from every US book + Pinnacle (the sharp anchor) | The Odds API (free key) | See schedule below |
| Discord alerts for new or upgraded plays | Discord webhook | After each odds pull |
| Play tracker (every Discord-alerted play and teaser, logged when sent) + grading | nflverse scores + closing lines | Automatic |
| Refit + backtest | GitHub Actions | 1st of every month |
| **Confirm a QB** when the starter is Questionable / Out / unclear | **You** | When the site shows **QB?** |
| **Save bet** / **Skip** | **You** | Per play |
| Optional: tick Questionable starters you think will sit; manual adjustment | You | Rarely |

### Odds schedule (Central time)

| Day | Time (CT, winter) | Purpose |
|---|---|---|
| Tue | 9:17 AM | Opening lines |
| Thu | 5:17 PM | Before Thursday night |
| Sat | 9:47 AM | Saturday games / early look |
| **Sun** | **7:00 AM** | **Early Sunday look (stays 7 AM year-round)** |
| Sun | 10:17 AM | Before the noon CT games |
| Sun | 2:17 PM | Before the afternoon games |
| Sun | 6:17 PM | Before Sunday night |
| Mon | 6:17 PM | Before Monday night |

- **Daylight time:** from March to early November, every pull except the Sunday 7 AM one runs an hour later in Central time. The Sunday 7 AM pull has two scheduled runs and the script keeps whichever one lands at 7 AM.
- **Credits:** each pull costs 6 credits. That's 8 pulls a week, about 210 of your 500 free credits a month. Each ↻ Refresh costs 6 more.
- **GitHub delays:** GitHub can start scheduled runs 5–20 minutes late, so use ↻ Refresh for an exact pre-kickoff price.

## Upgrading from v1 (5 minutes)
1. In your repo: **Add file → Upload files** and drag in everything from the new zip, keeping the folders. Let it replace the old files.
2. Check that the **two new scripts** are there: `scripts/pipeline.py` and `scripts/weather_backfill.py`.
3. **Actions → Update model data → Run workflow** → tick **Refit model** → Run. This takes about 20–25 minutes.
   - It loads historical rain data for the first time and rebuilds the backtest with rain included.
   - Your bets, QB confirmations and settings are kept, since they live in your browser and sync gist.
4. **Optional:** set up the ↻ Refresh odds button. Settings → Refresh odds now → paste a token (see below).

## First-time setup

### 1. Create the repo and upload the files
GitHub → **New repository** → **Public** → **Add file → Upload files** → drag in everything from the zip, keeping the folders:

```
index.html
README.md
requirements.txt
.gitignore
data/data.json            (rebuilt by the workflow)
data/fits_static.json     (model coefficients; keep it)
data/backtest.json        (backtest results; keep it)
scripts/nflmodel.py
scripts/pipeline.py
scripts/build_data.py
scripts/fit_model.py
scripts/weather_backfill.py
.github/workflows/update-data.yml
```

The workflow creates `data/plays_log.json`, `data/weather_hist.json`, `data/odds_latest.json`, `data/odds_history.json` and `data/alerts_state.json` itself.

If `.github` doesn't upload: **Add file → Create new file** → name it `.github/workflows/update-data.yml` → paste the contents.

### 2. Pages + permissions
- **Settings → Pages →** Deploy from a branch → `main` / `(root)`.
- **Settings → Actions → General → Workflow permissions →** Read and write.

### 3. Odds API key
Sign up for the free Starter plan at the-odds-api.com, then add it under **Settings → Secrets and variables → Actions → New repository secret** as `ODDS_API_KEY`.

### 4. Discord alerts
1. **Make a private server.** In the Discord app: **+** → *Create My Own* → *For me and my friends* → name it "NFL Edges".
2. **Create the webhook.** Long-press **#general** → ⚙ *Edit Channel* → **Integrations → Webhooks → New Webhook** → **Copy Webhook URL**.
3. **Store it in GitHub.** Repo **Settings → Secrets and variables → Actions → New repository secret** → name `DISCORD_WEBHOOK_URL`.
4. **Turn on notifications.** In the Discord app, long-press the server → *Notification Settings* → **All Messages**.

What an alert looks like:

```
🟢 HIGH 1.5u · CAR -5.5 (-108) @ DraftKings · NO @ CAR, Sun 12:00 PM ET
   Model CAR -9.6 / 46.1 · gap +4.1 pts · EV +20.8% (calibrated -1.4%) · Pure model · line -5→-5.5 ✓ toward pick
🟢 HIGH 1.5u · Under 50.5 (-101) @ FanDuel · BUF @ GB, Sun 8:20 PM ET
   Model BUF -3.6 / 46.6 · gap +3.9 pts · EV +9.8% · Market-anchored
```

**Optional repo variables** (Settings → Secrets and variables → Actions → **Variables**):

| Variable | Values | Default |
|---|---|---|
| `ALERT_MODES` | `pure,anchored` · `anchored` · `pure` | both |
| `ALERT_MIN_UNITS` | `1` or `1.5` | `1` |
| `SITE_URL` | link in alerts | your Pages URL |

### 5. ↻ Refresh odds button (optional)
1. Go to GitHub → **Settings → Developer settings → Fine-grained tokens → Generate new token**.
2. Under *Repository access*, pick **Only select repositories** and choose this repo.
3. Under *Repository permissions*, set **Actions: Read and write**.
   - To use the same token for sync, also set *Account permissions → Gists: Read and write*.
4. On the site: **Settings → Refresh odds now** → paste the token → Save.

The button runs the workflow and reloads the page when the new data lands, usually in 2–3 minutes.

### 6. Cross-device sync (optional)
Create a fine-grained token with *Account permissions → Gists: Read and write*. Then on the site, go to **Settings → Cross-device sync** → paste it → Connect. Do this on each device.

Bets, skips, QB confirmations, injury ticks and settings all sync.

## Weekly workflow

1. **Before you bet:** open **Plays**, or tap ↻ Refresh odds first if the last pull is old. Plays shows everything to bet this week in one place: suggested **teasers** at the top, **totals** below.
2. **Confirm QBs:** any dimmed row or "Waiting on QB confirm" count means a QB is uncertain. Pick the starter on **Games & QBs** and click Confirm.
3. **Questionable starters (optional):** on Games & QBs, tick the ones you think will sit.
4. **Check line movement:** the **Line move** column shows whether the sharp line moved toward ✓ or away from ✗ the pick this week.
5. **Bet or skip:** place each bet and click **Save bet** / **Save teaser**, or choose a **Skip…** reason. For teasers, first check that the lines are still in range at DraftKings or FanDuel (e.g. +2.5, not +3) and that the price is −120.
6. **Teasers tab (optional):** shows every teaser-eligible line this week, why each one does or doesn't qualify, and the teaser backtest.
7. **After the games:** nothing to do. The Bet log, Skipped plays, Play tracker and Teaser tracker grade themselves.

## How the model works

```
Ratings, per stat:
  stats: pass EPA, rush EPA, pass rate, plays, PROE, special-teams EPA, sack+hit rate, neutral sec/play
  stat ~ league avg + offense rating + opponent defense rating        (weighted ridge regression)
  only plays with win probability 10–90% count (no garbage time); fumbles count as an average fumble
  recent games weigh more (half-life 12 weeks)
  last season is the prior; its weight fades to 0 by Week 9

QB rating = decayed EPA/dropback, opponent-adjusted, shrunk toward a draft-slot prior
Elo       = 538-style score-based rating (K=20, home +48, one-third revert each offseason)

Pure margin = 1.77 × home field + 0.32 × EPA matchup × plays + 0.94 × QB vs team baseline
            + 0.26 × rest diff + 0.66 × Elo diff (in points) + 1.12 × offensive starters newly out
            + 0.39 × special-teams EPA diff
Pure total  = intercept + EPA sum × plays + league scoring + QB + pace + wind + cold + indoors + PROE + neutral pace

Market-anchored = market + w × (pure − market)     w fitted out-of-sample: spread 0.15 (was 0 in v1), total 0.12
Probabilities   = historical distribution of final margins/totals around that expected value (key numbers)
```

The coefficients are refit monthly; the **Model & backtest** tab always shows the current ones.

## Edge rules (rule set C, since Dec 21, 2026)

Every non-teaser play is **anchored to the market line**: the projection is the market (Pinnacle, or the US median) moved by 17% of the model's disagreement on totals.

| Market | Plays when… | Size |
|---|---|---|
| **Total** | market-anchored EV ≥ **8%** at the best US price | 1u |
| Spread | off (anchored spreads showed no edge at any model weight, 15–100%) | — |
| Moneyline | off | — |
| **Teasers** | unchanged (Teasers tab) | 1u |

**Rule set C backtest** (out-of-sample, closing lines):

| Period | Bets | W-L-P | ROI |
|---|---|---|---|
| 2018–21 | 70 | 39-30-1 | +12.1% |
| 2022–25 | 25 | 14-11 | +9.9% |
| **2018–25** | **95** | **53-41-1** | **+11.5%** |
| 2026 to date | 11 | 5-6 | −10.5% |

- **Volume:** about 0.5 plays a week, plus about 0.5 teasers.
- **How C was chosen:** after looking at both periods (Dec 21 sweep), so 2022–25 isn't a fully clean check. 95 bets is not statistically significant either.
- **Rule set B** (Dec 12–21), for comparison: +3.3% over 727 bets.
- **Settings:** every rule is still editable under Settings → Edge rules. Saved B settings reset to C automatically.

## Backtest (2018–2025, out-of-sample, at closing lines, which is close to how you bet)

**Rule set B vs. the original thresholds (same v2 model)**

| | Bets | ROI |
|---|---|---|
| **Rule set B, 2018–25** | 684 (~4/week) | **+4.7%** |
| 2018–21 (rules chosen on these) | 426 | +5.5% |
| 2022–25 (check, not used to choose) | 258 | +3.4% |
| 2026 to date | 64 | −14.0% |
| B: spreads / totals | 299 / 385 | +1.9% / +6.6% |
| B: 1u / 1.5u plays | 553 / 131 | +0.8% / +15.7% |
| B: pure only / anchored only / both agree | 428 / 179 / 77 | +1.9% / +4.4% / +15.6% |
| Original thresholds: pure / anchored | 2,261 / 1,258 | −3.8% / −0.4% |

**Model accuracy (RMSE vs. the closing line, points)**

| | v1 | v2 | Closing line |
|---|---|---|---|
| Margin | 13.25 | 12.98 | 12.74 |
| Total | 13.48 | 13.47 | 13.19 |

**How to read this:**
- **B improved in both periods**, including 2022–25, which wasn't used to choose it. But +3.4% on 258 bets is within normal variance (one standard error is about ±6%), so no edge is proven.
- **2026 so far is negative** on a small sample. The Play tracker shows how B does live.
- **Most of the value is in totals and the 1.5u "both agree" plays.** Spreads at 4+ points are about breakeven.
- **Accuracy:** v2 halved the spread-error gap to the closing line, and the anchored weight on the model went from 0 to 0.15. Rain is tested on the first refit in GitHub Actions.

## Play tracker (since Dec 31, 2026)
- **What it logs:** every straight play and teaser the moment it's sent to Discord, at the alerted price, whether or not you bet it. That makes the tracker the model's own record; your Bet log stays separate.
- **QB rule:** games with an unconfirmed QB never alert, so their plays aren't logged. If a play disappears once you confirm the QB, it never counts. If it still qualifies, it alerts on the next odds pull and is logged then.
- **What's graded:** both the alerted price and the last pre-kickoff price, so you can see whether waiting helps or hurts.
- **Rule set tag:** each play carries the rule set in force when it was sent. Alerts sent before this change were backfilled from `alerts_state.json` (weeks 14–15 = rule set B, week 16 on = C).
- **Other flagged plays** (never alerted) are kept as "watch" entries only and don't count.

## Tested and not adopted (Dec 21, 2026)

**Anchored-only plays with a heavier model weight** were tested with the live model (rain included), out-of-sample at closing lines, 2018–2026.
- **Spreads:** raising the model's weight on the line from the fitted ~15% up to 100% did not create an edge. Every weight ran about −2% to −3% overall (about the vig). The few positive cells, e.g. 50% weight with gap ≥ 3 at +7.5% on 70 bets, flipped sign between periods. Weighting only the "news" factors (QB, injuries, rest) at full strength was also negative (−0.8% to −7.5%).
- **The fitted spread weight has shrunk over time:** 0.33 in 2018 → 0.15 now. The closing spread already reflects most of what the model knows.
- **Totals:** anchored EV ≥ 8% (1u) went +12.1% (2018–21) and +9.9% (2022–25), but −10.5% in 2026 (11 bets): +9.2% on 106 bets overall. That's not significant.
- **Decision (same day):** adopted anchored totals at EV ≥ 8% as rule set C. Spreads are off; teasers are unchanged.
- **Live (weeks 14–15):** rule set B 9-14 on 23 tracked plays; teasers 1-0.

## Troubleshooting

| Problem | Fix |
|---|---|
| Fails at **Check repo layout** | The message names the missing file (v2 adds `scripts/pipeline.py` and `scripts/weather_backfill.py`). |
| Build says "fits_static.json missing or from v1" | Upload the v2 `data/fits_static.json`, or run the workflow with Refit ticked. |
| Fails at **Commit updated data** (403) | Settings → Actions → General → Workflow permissions → Read and write. |
| ↻ Refresh says 403/404 | The token needs this repo selected with Actions: Read and write. Also check the repo name in Settings. |
| "odds: nflverse consensus" | No Odds API pull yet, the key is missing, or credits ran out (they reset on the 1st). |
| No Discord messages | Check the `DISCORD_WEBHOOK_URL` secret. Alerts send only on odds runs and only for confirmed-QB games. |
| Sync says 401/403/404 | Token wrong/expired or missing Gists: Read and write. |

Data: nflverse (CC-BY 4.0; FTN/PFR data via nflverse), The Odds API, Open-Meteo (CC-BY 4.0). For entertainment and research. Not financial advice.
