# NFL Game Edge Model (spreads, moneylines, totals), v1

A static web app (GitHub Pages) plus a free scheduled data job (GitHub Actions). Each week it:
1. Rebuilds opponent-adjusted EPA ratings for every team from nflverse play-by-play.
2. Projects each game's margin and total two ways: **Pure model** and **Market-anchored**.
3. Shops every US sportsbook for the best price and scores each side by gap (points) and expected value (EV).
4. Sizes plays at 1u / 1.5u, sends new plays to Discord, and grades your saved bets with closing line value (CLV).

## What's automated vs. what you do

| Item | Source | When |
|---|---|---|
| Team EPA (offense, defense, pass/rush, opponent-adjusted), pace, pass rate | nflverse play-by-play | Every run |
| Projected starting QBs, QB ratings, injury report, rest, schedule | nflverse | Every run |
| Kickoff weather (wind, temp, rain/snow %) | Open-Meteo (free, no key) | Every run |
| Odds from every US book + Pinnacle (the sharp anchor) | The Odds API (free key) | Tue, Thu, Sat, Sun morning, Mon |
| Fallback lines when there's no API pull | nflverse consensus line | Every run |
| Discord alerts for new or upgraded plays | Discord webhook (free) | After each odds pull |
| Grading, P/L, CLV for saved bets | nflverse final scores + closing lines | Automatic |
| **Confirm a QB when the starter is Questionable / Out / unclear** | **You** (Games & QBs tab) | When the site shows **QB?** |
| **Click "Save bet" for bets you place** | **You** | Per bet |
| Optional: manual adjustment for news the model can't see | You | Rarely |

## Setup (one time, about 20 minutes)

### 1. Create the repo and upload the files
1. GitHub → **New repository** → name it (e.g. `nfl-edge-model`) → **Public** → Create.
2. **Add file → Upload files** → drag in everything from the zip, keeping the folders. The layout must match exactly:

```
index.html
README.md
requirements.txt
.gitignore
data/data.json            (rebuilt by the workflow)
data/fits_static.json     (model coefficients; keep it)
data/backtest.json        (backtest results; keep it)
scripts/nflmodel.py
scripts/build_data.py
scripts/fit_model.py
.github/workflows/update-data.yml
```

The `.github` folder is hidden on Mac. If it doesn't upload, use **Add file → Create new file**, type `.github/workflows/update-data.yml` as the name, and paste the file's contents.

### 2. Turn on Pages and workflow permissions
- **Settings → Pages →** Source: *Deploy from a branch* → Branch: `main` / `(root)` → Save. Your site will be `https://<your-username>.github.io/<repo-name>/`.
- **Settings → Actions → General → Workflow permissions →** *Read and write permissions* → Save.

### 3. Odds API key
1. Sign up for the free **Starter** plan at the-odds-api.com. The key is emailed to you.
2. **Settings → Secrets and variables → Actions → New repository secret** → Name `ODDS_API_KEY` → paste the key.

Use a different key from the WR model's so the two don't share credits.

**Credit budget:** each pull costs 6 credits (US books 3 + Pinnacle 3). That's 5 scheduled pulls a week, about 130 of your 500 free monthly credits. Each manual run with "Pull odds" ticked costs 6 more.

### 4. Discord alerts
1. **Make a private server.** In the Discord app (phone or desktop), tap **+** in the server list → *Create My Own* → *For me and my friends* → name it "NFL Edges".
2. **Create the webhook.** Hover over the `#general` channel (on phone, long-press it) → ⚙ *Edit Channel* → **Integrations → Webhooks → New Webhook** → name it "Edge Model" → **Copy Webhook URL**.
3. **Store it in GitHub.** **Settings → Secrets and variables → Actions → New repository secret** → Name `DISCORD_WEBHOOK_URL` → paste the URL.
4. **Turn on notifications.** In the Discord app, long-press the server → *Notification Settings* → **All Messages**.

What an alert looks like:

```
NFL edges — 2 new/upgraded play(s) · <your site>
🟢 HIGH 1.5u · CLE -2.5 (-110) @ DraftKings · ATL @ CLE, Sun 1:00 PM ET
   Model CLE -6.6 / 38.7 · gap +4.1 pts · EV +28.3% (calibrated +4.6%) · Pure model
⏳ 1 game(s) with plays are waiting for you to confirm a QB on the site.
```

**How alerts behave:**
- Each play is sent once. It's sent again only if it moves up a tier, or the best line improves by ≥ 0.5 pt (≥ 15 cents on a moneyline).
- Games with an unconfirmed QB never alert. Confirm the QB on the site; the play alerts on the next odds pull.

**Optional controls.** Set these under **Settings → Secrets and variables → Actions → Variables** tab:

| Variable | Values | Default |
|---|---|---|
| `ALERT_MODES` | `pure,anchored` · `anchored` · `pure` | both |
| `ALERT_MIN_UNITS` | `1` or `1.5` | `1` |
| `ALERT_PURE_ML` | `0` mutes pure-model moneyline alerts | `1` |
| `SITE_URL` | link shown in alerts | your Pages URL |

### 5. First run
**Actions → Update model data → Run workflow** (keep "Pull odds" ticked) → wait ~2 min → open your site and hard-refresh.

### 6. Cross-device sync (optional)
1. Go to GitHub → **Settings → Developer settings → Fine-grained tokens → Generate new token**.
2. Set *Account permissions → Gists: Read and write*. No repository access is needed.
3. On the site, open **Settings → Cross-device sync**, paste the token and click Connect. Do this on each device.

Bets, QB confirmations, adjustments and settings are stored in a secret gist and merge item by item, so edits on two devices don't erase each other.

## Weekly workflow (about 5 minutes)

1. **Tuesday onward:** a Discord alert arrives after each odds pull, if there are plays.
2. **Plays tab:** green rows mean both modes agree. Dimmed rows show **Confirm QB**.
3. **Games & QBs tab:** for any **QB?** game, pick the starter and click **Confirm**. Check the ⚠ games and the injury list.
4. **Place the bet** at the listed book, then click **Save bet**. If you got a different number, edit the point, price or book in the Bet log.
5. **After the games:** nothing to do. Results, P/L and CLV fill in automatically.
6. **Week 18:** games show a "Week 18" badge. Check who's resting starters, and use the manual adjustment if needed.

## How the model works

```
Ratings (per stat: pass EPA, rush EPA, pass rate, plays, PROE)
  stat ~ league avg + offense rating + opponent defense rating        (weighted ridge regression)
  plays with win probability 10–90% only (no garbage time); recent games weighted more (half-life 10 weeks)
  last season's rating (×0.85) is the prior; its weight fades linearly to 0 by Week 9 (current season only after that)

Matchup EPA/play = pass rate × (pass off + opp pass def) + (1 − pass rate) × (rush off + opp rush def)

Pure margin = 1.81 × home field
            + 1.05 × (home matchup EPA − away matchup EPA) × avg plays
            + 1.02 × QB adjustment (starter's EPA/dropback vs the QBs behind the team's rating) × pass rate × plays
            + 0.31 × rest-day difference
Pure total  = intercept + EPA sum × plays + league scoring level + QB adjustment + pace + wind + cold + indoors

Market-anchored = market + w × (pure − market)     w fitted out-of-sample: spread 0.00, total 0.08
                  market = Pinnacle when available, else the median of US books

Probabilities   = historical distribution of final margins/totals at that expected value (captures key numbers 3, 7, 10 / 37, 41, 44, 47)
EV              = P(win) × payout − P(loss)   (pushes refunded)
```

Coefficients are refit by `scripts/fit_model.py` (seasons 2013 to date; recent seasons weighted more).

## Your thresholds

| Market | 1 unit ($10) | 1.5 units ($15) | ⚠ check inputs |
|---|---|---|---|
| Spread | gap 2–4 pts **or** EV 5–8% | gap ≥ 4 pts **or** EV ≥ 8% | gap > 6 pts |
| Total | gap 2–4.5 pts **or** EV 5–8% | gap ≥ 4.5 pts **or** EV ≥ 8% | gap > 7 pts |
| Moneyline | EV 5–8% | EV ≥ 8% | — |

- **Market-anchored:** uses the higher of the points tier and the EV tier.
- **Pure model:**
  - Spreads and totals are sized by points only, because the pure model's EV is not calibrated (see below).
  - A moneyline play also needs the same team's spread gap to qualify.
- **Every play:** must have EV > 0 at the offered price.
- **On the site:** all of these can be changed under Settings.

## Backtest (2018–2025, out-of-sample, at closing lines)

| | Bets/week | Win % | ROI |
|---|---|---|---|
| **Pure model, all** | 19.6 | 45.5% | **−6.5%** |
| Pure: spreads | | 49.3% | −5.4% |
| Pure: totals | | 51.1% | −1.5% |
| Pure: moneylines | | 35.5% | −12.9% |
| **Market-anchored, all** | 4.9 | 45.0% | **+3.5%** |
| Anchored: totals | | 56.9% (197 bets) | +13.1% |

**How to read this honestly:**
- **Closing lines are the hardest test.** These bets were placed at nflverse's closing lines. Live bets are placed earlier in the week at the best price across books, which this can't backtest (free historical opening odds don't exist). Your CLV in the Bet log is how you find out whether early bets beat the close.
- **The pure model doesn't beat closing spreads.** Its side won 48–52% at every gap size, and 43% at gaps over 6 points (hence the ⚠). That's why the fitted anchor weight for spreads is 0.
- **Pure-model EV is too confident.** When it said 60–65%, spreads actually won about 49%. The **Cal. EV** column shows the market-anchored EV for the same bet.
- **The anchored results are not statistically significant.** 197 totals bets at 56.9% is about 1.3 standard errors above breakeven.
- Full tables are in the **Model & backtest** tab.

## Offseason refit

Once a year, in August: **Actions → Run workflow → tick "Refit model"**. It retunes the rating settings on 2013–2017, re-runs the backtest and rewrites `fits_static.json` and `backtest.json`. It takes about 10 minutes.

## Troubleshooting

| Problem | Fix |
|---|---|
| No "Update model data" in Actions | The workflow must be at exactly `.github/workflows/update-data.yml`. |
| Fails at **Check repo layout** | The red message names the missing file; upload it at that path. |
| Fails at **Commit updated data** (403) | Settings → Actions → General → Workflow permissions → **Read and write**. |
| Fails at **Build data/data.json** | Usually a temporary nflverse download error; re-run once. Otherwise copy the last red lines. |
| "odds: nflverse consensus" in the top bar | No Odds API pull yet, the key is missing, or credits ran out (they reset on the 1st). The nflverse line is used meanwhile. |
| No Discord messages | Check the `DISCORD_WEBHOOK_URL` secret. Alerts only send on odds-pull runs and only for confirmed-QB games. |
| A game shows **QB?** | The projected starter is Questionable/Out/unknown. Pick the QB on the Games tab and click Confirm. |
| Sync says 401/403/404 | Token is wrong, expired, or lacks Gists: Read and write. Make a new one and reconnect. |

Data: nflverse (CC-BY 4.0), The Odds API, Open-Meteo (CC-BY 4.0). For entertainment and research. Not financial advice.
