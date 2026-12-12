"""Scheduled build: current ratings -> projections -> odds -> edges -> Discord alerts -> data/data.json.

Environment (all optional except where noted):
  ODDS_API_KEY         The Odds API key (repo secret). Without it, nflverse consensus lines are used.
  DISCORD_WEBHOOK_URL  Discord webhook (repo secret). Without it, no alerts are sent.
  PULL_ODDS            "1" = pull odds this run (set by the workflow on odds days / manual runs).
  ALERT_MODES          "pure,anchored" (default) - which modes can trigger alerts.
  ALERT_MIN_UNITS      "1" (default) or "1.5" - smallest play size that triggers an alert.
  SITE_URL             link used in alerts (default: https://<owner>.github.io/<repo>/).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import nflmodel as M  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
ET = ZoneInfo("America/New_York")
ODDS_URL = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"

TEAM_NAMES = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC", "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "Seattle Seahawks": "SEA",
    "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",
}
OUT_STATUSES = {"Out", "Doubtful"}
RESERVE = {"RES", "INA", "CUT", "RET", "EXE", "DEV", "SUS", "NWT", "UFA", "TRD", "PUP", "NFI"}


def jload(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def jdump(path, obj, indent=None):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=_default, separators=None if indent else (",", ":"))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


def r4(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), 4)


def kickoff_utc(g) -> datetime:
    t = str(g["gametime"]) if pd.notna(g["gametime"]) else "13:00"
    hh, mm = (int(x) for x in t.split(":")[:2])
    d = pd.Timestamp(g["gameday"]).to_pydatetime().replace(hour=hh, minute=mm, tzinfo=ET)
    return d.astimezone(timezone.utc)


# --------------------------------------------------------------------------------------
# Odds
# --------------------------------------------------------------------------------------
def fetch_odds(key: str) -> tuple[list, dict]:
    """Two calls: US books (3 credits) + Pinnacle as the sharp anchor (3 credits)."""
    out, meta = [], {}
    for tag, extra in (("us", {"regions": "us"}), ("sharp", {"bookmakers": "pinnacle"})):
        q = {"apiKey": key, "markets": "h2h,spreads,totals", "oddsFormat": "american", **extra}
        url = ODDS_URL + "?" + urllib.parse.urlencode(q)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nfl-edge"}), timeout=60) as r:
                data = json.loads(r.read())
                meta["remaining"] = r.headers.get("x-requests-remaining")
                meta["used"] = r.headers.get("x-requests-used")
        except Exception as e:  # noqa: BLE001
            print(f"WARN odds ({tag}): {e}")
            meta[f"error_{tag}"] = str(e)[:200]
            continue
        for ev in data:
            h, a = TEAM_NAMES.get(ev["home_team"]), TEAM_NAMES.get(ev["away_team"])
            if not h or not a:
                continue
            for bk in ev.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    for oc in mk.get("outcomes", []):
                        market = {"h2h": "ml", "spreads": "spread", "totals": "total"}[mk["key"]]
                        if market == "total":
                            side = oc["name"].lower()
                        else:
                            side = "home" if TEAM_NAMES.get(oc["name"]) == h else "away"
                        out.append({"home": h, "away": a, "commence": ev["commence_time"], "book": bk["title"],
                                    "key": bk["key"], "region": tag, "market": market, "side": side,
                                    "point": oc.get("point", 0.0) if market != "ml" else 0.0, "price": oc["price"],
                                    "updated": mk.get("last_update", bk.get("last_update"))})
    meta["pulled_at"] = M.utcnow()
    return out, meta


def nflverse_offers(g) -> list:
    """Fallback 'book' from the nflverse schedule (consensus line)."""
    o = []
    if pd.notna(g.get("spread_line")):
        hs = -float(g["spread_line"])
        o += [{"book": "nflverse consensus", "key": "nflverse", "region": "us", "market": "spread", "side": "home",
               "point": hs, "price": g["home_spread_odds"] if pd.notna(g["home_spread_odds"]) else -110},
              {"book": "nflverse consensus", "key": "nflverse", "region": "us", "market": "spread", "side": "away",
               "point": -hs, "price": g["away_spread_odds"] if pd.notna(g["away_spread_odds"]) else -110}]
    if pd.notna(g.get("total_line")):
        o += [{"book": "nflverse consensus", "key": "nflverse", "region": "us", "market": "total", "side": "over",
               "point": float(g["total_line"]), "price": g["over_odds"] if pd.notna(g["over_odds"]) else -110},
              {"book": "nflverse consensus", "key": "nflverse", "region": "us", "market": "total", "side": "under",
               "point": float(g["total_line"]), "price": g["under_odds"] if pd.notna(g["under_odds"]) else -110}]
    if pd.notna(g.get("home_moneyline")) and pd.notna(g.get("away_moneyline")):
        o += [{"book": "nflverse consensus", "key": "nflverse", "region": "us", "market": "ml", "side": "home",
               "point": 0.0, "price": float(g["home_moneyline"])},
              {"book": "nflverse consensus", "key": "nflverse", "region": "us", "market": "ml", "side": "away",
               "point": 0.0, "price": float(g["away_moneyline"])}]
    for x in o:
        x["price"] = float(x["price"])
    return o


def market_summary(offers: list) -> dict:
    """Consensus = median across US books; sharp = Pinnacle when present. Home perspective."""
    def med(rows):
        return float(np.median(rows)) if rows else None
    out = {}
    for tag in ("us", "sharp"):
        o = [x for x in offers if x["region"] == tag]
        hs = [x["point"] for x in o if x["market"] == "spread" and x["side"] == "home"]
        tl = [x["point"] for x in o if x["market"] == "total" and x["side"] == "over"]
        mh = [x["price"] for x in o if x["market"] == "ml" and x["side"] == "home"]
        ma = [x["price"] for x in o if x["market"] == "ml" and x["side"] == "away"]
        if not (hs or tl or mh):
            out[tag] = None
            continue
        out[tag] = {"home_spread": med(hs), "total": med(tl), "ml_home": med(mh), "ml_away": med(ma),
                    "books": len({x["key"] for x in o})}
    return out


# --------------------------------------------------------------------------------------
# Weather (Open-Meteo, free, no key)
# --------------------------------------------------------------------------------------
def forecast(stadium_id: str, kick: datetime) -> dict | None:
    st = M.STADIUMS.get(str(stadium_id))
    if not st or st[2] != "outdoors":
        return None
    if kick - datetime.now(timezone.utc) > timedelta(days=15):
        return None
    lat, lon, _ = st
    day = kick.strftime("%Y-%m-%d")
    q = {"latitude": lat, "longitude": lon, "hourly": "temperature_2m,wind_speed_10m,precipitation_probability",
         "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "UTC",
         "start_date": day, "end_date": day}
    try:
        url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=30) as r:
            d = json.loads(r.read())["hourly"]
        i = min(kick.hour, len(d["time"]) - 1)
        # average kickoff hour and the two after
        sl = slice(i, min(i + 3, len(d["time"])))
        return {"temp": round(float(np.mean(d["temperature_2m"][sl])), 1),
                "wind": round(float(np.mean(d["wind_speed_10m"][sl])), 1),
                "precip_prob": int(np.max(d["precipitation_probability"][sl] or [0])), "source": "Open-Meteo"}
    except Exception as e:  # noqa: BLE001
        print(f"WARN weather {stadium_id}: {e}")
        return None


# --------------------------------------------------------------------------------------
# Edges (mirrors computeGame() in index.html)
# --------------------------------------------------------------------------------------
def evaluate(game: dict, mpmf, tpmf, fits, rules, us_only=True) -> list:
    plays = []
    mk_sum = game["market"]
    anchor = mk_sum.get("sharp") or mk_sum.get("us")
    proj = {"pure": (game["pure"]["margin"], game["pure"]["total"])}
    if anchor and anchor.get("home_spread") is not None and anchor.get("total") is not None:
        am = -anchor["home_spread"]
        at = anchor["total"]
        proj["anchored"] = (am + fits["anchor"]["w_margin"] * (proj["pure"][0] - am),
                            at + fits["anchor"]["w_total"] * (proj["pure"][1] - at))
    cons = mk_sum.get("us") or anchor
    offers = [o for o in game["offers"] if (o["region"] == "us" or not us_only)]
    for mode, (mu, mt) in proj.items():
        best = {}
        for o in offers:
            pw, pp = M.side_probs(o["market"], o["side"], o["point"], mu, mt, mpmf, tpmf)
            e = M.ev(pw, pp, o["price"])
            k = (o["market"], o["side"])
            if k not in best or e > best[k][0]:
                best[k] = (e, o, pw)
        for (market, side), (e, o, pw) in best.items():
            mu_side = mu if side in ("home",) else -mu
            if market == "spread":
                gap = mu_side + o["point"]
            elif market == "total":
                gap = (mt - o["point"]) if side == "over" else (o["point"] - mt)
            else:
                gap = None
            sgap = None
            if cons and cons.get("home_spread") is not None and market == "ml":
                hs = cons["home_spread"] if side == "home" else -cons["home_spread"]
                sgap = mu_side + hs
            t = M.tier(mode, market, gap, e, spread_gap=sgap, rules=rules)
            if t == 0:
                continue
            # calibrated EV = EV under the market-anchored projection
            cal = None
            if "anchored" in proj:
                pa, pq = M.side_probs(market, side, o["point"], proj["anchored"][0], proj["anchored"][1], mpmf, tpmf)
                cal = M.ev(pa, pq, o["price"])
            warn = gap is not None and gap > rules["warn"].get(market, 99)
            plays.append({"mode": mode, "market": market, "side": side, "point": o["point"], "price": o["price"],
                          "book": o["book"], "gap": r4(gap), "ev": r4(e), "cal_ev": r4(cal), "p": r4(pw),
                          "tier": t, "units": rules["units"][t - 1], "warn": bool(warn)})
    return plays


def pick_label(game, p):
    if p["market"] == "total":
        return f"{p['side'].title()} {p['point']:g}"
    team = game["home"] if p["side"] == "home" else game["away"]
    if p["market"] == "ml":
        return f"{team} ML"
    return f"{team} {p['point']:+g}"


def model_line(g):
    m = g["pure"]["margin"]
    return f"{g['home']} {-m:+.1f}" if m >= 0 else f"{g['away']} {m:+.1f}"


def fmt_price(x):
    return f"{int(x):+d}"


def send_alerts(games: list, state: dict) -> tuple[int, dict]:
    hook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    modes = set((os.environ.get("ALERT_MODES") or "pure,anchored").replace(" ", "").split(","))
    min_units = float(os.environ.get("ALERT_MIN_UNITS", "1") or 1)
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    site = os.environ.get("SITE_URL") or (f"https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/" if "/" in repo else "")
    now = datetime.now(timezone.utc)
    lines, new_state, awaiting = [], dict(state), 0
    for g in games:
        if datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")) <= now:
            continue
        if not (g["qb"]["home"]["confirmed"] and g["qb"]["away"]["confirmed"]):
            if g["plays"]:
                awaiting += 1
            continue
        by_key = {}
        for p in g["plays"]:
            by_key.setdefault((p["market"], p["side"]), []).append(p)
        for (market, side), ps in by_key.items():
            ps = [p for p in ps if p["mode"] in modes and p["units"] >= min_units
                  and not (p["market"] == "ml" and p["mode"] == "pure" and (os.environ.get("ALERT_PURE_ML") or "1") == "0")]
            if not ps:
                continue
            top = max(ps, key=lambda p: (p["tier"], p["ev"]))
            k = f"{g['game_id']}|{market}|{side}"
            prev = state.get(k)
            sig = {"tier": top["tier"], "point": top["point"], "price": top["price"]}
            better = prev is None or top["tier"] > prev["tier"] or (
                market != "ml" and abs(top["point"] - prev["point"]) >= 0.5) or (
                market == "ml" and top["price"] - prev["price"] >= 15)
            new_state[k] = sig
            if not better:
                continue
            both = len({p["mode"] for p in ps}) == 2
            icon = "🟢 **HIGH 1.5u**" if top["tier"] == 2 else "🔵 **1u**"
            modes_txt = "Pure ✔ / Anchored ✔" if both else ("Pure model" if top["mode"] == "pure" else "Market-anchored")
            gap = f" · gap {top['gap']:+.1f} pts" if top["gap"] is not None else ""
            warn = " · ⚠ check inputs" if top["warn"] else ""
            cal = f" (calibrated {top['cal_ev']*100:+.1f}%)" if top.get("cal_ev") is not None and top["mode"] == "pure" else ""
            kick = datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")).astimezone(ET).strftime("%a %-I:%M %p ET")
            lines.append(f"{icon} · **{pick_label(g, top)} ({fmt_price(top['price'])}) @ {top['book']}** · "
                         f"{g['away']} @ {g['home']}, {kick}\n   Model {model_line(g)} / {g['pure']['total']:.1f}"
                         f"{gap} · EV {top['ev']*100:+.1f}%{cal} · {modes_txt}{warn}")
    if not hook:
        return 0, new_state
    msgs = []
    if lines:
        head = f"**NFL edges — {len(lines)} new/upgraded play(s)**" + (f" · <{site}>" if site else "")
        msgs.append(head)
        msgs += lines
    if awaiting:
        msgs.append(f"⏳ {awaiting} game(s) with plays are waiting for you to confirm a QB on the site.")
    if not msgs:
        return 0, new_state
    chunks, cur = [], ""
    for m in msgs:
        if len(cur) + len(m) + 1 > 1900:
            chunks.append(cur); cur = ""
        cur += m + "\n"
    if cur:
        chunks.append(cur)
    sent = 0
    for c in chunks:
        try:
            req = urllib.request.Request(hook, data=json.dumps({"content": c}).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": "nfl-edge"})
            urllib.request.urlopen(req, timeout=30).read()
            sent += 1
        except Exception as e:  # noqa: BLE001
            print(f"WARN discord: {e}")
            return sent, state  # keep old state so the alert is retried next run
    return len(lines), new_state


# --------------------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------------------
def main():
    fits = jload(os.path.join(DATA, "fits_static.json"), None)
    if fits is None:
        sys.exit("data/fits_static.json missing. Upload it from the zip (or run the workflow with refit).")
    rules = M.DEFAULT_RULES
    now = datetime.now(timezone.utc)
    games = M.load_games(max_age_h=0)
    games["kick"] = games.apply(kickoff_utc, axis=1)
    upcoming_all = games[games["result"].isna() & (games["kick"] > now - timedelta(hours=4))]
    season = int(upcoming_all["season"].min()) if len(upcoming_all) else int(games["season"].max())
    if len(upcoming_all):
        wk = int(upcoming_all[upcoming_all["season"] == season]["week"].min())
        up = upcoming_all[(upcoming_all["season"] == season) & (upcoming_all["week"] == wk)].copy()
    else:
        wk, up = None, upcoming_all
    print(f"Season {season}, week {wk}, {len(up)} upcoming games")

    # ---- ratings ----
    seasons = [season - 2, season - 1, season]
    pbp = pd.concat([M.load_pbp(s, max_age_h=None if s < season else 0) for s in seasons
                     if s <= season], ignore_index=True)
    tg = M.team_game_stats(pbp)
    qbg = M.qb_game_stats(pbp)
    del pbp
    tgp = M.prep_team_games(tg)
    teams = sorted(M.TEAM_TZ.keys())
    idx = {t: i for i, t in enumerate(teams)}
    params, home_eff = fits["params"], fits["home_eff"]
    rater = M.QBRater(qbg, fits["qb"]["half_life_days"], fits["qb"]["k"], fits["qb"]["p0"])
    prev_games = games[games["season"] == season - 1]
    prev_end = prev_games["gameday"].max() + pd.Timedelta(days=1)
    prev_rt = M.SeasonRater(tgp, season - 1, teams, params, None, home_eff).ratings(prev_end, 30)
    prior = M.final_prior(prev_rt)
    asof = pd.Timestamp(now.replace(tzinfo=None))
    rt = M.SeasonRater(tgp, season, teams, params, prior, home_eff).ratings(asof, wk or 30)
    lh = games[games["total"].notna() & (games["gameday"] < asof)].sort_values("gameday").tail(256)
    league = float(lh["total"].mean())

    # ---- raw season EPA table (what you asked to see) ----
    cur = tgp[tgp["season"] == season]
    off = cur.groupby("posteam").agg(off_epa=("epa_sum", "sum"), off_plays=("plays", "sum"), games=("game_id", "nunique"),
                                     ppass=("epa_pass_f", "sum"), npass=("n_pass_f", "sum"),
                                     prush=("epa_rush_f", "sum"), nrush=("n_rush_f", "sum"),
                                     proe_s=("proe_sum", "sum"), proe_n=("proe_cnt", "sum"))
    dfn = cur.groupby("defteam").agg(def_epa=("epa_sum", "sum"), def_plays=("plays", "sum"))
    team_rows = []
    for t in teams:
        i = idx[t]
        o = off.loc[t] if t in off.index else None
        d = dfn.loc[t] if t in dfn.index else None
        oe = float(o["off_epa"] / o["off_plays"]) if o is not None and o["off_plays"] else None
        de = float(d["def_epa"] / d["def_plays"]) if d is not None and d["def_plays"] else None
        prm = rt["prate"]["mu"]
        pr_o = prm + rt["prate"]["O"][i]
        adj_o_rel = prm * rt["pass"]["O"][i] + (1 - prm) * rt["rush"]["O"][i]
        adj_d = prm * rt["pass"]["D"][i] + (1 - prm) * rt["rush"]["D"][i]
        team_rows.append({
            "team": t, "games": int(o["games"]) if o is not None else 0,
            "off_epa": r4(oe), "def_epa": r4(de), "net_epa": r4(oe - de) if oe is not None and de is not None else None,
            "adj_off": r4(adj_o_rel), "adj_def": r4(adj_d), "adj_net": r4(adj_o_rel - adj_d),
            "adj_pass_off": r4(rt["pass"]["O"][i]), "adj_rush_off": r4(rt["rush"]["O"][i]),
            "adj_pass_def": r4(rt["pass"]["D"][i]), "adj_rush_def": r4(rt["rush"]["D"][i]),
            "plays": r4(rt["plays"]["mu"] + rt["plays"]["O"][i]), "proe": r4(rt["proe"]["mu"] + rt["proe"]["O"][i]),
            "pass_rate": r4(pr_o),
        })

    # ---- QB info ----
    inj = M.load_optional("injuries", season, max_age_h=0)
    ros = M.load_optional("rosters", season, max_age_h=0)
    inj_w = inj[inj["week"] == inj["week"].max()] if inj is not None and len(inj) else None
    if inj_w is not None and wk is not None and (inj["week"] == wk).any():
        inj_w = inj[inj["week"] == wk]
    ros_w = ros[ros["week"] == ros["week"].max()] if ros is not None and len(ros) else None
    qb_season = qbg[qbg["season"] == season]
    qb_prev = qbg[qbg["season"] == season - 1]

    def status_of(pid):
        st = {"report": None, "practice": None, "roster": None}
        if pid is None:
            return st
        if inj_w is not None:
            r = inj_w[inj_w["gsis_id"] == pid]
            if len(r):
                st["report"] = r.iloc[-1]["report_status"] if pd.notna(r.iloc[-1]["report_status"]) else None
                st["practice"] = r.iloc[-1]["practice_status"] if pd.notna(r.iloc[-1]["practice_status"]) else None
        if ros_w is not None:
            r = ros_w[ros_w["gsis_id"] == pid]
            if len(r):
                st["roster"] = r.iloc[-1]["status"]
        return st

    def qb_options(team):
        opts = {}
        if ros_w is not None:
            for _, r in ros_w[(ros_w["team"] == team) & (ros_w["position"] == "QB")].iterrows():
                opts[r["gsis_id"]] = r["full_name"]
        for pid, nm in qb_season[qb_season["posteam"] == team].groupby("passer_id")["name"].last().items():
            opts.setdefault(pid, nm)
        out = []
        for pid, nm in opts.items():
            rating, n = rater.rating(pid, asof)
            db = int(qb_season[(qb_season["posteam"] == team) & (qb_season["passer_id"] == pid)]["db"].sum())
            out.append({"id": pid, "name": nm, "rating": r4(rating), "eff_db": int(n), "db_season": db,
                        **{k: v for k, v in status_of(pid).items()}})
        return sorted(out, key=lambda x: (-x["db_season"], -(x["rating"] or -9)))

    # ---- odds ----
    pull = os.environ.get("PULL_ODDS") == "1" and os.environ.get("ODDS_API_KEY")
    odds_latest = jload(os.path.join(DATA, "odds_latest.json"), {"offers": [], "meta": {}})
    if pull and len(up):
        offers, ometa = fetch_odds(os.environ["ODDS_API_KEY"])
        if offers:
            odds_latest = {"offers": offers, "meta": ometa}
            jdump(os.path.join(DATA, "odds_latest.json"), odds_latest)
        else:
            odds_latest["meta"].update({k: v for k, v in ometa.items() if k.startswith("error")})
    hist = jload(os.path.join(DATA, "odds_history.json"), {})

    # ---- games ----
    mpmf = np.array(fits["pmf"]["margin"]); tpmf = np.array(fits["pmf"]["total"])
    gm_out = []
    for _, g in up.sort_values(["kick", "game_id"]).iterrows():
        h, a = g["home_team"], g["away_team"]
        kick = g["kick"]
        roof_type = M.STADIUMS.get(str(g["stadium_id"]), (None, None, None))[2]
        wx = forecast(g["stadium_id"], kick)
        gg = g.copy()
        if roof_type in ("dome", "retractable"):
            gg["roof"] = "dome"
        elif roof_type == "outdoors":
            gg["roof"] = "outdoors"
        gg["wind"] = wx["wind"] if wx else np.nan
        gg["temp"] = wx["temp"] if wx else np.nan
        qb = {}
        for side, team in (("home", h), ("away", a)):
            pid = g.get(f"{side}_qb_id")
            pid = pid if isinstance(pid, str) else None
            st = status_of(pid)
            opts = qb_options(team)
            if pid and pid not in {o["id"] for o in opts}:
                rating, n = rater.rating(pid, asof)
                opts.insert(0, {"id": pid, "name": g.get(f"{side}_qb_name"), "rating": r4(rating), "eff_db": int(n),
                                "db_season": 0, **st})
            reason = None
            if pid is None:
                reason = "No projected starter in the nflverse schedule"
            elif st["report"] in OUT_STATUSES or (st["roster"] in RESERVE):
                reason = f"Projected starter listed {st['report'] or st['roster']}"
            elif st["report"] == "Questionable":
                reason = "Projected starter is Questionable"
            elif st["practice"] and str(st["practice"]).startswith("Did Not") and st["report"] is None:
                reason = "Projected starter did not practice (no game status yet)"
            suggested = pid
            if pid is None or (st["report"] in OUT_STATUSES or st["roster"] in RESERVE):
                alts = [o for o in opts if o["id"] != pid and o.get("report") not in OUT_STATUSES
                        and o.get("roster") not in RESERVE]
                suggested = alts[0]["id"] if alts else pid
            base = M.qb_baseline(rt, team, qb_season, qb_prev, rater, asof)
            rating = rater.rating(suggested, asof)[0]
            qb[side] = {"projected_id": pid, "projected_name": g.get(f"{side}_qb_name"), "starter_id": suggested,
                        "rating": r4(rating), "baseline": r4(base), "status": st, "confirmed": reason is None,
                        "reason": reason, "options": opts}
        f = M.game_features(gg, rt, idx, qb["home"]["rating"], qb["away"]["rating"],
                            qb["home"]["baseline"], qb["away"]["baseline"], league)
        mb = dict(zip(fits["margin"]["features"], fits["margin"]["beta"]))
        tb = fits["total"]["beta"]
        tb0, tbd = tb[0], dict(zip(fits["total"]["features"], tb[1:]))
        comp_m = [{"name": k, "value": r4(f[k]), "contrib": r4(b * f[k])} for k, b in mb.items()]
        comp_t = [{"name": "intercept", "value": 1, "contrib": r4(tb0)}] + \
                 [{"name": k, "value": r4(f[k]), "contrib": r4(b * f[k])} for k, b in tbd.items()]
        pure_m = sum(c["contrib"] for c in comp_m)
        pure_t = sum(c["contrib"] for c in comp_t)

        # offers for this game
        offs = [o for o in odds_latest["offers"] if o["home"] == h and o["away"] == a and
                abs((datetime.fromisoformat(o["commence"].replace("Z", "+00:00")) - kick).total_seconds()) < 36 * 3600]
        src = "The Odds API" if any(o["region"] == "us" for o in offs) else "nflverse consensus"
        if not any(o["region"] == "us" for o in offs):
            offs = [o for o in offs if o["region"] != "us"] + nflverse_offers(g)
        offs = [{k: o[k] for k in ("book", "key", "region", "market", "side", "point", "price")} for o in offs]
        msum = market_summary(offs)
        if msum.get("us") and odds_latest["meta"].get("pulled_at"):
            hh = hist.setdefault(g["game_id"], [])
            stamp = odds_latest["meta"]["pulled_at"]
            if not hh or hh[-1]["t"] != stamp:
                hh.append({"t": stamp, "us": msum["us"], "sharp": msum.get("sharp")})
        game = {
            "game_id": g["game_id"], "season": season, "week": int(g["week"]), "game_type": g["game_type"],
            "kickoff_utc": kick.strftime("%Y-%m-%dT%H:%M:%SZ"), "home": h, "away": a,
            "location": g["location"], "stadium": g["stadium"], "roof": roof_type or g.get("roof"),
            "div_game": int(g["div_game"]) if pd.notna(g["div_game"]) else 0,
            "rest": {"home": r4(g["home_rest"]), "away": r4(g["away_rest"])},
            "weather": wx, "features": {k: r4(v) for k, v in f.items()},
            "pure": {"margin": r4(pure_m), "total": r4(pure_t)},
            "components": {"margin": comp_m, "total": comp_t}, "qb": qb,
            "market": msum, "odds_source": src, "offers": offs,
            "line_history": hist.get(g["game_id"], []),
            "flags": {"week18": int(g["week"]) == 18 and g["game_type"] == "REG", "playoffs": g["game_type"] != "REG"},
            "nflverse_line": {"spread_line": r4(g["spread_line"]), "total_line": r4(g["total_line"])},
        }
        game["plays"] = evaluate(game, mpmf, tpmf, fits, rules)
        # injuries (non-QB) for context
        inj_list = []
        if inj_w is not None:
            for team in (a, h):
                r = inj_w[(inj_w["team"] == team) & inj_w["report_status"].notna() & (inj_w["position"] != "QB")]
                for _, x in r.iterrows():
                    inj_list.append({"team": team, "name": x["full_name"], "pos": x["position"], "status": x["report_status"]})
        game["injuries"] = inj_list
        gm_out.append(game)

    # ---- alerts ----
    state = jload(os.path.join(DATA, "alerts_state.json"), {})
    n_alerts = 0
    if gm_out and (pull or os.environ.get("ALERT_ALWAYS") == "1"):
        n_alerts, state = send_alerts(gm_out, state)
        jdump(os.path.join(DATA, "alerts_state.json"), state)
    # keep history only for recent games
    keep = {g["game_id"] for g in gm_out} | {k for k in hist if k.startswith(str(season))}
    hist = {k: v for k, v in hist.items() if k in keep}
    jdump(os.path.join(DATA, "odds_history.json"), hist)

    # ---- results for grading (this + last season) ----
    res = games[games["season"].isin([season - 1, season]) & games["result"].notna()]
    results = [{"game_id": r["game_id"], "season": int(r["season"]), "week": int(r["week"]), "home": r["home_team"],
                "away": r["away_team"], "home_score": int(r["home_score"]), "away_score": int(r["away_score"]),
                "close": {"spread_line": r4(r["spread_line"]), "total_line": r4(r["total_line"]),
                          "home_ml": r4(r["home_moneyline"]), "away_ml": r4(r["away_moneyline"]),
                          "home_spread_odds": r4(r["home_spread_odds"]), "away_spread_odds": r4(r["away_spread_odds"]),
                          "over_odds": r4(r["over_odds"]), "under_odds": r4(r["under_odds"])},
                "last_snapshot": (hist.get(r["game_id"]) or [None])[-1]}
               for _, r in res.iterrows()]

    out = {
        "meta": {"built": M.utcnow(), "season": season, "week": wk,
                 "game_type": str(up["game_type"].iloc[0]) if len(up) else None,
                 "odds": odds_latest.get("meta", {}), "alerts_sent": n_alerts, "league_ppg": round(league, 2),
                 "model": {"trained_through": fits["trained_through"], "w_margin": fits["anchor"]["w_margin"],
                           "w_total": fits["anchor"]["w_total"], "params": params},
                 "pulled_odds_this_run": bool(pull)},
        "rules": rules,
        "coef": {"margin": fits["margin"], "total": fits["total"], "anchor": fits["anchor"]},
        "pmf": {k: fits["pmf"][k] for k in ("spread_grid", "margin_values", "total_grid", "total_values", "margin", "total")},
        "teams": team_rows, "games": gm_out, "results": results,
    }
    jdump(os.path.join(DATA, "data.json"), out)
    n_plays = sum(len(g["plays"]) for g in gm_out)
    print(f"Wrote data.json: {len(gm_out)} games, {n_plays} plays, {n_alerts} alerts; odds: {odds_latest.get('meta')}")


if __name__ == "__main__":
    main()
