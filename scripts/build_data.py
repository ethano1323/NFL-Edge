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
import pipeline as PL  # noqa: E402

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
    q = {"latitude": lat, "longitude": lon, "hourly": "temperature_2m,wind_speed_10m,precipitation_probability,precipitation",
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
                "precip_prob": int(np.max([x or 0 for x in d["precipitation_probability"][sl]] or [0])),
                "precip_mm": round(float(np.mean([x or 0 for x in d["precipitation"][sl]])), 2), "source": "Open-Meteo"}
    except Exception as e:  # noqa: BLE001
        print(f"WARN weather {stadium_id}: {e}")
        return None


# --------------------------------------------------------------------------------------
# Edges (mirrors computeGame() in index.html)
# --------------------------------------------------------------------------------------
def evaluate(game: dict, mpmf, tpmf, fits, rules, us_only=True) -> list:
    """One play per qualifying side (mirrors computeGame() in index.html)."""
    mk_sum = game["market"]
    anchor = mk_sum.get("sharp") or mk_sum.get("us")
    pm, pt = game["pure"]["margin"], game["pure"]["total"]
    anch = None
    if anchor and anchor.get("home_spread") is not None and anchor.get("total") is not None:
        am, at = -anchor["home_spread"], anchor["total"]
        anch = (am + fits["anchor"]["w_margin"] * (pm - am), at + fits["anchor"]["w_total"] * (pt - at))
    cons = mk_sum.get("us") or anchor
    offers = [o for o in game["offers"] if (o["region"] == "us" or not us_only)]
    best = {}
    for o in offers:
        mkt, side = o["market"], o["side"]
        pw, pp = M.side_probs(mkt, side, o["point"], pm, pt, mpmf, tpmf)
        ev_p = M.ev(pw, pp, o["price"])
        ev_a = pa = None
        if anch:
            pa, qa = M.side_probs(mkt, side, o["point"], anch[0], anch[1], mpmf, tpmf)
            ev_a = M.ev(pa, qa, o["price"])
        mu_side = pm if side == "home" else -pm
        gap = gap_a = sgap = None
        if mkt == "spread":
            gap = mu_side + o["point"]
            if anch:
                gap_a = (anch[0] if side == "home" else -anch[0]) + o["point"]
        elif mkt == "total":
            gap = (pt - o["point"]) if side == "over" else (o["point"] - pt)
            if anch:
                gap_a = (anch[1] - o["point"]) if side == "over" else (o["point"] - anch[1])
        elif cons and cons.get("home_spread") is not None:
            sgap = mu_side + (cons["home_spread"] if side == "home" else -cons["home_spread"])
        t, modes = M.side_tier(mkt, gap, ev_p, ev_a, ev_a, sgap, rules)
        if not t:
            continue
        cand = {"market": mkt, "side": side, "point": o["point"], "price": o["price"], "book": o["book"],
                "gap": r4(gap), "gap_anch": r4(gap_a), "ev": r4(ev_p), "cal_ev": r4(ev_a), "p": r4(pw), "p_anch": r4(pa),
                "tier": t, "units": rules["units"][t - 1], "modes": modes,
                "warn": bool(gap is not None and gap > rules["warn"].get(mkt, 99))}
        k = (mkt, side)
        score = (t, ev_a if ev_a is not None else ev_p)
        if k not in best or score > best[k][0]:
            best[k] = (score, cand)
    return [c for _, c in best.values()]


def evaluate_teaser_legs(game: dict, rules=M.TEASER_RULES, excluded=()) -> list:
    """Wong-eligible legs at each US book, filtered by model edge and total (mirrors teaserLegs() in index.html)."""
    msum = game["market"]
    cons = msum.get("us") or msum.get("sharp") or {}
    total = cons.get("total") if cons else None
    pm = game["pure"]["margin"]
    out = []
    for side in ("home", "away"):
        mu = pm if side == "home" else -pm
        books = [o for o in game["offers"] if o["region"] == "us" and o["market"] == "spread" and o["side"] == side
                 and o["key"] not in excluded]
        elig = []
        for o in books:
            ok, kind = M.teaser_leg_ok(o["point"], total, mu + o["point"], {**rules, "edge_min": -99, "total_max": 999})
            if kind and ok:
                elig.append(o)
        if not elig:
            continue
        best = max(elig, key=lambda o: o["point"])           # most points (e.g. +2.5 over +1.5, -7.5 over -8.5)
        gap = mu + best["point"]
        ok, kind = M.teaser_leg_ok(best["point"], total, gap, rules)
        team = game["home"] if side == "home" else game["away"]
        why = None
        if not ok:
            why = (f"total {total:g} > {rules['total_max']:g}" if total is not None and total > rules["total_max"]
                   else f"model edge {gap:+.1f} < {rules['edge_min']:g}")
        out.append({"game_id": game["game_id"], "side": side, "team": team,
                    "opp": game["away"] if side == "home" else game["home"], "point": best["point"],
                    "teased": best["point"] + rules["points"], "book": best["book"], "kind": kind, "gap": r4(gap),
                    "total": total, "qualified": bool(ok), "why_not": why, "kickoff": game["kickoff_utc"],
                    "books": sorted({(o["book"], o["point"]) for o in elig}, key=lambda x: -x[1])})
    return out


def week_teasers(games_out: list, now: datetime, rules=M.TEASER_RULES) -> dict:
    """Qualified legs from games not started with both QBs confirmed -> disjoint 2-team pairs (+ optional 3-team)."""
    legs = []
    for g in games_out:
        if datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")) <= now:
            continue
        if not (g["qb"]["home"]["confirmed"] and g["qb"]["away"]["confirmed"]):
            continue
        legs += [lg for lg in g.get("teaser_legs", []) if lg["qualified"]]
    pairs = M.pair_teasers(legs, 2)
    three = M.pair_teasers(legs, 3)[:1]
    return {"legs": sorted(legs, key=lambda x: -x["gap"]), "pairs": pairs, "three": three}


def teaser_label(lg):
    return f"{lg['team']} {lg['point']:+g} → {lg['teased']:+g}"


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


def move_txt(g, market, side):
    """Sharp (or median) line movement since the first pull, relative to the pick."""
    H = g.get("line_history") or []
    if len(H) < 2 or market == "ml":
        return ""
    src = "sharp" if H[0].get("sharp") and H[-1].get("sharp") and H[0]["sharp"].get("home_spread") is not None else "us"
    a, b = H[0].get(src), H[-1].get(src)
    if not a or not b:
        return ""
    key = "home_spread" if market == "spread" else "total"
    if a.get(key) is None or b.get(key) is None or a[key] == b[key]:
        return ""
    d = b[key] - a[key]
    toward = (d < 0 if side == "home" else d > 0) if market == "spread" else (d > 0 if side == "over" else d < 0)
    return f" · line {a[key]:+g}→{b[key]:+g} {'✓ toward pick' if toward else '✗ away from pick'}" if market == "spread" else \
        f" · total {a[key]:g}→{b[key]:g} {'✓ toward pick' if toward else '✗ away from pick'}"


def fmt_price(x):
    return f"{int(x):+d}"


def send_alerts(games: list, state: dict, teasers: dict | None = None) -> tuple[int, dict, dict]:
    """Returns (count, new_state, sent). sent = {"plays": [(game, play)], "teasers": [pair]} for every
    new/upgraded alert that went out (or would have, when no webhook is set). The tracker logs exactly these."""
    hook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    modes = set((os.environ.get("ALERT_MODES") or "pure,anchored").replace(" ", "").split(","))
    min_units = float(os.environ.get("ALERT_MIN_UNITS", "1") or 1)
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    site = os.environ.get("SITE_URL") or (f"https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/" if "/" in repo else "")
    now = datetime.now(timezone.utc)
    lines, new_state, awaiting = [], dict(state), 0
    sent_items = {"plays": [], "teasers": []}
    for g in games:
        if datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")) <= now:
            continue
        if not (g["qb"]["home"]["confirmed"] and g["qb"]["away"]["confirmed"]):
            if g["plays"]:
                awaiting += 1
            continue
        for p in g["plays"]:
            market, side = p["market"], p["side"]
            if not (set(p["modes"]) & modes) or p["units"] < min_units:
                continue
            top = p
            k = f"{g['game_id']}|{market}|{side}"
            prev = state.get(k)
            sig = {"tier": top["tier"], "point": top["point"], "price": top["price"]}
            better = prev is None or top["tier"] > prev["tier"] or (
                market != "ml" and abs(top["point"] - prev["point"]) >= 0.5) or (
                market == "ml" and top["price"] - prev["price"] >= 15)
            new_state[k] = sig
            if not better:
                continue
            sent_items["plays"].append((g, top))
            both = len(top["modes"]) == 2
            icon = "🟢 **HIGH 1.5u**" if top["tier"] == 2 else "🔵 **1u**"
            modes_txt = "Pure ✔ / Anchored ✔" if both else ("Pure model" if top["modes"][0] == "pure" else "Market-anchored")
            gap = f" · gap {top['gap']:+.1f} pts" if top["gap"] is not None else ""
            warn = (" · ⚠ check inputs" if top["warn"] else "") + move_txt(g, market, side)
            cal = f" (calibrated {top['cal_ev']*100:+.1f}%)" if top.get("cal_ev") is not None and "pure" in top["modes"] else ""
            kick = datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")).astimezone(ET).strftime("%a %-I:%M %p ET")
            lines.append(f"{icon} · **{pick_label(g, top)} ({fmt_price(top['price'])}) @ {top['book']}** · "
                         f"{g['away']} @ {g['home']}, {kick}\n   Model {model_line(g)} / {g['pure']['total']:.1f}"
                         f"{gap} · EV {(top['ev'] if 'pure' in top['modes'] else top['cal_ev'])*100:+.1f}%{cal} · {modes_txt}{warn}")
    for pr in (teasers or {}).get("pairs", []):
        k = "teaser|" + "+".join(sorted(f"{lg['game_id']}:{lg['side']}" for lg in pr))
        sig = {"points": [lg["point"] for lg in pr]}
        if state.get(k) == sig:
            new_state[k] = sig
            continue
        new_state[k] = sig
        sent_items["teasers"].append(pr)
        legs_txt = " + ".join(f"**{teaser_label(lg)}** (@ {lg['book']}, edge {lg['gap']:+.1f})" for lg in pr)
        lines.append(f"🟣 **TEASER 6-pt 2-team ({M.TEASER_RULES['price']:+d})** · {legs_txt}")
    if not hook:
        return 0, new_state, sent_items
    msgs = []
    if lines:
        head = f"**NFL edges — {len(lines)} new/upgraded play(s)**" + (f" · <{site}>" if site else "")
        msgs.append(head)
        msgs += lines
    if awaiting:
        msgs.append(f"⏳ {awaiting} game(s) with plays are waiting for you to confirm a QB on the site.")
    if not msgs:
        return 0, new_state, sent_items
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
            return sent, state, {"plays": [], "teasers": []}  # keep old state so the alert is retried next run
    return len(lines), new_state, sent_items


# --------------------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Odds schedule: the two Sunday crons cover 7 AM Central in both CST and CDT; only the one
# that lands in the 7 o'clock hour Central pulls odds.
# --------------------------------------------------------------------------------------
CT7_CRONS = {"3 12 * * 0", "3 13 * * 0"}


def should_pull() -> bool:
    if os.environ.get("PULL_ODDS") != "1" or not os.environ.get("ODDS_API_KEY"):
        return False
    if os.environ.get("SCHEDULE", "") in CT7_CRONS:
        return datetime.now(ZoneInfo("America/Chicago")).hour == 7
    return True


# --------------------------------------------------------------------------------------
# Non-QB injuries (live): established starters from snap counts x injury report
# --------------------------------------------------------------------------------------
def live_injuries(season, wk, inj_w, ros_w):
    snaps = M.load_optional("snaps", season, max_age_h=0)
    out = {}
    if snaps is None or not len(snaps):
        return out
    s = M.snap_profiles(snaps)
    s = s[s["share"] > 0].sort_values(["season", "week"])
    s["est_incl"] = s.groupby("pfr_player_id")["share"].transform(lambda x: x.rolling(4, min_periods=1).mean())
    pfr2gsis = {}
    if ros_w is not None:
        pfr2gsis = ros_w.dropna(subset=["pfr_id"]).set_index("pfr_id")["gsis_id"].to_dict()
    rstat = ros_w.set_index("gsis_id")["status"].to_dict() if ros_w is not None else {}
    rep = {}
    if inj_w is not None:
        for _, r in inj_w.iterrows():
            rep[r["gsis_id"]] = r["report_status"] if pd.notna(r["report_status"]) else None
    for team, d in s.groupby("team"):
        last = d[d["week"] == d["week"].max()]
        st = last[last["est_incl"] >= 0.6]
        rows = []
        for _, p in st.iterrows():
            gid = pfr2gsis.get(p["pfr_player_id"])
            status = rep.get(gid)
            roster = rstat.get(gid)
            auto = status in ("Out", "Doubtful") or roster in ("RES", "INA", "CUT", "SUS", "PUP", "NFI")
            if status is None and not auto:
                continue
            rows.append({"name": p["player"], "pos": p["position"], "group": p["group"],
                         "share": round(float(p["est_incl"]), 3), "status": status or roster, "auto_out": bool(auto)})
        out[team] = sorted(rows, key=lambda x: (-x["auto_out"], -x["share"]))
    return out


def inj_dict(rows):
    d = {}
    for r in rows:
        if r["auto_out"]:
            d[r["group"]] = d.get(r["group"], 0) + r["share"]
    return d


# --------------------------------------------------------------------------------------
# Play tracker: every flagged play, graded automatically (no input needed)
# --------------------------------------------------------------------------------------
def _snap(p, stamp):
    return {"t": stamp, "point": p["point"], "price": p["price"], "book": p["book"], "tier": p["tier"],
            "units": p["units"], "gap": p.get("gap"), "ev": p.get("ev"), "cal": p.get("cal_ev")}


def update_tracker(log: dict, games_out: list, results: dict, now: datetime, alerted=None, rules_name=None) -> dict:
    """Every flagged play is watched (first/last seen). Plays sent to Discord get an "alerted" snapshot at the
    alerted price; only those count in the record. Graded at the alerted price and at the last pre-kickoff price."""
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    for g in games_out:
        if datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")) <= now:
            continue
        for p in g["plays"]:
            k = f"{g['game_id']}|{p['market']}|{p['side']}"
            snap = {"t": stamp, "point": p["point"], "price": p["price"], "book": p["book"], "tier": p["tier"],
                    "units": p["units"], "gap": p["gap"], "ev": p["ev"], "cal": p["cal_ev"]}
            e = log.setdefault(k, {"game_id": g["game_id"], "season": g["season"], "week": g["week"], "home": g["home"],
                                   "away": g["away"], "kickoff": g["kickoff_utc"], "modes": p["modes"], "market": p["market"],
                                   "side": p["side"], "first": snap, "qb_confirmed": None})
            e["last"] = snap
            e["modes"] = p["modes"]
            e["qb_confirmed"] = bool(g["qb"]["home"]["confirmed"] and g["qb"]["away"]["confirmed"])
    for g, p in (alerted or []):
        k = f"{g['game_id']}|{p['market']}|{p['side']}"
        snap = _snap(p, stamp)
        e = log.setdefault(k, {"game_id": g["game_id"], "season": g["season"], "week": g["week"], "home": g["home"],
                               "away": g["away"], "kickoff": g["kickoff_utc"], "modes": p["modes"], "market": p["market"],
                               "side": p["side"], "first": snap, "last": snap, "qb_confirmed": True})
        if "alerted" not in e:
            e["alerted"] = snap
            e["rules"] = rules_name
        e["alerted_last"] = snap
    for k, e in log.items():
        if k.startswith("_"):          # "_teasers" holds the teaser tracker, graded separately
            continue
        if e["game_id"] not in results or ("result" in e and ("alerted" not in e or "alerted" in e["result"])):
            continue
        r = results[e["game_id"]]
        m, tot = r["home_score"] - r["away_score"], r["home_score"] + r["away_score"]
        cl = r["close"]
        e["result"] = {}
        for which in ("first", "last", "alerted"):
            if which not in e:
                continue
            b = e[which]
            if e["market"] == "total":
                v = (tot - b["point"]) if e["side"] == "over" else (b["point"] - tot)
            else:
                v = (m if e["side"] == "home" else -m) + (b["point"] if e["market"] == "spread" else 0)
            res = 1 if v > 0 else (0 if v == 0 else -1)
            pl = b["units"] * (M.am_to_dec(b["price"]) - 1) if res == 1 else (0.0 if res == 0 else -b["units"])
            clv = None
            if e["market"] == "spread" and cl.get("spread_line") is not None:
                clv = b["point"] + cl["spread_line"] if e["side"] == "home" else b["point"] - cl["spread_line"]
            elif e["market"] == "total" and cl.get("total_line") is not None:
                clv = (cl["total_line"] - b["point"]) if e["side"] == "over" else (b["point"] - cl["total_line"])
            e["result"][which] = {"res": res, "pl": round(pl, 3), "clv": None if clv is None else round(clv, 2)}
    return log


def update_teaser_tracker(log: dict, games_out: list, teasers: dict, results: dict, now: datetime, wk, season,
                          alerted_teasers=None) -> dict:
    """Legs: graded at the teased line (first/last seen). Teasers: the suggested 2-team pairs, frozen once a leg kicks off."""
    pts = M.TEASER_RULES["points"]
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    T = log.setdefault("_teasers", {"legs": {}, "pairs": {}})
    for g in games_out:
        if datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")) <= now:
            continue
        for lg in g.get("teaser_legs", []):
            if not lg["qualified"]:
                continue
            k = f"{lg['game_id']}:{lg['side']}"
            e = T["legs"].setdefault(k, {**{x: lg[x] for x in ("game_id", "side", "team", "opp", "kind", "kickoff")},
                                         "season": season, "week": wk, "first": {"t": stamp, "point": lg["point"], "gap": lg["gap"], "book": lg["book"]}})
            e["last"] = {"t": stamp, "point": lg["point"], "gap": lg["gap"], "book": lg["book"]}
    # teasers sent to Discord: these are the ones that count
    A = T.setdefault("alerted", {})
    for pr in (alerted_teasers or []):
        k = "+".join(sorted(f"{lg['game_id']}:{lg['side']}" for lg in pr))
        if k not in A:
            A[k] = {"legs": [{x: lg[x] for x in ("game_id", "side", "team", "opp", "point", "teased", "book", "gap", "kind")} for lg in pr],
                    "t": stamp, "price": M.TEASER_RULES["price"], "season": season, "week": wk}
    # pairs for this week: keep frozen ones, replace the rest with the current suggestion
    wkey = f"{season}-{wk}"
    cur = T["pairs"].get(wkey, [])
    started = lambda gid: any(gg["game_id"] == gid and datetime.fromisoformat(gg["kickoff_utc"].replace("Z", "+00:00")) <= now for gg in games_out) or gid in results  # noqa: E731
    frozen = [p for p in cur if any(started(lg["game_id"]) for lg in p["legs"])]
    taken = {lg["game_id"] for p in frozen for lg in p["legs"]}
    fresh = [{"legs": [{x: lg[x] for x in ("game_id", "side", "team", "opp", "point", "teased", "book", "gap", "kind")} for lg in pr],
              "t": stamp, "price": M.TEASER_RULES["price"]}
             for pr in teasers.get("pairs", []) if not ({lg["game_id"] for lg in pr} & taken)]
    T["pairs"][wkey] = frozen + fresh
    # grading
    for k, e in T["legs"].items():
        if "result" in e or e["game_id"] not in results:
            continue
        r = results[e["game_id"]]
        m = (r["home_score"] - r["away_score"]) * (1 if e["side"] == "home" else -1)
        e["result"] = {w: M.grade_teaser_leg(m, (e.get(w) or e["first"])["point"], pts) for w in ("first", "last")}
    for p in list(T.get("alerted", {}).values()) + [p for plist in T["pairs"].values() for p in plist]:
        if "result" in p or not all(lg["game_id"] in results for lg in p["legs"]):
            continue
        if True:
            lr = []
            for lg in p["legs"]:
                r = results[lg["game_id"]]
                m = (r["home_score"] - r["away_score"]) * (1 if lg["side"] == "home" else -1)
                lr.append(M.grade_teaser_leg(m, lg["point"], pts))
            res, pl = M.grade_teaser(lr, p["price"], M.TEASER_RULES["units"])
            p["result"] = {"res": res, "pl": round(pl, 3), "legs": lr}
    return log


def teaser_tracker_view(log: dict) -> dict:
    T = log.get("_teasers", {"legs": {}, "pairs": {}})
    legs = [e for e in T["legs"].values() if "result" in e]
    pairs = list(T.get("alerted", {}).values())          # only teasers that were sent to you count
    done = [p for p in pairs if "result" in p]
    lw = [e["result"]["last"] for e in legs]
    return {"legs_graded": len(legs), "leg_win_pct": round(100 * sum(1 for x in lw if x == 1) / max(1, sum(1 for x in lw if x != 0.5)), 1) if legs else None,
            "teasers_graded": len(done), "wins": sum(p["result"]["res"] == 1 for p in done), "losses": sum(p["result"]["res"] == -1 for p in done),
            "units_pl": round(sum(p["result"]["pl"] for p in done), 2),
            "recent_pairs": sorted(pairs, key=lambda p: p["t"], reverse=True)[:60],
            "recent_legs": sorted(T["legs"].values(), key=lambda e: e["kickoff"], reverse=True)[:120]}


def backfill_alerts(log: dict, state: dict) -> None:
    """One time: mark plays/teasers already sent to Discord (from alerts_state.json) as alerted.
    Weeks 14-15 ran rule set B, week 16 on rule set C."""
    meta = log.setdefault("_meta", {})
    if meta.get("alert_backfill"):
        return
    for k, sig in state.items():
        if k.startswith("teaser|"):
            key = k.split("|", 1)[1]
            T = log.setdefault("_teasers", {"legs": {}, "pairs": {}})
            for wkey, plist in T.get("pairs", {}).items():
                for p in plist:
                    if "+".join(sorted(f"{lg['game_id']}:{lg['side']}" for lg in p["legs"])) == key:
                        s_, w_ = (int(x) for x in wkey.split("-"))
                        T.setdefault("alerted", {}).setdefault(key, {**p, "season": s_, "week": w_})
            continue
        e = log.get(k)
        if not e or "alerted" in e:
            continue
        t = sig.get("tier", 1)
        e["alerted"] = {**e["first"], "point": sig["point"], "price": sig["price"], "tier": t,
                        "units": M.DEFAULT_RULES["units"][t - 1]}
        e["rules"] = "B" if int(e.get("week", 0)) <= 15 else "C"
        e.pop("result", None)
    meta["alert_backfill"] = M.utcnow()


def tracker_summary(log: dict) -> dict:
    done = [e for e in log.values() if "result" in e and "alerted" in e and "alerted" in e["result"]]
    out = {}
    lab = lambda e, key: ("both" if len(e.get("modes", [])) == 2 else (e.get("modes") or ["?"])[0]) if key == "modes" else (  # noqa: E731
        f"{e['alerted']['units']}u" if key == "size" else (e.get("rules") or "?") if key == "rules" else e[key])
    for key in ("rules", "market", "size"):
        for val in sorted({lab(e, key) for e in done}):
            for which in ("alerted", "last"):
                sub = [e for e in done if lab(e, key) == val]
                rs = [e["result"][which] for e in sub]
                units = sum(e[which]["units"] for e in sub)
                dec = [r for r in rs if r["res"] != 0]
                clv = [r["clv"] for r in rs if r["clv"] is not None]
                out.setdefault(f"{key}:{val}", {})[which] = {
                    "bets": len(rs), "wins": sum(r["res"] == 1 for r in rs), "losses": sum(r["res"] == -1 for r in rs),
                    "units_pl": round(sum(r["pl"] for r in rs), 2), "roi_pct": round(100 * sum(r["pl"] for r in rs) / units, 1) if units else None,
                    "win_pct": round(100 * sum(r["res"] == 1 for r in dec) / len(dec), 1) if dec else None,
                    "avg_clv": round(float(np.mean(clv)), 2) if clv else None}
    return out


# --------------------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------------------
def main():
    fits = jload(os.path.join(DATA, "fits_static.json"), None)
    if fits is None or fits.get("version") != 2:
        sys.exit("data/fits_static.json missing or from v1. Upload the v2 file from the zip (or run the workflow with refit).")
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

    # ---- ratings (same pipeline as the fit) ----
    params, home_eff = fits["params"], fits["home_eff"]
    luck_on, iw = {0: (False, 1.0), 1: (True, 1.0), 2: (True, 0.5)}[fits["luck_mode"]]
    seasons = [season - 2, season - 1, season]
    pbp = pd.concat([M.load_pbp(s, max_age_h=None if s < season else 0) for s in seasons], ignore_index=True)
    tg = M.team_game_stats(pbp, fits["luck"], iw)
    qbg = M.qb_game_stats(pbp, fits["luck"], iw)
    del pbp
    tgp = M.prep_team_games(tg, luck_on)
    teams = sorted(M.TEAM_TZ.keys())
    idx = {t: i for i, t in enumerate(teams)}
    g3 = games[games["season"].isin(seasons)]
    rts, _ = PL.ratings_by_week(tgp, g3[g3["season"] < season], seasons[:2], teams, params, home_eff)
    prior = M.final_prior(M.SeasonRater(tgp, season - 1, teams, params, None, home_eff).ratings(
        games[games["season"] == season - 1]["gameday"].max() + pd.Timedelta(days=1), 30))
    rts_c, _ = PL.ratings_by_week(tgp, g3[g3["season"] == season], [season], teams, params, home_eff, prior0=prior)
    rts.update(rts_c)
    qadj = PL.adjust_qb(qbg, rts, idx, g3)
    dr = M.load_optional("draft", max_age_h=24 * 7)
    draft = {} if dr is None else dr.dropna(subset=["gsis_id"]).groupby("gsis_id")["pick"].min().astype(float).to_dict()
    q = fits["qb"]
    rater = M.QBRater(qadj, q["half_life_days"], q["k"], q["cpoe_w"], draft, prior=q["prior"], kc=q["kc"])
    asof = pd.Timestamp(now.replace(tzinfo=None))
    rt = M.SeasonRater(tgp, season, teams, params, prior, home_eff).ratings(asof, wk or 30)
    league = PL.league_level(games, asof)
    elo_df, elo_now = M.elo_table(games[games["season"] >= 2006])
    elo_map = elo_df.set_index("game_id")[["elo_h", "elo_a"]].to_dict("index")
    refs = M.referee_current(games[games["season"] >= 2006])

    # ---- team table (raw + adjusted EPA) ----
    cur = tgp[tgp["season"] == season]
    off = cur.groupby("posteam").agg(off_epa=("epa_sum", "sum"), off_plays=("plays", "sum"), games=("game_id", "nunique"))
    dfn = cur.groupby("defteam").agg(def_epa=("epa_sum", "sum"), def_plays=("plays", "sum"))
    team_rows = []
    for t in teams:
        i = idx[t]
        o = off.loc[t] if t in off.index else None
        d = dfn.loc[t] if t in dfn.index else None
        oe = float(o["off_epa"] / o["off_plays"]) if o is not None and o["off_plays"] else None
        de = float(d["def_epa"] / d["def_plays"]) if d is not None and d["def_plays"] else None
        prm = rt["prate"]["mu"]
        adj_o = prm * rt["pass"]["O"][i] + (1 - prm) * rt["rush"]["O"][i]
        adj_d = prm * rt["pass"]["D"][i] + (1 - prm) * rt["rush"]["D"][i]
        team_rows.append({
            "team": t, "games": int(o["games"]) if o is not None else 0,
            "off_epa": r4(oe), "def_epa": r4(de), "net_epa": r4(oe - de) if oe is not None and de is not None else None,
            "adj_off": r4(adj_o), "adj_def": r4(adj_d), "adj_net": r4(adj_o - adj_d),
            "adj_pass_off": r4(rt["pass"]["O"][i]), "adj_rush_off": r4(rt["rush"]["O"][i]),
            "adj_pass_def": r4(rt["pass"]["D"][i]), "adj_rush_def": r4(rt["rush"]["D"][i]),
            "st": r4(rt["st"]["O"][i] - rt["st"]["D"][i]), "hit_allowed": r4(rt["hit"]["mu"] + rt["hit"]["O"][i]),
            "hit_gen": r4(rt["hit"]["mu"] + rt["hit"]["D"][i]), "elo": r4(elo_now.get(t, 1505)),
            "plays": r4(rt["plays"]["mu"] + rt["plays"]["O"][i]), "spp": r4(rt["spp"]["mu"] + rt["spp"]["O"][i]),
            "proe": r4(rt["proe"]["mu"] + rt["proe"]["O"][i]), "pass_rate": r4(rt["prate"]["mu"] + rt["prate"]["O"][i]),
        })

    # ---- injuries / rosters ----
    inj = M.load_optional("injuries", season, max_age_h=0)
    ros = M.load_optional("rosters", season, max_age_h=0)
    inj_w = None
    if inj is not None and len(inj):
        inj_w = inj[inj["week"] == (wk if wk is not None and (inj["week"] == wk).any() else inj["week"].max())]
    ros_w = ros[ros["week"] == ros["week"].max()] if ros is not None and len(ros) else None
    inj_live = live_injuries(season, wk, inj_w, ros_w)
    qb_season = qadj[qadj["season"] == season]
    qb_prev = qadj[qadj["season"] == season - 1]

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
                        "draft_pick": int(draft[pid]) if pid in draft else None, **status_of(pid)})
        return sorted(out, key=lambda x: (-x["db_season"], -(x["rating"] or -9)))

    # ---- odds ----
    pull = should_pull()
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
    mb = dict(zip(fits["margin"]["features"], fits["margin"]["beta"]))
    tb = fits["total"]["beta"]
    tb0, tbd = tb[0], dict(zip(fits["total"]["features"], tb[1:]))
    gm_out = []
    for _, g in up.sort_values(["kick", "game_id"]).iterrows():
        h, a = g["home_team"], g["away_team"]
        kick = g["kick"]
        roof_type = M.STADIUMS.get(str(g["stadium_id"]), (None, None, None))[2]
        wx = forecast(g["stadium_id"], kick)
        gg = g.copy()
        gg["roof"] = "dome" if roof_type in ("dome", "retractable") else ("outdoors" if roof_type == "outdoors" else g.get("roof"))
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
                                "db_season": 0, "draft_pick": int(draft[pid]) if pid in draft else None, **st})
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
                alts = [o for o in opts if o["id"] != pid and o.get("report") not in OUT_STATUSES and o.get("roster") not in RESERVE]
                suggested = alts[0]["id"] if alts else pid
            base = M.qb_baseline(rt, team, qb_season, qb_prev, rater, asof)
            qb[side] = {"projected_id": pid, "projected_name": g.get(f"{side}_qb_name"), "starter_id": suggested,
                        "rating": r4(rater.rating(suggested, asof)[0]), "baseline": r4(base), "status": st,
                        "confirmed": reason is None, "reason": reason, "options": opts}
        ref = g.get("referee") if isinstance(g.get("referee"), str) else None
        injh, inja = inj_live.get(h, []), inj_live.get(a, [])
        e = elo_map.get(g["game_id"], {"elo_h": elo_now.get(h, 1505), "elo_a": elo_now.get(a, 1505)})
        extra = {"elo_h": e["elo_h"], "elo_a": e["elo_a"], "ref_tot": refs.get(ref, 0.0) if ref else 0.0,
                 "precip": wx.get("precip_mm") if wx else 0.0, "inj_h": inj_dict(injh), "inj_a": inj_dict(inja)}
        f = M.game_features(gg, rt, idx, qb["home"]["rating"], qb["away"]["rating"],
                            qb["home"]["baseline"], qb["away"]["baseline"], league, extra)
        comp_m = [{"name": k, "value": r4(f[k]), "contrib": r4(b * f[k])} for k, b in mb.items()]
        comp_t = [{"name": "intercept", "value": 1, "contrib": r4(tb0)}] + \
                 [{"name": k, "value": r4(f[k]), "contrib": r4(b * f[k])} for k, b in tbd.items()]
        pure_m = sum(c["contrib"] for c in comp_m)
        pure_t = sum(c["contrib"] for c in comp_t)
        offs = [o for o in odds_latest["offers"] if o["home"] == h and o["away"] == a and
                abs((datetime.fromisoformat(o["commence"].replace("Z", "+00:00")) - kick).total_seconds()) < 36 * 3600]
        src = "The Odds API" if any(o["region"] == "us" for o in offs) else "nflverse consensus"
        if not any(o["region"] == "us" for o in offs):
            offs = [o for o in offs if o["region"] != "us"] + nflverse_offers(g)
        offs = [{k: o[k] for k in ("book", "key", "region", "market", "side", "point", "price")} for o in offs]
        msum = market_summary(offs)
        if msum.get("us") and odds_latest["meta"].get("pulled_at") and src == "The Odds API":
            hh = hist.setdefault(g["game_id"], [])
            stamp = odds_latest["meta"]["pulled_at"]
            if not hh or hh[-1]["t"] != stamp:
                hh.append({"t": stamp, "us": msum["us"], "sharp": msum.get("sharp")})
        game = {
            "game_id": g["game_id"], "season": season, "week": int(g["week"]), "game_type": g["game_type"],
            "kickoff_utc": kick.strftime("%Y-%m-%dT%H:%M:%SZ"), "home": h, "away": a,
            "location": g["location"], "stadium": g["stadium"], "roof": roof_type or g.get("roof"),
            "div_game": int(g["div_game"]) if pd.notna(g["div_game"]) else 0, "referee": ref,
            "rest": {"home": r4(g["home_rest"]), "away": r4(g["away_rest"])},
            "weather": wx, "features": {k: r4(v) for k, v in f.items()},
            "pure": {"margin": r4(pure_m), "total": r4(pure_t)},
            "components": {"margin": comp_m, "total": comp_t}, "qb": qb,
            "injuries_model": {"home": injh, "away": inja},
            "market": msum, "odds_source": src, "offers": offs, "line_history": hist.get(g["game_id"], []),
            "flags": {"week18": int(g["week"]) == 18 and g["game_type"] == "REG", "playoffs": g["game_type"] != "REG"},
            "nflverse_line": {"spread_line": r4(g["spread_line"]), "total_line": r4(g["total_line"])},
        }
        game["plays"] = evaluate(game, mpmf, tpmf, fits, rules)
        game["teaser_legs"] = evaluate_teaser_legs(game)
        inj_list = []
        if inj_w is not None:
            for team in (a, h):
                r = inj_w[(inj_w["team"] == team) & inj_w["report_status"].notna() & (inj_w["position"] != "QB")]
                inj_list += [{"team": team, "name": x["full_name"], "pos": x["position"], "status": x["report_status"]}
                             for _, x in r.iterrows()]
        game["injuries"] = inj_list
        gm_out.append(game)

    # ---- alerts ----
    state = jload(os.path.join(DATA, "alerts_state.json"), {})
    n_alerts = 0
    sent = {"plays": [], "teasers": []}
    teasers = week_teasers(gm_out, now)
    if gm_out and (pull or os.environ.get("ALERT_ALWAYS") == "1"):
        n_alerts, state, sent = send_alerts(gm_out, state, teasers)
        jdump(os.path.join(DATA, "alerts_state.json"), state)
    keep = {g["game_id"] for g in gm_out} | {k for k in hist if k.startswith(str(season))}
    hist = {k: v for k, v in hist.items() if k in keep}
    jdump(os.path.join(DATA, "odds_history.json"), hist)

    # ---- results (this + last season) ----
    res = games[games["season"].isin([season - 1, season]) & games["result"].notna()]
    results = [{"game_id": r["game_id"], "season": int(r["season"]), "week": int(r["week"]), "home": r["home_team"],
                "away": r["away_team"], "home_score": int(r["home_score"]), "away_score": int(r["away_score"]),
                "close": {"spread_line": r4(r["spread_line"]), "total_line": r4(r["total_line"]),
                          "home_ml": r4(r["home_moneyline"]), "away_ml": r4(r["away_moneyline"]),
                          "home_spread_odds": r4(r["home_spread_odds"]), "away_spread_odds": r4(r["away_spread_odds"]),
                          "over_odds": r4(r["over_odds"]), "under_odds": r4(r["under_odds"])},
                "last_snapshot": (hist.get(r["game_id"]) or [None])[-1]}
               for _, r in res.iterrows()]

    # ---- automatic play tracker ----
    tracker = jload(os.path.join(DATA, "plays_log.json"), {})
    backfill_alerts(tracker, state)
    tracker = update_tracker(tracker, gm_out, {r["game_id"]: r for r in results}, now, sent["plays"], rules["name"])
    tracker = update_teaser_tracker(tracker, gm_out, teasers, {r["game_id"]: r for r in results}, now, wk, season,
                                    sent["teasers"])
    jdump(os.path.join(DATA, "plays_log.json"), tracker)
    recent = sorted([e for k, e in tracker.items() if not k.startswith("_") and "alerted" in e], key=lambda e: e["kickoff"], reverse=True)[:400]

    out = {
        "meta": {"built": M.utcnow(), "season": season, "week": wk,
                 "game_type": str(up["game_type"].iloc[0]) if len(up) else None,
                 "odds": odds_latest.get("meta", {}), "alerts_sent": n_alerts, "league_ppg": round(league, 2),
                 "model": {"version": 2, "trained_through": fits["trained_through"], "w_margin": fits["anchor"]["w_margin"],
                           "w_total": fits["anchor"]["w_total"], "params": params},
                 "pulled_odds_this_run": bool(pull)},
        "rules": rules,
        "coef": {"margin": fits["margin"], "total": fits["total"], "anchor": fits["anchor"]},
        "pmf": {k: fits["pmf"][k] for k in ("spread_grid", "margin_values", "total_grid", "total_values", "margin", "total")},
        "teams": team_rows, "games": gm_out, "results": results,
        "tracker": {"summary": tracker_summary({k: v for k, v in tracker.items() if not k.startswith("_")}), "recent": recent,
                    "teasers": teaser_tracker_view(tracker)},
        "teaser_rules": M.TEASER_RULES, "teaser_leg_rates": fits.get("teaser_leg_rates", {}),
        "teasers_now": teasers,
    }
    jdump(os.path.join(DATA, "data.json"), out)
    print(f"Wrote data.json: {len(gm_out)} games, {sum(len(g['plays']) for g in gm_out)} plays, {n_alerts} alerts, "
          f"{len(tracker)} tracked plays; odds pulled: {bool(pull)}")


if __name__ == "__main__":
    main()
