"""Refit + walk-forward backtest (v2). Runs monthly from the workflow, or manually.

Steps
  1. Load nflverse data (2012-current), backfill kickoff rain (Open-Meteo archive, if reachable).
  2. Tune rating settings on out-of-sample accuracy 2015-2017 (coordinate search).
  3. Pick extra factors by forward selection on 2015-2019 out-of-sample accuracy.
  4. Backtest 2018-2025 (+ current season) at closing lines, your thresholds, both modes.
  5. Fit final coefficients on everything. Writes data/fits_static.json and data/backtest.json.

Flags: --no-tune (reuse current settings), --quick (smaller search).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import nflmodel as M  # noqa: E402
import pipeline as PL  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIRST = 2012
TUNE_TEST = [2015, 2016, 2017]
SELECT_TEST = [2015, 2016, 2017, 2018, 2019]
TEST = list(range(2018, 2026))
HOLDOUT = list(range(2020, 2026))
LUCK = {0: (False, 1.0), 1: (True, 1.0), 2: (True, 0.5)}   # off / fumbles only / fumbles + half of INTs


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def season_weights(seasons, test_season, hl=4.0):
    return 0.5 ** ((test_season - np.asarray(seasons)) / hl)


def walk_forward(F, mfeat, tfeat, test_seasons):
    out = []
    for S in test_seasons:
        tr = F[(F["season"] < S) & F["result"].notna() & (F["season"] >= 2013)]
        te = F[F["season"] == S].copy()
        if not len(tr) or not len(te):
            continue
        w = season_weights(tr["season"].values, S)
        bm = M.fit_linear(tr[mfeat].values, tr["result"].values, w, False)
        bt = M.fit_linear(tr[tfeat].values, tr["total"].values, w, True)
        te["pred_margin"] = M.predict_linear(bm, te[mfeat].values, False)
        te["pred_total"] = M.predict_linear(bt, te[tfeat].values, True)
        out.append(te)
    return pd.concat(out)


def oos(F, mfeat, tfeat, seasons):
    P = walk_forward(F, mfeat, tfeat, seasons)
    P = P[P["result"].notna()]
    return rmse(P.result - P.pred_margin), rmse(P.total - P.pred_total)


class Ctx:
    def __init__(self):
        t0 = time.time()
        self.games_all = M.load_games(max_age_h=6)
        g = self.games_all
        self.cur = int(g.loc[g["result"].isna() & (g["game_type"] == "REG"), "season"].min()) if g["result"].isna().any() else int(g["season"].max())
        self.seasons = list(range(FIRST, self.cur + 1))
        self.games = g[g["season"].isin(self.seasons)].copy()
        pbp = pd.concat([M.load_pbp(s, max_age_h=None if s < self.cur else 12) for s in self.seasons], ignore_index=True)
        self.luck = M.luck_constants(pbp)
        self.tg = {iw: M.team_game_stats(pbp, self.luck, iw) for iw in (1.0, 0.5)}
        self.qbg = {iw: M.qb_game_stats(pbp, self.luck, iw) for iw in (1.0, 0.5)}
        del pbp
        self.teams = sorted(M.TEAM_TZ.keys())
        self.idx = {t: i for i, t in enumerate(self.teams)}
        dr = M.load_optional("draft", max_age_h=None)
        self.draft = {} if dr is None else dr.dropna(subset=["gsis_id"]).groupby("gsis_id")["pick"].min().astype(float).to_dict()
        snaps = [M.load_optional("snaps", s, max_age_h=None if s < self.cur else 12) for s in range(2013, self.cur + 1)]
        snaps = pd.concat([s for s in snaps if s is not None and len(s)], ignore_index=True)
        self.inj = M.injury_table(snaps, self.games)
        self.elo, _ = M.elo_table(g[g["season"] >= 2006])
        self.ref = M.referee_table(g[g["season"] >= 2006])
        try:
            import weather_backfill
            self.weather = weather_backfill.backfill(self.games_all)
        except Exception as e:  # noqa: BLE001
            print("WARN weather backfill skipped:", e)
            self.weather = M.load_weather_hist()
        self.extras = PL.extras_lookup(self.elo, self.ref, self.inj, self.weather)
        print(f"Loaded in {time.time()-t0:.0f}s; luck={self.luck}; draft picks={len(self.draft)}; "
              f"injury rows={len(self.inj)}; weather games={len(self.weather)}")

    def features(self, params, seasons, last_season=None):
        luck_on, iw = LUCK[params["luck"]]
        tgp = M.prep_team_games(self.tg[iw], luck_on)
        home_eff = M.estimate_home_eff(tgp[tgp["season"] < 2018])
        upto = last_season or max(seasons)
        games = self.games[self.games["season"] <= upto]
        rts, prior = PL.ratings_by_week(tgp, games, list(range(FIRST, upto + 1)), self.teams, params, home_eff)
        qadj = PL.adjust_qb(self.qbg[iw], rts, self.idx, games)
        rater = M.QBRater(qadj, 365, 300, params["cpoe_w"], self.draft)
        F = PL.features_for_games(games, rts, qadj, rater, self.teams, self.extras, seasons, self.games_all)
        return F, {"home_eff": home_eff, "rater": rater, "rts": rts, "prior": prior}


def simulate(P, mpmf, tpmf, rules):
    """Rule set at CLOSING lines/odds: one decision per side using both legs (pure + anchored)."""
    bets = []
    for _, g in P.iterrows():
        if pd.isna(g["result"]) or pd.isna(g["spread_line"]):
            continue
        mu, mt, am, at = g["pred_margin"], g["pred_total"], g["anch_margin"], g["anch_total"]
        hs = -g["spread_line"]
        offers = [("spread", "home", hs, g["home_spread_odds"]), ("spread", "away", -hs, g["away_spread_odds"])]
        if pd.notna(g["total_line"]):
            offers += [("total", "over", g["total_line"], g["over_odds"]), ("total", "under", g["total_line"], g["under_odds"])]
        if pd.notna(g["home_moneyline"]) and pd.notna(g["away_moneyline"]):
            offers += [("ml", "home", 0.0, g["home_moneyline"]), ("ml", "away", 0.0, g["away_moneyline"])]
        for mk, side, pt, price in offers:
            price = -110.0 if pd.isna(price) else float(price)
            pw, pp = M.side_probs(mk, side, pt, mu, mt, mpmf, tpmf)
            ev_p = M.ev(pw, pp, price)
            ev_a = None
            if pd.notna(am):
                a, q = M.side_probs(mk, side, pt, am, at, mpmf, tpmf)
                ev_a = M.ev(a, q, price)
            ms = mu if side == "home" else -mu
            gap = sgap = None
            if mk == "spread":
                gap = ms + pt
            elif mk == "total":
                gap = (mt - pt) if side == "over" else (pt - mt)
            else:
                sgap = ms + (hs if side == "home" else -hs)
            t, modes = M.side_tier(mk, gap, ev_p, ev_a, ev_a, sgap, rules)
            if t == 0:
                continue
            if mk in ("spread", "ml"):
                v = (g["result"] if side == "home" else -g["result"]) + (pt if mk == "spread" else 0)
            else:
                v = (g["total"] - pt) if side == "over" else (pt - g["total"])
            units = rules["units"][t - 1]
            res = 1 if v > 0 else (0 if v == 0 else -1)
            pl = units * (M.am_to_dec(price) - 1) if res == 1 else (0.0 if res == 0 else -units)
            bets.append({"season": g["season"], "week": g["week"], "market": mk, "side": side, "gap": gap, "ev": ev_p,
                         "cal": ev_a, "p": pw, "tier": t, "units": units, "res": res, "pl": pl,
                         "modes": "both" if len(modes) == 2 else modes[0],
                         "warn": gap is not None and mk != "ml" and gap > rules["warn"].get(mk, 99)})
    return pd.DataFrame(bets)


def teaser_backtest(P: pd.DataFrame, rules=M.TEASER_RULES) -> dict:
    """Out-of-sample teaser backtest at closing (consensus) lines: legs, then disjoint 2-team pairs per week."""
    legs = []
    for _, g in P[P["result"].notna() & P["spread_line"].notna()].iterrows():
        for side in ("home", "away"):
            point = -g["spread_line"] if side == "home" else g["spread_line"]
            mu = g["pred_margin"] if side == "home" else -g["pred_margin"]
            ok, kind = M.teaser_leg_ok(point, g["total_line"], mu + point, rules)
            if not ok:
                continue
            margin = g["result"] if side == "home" else -g["result"]
            legs.append({"season": int(g["season"]), "week": int(g["week"]), "game_id": g["game_id"], "side": side,
                         "kind": kind, "gap": float(mu + point), "point": float(point),
                         "win": M.grade_teaser_leg(margin, point, rules["points"])})
    L = pd.DataFrame(legs)
    out = {"rules": rules, "legs": {}, "teasers": {}}
    if not len(L):
        return out
    periods = {"2015-17": (2015, 2017), "2018-21": (2018, 2021), "2022-25": (2022, 2025),
               f"{int(L.season.max())} to date": (int(L.season.max()), int(L.season.max())), "2018-now": (2018, 3000)}

    def leg_stats(d):
        n = len(d)
        if not n:
            return {"legs": 0}
        w = float(d["win"].mean())
        return {"legs": n, "win_pct": round(w * 100, 1), "per_week": None,
                "roi2_at_120_pct": round((w ** 2 * M.am_to_dec(-120) - 1) * 100, 1),
                "roi2_at_130_pct": round((w ** 2 * M.am_to_dec(-130) - 1) * 100, 1),
                "z_vs_breakeven": round((w - (1 / M.am_to_dec(rules["price"])) ** 0.5) / np.sqrt(w * (1 - w) / n), 2) if 0 < w < 1 else None}
    for k, (a, b) in periods.items():
        d = L[L.season.between(a, b)]
        out["legs"][k] = leg_stats(d)
        out["legs"][k + " dogs"] = leg_stats(d[d.kind == "dog"])
        out["legs"][k + " favorites"] = leg_stats(d[d.kind == "fav"])
    rec = L[L.season >= 2018]
    out["legs_by_edge"] = []
    for lo, hi in ((rules["edge_min"], 2.5), (2.5, 4.0), (4.0, 99)):
        d = rec[(rec.gap >= lo) & (rec.gap < hi)]
        out["legs_by_edge"].append({"edge": f"{lo:g}-{hi:g}" if hi < 99 else f"{lo:g}+", **leg_stats(d)})
    # actual strategy: disjoint 2-team pairs each week, best edges first
    tz = []
    for (s, w), d in L.groupby(["season", "week"]):
        for pr in M.pair_teasers(d.to_dict("records"), 2):
            res, pl = M.grade_teaser([x["win"] for x in pr], rules["price"], rules["units"])
            res130, pl130 = M.grade_teaser([x["win"] for x in pr], -130, rules["units"])
            tz.append({"season": s, "week": w, "res": res, "pl": pl, "pl130": pl130})
    T = pd.DataFrame(tz)
    nweeks = P[P["season"] >= 2018].groupby(["season", "week"]).ngroups
    for k, (a, b) in periods.items():
        d = T[T.season.between(a, b)] if len(T) else T
        if not len(d):
            out["teasers"][k] = {"teasers": 0}
            continue
        out["teasers"][k] = {"teasers": int(len(d)), "wins": int((d.res == 1).sum()), "losses": int((d.res == -1).sum()),
                             "pushes": int((d.res == 0).sum()), "units_pl": round(float(d.pl.sum()), 2),
                             "roi_pct": round(float(d.pl.sum() / (len(d) * rules["units"])) * 100, 1),
                             "roi_at_130_pct": round(float(d.pl130.sum() / (len(d) * rules["units"])) * 100, 1)}
    out["teasers_per_week"] = round(len(T[T.season >= 2018]) / max(nweeks, 1), 2) if len(T) else 0
    out["legs_per_week"] = round(len(rec) / max(nweeks, 1), 2)
    out["teasers_by_season"] = [{"season": int(s), "teasers": int(len(d)), "wins": int((d.res == 1).sum()),
                                 "losses": int((d.res == -1).sum()), "units_pl": round(float(d.pl.sum()), 2)}
                                for s, d in T.groupby("season")] if len(T) else []
    return out


def summarize(b):
    if b is None or not len(b):
        return {"bets": 0}
    dec = b[b["res"] != 0]
    return {"bets": int(len(b)), "wins": int((b.res == 1).sum()), "losses": int((b.res == -1).sum()),
            "pushes": int((b.res == 0).sum()),
            "win_pct": round(float((dec.res == 1).mean()) * 100, 1) if len(dec) else None,
            "units_risked": round(float(b.units.sum()), 1), "units_pl": round(float(b.pl.sum()), 1),
            "roi_pct": round(float(b.pl.sum() / b.units.sum()) * 100, 1),
            "avg_ev_pct": round(float(b.ev.mean()) * 100, 1), "exp_win_pct": round(float(b.p.mean()) * 100, 1)}


def by(b, keys):
    if not len(b):
        return []
    return [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **summarize(x)} for k, x in b.groupby(keys)]


def main():
    t0 = time.time()
    C = Ctx()
    fits_path = os.path.join(ROOT, "data", "fits_static.json")
    old_fits = json.load(open(fits_path)) if os.path.exists(fits_path) else {}
    old_bt = json.load(open(os.path.join(ROOT, "data", "backtest.json"))) if os.path.exists(os.path.join(ROOT, "data", "backtest.json")) else {}

    # ---------- 1. tune rating settings (out-of-sample 2015-2017) ----------
    params = {"half_life_wk": 10, "lam_off": 150, "lam_def": 150, "k0": 400, "r": 0.85, "luck": 2, "cpoe_w": 0.004}
    if old_fits.get("params", {}).get("lam_off") is not None:
        params.update({k: v for k, v in old_fits["params"].items() if k in params})
    grid = {"half_life_wk": [5, 8, 12, 20], "lam_off": [75, 150, 300, 600], "lam_def": [75, 150, 300, 600],
            "k0": [200, 400, 800, 1600], "r": [0.7, 0.85, 1.0], "luck": [0, 1, 2], "cpoe_w": [0.0, 0.004, 0.008]}
    allm = M.MARGIN_BASE + M.MARGIN_OPTIONAL
    allt = M.TOTAL_BASE + [f for f in M.TOTAL_OPTIONAL if f != "f_precip"]
    tune_log = []

    def score(p):
        F, _ = C.features(p, list(range(2013, max(TUNE_TEST) + 1)))
        rm, rt_ = oos(F, allm, allt, TUNE_TEST)
        s = (rm / 13.5) ** 2 + (rt_ / 13.5) ** 2
        tune_log.append({**p, "rmse_margin": round(rm, 3), "rmse_total": round(rt_, 3), "score": round(s, 5)})
        print(p, round(rm, 3), round(rt_, 3), f"{time.time()-t0:.0f}s", flush=True)
        return s

    if "--no-tune" not in sys.argv:
        best = score(params)
        rounds = 1 if "--quick" in sys.argv else 2
        for _ in range(rounds):
            improved = False
            for k, vals in grid.items():
                for v in vals:
                    if v == params[k]:
                        continue
                    p = {**params, k: v}
                    s = score(p)
                    if s < best - 1e-6:
                        best, params, improved = s, p, True
            if not improved:
                break
    print("PARAMS", params)

    # ---------- 2. features for every game ----------
    F, aux = C.features(params, list(range(2013, C.cur + 1)), C.cur)
    os.makedirs(M.CACHE, exist_ok=True)
    F.to_parquet(os.path.join(M.CACHE, "features_v2.parquet"))
    print(f"Features {len(F)} games, {time.time()-t0:.0f}s")

    # ---------- 3. forward selection of extra factors (2015-2019 out-of-sample) ----------
    has_precip = sum(1 for v in C.weather.values() if v is not None) > 1000
    m_opt = list(M.MARGIN_OPTIONAL)
    t_opt = [f for f in M.TOTAL_OPTIONAL if f != "f_precip" or has_precip]
    tests = []
    mfeat, tfeat = list(M.MARGIN_BASE), list(M.TOTAL_BASE)
    base_m, base_t = oos(F, mfeat, tfeat, SELECT_TEST)
    tests.append({"factor": "v1 factors", "target": "both", "rmse_margin": round(base_m, 3), "rmse_total": round(base_t, 3)})
    for target, opts, cur in (("margin", m_opt, mfeat), ("total", t_opt, tfeat)):
        best = base_m if target == "margin" else base_t
        while True:
            trial = {}
            for f in opts:
                if f in cur:
                    continue
                mm = cur + [f] if target == "margin" else mfeat
                tt = cur + [f] if target == "total" else tfeat
                r = oos(F, mm, tt, SELECT_TEST)[0 if target == "margin" else 1]
                trial[f] = r
            if not trial:
                break
            f, r = min(trial.items(), key=lambda x: x[1])
            if r < best - 0.002:
                tests.append({"factor": f, "target": target, "delta_rmse": round(r - best, 4), "kept": True})
                cur.append(f)
                best = r
            else:
                for f2, r2 in trial.items():
                    tests.append({"factor": f2, "target": target, "delta_rmse": round(r2 - best, 4), "kept": False})
                break
    if not has_precip:
        tests.append({"factor": "f_precip", "target": "total", "delta_rmse": None, "kept": False,
                      "note": "rain history not loaded yet (fills on the first refit in GitHub Actions)"})
    print("Selected margin:", mfeat, "total:", tfeat)

    # ---------- 4. walk-forward predictions + anchored weights ----------
    P = walk_forward(F, mfeat, tfeat, range(2015, C.cur + 1))
    P["anch_margin"] = np.nan; P["anch_total"] = np.nan
    wts = {}
    for S in range(2018, C.cur + 1):
        h = P[(P["season"] < S) & P["result"].notna()]
        xm = (h.pred_margin - h.spread_line).values; ym = (h.result - h.spread_line).values
        xt = (h.pred_total - h.total_line).values; yt = (h.total - h.total_line).values
        wm = float(np.clip((xm * ym).sum() / (xm * xm).sum(), 0, 1))
        wt = float(np.clip((xt * yt).sum() / (xt * xt).sum(), 0, 1))
        wts[S] = (wm, wt)
        m = P["season"] == S
        P.loc[m, "anch_margin"] = P.loc[m, "spread_line"] + wm * (P.loc[m, "pred_margin"] - P.loc[m, "spread_line"])
        P.loc[m, "anch_total"] = P.loc[m, "total_line"] + wt * (P.loc[m, "pred_total"] - P.loc[m, "total_line"])

    # ---------- 5. betting backtest at closing lines ----------
    hist = C.games_all[C.games_all["season"] >= 2006]
    BT = P[P["season"] >= 2018].copy()
    BT = BT[BT["result"].notna()]
    res = []
    for S in sorted(BT["season"].unique()):
        hh = hist[hist["season"] < S]
        mp, tp = M.build_margin_pmf(hh), M.build_total_pmf(hh)
        res.append(simulate(BT[BT["season"] == S], mp, tp, M.DEFAULT_RULES))
    res = pd.concat(res) if res else pd.DataFrame()
    tsel = lambda b, ss: b[b["season"].isin(ss)] if len(b) else b  # noqa: E731
    nweeks = BT[BT["season"].isin(TEST)].groupby(["season", "week"]).ngroups

    def block(b):
        t = tsel(b, TEST)
        return {"all": summarize(t), "chosen_2018_21": summarize(tsel(b, [2018, 2019, 2020, 2021])),
                "check_2022_25": summarize(tsel(b, [2022, 2023, 2024, 2025])),
                "per_week": round(len(t) / max(nweeks, 1), 1),
                "by_market": by(t, ["market"]), "by_tier": by(t, ["tier"]), "by_modes": by(t, ["modes"]),
                "by_season": by(b, ["season"]), "warned": summarize(t[t["warn"]]) if len(t) else {"bets": 0}}

    acc = []
    for S in sorted(BT["season"].unique()):
        s = BT[BT["season"] == S]
        acc.append({"season": int(S), "games": int(len(s)),
                    "rmse_margin_model": round(rmse(s.result - s.pred_margin), 2),
                    "rmse_margin_anch": round(rmse(s.result - s.anch_margin), 2),
                    "rmse_margin_market": round(rmse(s.result - s.spread_line), 2),
                    "rmse_total_model": round(rmse(s.total - s.pred_total), 2),
                    "rmse_total_anch": round(rmse(s.total - s.anch_total), 2),
                    "rmse_total_market": round(rmse(s.total - s.total_line), 2),
                    "w_margin": round(wts[S][0], 3), "w_total": round(wts[S][1], 3)})
    tb = BT[BT["season"].isin(TEST)]
    gb = []
    for col, r_, line, name in (("pred_margin", "result", "spread_line", "spread"), ("pred_total", "total", "total_line", "total")):
        gap = tb[col] - tb[line]
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 99)):
            d = tb[gap.abs().between(lo, hi, inclusive="left")]
            v = (d[r_] - d[line]) * np.sign(d[col] - d[line])
            v = v[v != 0]
            gb.append({"market": name, "gap": f"{lo}-{hi}" if hi < 99 else f"{lo}+", "games": int(len(d)),
                       "model_side_win_pct": round(float((v > 0).mean()) * 100, 1) if len(v) else None})
    cal = old_bt.get("calibration_spread_pure", [])
    mean_acc = lambda k: round(float(np.mean([a[k] for a in acc if a["season"] in TEST])), 3)  # noqa: E731
    v1 = old_bt if old_bt.get("version") is None else old_bt.get("v1", {})
    backtest = {
        "version": 2, "built": M.utcnow(), "test_seasons": f"{min(TEST)}-{max(TEST)}", "current_season": C.cur,
        "note": "Bets placed at CLOSING lines and odds from nflverse - close to how you bet (just before kickoff).",
        "rules": M.DEFAULT_RULES, "rules_result": block(res),
        "previous_rule_set": ({"name": (old_bt.get("rules") or {}).get("name", "B"),
                               **{k: old_bt["rules_result"][k] for k in ("all", "chosen_2018_21", "check_2022_25", "per_week")}}
                              if old_bt.get("rules_result") and (old_bt.get("rules") or {}).get("name") != M.DEFAULT_RULES["name"]
                              else old_bt.get("previous_rule_set")),
        "previous_rules": old_bt.get("previous_rules") or ({"pure": old_bt["pure"].get("all"), "anchored": old_bt["anchored"].get("all"),
                                                             "label": "v2 with your original thresholds"} if old_bt.get("pure") else None),
        "accuracy": acc, "accuracy_mean": {k: mean_acc(k) for k in ("rmse_margin_model", "rmse_margin_market", "rmse_total_model", "rmse_total_market")},
        "factor_tests": tests, "gap_buckets": gb, "calibration_spread_pure": cal,
        "tuning": sorted(tune_log, key=lambda x: x["score"])[:12],
        "v1": {k: v1.get(k) for k in ("pure", "anchored", "accuracy")} if v1 else {},
        "selected": {"margin": mfeat, "total": tfeat},
        "teasers": teaser_backtest(P[P["season"] >= 2015]),
    }

    # ---------- 6. final fit ----------
    tr = F[F["result"].notna() & (F["season"] >= 2013)]
    w = season_weights(tr["season"].values, C.cur)
    bm = M.fit_linear(tr[mfeat].values, tr["result"].values, w, False)
    bt = M.fit_linear(tr[tfeat].values, tr["total"].values, w, True)
    h = P[P["result"].notna() & (P["season"] < C.cur)]
    xm = (h.pred_margin - h.spread_line).values; ym = (h.result - h.spread_line).values
    xt = (h.pred_total - h.total_line).values; yt = (h.total - h.total_line).values
    wm = float(np.clip((xm * ym).sum() / (xm * xm).sum(), 0, 1))
    wt = float(np.clip((xt * yt).sum() / (xt * xt).sum(), 0, 1))
    hist_all = hist[hist["season"] < C.cur]
    rater = aux["rater"]
    fits = {
        "version": 2, "built": M.utcnow(), "trained_through": int(tr["season"].max()),
        "params": params, "home_eff": aux["home_eff"], "luck": C.luck, "luck_mode": params["luck"],
        "qb": {"half_life_days": rater.hl, "k": rater.k, "cpoe_w": rater.cw, "kc": rater.kc, "prior": rater.prior},
        "elo": {"k": 20, "hfa": 48, "revert": 1 / 3}, "inj": {"min_share": 0.6}, "ref": {"k": 30},
        "margin": {"features": mfeat, "beta": [float(x) for x in bm]},
        "total": {"features": tfeat, "beta": [float(x) for x in bt]},
        "anchor": {"w_margin": wm, "w_total": wt},
        "teaser_leg_rates": {r["edge"]: r.get("win_pct") for r in backtest["teasers"].get("legs_by_edge", [])},
        "resid_sd": {"margin": rmse(h.result - h.pred_margin), "total": rmse(h.total - h.pred_total)},
        "pmf": {"spread_grid": M.SPREAD_GRID.tolist(), "margin_values": [int(M.MARGIN_VALUES[0]), int(M.MARGIN_VALUES[-1])],
                "total_grid": M.TOTAL_GRID.tolist(), "total_values": [int(M.TOTAL_VALUES[0]), int(M.TOTAL_VALUES[-1])],
                "margin": np.round(M.build_margin_pmf(hist_all), 6).tolist(),
                "total": np.round(M.build_total_pmf(hist_all), 6).tolist()},
    }
    with open(fits_path, "w") as f:
        json.dump(fits, f)
    with open(os.path.join(ROOT, "data", "backtest.json"), "w") as f:
        json.dump(backtest, f, indent=1, default=float)
    print(json.dumps({"params": params, "selected": backtest["selected"], "acc": backtest["accuracy_mean"],
                      "rules": {k: backtest["rules_result"][k] for k in ("all", "chosen_2018_21", "check_2022_25", "per_week", "by_market", "by_modes")},
                      "teasers": backtest["teasers"]},
                     indent=1, default=float))
    print(f"Done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
