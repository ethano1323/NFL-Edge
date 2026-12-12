"""One-time / offseason fit + walk-forward backtest.

Run locally or from the workflow ("Run workflow" -> refit = true). Takes ~10-20 minutes.
Writes:
  data/fits_static.json  coefficients, rating hyperparameters, outcome distributions
  data/backtest.json     out-of-sample results 2018-2025 (+ current season to date)
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import nflmodel as M  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIRST = 2012          # first pbp season (prior only)
TUNE = range(2013, 2018)
TEST = range(2018, 2026)


def week_asof(g: pd.DataFrame) -> pd.Series:
    return g.groupby(["season", "week"])["gameday"].transform("min")


def compute_features(games, tgp, qbg, rater, teams, params, home_eff, seasons, with_qb=True):
    idx = {t: i for i, t in enumerate(teams)}
    rows = []
    prior = None
    league_hist = games.dropna(subset=["total"]).sort_values("gameday")
    for season in seasons:
        sr = M.SeasonRater(tgp, season, teams, params, prior, home_eff)
        gs = games[games["season"] == season].copy()
        gs["asof"] = week_asof(gs)
        qb_season = qbg[qbg["season"] == season]
        qb_prev = qbg[qbg["season"] == season - 1]
        for (wk, asof), grp in gs.groupby(["week", "asof"]):
            rt = sr.ratings(asof, int(wk))
            lh = league_hist[league_hist["gameday"] < asof].tail(256)
            league = float(lh["total"].mean()) if len(lh) else 44.0
            base = {}
            for _, g in grp.iterrows():
                if with_qb:
                    for side in ("home", "away"):
                        t = g[f"{side}_team"]
                        if t not in base:
                            base[t] = M.qb_baseline(rt, t, qb_season, qb_prev, rater, asof)
                    qh = rater.rating(g.get("home_qb_id"), asof)[0]
                    qa = rater.rating(g.get("away_qb_id"), asof)[0]
                    bh, ba = base[g["home_team"]], base[g["away_team"]]
                else:
                    qh = qa = bh = ba = 0.0
                f = M.game_features(g, rt, idx, qh, qa, bh, ba, league)
                f.update({"game_id": g["game_id"], "season": season, "week": int(wk),
                          "game_type": g["game_type"], "result": g["result"], "total": g["total"],
                          "spread_line": g["spread_line"], "total_line": g["total_line"],
                          "home_moneyline": g["home_moneyline"], "away_moneyline": g["away_moneyline"],
                          "home_spread_odds": g["home_spread_odds"], "away_spread_odds": g["away_spread_odds"],
                          "over_odds": g["over_odds"], "under_odds": g["under_odds"],
                          "home_team": g["home_team"], "away_team": g["away_team"],
                          "n_games_h": rt["n_games"][idx[g["home_team"]]],
                          "n_games_a": rt["n_games"][idx[g["away_team"]]]})
                rows.append(f)
        # final ratings of the season become next season's prior
        end = gs["gameday"].max() + pd.Timedelta(days=1)
        prior = M.final_prior(sr.ratings(end, 30))
    return pd.DataFrame(rows), prior


def quick_score(F: pd.DataFrame) -> float:
    d = F[F["season"].isin(TUNE) & F["result"].notna()]
    Xm = d[["f_hfa", "f_epa_diff"]].values
    bm = M.fit_linear(Xm, d["result"].values, np.ones(len(d)), False)
    rm = d["result"].values - M.predict_linear(bm, Xm, False)
    Xt = d[["f_epa_sum", "f_pace"]].values
    bt = M.fit_linear(Xt, d["total"].values, np.ones(len(d)), True)
    rt_ = d["total"].values - M.predict_linear(bt, Xt, True)
    return float(np.mean(rm ** 2) / 13.5 ** 2 + np.mean(rt_ ** 2) / 13.5 ** 2)


def season_weights(seasons: np.ndarray, test_season: int, hl: float = 4.0) -> np.ndarray:
    return 0.5 ** ((test_season - seasons) / hl)


def walk_forward(F: pd.DataFrame, mfeat: list, tfeat: list, test_seasons) -> pd.DataFrame:
    out = []
    for S in test_seasons:
        tr = F[(F["season"] < S) & F["result"].notna() & (F["season"] >= 2013)]
        te = F[F["season"] == S].copy()
        w = season_weights(tr["season"].values, S)
        bm = M.fit_linear(tr[mfeat].values, tr["result"].values, w, False)
        bt = M.fit_linear(tr[tfeat].values, tr["total"].values, w, True)
        te["pred_margin"] = M.predict_linear(bm, te[mfeat].values, False)
        te["pred_total"] = M.predict_linear(bt, te[tfeat].values, True)
        out.append(te)
    return pd.concat(out)


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def simulate(P: pd.DataFrame, mpmf, tpmf, mode_col_m, mode_col_t, mode, rules=M.DEFAULT_RULES):
    """Bet every qualifying side at CLOSING lines/odds (hardest test). Returns bet rows."""
    bets = []
    for _, g in P.iterrows():
        if pd.isna(g["result"]) or pd.isna(g["spread_line"]):
            continue
        mu, mt = g[mode_col_m], g[mode_col_t]
        offers = []
        hs = -g["spread_line"]
        offers.append(("spread", "home", hs, g["home_spread_odds"] if pd.notna(g["home_spread_odds"]) else -110, mu + hs))
        offers.append(("spread", "away", -hs, g["away_spread_odds"] if pd.notna(g["away_spread_odds"]) else -110, -mu - hs))
        if pd.notna(g["total_line"]):
            offers.append(("total", "over", g["total_line"], g["over_odds"] if pd.notna(g["over_odds"]) else -110, mt - g["total_line"]))
            offers.append(("total", "under", g["total_line"], g["under_odds"] if pd.notna(g["under_odds"]) else -110, g["total_line"] - mt))
        if pd.notna(g["home_moneyline"]) and pd.notna(g["away_moneyline"]):
            offers.append(("ml", "home", 0.0, g["home_moneyline"], mu + hs))
            offers.append(("ml", "away", 0.0, g["away_moneyline"], -mu - hs))
        for mk, side, pt, price, gap in offers:
            pw, pp = M.side_probs(mk, side, pt, mu, mt, mpmf, tpmf)
            e = M.ev(pw, pp, price)
            t = M.tier(mode, mk, None if mk == "ml" else gap, e, spread_gap=gap, rules=rules)
            if t == 0:
                continue
            # grade
            if mk in ("spread", "ml"):
                m = g["result"] if side == "home" else -g["result"]
                v = m + (pt if mk == "spread" else 0)
            else:
                v = (g["total"] - pt) if side == "over" else (pt - g["total"])
            units = rules["units"][t - 1]
            res = 1 if v > 0 else (0 if v == 0 else -1)
            pl = units * (M.am_to_dec(price) - 1) if res == 1 else (0.0 if res == 0 else -units)
            warn = mk != "ml" and gap > rules["warn"].get(mk, 99)
            bets.append({"season": g["season"], "week": g["week"], "game_id": g["game_id"], "market": mk,
                         "side": side, "gap": gap, "ev": e, "p": pw, "tier": t, "units": units,
                         "res": res, "pl": pl, "warn": warn})
    return pd.DataFrame(bets)


def summarize(b: pd.DataFrame) -> dict:
    if not len(b):
        return {"bets": 0}
    dec = b[b["res"] != 0]
    return {"bets": int(len(b)), "wins": int((b.res == 1).sum()), "losses": int((b.res == -1).sum()),
            "pushes": int((b.res == 0).sum()),
            "win_pct": round(float((dec.res == 1).mean()) * 100, 1) if len(dec) else None,
            "units_risked": round(float(b.units.sum()), 1), "units_pl": round(float(b.pl.sum()), 1),
            "roi_pct": round(float(b.pl.sum() / b.units.sum()) * 100, 1),
            "avg_ev_pct": round(float(b.ev.mean()) * 100, 1),
            "exp_win_pct": round(float(b.p.mean()) * 100, 1)}


def main():
    t0 = time.time()
    games = M.load_games(max_age_h=12)
    cur_season = int(games.loc[games["result"].isna() & (games["game_type"] == "REG"), "season"].min()
                     if games["result"].isna().any() else games["season"].max())
    seasons = list(range(FIRST, cur_season + 1))
    games = games[games["season"].isin(seasons)].copy()
    pbps = [M.load_pbp(s, max_age_h=None if s < cur_season else 12) for s in seasons]
    pbp = pd.concat(pbps, ignore_index=True)
    tg = M.team_game_stats(pbp)
    qbg = M.qb_game_stats(pbp)
    del pbp, pbps
    tgp = M.prep_team_games(tg)
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    home_eff = M.estimate_home_eff(tgp[tgp["season"] < 2018])
    rater = M.QBRater(qbg)
    print(f"Loaded in {time.time()-t0:.0f}s. QB prior p0={rater.p0:.3f}, home_eff={home_eff}")

    # ---------- 1. tune rating hyperparameters on 2013-2017 only ----------
    grid = {"half_life_wk": [5, 10, 25], "lam": [150, 400, 1000], "k0": [400, 1200, 3000], "r": [0.6, 0.85]}
    old = os.path.join(ROOT, "data", "fits_static.json")
    if "--no-tune" in sys.argv and os.path.exists(old):
        grid = {k: [v] for k, v in json.load(open(old))["params"].items()}
    best = None
    tune_games = games[games["season"] <= max(TUNE)]
    scores = []
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        F, _ = compute_features(tune_games, tgp, qbg, rater, teams, params, home_eff,
                                range(FIRST, max(TUNE) + 1), with_qb=False)
        sc = quick_score(F)
        scores.append({**params, "score": round(sc, 5)})
        if best is None or sc < best[0]:
            best = (sc, params)
        print(params, round(sc, 5), f"{time.time()-t0:.0f}s")
    params = best[1]
    print("BEST", params)

    # ---------- 2. features for every game 2012-current with the tuned params ----------
    F, last_prior = compute_features(games, tgp, qbg, rater, teams, params, home_eff, seasons, with_qb=True)
    F.to_parquet(os.path.join(M.CACHE, "features.parquet"))
    print(f"Features: {len(F)} games, {time.time()-t0:.0f}s")

    # ---------- 3. factor tests (out-of-sample 2018-2025) ----------
    tests = []
    base_m, base_t = M.MARGIN_BASE, M.TOTAL_BASE
    P0 = walk_forward(F, base_m, base_t, TEST)
    P0 = P0[P0["result"].notna()]
    r0m, r0t = rmse(P0.result - P0.pred_margin), rmse(P0.total - P0.pred_total)
    tests.append({"factor": "Base (EPA + HFA)", "target": "both", "rmse_margin": round(r0m, 3), "rmse_total": round(r0t, 3)})
    keep_m, keep_t = [], []
    for f in M.MARGIN_OPTIONAL:
        P = walk_forward(F, base_m + [f], base_t, TEST); P = P[P["result"].notna()]
        d = rmse(P.result - P.pred_margin) - r0m
        tests.append({"factor": f, "target": "margin", "delta_rmse": round(d, 4)})
        if d < 0:
            keep_m.append(f)
    for f in M.TOTAL_OPTIONAL:
        P = walk_forward(F, base_m, base_t + [f], TEST); P = P[P["result"].notna()]
        d = rmse(P.total - P.pred_total) - r0t
        tests.append({"factor": f, "target": "total", "delta_rmse": round(d, 4)})
        if d < 0:
            keep_t.append(f)
    # HFA check: margin model without the HFA term
    P = walk_forward(F, ["f_epa_diff"], base_t, TEST); P = P[P["result"].notna()]
    tests.append({"factor": "f_hfa", "target": "margin", "delta_rmse": round(r0m - rmse(P.result - P.pred_margin), 4),
                  "note": "removing it changes RMSE by -delta"})
    mfeat, tfeat = base_m + keep_m, base_t + keep_t
    print("Kept margin:", mfeat, "total:", tfeat)

    # ---------- 4. final walk-forward with selected features (2015-current) ----------
    P = walk_forward(F, mfeat, tfeat, range(2015, cur_season + 1))
    # market-anchored weight, fitted only on earlier seasons' OOS predictions
    P["anch_margin"] = np.nan
    P["anch_total"] = np.nan
    wts = {}
    for S in range(2018, cur_season + 1):
        h = P[(P["season"] < S) & P["result"].notna()]
        xm = (h.pred_margin - h.spread_line).values; ym = (h.result - h.spread_line).values
        xt = (h.pred_total - h.total_line).values; yt = (h.total - h.total_line).values
        wm = float(np.clip((xm * ym).sum() / (xm * xm).sum(), 0, 1))
        wt = float(np.clip((xt * yt).sum() / (xt * xt).sum(), 0, 1))
        wts[S] = (wm, wt)
        m = P["season"] == S
        P.loc[m, "anch_margin"] = P.loc[m, "spread_line"] + wm * (P.loc[m, "pred_margin"] - P.loc[m, "spread_line"])
        P.loc[m, "anch_total"] = P.loc[m, "total_line"] + wt * (P.loc[m, "pred_total"] - P.loc[m, "total_line"])

    # ---------- 5. distributions (built only from seasons before the test season for the backtest) ----------
    hist = M.load_games(max_age_h=12)
    hist = hist[(hist["season"] >= 2006)]
    BT = P[P["season"].isin(list(TEST) + [cur_season]) & P["result"].notna()].copy()
    bets_pure, bets_anch = [], []
    for S in sorted(BT["season"].unique()):
        hh = hist[hist["season"] < S]
        mp, tp = M.build_margin_pmf(hh), M.build_total_pmf(hh)
        sub = BT[BT["season"] == S]
        bets_pure.append(simulate(sub, mp, tp, "pred_margin", "pred_total", "pure"))
        bets_anch.append(simulate(sub, mp, tp, "anch_margin", "anch_total", "anchored"))
    bp = pd.concat(bets_pure); ba = pd.concat(bets_anch)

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

    def by(b, keys):
        return [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **summarize(x)} for k, x in b.groupby(keys)]

    test_only = lambda b: b[b["season"].isin(list(TEST))]  # noqa: E731
    backtest = {
        "built": M.utcnow(), "test_seasons": f"{min(TEST)}-{max(TEST)}", "current_season": cur_season,
        "note": "Bets placed at CLOSING lines and odds from nflverse (hardest test). Live bets are made earlier in the week at the best available price.",
        "accuracy": acc, "factor_tests": tests,
        "pure": {"all": summarize(test_only(bp)), "by_market": by(test_only(bp), ["market"]),
                 "by_tier": by(test_only(bp), ["tier"]), "by_season": by(bp, ["season"]),
                 "warned": summarize(test_only(bp)[test_only(bp)["warn"]]),
                 "not_warned": summarize(test_only(bp)[~test_only(bp)["warn"]])},
        "anchored": {"all": summarize(test_only(ba)), "by_market": by(test_only(ba), ["market"]),
                     "by_tier": by(test_only(ba), ["tier"]), "by_season": by(ba, ["season"])},
        "tuning": sorted(scores, key=lambda x: x["score"])[:10],
    }
    nweeks = BT[BT["season"].isin(list(TEST))].groupby(["season", "week"]).ngroups
    backtest["pure"]["per_week"] = round(len(test_only(bp)) / nweeks, 1)
    backtest["anchored"]["per_week"] = round(len(test_only(ba)) / nweeks, 1)
    gb = []
    tb = BT[BT["season"].isin(list(TEST))]
    for col, res, line, name in (("pred_margin", "result", "spread_line", "spread"), ("pred_total", "total", "total_line", "total")):
        gap = tb[col] - tb[line]
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 99)):
            d = tb[gap.abs().between(lo, hi, inclusive="left")]
            gg = (d[col] - d[line])
            v = (d[res] - d[line]) * np.sign(gg)
            v = v[v != 0]
            gb.append({"market": name, "gap": f"{lo}-{hi}" if hi < 99 else f"{lo}+", "games": int(len(d)),
                       "model_side_win_pct": round(float((v > 0).mean()) * 100, 1) if len(v) else None})
    backtest["gap_buckets"] = gb
    # calibration of the pure model's spread probabilities
    sp = test_only(bp)[test_only(bp)["market"] == "spread"]
    if len(sp):
        sp = sp[sp.res != 0]
        bins = pd.cut(sp["p"], [0.5, 0.55, 0.6, 0.65, 0.7, 1.0])
        backtest["calibration_spread_pure"] = [
            {"bucket": str(k), "bets": int(len(x)), "model_p": round(float(x.p.mean()) * 100, 1),
             "actual": round(float((x.res == 1).mean()) * 100, 1)} for k, x in sp.groupby(bins, observed=True)]

    # ---------- 6. final fit on everything up to the current season ----------
    tr = F[(F["result"].notna()) & (F["season"] >= 2013)]
    w = season_weights(tr["season"].values, cur_season + (0 if (F["season"] == cur_season).any() else 1))
    bm = M.fit_linear(tr[mfeat].values, tr["result"].values, w, False)
    bt = M.fit_linear(tr[tfeat].values, tr["total"].values, w, True)
    h = P[P["result"].notna() & (P["season"] < cur_season)]
    xm = (h.pred_margin - h.spread_line).values; ym = (h.result - h.spread_line).values
    xt = (h.pred_total - h.total_line).values; yt = (h.total - h.total_line).values
    wm = float(np.clip((xm * ym).sum() / (xm * xm).sum(), 0, 1))
    wt = float(np.clip((xt * yt).sum() / (xt * xt).sum(), 0, 1))
    hist_all = hist[hist["season"] < cur_season]
    fits = {
        "built": M.utcnow(), "trained_through": int(tr["season"].max()),
        "params": params, "home_eff": home_eff, "qb": {"half_life_days": rater.hl, "k": rater.k, "p0": rater.p0},
        "margin": {"features": mfeat, "beta": [float(x) for x in bm]},
        "total": {"features": tfeat, "beta": [float(x) for x in bt]},
        "anchor": {"w_margin": wm, "w_total": wt},
        "resid_sd": {"margin": rmse(h.result - h.pred_margin), "total": rmse(h.total - h.pred_total)},
        "pmf": {"spread_grid": M.SPREAD_GRID.tolist(), "margin_values": [int(M.MARGIN_VALUES[0]), int(M.MARGIN_VALUES[-1])],
                "total_grid": M.TOTAL_GRID.tolist(), "total_values": [int(M.TOTAL_VALUES[0]), int(M.TOTAL_VALUES[-1])],
                "margin": np.round(M.build_margin_pmf(hist_all), 6).tolist(),
                "total": np.round(M.build_total_pmf(hist_all), 6).tolist()},
    }
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "fits_static.json"), "w") as f:
        json.dump(fits, f)
    with open(os.path.join(ROOT, "data", "backtest.json"), "w") as f:
        json.dump(backtest, f, indent=1, default=float)
    print(json.dumps({k: backtest[k] for k in ("pure", "anchored")}, indent=1, default=float)[:4000])
    print(f"Done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
