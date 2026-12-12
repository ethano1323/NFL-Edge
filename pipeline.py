"""Rating -> QB -> feature pipeline shared by fit_model.py and build_data.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

import nflmodel as M


def ratings_by_week(tgp, games, seasons, teams, params, home_eff, prior0=None):
    """Ratings as of the first game day of every week. Returns {(season, week): (asof, rt)}, last prior."""
    rts, prior = {}, prior0
    for season in seasons:
        sr = M.SeasonRater(tgp, season, teams, params, prior, home_eff)
        gs = games[games["season"] == season]
        if not len(gs):
            continue
        for wk, asof in gs.groupby("week")["gameday"].min().items():
            rts[(season, int(wk))] = (asof, sr.ratings(asof, int(wk)))
        played = gs[gs["result"].notna()]
        if len(played):
            prior = M.final_prior(sr.ratings(played["gameday"].max() + pd.Timedelta(days=1), 30))
    return rts, prior


def adjust_qb(qbg, rts, idx, games):
    """Opponent-adjust each QB game: EPA - dropbacks x opponent pass-defense rating at that time."""
    wk = games[["game_id", "season", "week"]].rename(columns={"season": "g_season", "week": "g_week"})
    q = qbg.merge(wk, on="game_id", how="left")
    dp = np.zeros(len(q))
    for (s, w), grp in q.groupby(["g_season", "g_week"]).groups.items():
        r = rts.get((int(s), int(w)))
        if r is None:
            continue
        D = r[1]["pass"]["D"]
        dp[np.asarray(grp)] = [D[idx[t]] if t in idx else 0.0 for t in q.loc[grp, "defteam"]]
    q["epa"] = q["epa"] - q["db"] * dp
    return q.drop(columns=["g_season", "g_week"])


def league_level(games, asof):
    lh = games[games["total"].notna() & (games["gameday"] < asof)].sort_values("gameday").tail(256)
    return float(lh["total"].mean()) if len(lh) else 44.0


def extras_lookup(elo_df, ref_df, inj_df, weather):
    elo = elo_df.set_index("game_id")[["elo_h", "elo_a"]].to_dict("index") if elo_df is not None else {}
    ref = ref_df.set_index("game_id")["ref_tot"].to_dict() if ref_df is not None else {}
    inj = {}
    if inj_df is not None and len(inj_df):
        for r in inj_df.itertuples(index=False):
            inj[(r.game_id, r.team)] = {g: getattr(r, g) for g in M.OFF_GROUPS + M.DEF_GROUPS}

    def get(g):
        e = elo.get(g["game_id"], {})
        return {"elo_h": e.get("elo_h", 1505), "elo_a": e.get("elo_a", 1505),
                "ref_tot": ref.get(g["game_id"], 0.0),
                "precip": (weather or {}).get(g["game_id"]),
                "inj_h": inj.get((g["game_id"], g["home_team"]), {}),
                "inj_a": inj.get((g["game_id"], g["away_team"]), {})}
    return get


def features_for_games(games, rts, qbg_adj, rater, teams, extras, seasons, all_games=None):
    """Pre-game features for every game in `seasons` (uses ratings as of that week)."""
    idx = {t: i for i, t in enumerate(teams)}
    all_games = games if all_games is None else all_games
    rows = []
    for season in seasons:
        gs = games[games["season"] == season]
        qs, qp = qbg_adj[qbg_adj["season"] == season], qbg_adj[qbg_adj["season"] == season - 1]
        for wk, grp in gs.groupby("week"):
            if (season, int(wk)) not in rts:
                continue
            asof, rt = rts[(season, int(wk))]
            league = league_level(all_games, asof)
            base = {}
            for _, g in grp.iterrows():
                for t in (g["home_team"], g["away_team"]):
                    if t not in base:
                        base[t] = M.qb_baseline(rt, t, qs, qp, rater, asof)
                qh = rater.rating(g.get("home_qb_id"), asof)[0]
                qa = rater.rating(g.get("away_qb_id"), asof)[0]
                f = M.game_features(g, rt, idx, qh, qa, base[g["home_team"]], base[g["away_team"]], league, extras(g))
                f.update({k: g[k] for k in ("game_id", "game_type", "result", "total", "spread_line", "total_line",
                                            "home_moneyline", "away_moneyline", "home_spread_odds",
                                            "away_spread_odds", "over_odds", "under_odds", "home_team", "away_team")})
                f.update({"season": season, "week": int(wk)})
                rows.append(f)
    return pd.DataFrame(rows)
