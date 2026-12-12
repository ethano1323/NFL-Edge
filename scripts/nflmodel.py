"""Shared model code for the NFL game edge model.

Used by:
  scripts/fit_model.py   (one-time / offseason: tune, backtest, fit coefficients)
  scripts/build_data.py  (scheduled: current ratings, projections, odds, edges, alerts)

All data is free: nflverse (play-by-play, schedules with closing lines, injuries, rosters).
"""
from __future__ import annotations

import io
import math
import os
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
CACHE = os.environ.get("NFL_CACHE", os.path.join(os.path.dirname(__file__), "..", ".cache"))

PBP_COLS = [
    "game_id", "season", "week", "season_type", "game_date", "posteam", "defteam",
    "home_team", "away_team", "pass", "rush", "epa", "wp", "qb_dropback", "qb_epa",
    "passer_id", "passer_player_name", "pass_oe", "down", "play_type",
]

# Team time zones (UTC offset in standard time, used only for travel direction/size)
TEAM_TZ = {
    "ARI": -7, "ATL": -5, "BAL": -5, "BUF": -5, "CAR": -5, "CHI": -6, "CIN": -5, "CLE": -5,
    "DAL": -6, "DEN": -7, "DET": -5, "GB": -6, "HOU": -6, "IND": -5, "JAX": -5, "KC": -6,
    "LA": -8, "LAC": -8, "LV": -8, "MIA": -5, "MIN": -6, "NE": -5, "NO": -6, "NYG": -5,
    "NYJ": -5, "PHI": -5, "PIT": -5, "SEA": -8, "SF": -8, "TB": -5, "TEN": -6, "WAS": -5,
}
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}

# Stadium coordinates for the kickoff weather forecast (outdoor / retractable only).
STADIUMS = {
    "ATL97": (33.7554, -84.4008, "retractable"), "BAL00": (39.2780, -76.6227, "outdoors"),
    "BOS00": (42.0909, -71.2643, "outdoors"), "BUF00": (42.7738, -78.7870, "outdoors"),
    "BUF01": (42.7738, -78.7870, "outdoors"),
    "CAR00": (35.2258, -80.8528, "outdoors"), "CHI98": (41.8623, -87.6167, "outdoors"),
    "CIN00": (39.0955, -84.5161, "outdoors"), "CLE00": (41.5061, -81.6995, "outdoors"),
    "DAL00": (32.7473, -97.0945, "retractable"), "DEN00": (39.7439, -105.0201, "outdoors"),
    "DET00": (42.3400, -83.0456, "dome"), "GNB00": (44.5013, -88.0622, "outdoors"),
    "HOU00": (29.6847, -95.4107, "retractable"), "IND00": (39.7601, -86.1639, "retractable"),
    "JAX00": (30.3239, -81.6373, "outdoors"), "KAN00": (39.0489, -94.4839, "outdoors"),
    "LAX01": (33.9535, -118.3392, "dome"), "MIA00": (25.9580, -80.2389, "outdoors"),
    "MIN01": (44.9737, -93.2577, "dome"), "NAS00": (36.1665, -86.7713, "outdoors"),
    "NOR00": (29.9511, -90.0812, "dome"), "NYC01": (40.8135, -74.0745, "outdoors"),
    "PHI00": (39.9008, -75.1675, "outdoors"), "PHO00": (33.5276, -112.2626, "retractable"),
    "PIT00": (40.4468, -80.0158, "outdoors"), "SEA00": (47.5952, -122.3316, "outdoors"),
    "SFO01": (37.4030, -121.9700, "outdoors"), "TAM00": (27.9759, -82.5033, "outdoors"),
    "VEG00": (36.0909, -115.1833, "dome"), "WAS00": (38.9076, -76.8645, "outdoors"),
}


# --------------------------------------------------------------------------------------
# Download helpers
# --------------------------------------------------------------------------------------
def _get(url: str, dest: str, max_age_h: float | None = None, tries: int = 3) -> str:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        if max_age_h is None or (time.time() - os.path.getmtime(dest)) / 3600 < max_age_h:
            return dest
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nfl-edge-model"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            with open(dest, "wb") as f:
                f.write(data)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    if os.path.exists(dest):
        print(f"WARN: download failed ({last}); using cached {dest}")
        return dest
    raise RuntimeError(f"Download failed: {url}: {last}")


def load_games(max_age_h: float = 2) -> pd.DataFrame:
    path = _get(GAMES_URL, os.path.join(CACHE, "games.csv"), max_age_h)
    g = pd.read_csv(path, low_memory=False)
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(TEAM_FIX)
    g["gameday"] = pd.to_datetime(g["gameday"])
    return g


def load_pbp(season: int, max_age_h: float | None = None) -> pd.DataFrame:
    path = _get(f"{NFLVERSE}/pbp/play_by_play_{season}.parquet",
                os.path.join(CACHE, f"pbp_{season}.parquet"), max_age_h)
    p = pd.read_parquet(path, columns=PBP_COLS)
    for c in ("posteam", "defteam", "home_team", "away_team"):
        p[c] = p[c].replace(TEAM_FIX)
    return p


def load_optional(kind: str, season: int, max_age_h: float = 2) -> pd.DataFrame | None:
    url = {
        "injuries": f"{NFLVERSE}/injuries/injuries_{season}.parquet",
        "rosters": f"{NFLVERSE}/weekly_rosters/roster_weekly_{season}.parquet",
    }[kind]
    try:
        path = _get(url, os.path.join(CACHE, f"{kind}_{season}.parquet"), max_age_h)
        d = pd.read_parquet(path)
        if "team" in d:
            d["team"] = d["team"].replace(TEAM_FIX)
        return d
    except Exception as e:  # noqa: BLE001
        print(f"WARN: {kind} {season} unavailable: {e}")
        return None


# --------------------------------------------------------------------------------------
# Per team-game and per QB-game aggregates
# --------------------------------------------------------------------------------------
def team_game_stats(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, offense). Filtered = win probability 10-90% (no garbage time)."""
    p = pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & pbp["epa"].notna() & pbp["posteam"].notna()].copy()
    p["is_pass"] = (p["pass"] == 1).astype(int)
    p["filt"] = p["wp"].between(0.10, 0.90).astype(int)
    p["ep_f"] = p["epa"] * p["filt"]
    p["pass_f"] = p["is_pass"] * p["filt"]
    p["rush_f"] = (1 - p["is_pass"]) * p["filt"]
    p["epa_pass_f"] = p["ep_f"] * p["is_pass"]
    p["epa_rush_f"] = p["ep_f"] * (1 - p["is_pass"])
    p["neutral"] = (p["wp"].between(0.20, 0.80) & p["down"].isin([1, 2, 3])).astype(int)
    p["proe_n"] = p["pass_oe"].fillna(0) * p["neutral"] * p["pass_oe"].notna()
    p["proe_cnt"] = p["neutral"] * p["pass_oe"].notna()
    agg = p.groupby(["game_id", "season", "week", "season_type", "posteam", "defteam"], as_index=False).agg(
        plays=("epa", "size"), epa_sum=("epa", "sum"),
        n_pass_f=("pass_f", "sum"), n_rush_f=("rush_f", "sum"),
        epa_pass_f=("epa_pass_f", "sum"), epa_rush_f=("epa_rush_f", "sum"),
        proe_sum=("proe_n", "sum"), proe_cnt=("proe_cnt", "sum"),
        home_team=("home_team", "first"), game_date=("game_date", "first"),
    )
    agg["game_date"] = pd.to_datetime(agg["game_date"])
    return agg


def qb_game_stats(pbp: pd.DataFrame) -> pd.DataFrame:
    d = pbp[(pbp["qb_dropback"] == 1) & pbp["qb_epa"].notna() & pbp["passer_id"].notna()]
    agg = d.groupby(["game_id", "season", "posteam", "passer_id"], as_index=False).agg(
        db=("qb_epa", "size"), epa=("qb_epa", "sum"), name=("passer_player_name", "first"),
        game_date=("game_date", "first"))
    agg["game_date"] = pd.to_datetime(agg["game_date"])
    return agg


# --------------------------------------------------------------------------------------
# QB ratings: decayed EPA per dropback, shrunk to a below-average prior
# --------------------------------------------------------------------------------------
class QBRater:
    def __init__(self, qbg: pd.DataFrame, half_life_days: float = 365, k: float = 300, p0: float | None = None):
        self.q = qbg.sort_values("game_date").reset_index(drop=True)
        self.hl = half_life_days
        self.k = k
        if p0 is None:
            # Typical EPA/dropback of QBs with little history = backups/rookies
            q = self.q.copy()
            q["cum_db"] = q.groupby("passer_id")["db"].cumsum() - q["db"]
            first_season = q["season"].min()
            early = q[(q["cum_db"] < 200) & (q["season"] >= first_season + 2)]
            p0 = float(early["epa"].sum() / max(early["db"].sum(), 1))
        self.p0 = p0
        self.names = self.q.groupby("passer_id")["name"].last().to_dict()
        self.by_qb = {pid: (g["game_date"].values, g["db"].values.astype(float), g["epa"].values.astype(float))
                      for pid, g in self.q.groupby("passer_id")}

    def rating(self, pid, asof) -> tuple[float, float]:
        """(rating EPA/dropback, effective dropbacks) using games strictly before `asof`."""
        if pid is None or (isinstance(pid, float) and math.isnan(pid)) or pid not in self.by_qb:
            return self.p0, 0.0
        dates, db, ep = self.by_qb[pid]
        asof = np.datetime64(pd.Timestamp(asof))
        m = dates < asof
        if not m.any():
            return self.p0, 0.0
        age = (asof - dates[m]) / np.timedelta64(1, "D")
        w = 0.5 ** (age / self.hl)
        n = float((w * db[m]).sum())
        return float(((w * ep[m]).sum() + self.k * self.p0) / (n + self.k)), n


# --------------------------------------------------------------------------------------
# Opponent-adjusted team ratings (weighted ridge, prior fades to zero by week 9)
# --------------------------------------------------------------------------------------
STATS = {
    # name: (value column, weight column, scale for penalties: plays-equivalent per obs-weight unit)
    "pass": ("pass_epa", "n_pass_f", 1.0),
    "rush": ("rush_epa", "n_rush_f", 1.0),
    "prate": ("pass_rate", "n_f", 1.0),
    "plays": ("plays", "one", 60.0),
    "proe": ("proe", "proe_cnt", 1.0),
}


def prior_weight(week: int, k0: float) -> float:
    """Plays-equivalent weight on last season. Linear fade, zero from week 9 on (user rule)."""
    if week >= 9:
        return 0.0
    return k0 * (9 - week) / 8.0


def _ridge(teams, off, dfn, y, w, home, lam, k, prior_o, prior_d, prior_mu, h_fixed):
    """Solve y ~ mu + h_fixed*home + O[off] + D[def] with penalties.
    lam: shrink toward 0 (always, current-season-only regularization)
    k:   pull toward last season's (regressed) rating
    """
    T = len(teams)
    nP = 1 + 2 * T
    A = np.zeros((nP, nP))
    b = np.zeros(nP)
    if len(y):
        X_idx_o = 1 + off
        X_idx_d = 1 + T + dfn
        yy = y - h_fixed * home
        # normal equations, built sparsely
        np.add.at(A, (0, 0), w.sum())
        np.add.at(A, (0, X_idx_o), w)
        np.add.at(A, (0, X_idx_d), w)
        np.add.at(A, (X_idx_o, 0), w)
        np.add.at(A, (X_idx_d, 0), w)
        np.add.at(A, (X_idx_o, X_idx_o), w)
        np.add.at(A, (X_idx_d, X_idx_d), w)
        np.add.at(A, (X_idx_o, X_idx_d), w)
        np.add.at(A, (X_idx_d, X_idx_o), w)
        b[0] += (w * yy).sum()
        np.add.at(b, X_idx_o, w * yy)
        np.add.at(b, X_idx_d, w * yy)
    # mu: weak pull toward prior mean (only matters with no data)
    kmu = 50.0
    A[0, 0] += kmu
    b[0] += kmu * prior_mu
    for i in range(T):
        for j, pr in ((1 + i, prior_o[i]), (1 + T + i, prior_d[i])):
            A[j, j] += lam + k
            b[j] += k * pr
    sol = np.linalg.solve(A, b)
    return sol[0], sol[1:1 + T], sol[1 + T:]


def prep_team_games(tg: pd.DataFrame) -> pd.DataFrame:
    t = tg.copy()
    t["pass_epa"] = t["epa_pass_f"] / t["n_pass_f"].clip(lower=1)
    t["rush_epa"] = t["epa_rush_f"] / t["n_rush_f"].clip(lower=1)
    t["n_f"] = t["n_pass_f"] + t["n_rush_f"]
    t["pass_rate"] = t["n_pass_f"] / t["n_f"].clip(lower=1)
    t["proe"] = t["proe_sum"] / t["proe_cnt"].clip(lower=1)
    t["one"] = 1.0
    t["is_home"] = (t["posteam"] == t["home_team"]).astype(float)
    return t


class SeasonRater:
    """Computes ratings for one season as of any date, given last season's final ratings as prior."""

    def __init__(self, tgp: pd.DataFrame, season: int, teams: list[str], params: dict,
                 prior: dict | None, home_eff: dict):
        self.t = tgp[(tgp["season"] == season)].sort_values("game_date")
        self.teams = teams
        self.idx = {t: i for i, t in enumerate(teams)}
        self.p = params
        self.prior = prior
        self.home_eff = home_eff

    def ratings(self, asof, week: int) -> dict:
        d = self.t[self.t["game_date"] < pd.Timestamp(asof)]
        T = len(self.teams)
        off = d["posteam"].map(self.idx).values.astype(int)
        dfn = d["defteam"].map(self.idx).values.astype(int)
        age_w = ((pd.Timestamp(asof) - d["game_date"]).dt.days.values / 7.0)
        decay = 0.5 ** (age_w / self.p["half_life_wk"])
        out = {"n_games": d.groupby("posteam").size().reindex(self.teams).fillna(0).values}
        kw = prior_weight(week, self.p["k0"]) if self.prior is not None else 0.0
        for s, (col, wcol, scale) in STATS.items():
            y = d[col].values.astype(float)
            w = d[wcol].values.astype(float) * decay
            if self.prior is not None:
                po = np.array(self.prior[s]["O"]) * self.p["r"]
                pdn = np.array(self.prior[s]["D"]) * self.p["r"]
                pmu = self.prior[s]["mu"]
            else:
                po = np.zeros(T); pdn = np.zeros(T)
                pmu = float(np.average(y, weights=w)) if len(y) else 0.0
            lam = self.p["lam"] / scale
            k = kw / scale
            mu, O, D = _ridge(self.teams, off, dfn, y, w, d["is_home"].values, lam, k, po, pdn, pmu,
                              self.home_eff.get(s, 0.0))
            out[s] = {"mu": float(mu), "O": O, "D": D}
        # QB mix underlying the passing rating (for the QB adjustment)
        out["_pass_w"] = (d[["game_id", "posteam"]].assign(w=(d["n_pass_f"].values * decay)))
        out["_prior_k_pass"] = kw * self.p["r"]
        return out


def final_prior(rt: dict) -> dict:
    return {s: {"mu": rt[s]["mu"], "O": list(map(float, rt[s]["O"])), "D": list(map(float, rt[s]["D"]))}
            for s in STATS}


def estimate_home_eff(tgp: pd.DataFrame) -> dict:
    """Average home-minus-away per-play difference /2 for each stat (fixed term in the ridge)."""
    out = {}
    for s, (col, wcol, _) in STATS.items():
        h = tgp[tgp["is_home"] == 1]
        a = tgp[tgp["is_home"] == 0]
        out[s] = float((np.average(h[col], weights=h[wcol].clip(lower=1e-9)) -
                        np.average(a[col], weights=a[wcol].clip(lower=1e-9))) / 2)
    return out


# --------------------------------------------------------------------------------------
# Matchup features for a game
# --------------------------------------------------------------------------------------
def matchup(rt: dict, idx: dict, off: str, dfn: str) -> dict:
    i, j = idx[off], idx[dfn]
    pe = rt["pass"]["mu"] + rt["pass"]["O"][i] + rt["pass"]["D"][j]
    re = rt["rush"]["mu"] + rt["rush"]["O"][i] + rt["rush"]["D"][j]
    pr = min(max(rt["prate"]["mu"] + rt["prate"]["O"][i] + rt["prate"]["D"][j], 0.3), 0.8)
    plays = rt["plays"]["mu"] + rt["plays"]["O"][i] + rt["plays"]["D"][j]
    proe = rt["proe"]["mu"] + rt["proe"]["O"][i]
    return {"pass_e": pe, "rush_e": re, "prate": pr, "e": pr * pe + (1 - pr) * re,
            "plays": plays, "proe": proe}


def qb_baseline(rt: dict, team: str, qbg_season: pd.DataFrame, qbg_prev: pd.DataFrame,
                rater: QBRater, asof) -> float:
    """Dropback-weighted rating of the QBs whose play built the team's passing rating."""
    pw = rt["_pass_w"]
    pw = pw[pw["posteam"] == team]
    num = 0.0; den = 0.0
    if len(pw):
        q = qbg_season[qbg_season["posteam"] == team].merge(pw[["game_id", "w"]], on="game_id")
        if len(q):
            tot = q.groupby("game_id")["db"].transform("sum")
            q["ww"] = q["w"] * q["db"] / tot
            for pid, ww in q.groupby("passer_id")["ww"].sum().items():
                num += ww * rater.rating(pid, asof)[0]; den += ww
    kp = rt["_prior_k_pass"]
    if kp > 0 and qbg_prev is not None:
        q = qbg_prev[qbg_prev["posteam"] == team]
        if len(q):
            sh = q.groupby("passer_id")["db"].sum()
            sh = sh / sh.sum()
            for pid, s in sh.items():
                num += kp * s * rater.rating(pid, asof)[0]; den += kp * s
    return num / den if den > 0 else rater.p0


def game_features(g: pd.Series, rt: dict, idx: dict, qb_h: float, qb_a: float,
                  base_h: float, base_a: float, league_ppg: float) -> dict:
    h, a = g["home_team"], g["away_team"]
    mh = matchup(rt, idx, h, a)
    ma = matchup(rt, idx, a, h)
    neutral = 1.0 if str(g.get("location", "Home")) == "Neutral" else 0.0
    roof = str(g.get("roof", "outdoors"))
    dome = 1.0 if roof in ("dome", "closed") else 0.0
    wind = g.get("wind")
    temp = g.get("temp")
    wind = 0.0 if (dome or pd.isna(wind)) else float(wind)
    temp = 60.0 if (dome or pd.isna(temp)) else float(temp)
    hr, ar = g.get("home_rest", 7), g.get("away_rest", 7)
    hr = 7 if pd.isna(hr) else hr
    ar = 7 if pd.isna(ar) else ar
    tz = 0.0 if neutral else float(TEAM_TZ.get(h, -5) - TEAM_TZ.get(a, -5))
    plays_avg = (mh["plays"] + ma["plays"]) / 2
    return {
        "e_h": mh["e"], "e_a": ma["e"], "plays_h": mh["plays"], "plays_a": ma["plays"],
        "prate_h": mh["prate"], "prate_a": ma["prate"], "proe_h": mh["proe"], "proe_a": ma["proe"],
        "pass_e_h": mh["pass_e"], "pass_e_a": ma["pass_e"], "rush_e_h": mh["rush_e"], "rush_e_a": ma["rush_e"],
        # model features
        "f_hfa": 1.0 - neutral,
        "f_epa_diff": (mh["e"] - ma["e"]) * plays_avg,
        "f_epa_sum": (mh["e"] + ma["e"]) * plays_avg,
        "f_qb_diff": ((qb_h - base_h) * mh["prate"] - (qb_a - base_a) * ma["prate"]) * plays_avg,
        "f_qb_sum": ((qb_h - base_h) * mh["prate"] + (qb_a - base_a) * ma["prate"]) * plays_avg,
        "f_rest": float(np.clip(hr - ar, -7, 7)),
        "f_tz": tz,
        "f_pace": mh["plays"] + ma["plays"],
        "f_proe": mh["proe"] + ma["proe"],
        "f_wind": max(0.0, wind - 10.0),
        "f_cold": max(0.0, 40.0 - temp),
        "f_dome": dome,
        "f_league": league_ppg,
        "qb_h": qb_h, "qb_a": qb_a, "qb_base_h": base_h, "qb_base_a": base_a,
        "wind": wind, "temp": temp,
    }


MARGIN_BASE = ["f_hfa", "f_epa_diff"]
MARGIN_OPTIONAL = ["f_qb_diff", "f_rest", "f_tz"]
TOTAL_BASE = ["f_epa_sum", "f_league"]
TOTAL_OPTIONAL = ["f_qb_sum", "f_pace", "f_proe", "f_wind", "f_cold", "f_dome"]


def fit_linear(X: np.ndarray, y: np.ndarray, w: np.ndarray, intercept: bool) -> np.ndarray:
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def predict_linear(beta: np.ndarray, X: np.ndarray, intercept: bool) -> np.ndarray:
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    return X @ beta


# --------------------------------------------------------------------------------------
# Outcome distributions (key numbers) and betting math
# --------------------------------------------------------------------------------------
SPREAD_GRID = np.round(np.arange(-24, 24.01, 0.5), 1)
MARGIN_VALUES = np.arange(-70, 71)
TOTAL_GRID = np.round(np.arange(28, 66.01, 0.5), 1)
TOTAL_VALUES = np.arange(0, 131)


def build_margin_pmf(games: pd.DataFrame, min_eff: float = 250) -> np.ndarray:
    """P(home margin = m | expected margin = grid value), from closing spreads.
    Uses games with a closing spread near the grid value (both directions, mirrored)."""
    d = games.dropna(subset=["result", "spread_line"])
    s = np.concatenate([d["spread_line"].values, -d["spread_line"].values])
    m = np.concatenate([d["result"].values, -d["result"].values]).astype(int)
    out = np.zeros((len(SPREAD_GRID), len(MARGIN_VALUES)))
    for gi, mu in enumerate(SPREAD_GRID):
        bw = 0.75
        while True:
            w = np.exp(-0.5 * ((s - mu) / bw) ** 2)
            if w.sum() ** 2 / (w ** 2).sum() >= min_eff or bw > 6:
                break
            bw *= 1.25
        # shift each game's margin by (mu - its spread) rounded, to keep the mean right
        shift = np.round(mu - s).astype(int)
        mm = np.clip(m + shift, MARGIN_VALUES[0], MARGIN_VALUES[-1])
        pmf = np.bincount(mm - MARGIN_VALUES[0], weights=w, minlength=len(MARGIN_VALUES))
        out[gi] = pmf / pmf.sum()
    return out


def build_total_pmf(games: pd.DataFrame, min_eff: float = 250) -> np.ndarray:
    d = games.dropna(subset=["total", "total_line"])
    s = d["total_line"].values
    t = d["total"].values.astype(int)
    out = np.zeros((len(TOTAL_GRID), len(TOTAL_VALUES)))
    for gi, mu in enumerate(TOTAL_GRID):
        bw = 0.75
        while True:
            w = np.exp(-0.5 * ((s - mu) / bw) ** 2)
            if w.sum() ** 2 / (w ** 2).sum() >= min_eff or bw > 6:
                break
            bw *= 1.25
        shift = np.round(mu - s).astype(int)
        tt = np.clip(t + shift, TOTAL_VALUES[0], TOTAL_VALUES[-1])
        pmf = np.bincount(tt - TOTAL_VALUES[0], weights=w, minlength=len(TOTAL_VALUES))
        out[gi] = pmf / pmf.sum()
    return out


def pmf_at(table: np.ndarray, grid: np.ndarray, mu: float) -> np.ndarray:
    mu = float(np.clip(mu, grid[0], grid[-1]))
    i = int(min(np.searchsorted(grid, mu, side="right") - 1, len(grid) - 2))
    f = (mu - grid[i]) / (grid[i + 1] - grid[i])
    return (1 - f) * table[i] + f * table[i + 1]


def am_to_dec(a: float) -> float:
    return 1 + (a / 100 if a > 0 else 100 / -a)


def side_probs(market: str, side: str, point, mu_margin: float, mu_total: float,
               mpmf_t, tpmf_t) -> tuple[float, float]:
    """(P win, P push) for a bet. side: 'home'/'away' (spread, ml) or 'over'/'under'."""
    if market in ("spread", "ml"):
        pm = pmf_at(mpmf_t, SPREAD_GRID, mu_margin)
        m = MARGIN_VALUES if side == "home" else -MARGIN_VALUES
        adj = m + (point if market == "spread" else 0.0)
        return float(pm[adj > 0].sum()), float(pm[adj == 0].sum())
    pt = pmf_at(tpmf_t, TOTAL_GRID, mu_total)
    v = TOTAL_VALUES - point if side == "over" else point - TOTAL_VALUES
    return float(pt[v > 0].sum()), float(pt[v == 0].sum())


def ev(pw: float, pp: float, price: float) -> float:
    return pw * (am_to_dec(price) - 1) - (1 - pw - pp)


DEFAULT_RULES = {
    # gap thresholds (points) and EV thresholds; tier = max(points tier, EV tier); EV must be > 0
    "spread": {"pts": [2.0, 4.0], "ev": [0.05, 0.08]},
    "total": {"pts": [2.0, 4.5], "ev": [0.05, 0.08]},
    "ml": {"pts": None, "ev": [0.05, 0.08]},
    "units": [1.0, 1.5],
    "warn": {"spread": 6.0, "total": 7.0},
    "unit_dollars": 10,
}


def _pts_tier(market, gap, rules):
    r = rules[market]
    if r["pts"] is None or gap is None:
        return 0
    return 2 if gap >= r["pts"][1] else (1 if gap >= r["pts"][0] else 0)


def _ev_tier(market, evv, rules):
    r = rules[market]["ev"]
    return 2 if evv >= r[1] else (1 if evv >= r[0] else 0)


def tier(mode: str, market: str, gap, evv: float, spread_gap=None, rules=DEFAULT_RULES) -> int:
    """Bet tier: 0 none, 1 = 1 unit, 2 = 1.5 units.
    pure:      spreads/totals by point gap only (model EV is uncalibrated, see backtest);
               moneyline needs BOTH the EV tier and the same team's spread-gap tier (lower of the two).
    anchored:  higher of the point-gap tier and the EV tier.
    Every play needs EV > 0 at the offered price."""
    if evv <= 0:
        return 0
    if mode == "pure":
        if market == "ml":
            return min(_ev_tier("ml", evv, rules), _pts_tier("spread", spread_gap, rules))
        return _pts_tier(market, gap, rules)
    return max(_pts_tier(market, gap, rules), _ev_tier(market, evv, rules))


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
