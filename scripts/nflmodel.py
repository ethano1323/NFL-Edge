"""Shared model code for the NFL game edge model (v2).

Used by:
  scripts/fit_model.py        (monthly / offseason: tune, factor tests, backtest, coefficients)
  scripts/build_data.py       (scheduled: current ratings, projections, odds, edges, alerts)
  scripts/weather_backfill.py (historical kickoff precipitation, run inside the refit)

All data is free: nflverse (play-by-play, schedules + closing lines, injuries, rosters, snap counts,
draft picks) and Open-Meteo (weather).
"""
from __future__ import annotations

import json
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
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

PBP_COLS = [
    "game_id", "play_id", "season", "week", "season_type", "game_date", "posteam", "defteam",
    "home_team", "away_team", "pass", "rush", "epa", "wp", "qb_dropback", "qb_epa",
    "passer_id", "passer_player_name", "pass_oe", "down", "play_type", "qtr", "drive",
    "game_seconds_remaining", "fumble", "fumble_lost", "interception", "incomplete_pass",
    "sack", "qb_hit", "cpoe",
]

TEAM_TZ = {
    "ARI": -7, "ATL": -5, "BAL": -5, "BUF": -5, "CAR": -5, "CHI": -6, "CIN": -5, "CLE": -5,
    "DAL": -6, "DEN": -7, "DET": -5, "GB": -6, "HOU": -6, "IND": -5, "JAX": -5, "KC": -6,
    "LA": -8, "LAC": -8, "LV": -8, "MIA": -5, "MIN": -6, "NE": -5, "NO": -6, "NYG": -5,
    "NYJ": -5, "PHI": -5, "PIT": -5, "SEA": -8, "SF": -8, "TB": -5, "TEN": -6, "WAS": -5,
}
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}

# lat, lon, roof type ("outdoors" gets weather; retractable treated as indoors)
STADIUMS = {
    "ATL97": (33.7554, -84.4008, "retractable"), "ATL00": (33.7577, -84.4008, "dome"),
    "BAL00": (39.2780, -76.6227, "outdoors"), "BOS00": (42.0909, -71.2643, "outdoors"),
    "BUF00": (42.7738, -78.7870, "outdoors"), "BUF01": (43.6414, -79.3894, "dome"),
    "CAR00": (35.2258, -80.8528, "outdoors"), "CHI98": (41.8623, -87.6167, "outdoors"),
    "CIN00": (39.0955, -84.5161, "outdoors"), "CLE00": (41.5061, -81.6995, "outdoors"),
    "DAL00": (32.7473, -97.0945, "retractable"), "DEN00": (39.7439, -105.0201, "outdoors"),
    "DET00": (42.3400, -83.0456, "dome"), "GNB00": (44.5013, -88.0622, "outdoors"),
    "HOU00": (29.6847, -95.4107, "retractable"), "IND00": (39.7601, -86.1639, "retractable"),
    "JAX00": (30.3239, -81.6373, "outdoors"), "KAN00": (39.0489, -94.4839, "outdoors"),
    "LAX01": (33.9535, -118.3392, "dome"), "LAX97": (33.8644, -118.2611, "outdoors"),
    "LAX99": (34.0141, -118.2879, "outdoors"), "MIA00": (25.9580, -80.2389, "outdoors"),
    "MIN01": (44.9737, -93.2577, "dome"), "MIN00": (44.9739, -93.2581, "dome"),
    "MIN98": (44.9765, -93.2245, "outdoors"), "NAS00": (36.1665, -86.7713, "outdoors"),
    "NOR00": (29.9511, -90.0812, "dome"), "NYC01": (40.8135, -74.0745, "outdoors"),
    "OAK00": (37.7516, -122.2005, "outdoors"), "PHI00": (39.9008, -75.1675, "outdoors"),
    "PHO00": (33.5276, -112.2626, "retractable"), "PIT00": (40.4468, -80.0158, "outdoors"),
    "SDG00": (32.7831, -117.1196, "outdoors"), "SEA00": (47.5952, -122.3316, "outdoors"),
    "SFO00": (37.7136, -122.3863, "outdoors"), "SFO01": (37.4030, -121.9700, "outdoors"),
    "STL00": (38.6328, -90.1885, "dome"), "TAM00": (27.9759, -82.5033, "outdoors"),
    "VEG00": (36.0909, -115.1833, "dome"), "WAS00": (38.9076, -76.8645, "outdoors"),
    "LON00": (51.5560, -0.2796, "outdoors"), "LON01": (51.4560, -0.3415, "outdoors"),
    "LON02": (51.6043, -0.0664, "outdoors"), "MEX00": (19.3029, -99.1505, "outdoors"),
    "FRA00": (50.0686, 8.6455, "outdoors"), "GER00": (48.2188, 11.6247, "outdoors"),
    "SAO00": (-23.5453, -46.4742, "outdoors"), "RIO00": (-22.9121, -43.2302, "outdoors"),
    "MUN01": (48.2188, 11.6247, "dome"), "MAD01": (40.4531, -3.6883, "dome"),
    "MEL00": (-37.8200, 144.9834, "dome"), "PAR00": (48.9245, 2.3602, "dome"),
}

POS_GROUP = {
    "T": "ol", "G": "ol", "C": "ol", "OT": "ol", "OG": "ol", "OL": "ol",
    "WR": "skill", "TE": "skill", "RB": "skill", "FB": "skill",
    "DE": "front", "DT": "front", "NT": "front", "DL": "front", "LB": "front", "ILB": "front",
    "OLB": "front", "MLB": "front", "EDGE": "front",
    "CB": "db", "S": "db", "FS": "db", "SS": "db", "DB": "db", "SAF": "db",
}
OFF_GROUPS = ("ol", "skill")
DEF_GROUPS = ("front", "db")


# --------------------------------------------------------------------------------------
# Downloads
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
    g = pd.read_csv(_get(GAMES_URL, os.path.join(CACHE, "games.csv"), max_age_h), low_memory=False)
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


def load_optional(kind: str, season: int | None = None, max_age_h: float | None = 2) -> pd.DataFrame | None:
    url, name = {
        "injuries": (f"{NFLVERSE}/injuries/injuries_{season}.parquet", f"injuries_{season}.parquet"),
        "rosters": (f"{NFLVERSE}/weekly_rosters/roster_weekly_{season}.parquet", f"roster_weekly_{season}.parquet"),
        "snaps": (f"{NFLVERSE}/snap_counts/snap_counts_{season}.parquet", f"snap_counts_{season}.parquet"),
        "draft": (f"{NFLVERSE}/draft_picks/draft_picks.parquet", "draft_picks.parquet"),
    }[kind]
    try:
        d = pd.read_parquet(_get(url, os.path.join(CACHE, name), max_age_h))
        for c in ("team", "opponent"):
            if c in d:
                d[c] = d[c].replace(TEAM_FIX)
        return d
    except Exception as e:  # noqa: BLE001
        print(f"WARN: {kind} {season} unavailable: {e}")
        return None


# --------------------------------------------------------------------------------------
# Turnover-luck adjustment
# --------------------------------------------------------------------------------------
def luck_constants(pbp: pd.DataFrame) -> dict:
    """Average EPA of a fumble play (recovery is ~a coin flip) and of an incompletion."""
    off = pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & pbp["epa"].notna()]
    fum = off[off["fumble"] == 1]
    return {
        "fum_pass": float(fum[fum["pass"] == 1]["epa"].mean()),
        "fum_rush": float(fum[fum["pass"] == 0]["epa"].mean()),
        "inc": float(off[off["incomplete_pass"] == 1]["epa"].mean()),
    }


def luck_epa(p: pd.DataFrame, col: str, luck: dict, int_w: float) -> pd.Series:
    """Fumbles -> average fumble EPA. Interceptions -> int_w*actual + (1-int_w)*incompletion."""
    e = p[col].copy()
    fm = p["fumble"] == 1
    e[fm & (p["pass"] == 1)] = luck["fum_pass"]
    e[fm & (p["pass"] != 1)] = luck["fum_rush"]
    it = (p["interception"] == 1) & ~fm
    e[it] = int_w * p.loc[it, col] + (1 - int_w) * luck["inc"]
    return e


# --------------------------------------------------------------------------------------
# Per team-game and per QB-game aggregates
# --------------------------------------------------------------------------------------
def team_game_stats(pbp: pd.DataFrame, luck: dict, int_w: float) -> pd.DataFrame:
    """One row per (game, offense). EPA filtered to win probability 10-90% (no garbage time)."""
    p = pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & pbp["epa"].notna() & pbp["posteam"].notna()].copy()
    p["epa_l"] = luck_epa(p, "epa", luck, int_w)
    p["is_pass"] = (p["pass"] == 1).astype(int)
    p["filt"] = p["wp"].between(0.10, 0.90).astype(int)
    for k, c in (("", "epa"), ("_l", "epa_l")):
        p[f"epa_pass_f{k}"] = p[c] * p["filt"] * p["is_pass"]
        p[f"epa_rush_f{k}"] = p[c] * p["filt"] * (1 - p["is_pass"])
    p["pass_f"] = p["is_pass"] * p["filt"]
    p["rush_f"] = (1 - p["is_pass"]) * p["filt"]
    p["neutral"] = (p["wp"].between(0.20, 0.80) & p["down"].isin([1, 2, 3])).astype(int)
    p["proe_n"] = p["pass_oe"].fillna(0) * p["neutral"] * p["pass_oe"].notna()
    p["proe_cnt"] = p["neutral"] * p["pass_oe"].notna()
    db = (p["qb_dropback"] == 1)
    p["db"] = db.astype(int)
    p["hit"] = (db & ((p["sack"] == 1) | (p["qb_hit"] == 1))).astype(int)
    # neutral seconds per play: time to the next snap in the same drive (quarters 1-3, close game)
    p = p.sort_values(["game_id", "play_id"])
    nxt = p.groupby(["game_id", "drive"])["game_seconds_remaining"].shift(-1)
    dt = (p["game_seconds_remaining"] - nxt)
    okp = p["wp"].between(0.20, 0.80) & (p["qtr"] <= 3) & dt.between(3, 50)
    p["spp_s"] = dt.where(okp, 0).fillna(0)
    p["spp_n"] = okp.astype(int)
    agg = p.groupby(["game_id", "season", "week", "season_type", "posteam", "defteam"], as_index=False).agg(
        plays=("epa", "size"), epa_sum=("epa", "sum"),
        n_pass_f=("pass_f", "sum"), n_rush_f=("rush_f", "sum"),
        epa_pass_f=("epa_pass_f", "sum"), epa_rush_f=("epa_rush_f", "sum"),
        epa_pass_f_l=("epa_pass_f_l", "sum"), epa_rush_f_l=("epa_rush_f_l", "sum"),
        proe_sum=("proe_n", "sum"), proe_cnt=("proe_cnt", "sum"),
        db=("db", "sum"), hits=("hit", "sum"), spp_s=("spp_s", "sum"), spp_n=("spp_n", "sum"),
        home_team=("home_team", "first"), game_date=("game_date", "first"),
    )
    # special teams: EPA of kicks/punts/kickoffs from the kicking (posteam) side
    st = pbp[pbp["play_type"].isin(["field_goal", "extra_point", "punt", "kickoff"]) & pbp["epa"].notna()
             & pbp["posteam"].notna()]
    st = st.groupby(["game_id", "posteam"], as_index=False).agg(st_epa=("epa", "sum"))
    agg = agg.merge(st, on=["game_id", "posteam"], how="left")
    agg["st_epa"] = agg["st_epa"].fillna(0.0)
    agg["game_date"] = pd.to_datetime(agg["game_date"])
    return agg


def qb_game_stats(pbp: pd.DataFrame, luck: dict, int_w: float) -> pd.DataFrame:
    d = pbp[(pbp["qb_dropback"] == 1) & pbp["qb_epa"].notna() & pbp["passer_id"].notna()].copy()
    d["qb_epa_l"] = luck_epa(d, "qb_epa", luck, int_w)
    d["cp_n"] = d["cpoe"].notna().astype(int)
    d["cp_s"] = d["cpoe"].fillna(0)
    agg = d.groupby(["game_id", "season", "week", "posteam", "defteam", "passer_id"], as_index=False).agg(
        db=("qb_epa", "size"), epa=("qb_epa_l", "sum"), epa_raw=("qb_epa", "sum"),
        cp_s=("cp_s", "sum"), cp_n=("cp_n", "sum"),
        name=("passer_player_name", "first"), game_date=("game_date", "first"))
    agg["game_date"] = pd.to_datetime(agg["game_date"])
    return agg


# --------------------------------------------------------------------------------------
# Score-based Elo (538-style)
# --------------------------------------------------------------------------------------
def elo_table(games: pd.DataFrame, k: float = 20.0, hfa: float = 48.0, revert: float = 1 / 3) -> tuple[pd.DataFrame, dict]:
    """Pre-game Elo for every game, plus current ratings after the last completed game."""
    g = games.sort_values(["gameday", "game_id"])
    elo: dict[str, float] = {}
    last_season = None
    rows = []
    for _, r in g.iterrows():
        if r["season"] != last_season:
            if last_season is not None:
                elo = {t: 1505 + (1 - revert) * (v - 1505) for t, v in elo.items()}
            last_season = r["season"]
        h, a = r["home_team"], r["away_team"]
        eh, ea = elo.get(h, 1505.0), elo.get(a, 1505.0)
        rows.append((r["game_id"], eh, ea))
        if pd.isna(r["result"]):
            continue
        adv = 0.0 if r.get("location") == "Neutral" else hfa
        exp_h = 1 / (1 + 10 ** (-(eh + adv - ea) / 400))
        res = 1.0 if r["result"] > 0 else (0.0 if r["result"] < 0 else 0.5)
        mov = abs(r["result"])
        wdiff = (eh + adv - ea) if r["result"] > 0 else (ea - eh - adv)
        mult = math.log(mov + 1) * 2.2 / (wdiff * 0.001 + 2.2) if mov > 0 else 1.0
        sh = k * mult * (res - exp_h)
        elo[h] = eh + sh
        elo[a] = ea - sh
    return pd.DataFrame(rows, columns=["game_id", "elo_h", "elo_a"]), elo


# --------------------------------------------------------------------------------------
# Referee tendency on totals (leak-free: only earlier games)
# --------------------------------------------------------------------------------------
def referee_table(games: pd.DataFrame, k: float = 30.0) -> pd.DataFrame:
    g = games.sort_values(["gameday", "game_id"]).copy()
    g["res_t"] = g["total"] - g["total_line"]
    out = []
    hist: dict[str, list] = {}
    for _, r in g.iterrows():
        ref = r.get("referee")
        vals = hist.get(ref, []) if isinstance(ref, str) else []
        n = len(vals)
        out.append((r["game_id"], (sum(vals) / (n + k)) if n else 0.0, n))
        if isinstance(ref, str) and pd.notna(r["res_t"]):
            hist.setdefault(ref, []).append(float(r["res_t"]))
    return pd.DataFrame(out, columns=["game_id", "ref_tot", "ref_n"])


def referee_current(games: pd.DataFrame, k: float = 30.0) -> dict:
    g = games.dropna(subset=["total", "total_line"])
    g = g[g["referee"].notna()]
    s = (g["total"] - g["total_line"]).groupby(g["referee"]).agg(["sum", "count"])
    return {ref: float(r["sum"] / (r["count"] + k)) for ref, r in s.iterrows()}


# --------------------------------------------------------------------------------------
# Non-QB injuries from snap counts: established starters newly missing
# --------------------------------------------------------------------------------------
def snap_profiles(snaps: pd.DataFrame) -> pd.DataFrame:
    """Per player-game snap share, with the player's established share from earlier games."""
    s = snaps.copy()
    s["group"] = s["position"].map(POS_GROUP)
    s = s[s["group"].notna()]
    s["share"] = np.where(s["group"].isin(OFF_GROUPS), s["offense_pct"], s["defense_pct"]).astype(float)
    s = s.sort_values(["season", "week"])
    s["est"] = s.groupby(["season", "pfr_player_id"])["share"].transform(
        lambda x: x.shift(1).rolling(4, min_periods=2).mean())
    return s


def injury_table(snaps: pd.DataFrame, games: pd.DataFrame, min_share: float = 0.6) -> pd.DataFrame:
    """For each team-game: sum of established shares of starters who played the team's previous
    game but are absent now (newly missing), by group."""
    s = snap_profiles(snaps)
    s = s[s["share"] > 0]
    out = []
    for (season, team), d in s.groupby(["season", "team"]):
        wk = sorted(d["week"].unique())
        byw = {w: d[d["week"] == w] for w in wk}
        for i in range(1, len(wk)):
            prev, cur = byw[wk[i - 1]], byw[wk[i]]
            starters = prev[prev["est"] >= min_share]
            gone = starters[~starters["pfr_player_id"].isin(cur["pfr_player_id"])]
            gid = cur["game_id"].iloc[0]
            row = {"game_id": gid, "team": team}
            for grp in OFF_GROUPS + DEF_GROUPS:
                row[grp] = float(gone[gone["group"] == grp]["est"].sum())
            out.append(row)
    return pd.DataFrame(out)


INJ_WEIGHTS_DEFAULT = {"ol": 1.0, "skill": 1.0, "front": 1.0, "db": 1.0}


def inj_features(inj_h: dict, inj_a: dict) -> dict:
    """Positive = helps the home team."""
    oh = sum(inj_h.get(g, 0) for g in OFF_GROUPS); oa = sum(inj_a.get(g, 0) for g in OFF_GROUPS)
    dh = sum(inj_h.get(g, 0) for g in DEF_GROUPS); da = sum(inj_a.get(g, 0) for g in DEF_GROUPS)
    return {"f_inj_off": oa - oh, "f_inj_def": da - dh, "f_inj_sum": oh + oa}


# --------------------------------------------------------------------------------------
# QB ratings: opponent- and luck-adjusted EPA/dropback + CPOE, prior by draft slot
# --------------------------------------------------------------------------------------
class QBRater:
    def __init__(self, qbg: pd.DataFrame, half_life_days: float = 365, k: float = 300, cpoe_w: float = 0.0,
                 draft: dict | None = None, prior: dict | None = None, kc: float = 150):
        """qbg needs columns db, epa (already opponent-adjusted if wanted), cp_s, cp_n, game_date, passer_id."""
        self.q = qbg.sort_values("game_date").reset_index(drop=True)
        self.hl, self.k, self.cw, self.kc = half_life_days, k, cpoe_w, kc
        self.draft = draft or {}
        self.prior = prior or self.fit_prior()
        self.names = self.q.groupby("passer_id")["name"].last().to_dict()
        self.by_qb = {pid: (g["game_date"].values, g["db"].values.astype(float), g["epa"].values.astype(float),
                            g["cp_s"].values.astype(float), g["cp_n"].values.astype(float))
                      for pid, g in self.q.groupby("passer_id")}

    def fit_prior(self) -> dict:
        """Early-career EPA/dropback vs log(draft pick). Undrafted = pick 262."""
        q = self.q.copy()
        q["cum_db"] = q.groupby("passer_id")["db"].cumsum() - q["db"]
        first = q.groupby("passer_id")["season"].transform("min")
        early = q[(q["cum_db"] < 300) & (first >= q["season"].min() + 2)].copy()
        if not len(early):
            return {"a": -0.06, "b": 0.0}
        early["lp"] = np.log(early["passer_id"].map(lambda x: self.draft.get(x, 262)).astype(float))
        g = early.groupby("passer_id").agg(epa=("epa", "sum"), db=("db", "sum"), lp=("lp", "first"))
        g = g[g["db"] >= 20]
        X = np.column_stack([np.ones(len(g)), g["lp"].values])
        y = (g["epa"] / g["db"]).values
        w = np.sqrt(g["db"].values)
        beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        return {"a": float(beta[0]), "b": float(beta[1])}

    def p0(self, pid) -> float:
        return self.prior["a"] + self.prior["b"] * math.log(self.draft.get(pid, 262))

    @property
    def p0_default(self) -> float:
        return self.prior["a"] + self.prior["b"] * math.log(262)

    def rating(self, pid, asof) -> tuple[float, float]:
        if pid is None or (isinstance(pid, float) and math.isnan(pid)):
            return self.p0_default, 0.0
        p0 = self.p0(pid)
        if pid not in self.by_qb:
            return p0, 0.0
        dates, db, ep, cs, cn = self.by_qb[pid]
        asof = np.datetime64(pd.Timestamp(asof))
        m = dates < asof
        if not m.any():
            return p0, 0.0
        age = (asof - dates[m]) / np.timedelta64(1, "D")
        w = 0.5 ** (age / self.hl)
        n = float((w * db[m]).sum())
        r = ((w * ep[m]).sum() + self.k * p0) / (n + self.k)
        if self.cw:
            r += self.cw * (w * cs[m]).sum() / ((w * cn[m]).sum() + self.kc)
        return float(r), n


# --------------------------------------------------------------------------------------
# Opponent-adjusted team ratings (weighted ridge, prior fades to zero by week 9)
# --------------------------------------------------------------------------------------
STATS = {
    # name: (value column, weight column, scale: plays-equivalent per weight unit)
    "pass": ("pass_epa", "n_pass_f", 1.0),
    "rush": ("rush_epa", "n_rush_f", 1.0),
    "prate": ("pass_rate", "n_f", 1.0),
    "plays": ("plays", "one", 60.0),
    "proe": ("proe", "proe_cnt", 1.0),
    "st": ("st_epa", "one", 60.0),
    "hit": ("hit_rate", "db", 1.0),
    "spp": ("spp", "spp_n", 1.0),
}


def prior_weight(week: int, k0: float) -> float:
    """Plays-equivalent weight on last season. Linear fade, zero from week 9 on (your rule)."""
    if week >= 9:
        return 0.0
    return k0 * (9 - week) / 8.0


def _ridge(T, off, dfn, y, w, home, lam_o, lam_d, k, prior_o, prior_d, prior_mu, h_fixed):
    nP = 1 + 2 * T
    A = np.zeros((nP, nP))
    b = np.zeros(nP)
    if len(y):
        io, idd = 1 + off, 1 + T + dfn
        yy = y - h_fixed * home
        A[0, 0] += w.sum()
        np.add.at(A, (0, io), w); np.add.at(A, (0, idd), w)
        np.add.at(A, (io, 0), w); np.add.at(A, (idd, 0), w)
        np.add.at(A, (io, io), w); np.add.at(A, (idd, idd), w)
        np.add.at(A, (io, idd), w); np.add.at(A, (idd, io), w)
        b[0] += (w * yy).sum()
        np.add.at(b, io, w * yy); np.add.at(b, idd, w * yy)
    A[0, 0] += 50.0
    b[0] += 50.0 * prior_mu
    di = np.arange(T)
    A[1 + di, 1 + di] += lam_o + k
    b[1 + di] += k * prior_o
    A[1 + T + di, 1 + T + di] += lam_d + k
    b[1 + T + di] += k * prior_d
    sol = np.linalg.solve(A, b)
    return sol[0], sol[1:1 + T], sol[1 + T:]


def prep_team_games(tg: pd.DataFrame, luck_on: bool = True) -> pd.DataFrame:
    t = tg.copy()
    sfx = "_l" if luck_on else ""
    t["pass_epa"] = t[f"epa_pass_f{sfx}"] / t["n_pass_f"].clip(lower=1)
    t["rush_epa"] = t[f"epa_rush_f{sfx}"] / t["n_rush_f"].clip(lower=1)
    t["n_f"] = t["n_pass_f"] + t["n_rush_f"]
    t["pass_rate"] = t["n_pass_f"] / t["n_f"].clip(lower=1)
    t["proe"] = t["proe_sum"] / t["proe_cnt"].clip(lower=1)
    t["hit_rate"] = t["hits"] / t["db"].clip(lower=1)
    t["spp"] = t["spp_s"] / t["spp_n"].clip(lower=1)
    t["one"] = 1.0
    t["is_home"] = (t["posteam"] == t["home_team"]).astype(float)
    return t


class SeasonRater:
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
        lam_o = self.p.get("lam_off", self.p.get("lam", 150))
        lam_d = self.p.get("lam_def", self.p.get("lam", 150))
        for s, (col, wcol, scale) in STATS.items():
            y = d[col].values.astype(float)
            w = d[wcol].values.astype(float) * decay
            if self.prior is not None and s in self.prior:
                po = np.array(self.prior[s]["O"]) * self.p["r"]
                pdn = np.array(self.prior[s]["D"]) * self.p["r"]
                pmu = self.prior[s]["mu"]
            else:
                po = np.zeros(T); pdn = np.zeros(T)
                pmu = float(np.average(y, weights=w)) if len(y) and w.sum() > 0 else 0.0
            mu, O, D = _ridge(T, off, dfn, y, w, d["is_home"].values, lam_o / scale, lam_d / scale,
                              kw / scale, po, pdn, pmu, self.home_eff.get(s, 0.0))
            out[s] = {"mu": float(mu), "O": O, "D": D}
        out["_pass_w"] = d[["game_id", "posteam"]].assign(w=(d["n_pass_f"].values * decay))
        out["_prior_k_pass"] = kw * self.p["r"]
        return out


def final_prior(rt: dict) -> dict:
    return {s: {"mu": rt[s]["mu"], "O": list(map(float, rt[s]["O"])), "D": list(map(float, rt[s]["D"]))}
            for s in STATS}


def estimate_home_eff(tgp: pd.DataFrame) -> dict:
    out = {}
    for s, (col, wcol, _) in STATS.items():
        h, a = tgp[tgp["is_home"] == 1], tgp[tgp["is_home"] == 0]
        out[s] = float((np.average(h[col], weights=h[wcol].clip(lower=1e-9)) -
                        np.average(a[col], weights=a[wcol].clip(lower=1e-9))) / 2)
    return out


# --------------------------------------------------------------------------------------
# Matchup features
# --------------------------------------------------------------------------------------
def matchup(rt: dict, idx: dict, off: str, dfn: str) -> dict:
    i, j = idx[off], idx[dfn]
    val = lambda s: rt[s]["mu"] + rt[s]["O"][i] + rt[s]["D"][j]  # noqa: E731
    pe, re = val("pass"), val("rush")
    pr = min(max(val("prate"), 0.3), 0.8)
    return {"pass_e": pe, "rush_e": re, "prate": pr, "e": pr * pe + (1 - pr) * re, "plays": val("plays"),
            "proe": rt["proe"]["mu"] + rt["proe"]["O"][i], "st": val("st"), "hit": val("hit"),
            "spp": val("spp")}


def qb_baseline(rt: dict, team: str, qbg_season: pd.DataFrame, qbg_prev: pd.DataFrame,
                rater: QBRater, asof) -> float:
    pw = rt["_pass_w"]
    pw = pw[pw["posteam"] == team]
    num = den = 0.0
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
    return num / den if den > 0 else rater.p0_default


def game_features(g, rt: dict, idx: dict, qb_h: float, qb_a: float, base_h: float, base_a: float,
                  league_ppg: float, extra: dict | None = None) -> dict:
    """extra: elo_h, elo_a, ref_tot, precip, inj_h{group:share}, inj_a{...}"""
    extra = extra or {}
    h, a = g["home_team"], g["away_team"]
    mh, ma = matchup(rt, idx, h, a), matchup(rt, idx, a, h)
    neutral = 1.0 if str(g.get("location", "Home")) == "Neutral" else 0.0
    roof = str(g.get("roof", "outdoors"))
    dome = 1.0 if roof in ("dome", "closed", "retractable") else 0.0
    wind, temp = g.get("wind"), g.get("temp")
    wind = 0.0 if (dome or pd.isna(wind)) else float(wind)
    temp = 60.0 if (dome or pd.isna(temp)) else float(temp)
    precip = 0.0 if dome else float(extra.get("precip") or 0.0)
    hr, ar = g.get("home_rest", 7), g.get("away_rest", 7)
    hr = 7 if pd.isna(hr) else hr
    ar = 7 if pd.isna(ar) else ar
    tz = 0.0 if neutral else float(TEAM_TZ.get(h, -5) - TEAM_TZ.get(a, -5))
    pavg = (mh["plays"] + ma["plays"]) / 2
    inj = inj_features(extra.get("inj_h", {}), extra.get("inj_a", {}))
    f = {
        "e_h": mh["e"], "e_a": ma["e"], "plays_h": mh["plays"], "plays_a": ma["plays"],
        "prate_h": mh["prate"], "prate_a": ma["prate"], "proe_h": mh["proe"], "proe_a": ma["proe"],
        "pass_e_h": mh["pass_e"], "pass_e_a": ma["pass_e"], "rush_e_h": mh["rush_e"], "rush_e_a": ma["rush_e"],
        "st_h": mh["st"], "st_a": ma["st"], "hit_h": mh["hit"], "hit_a": ma["hit"], "spp_h": mh["spp"], "spp_a": ma["spp"],
        "f_hfa": 1.0 - neutral,
        "f_epa_diff": (mh["e"] - ma["e"]) * pavg,
        "f_epa_sum": (mh["e"] + ma["e"]) * pavg,
        "f_qb_diff": ((qb_h - base_h) * mh["prate"] - (qb_a - base_a) * ma["prate"]) * pavg,
        "f_qb_sum": ((qb_h - base_h) * mh["prate"] + (qb_a - base_a) * ma["prate"]) * pavg,
        "f_rest": float(np.clip(hr - ar, -7, 7)),
        "f_tz": tz,
        "f_pace": mh["plays"] + ma["plays"],
        "f_npace": -(mh["spp"] + ma["spp"]),
        "f_proe": mh["proe"] + ma["proe"],
        "f_wind": max(0.0, wind - 10.0),
        "f_cold": max(0.0, 40.0 - temp),
        "f_dome": dome,
        "f_precip": min(precip, 4.0),
        "f_league": league_ppg,
        "f_st_diff": mh["st"] - ma["st"],
        "f_st_sum": mh["st"] + ma["st"],
        "f_hit_diff": (ma["hit"] - mh["hit"]) * pavg * 0.6,
        "f_hit_sum": (mh["hit"] + ma["hit"]) * pavg * 0.6,
        "f_elo_diff": ((extra.get("elo_h", 1505) - extra.get("elo_a", 1505)) / 25.0),
        "f_ref": float(extra.get("ref_tot") or 0.0),
        **inj,
        "qb_h": qb_h, "qb_a": qb_a, "qb_base_h": base_h, "qb_base_a": base_a,
        "wind": wind, "temp": temp, "precip": precip,
    }
    return f


MARGIN_BASE = ["f_hfa", "f_epa_diff", "f_qb_diff", "f_rest"]           # kept in v1
MARGIN_OPTIONAL = ["f_elo_diff", "f_st_diff", "f_hit_diff", "f_inj_off", "f_inj_def", "f_tz"]
TOTAL_BASE = ["f_epa_sum", "f_league", "f_qb_sum", "f_pace", "f_wind", "f_cold", "f_dome"]  # kept in v1
TOTAL_OPTIONAL = ["f_st_sum", "f_hit_sum", "f_npace", "f_ref", "f_precip", "f_inj_sum", "f_proe"]


def fit_linear(X, y, w, intercept: bool):
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def predict_linear(beta, X, intercept: bool):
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


def _pmf(s, m, grid, values, min_eff):
    out = np.zeros((len(grid), len(values)))
    for gi, mu in enumerate(grid):
        bw = 0.75
        while True:
            w = np.exp(-0.5 * ((s - mu) / bw) ** 2)
            if w.sum() ** 2 / (w ** 2).sum() >= min_eff or bw > 6:
                break
            bw *= 1.25
        shift = np.round(mu - s).astype(int)
        mm = np.clip(m + shift, values[0], values[-1])
        pmf = np.bincount(mm - values[0], weights=w, minlength=len(values))
        out[gi] = pmf / pmf.sum()
    return out


def build_margin_pmf(games: pd.DataFrame, min_eff: float = 250) -> np.ndarray:
    d = games.dropna(subset=["result", "spread_line"])
    s = np.concatenate([d["spread_line"].values, -d["spread_line"].values])
    m = np.concatenate([d["result"].values, -d["result"].values]).astype(int)
    return _pmf(s, m, SPREAD_GRID, MARGIN_VALUES, min_eff)


def build_total_pmf(games: pd.DataFrame, min_eff: float = 250) -> np.ndarray:
    d = games.dropna(subset=["total", "total_line"])
    return _pmf(d["total_line"].values, d["total"].values.astype(int), TOTAL_GRID, TOTAL_VALUES, min_eff)


def pmf_at(table, grid, mu):
    mu = float(np.clip(mu, grid[0], grid[-1]))
    i = int(min(np.searchsorted(grid, mu, side="right") - 1, len(grid) - 2))
    f = (mu - grid[i]) / (grid[i + 1] - grid[i])
    return (1 - f) * table[i] + f * table[i + 1]


def am_to_dec(a: float) -> float:
    return 1 + (a / 100 if a > 0 else 100 / -a)


def side_probs(market, side, point, mu_margin, mu_total, mpmf_t, tpmf_t):
    if market in ("spread", "ml"):
        pm = pmf_at(mpmf_t, SPREAD_GRID, mu_margin)
        m = MARGIN_VALUES if side == "home" else -MARGIN_VALUES
        adj = m + (point if market == "spread" else 0.0)
        return float(pm[adj > 0].sum()), float(pm[adj == 0].sum())
    pt = pmf_at(tpmf_t, TOTAL_GRID, mu_total)
    v = TOTAL_VALUES - point if side == "over" else point - TOTAL_VALUES
    return float(pt[v > 0].sum()), float(pt[v == 0].sum())


def ev(pw, pp, price):
    return pw * (am_to_dec(price) - 1) - (1 - pw - pp)


DEFAULT_RULES = {
    # Rule set C (Dec 21, 2026): market-anchored totals only, EV >= 8% at 1u. Spreads and moneylines off
    # (anchored spreads showed no edge at any model weight). Teasers are separate (TEASER_RULES).
    # pure_*: pure-model leg. anch_*: market-anchored leg. A side qualifies if either enabled leg does.
    # anch_ev = [1u threshold, 1.5u threshold or None for no 1.5u tier].
    "name": "C",
    "spread": {"pure_on": False, "pure_gap": 4.0, "pure_gap_max": None, "pure_cal_floor": None,
               "anch_on": False, "anch_ev": [0.05, 0.08], "both_upgrade": True},
    "total": {"pure_on": False, "pure_gap": 4.0, "pure_gap_max": 7.0, "pure_cal_floor": 0.0,
              "anch_on": True, "anch_ev": [0.08, None], "both_upgrade": False},
    "ml": {"pure_on": False, "pure_ev": 0.05, "pure_sgap": 4.0, "pure_cal_floor": None,
           "anch_on": False, "anch_ev": [0.12, 0.20], "both_upgrade": True},
    "units": [1.0, 1.5],
    "warn": {"spread": 6.0, "total": 7.0},
    "unit_dollars": 10,
}


def side_tier(market, gap_p, ev_p, cal, ev_a, sgap_p=None, rules=DEFAULT_RULES):
    """Returns (tier, modes). tier 0 none, 1 = 1u, 2 = 1.5u. modes = legs that qualified.
    gap_p / ev_p: pure-model gap (points) and EV at the offered price.
    cal / ev_a:   EV under the market-anchored projection (the same number; cal is used as a pure-leg filter).
    sgap_p:       pure-model spread gap for the same team (moneyline pure leg only)."""
    r = rules[market]
    pure = False
    if r.get("pure_on") and ev_p is not None and ev_p > 0:
        if market == "ml":
            pure = ev_p >= r.get("pure_ev", 0.05) and sgap_p is not None and sgap_p >= r.get("pure_sgap", 4.0)
        else:
            pure = gap_p is not None and gap_p >= r["pure_gap"] and (r.get("pure_gap_max") is None or gap_p <= r["pure_gap_max"])
        if pure and r.get("pure_cal_floor") is not None and cal is not None and cal < r["pure_cal_floor"]:
            pure = False
    at = 0
    if r.get("anch_on") and ev_a is not None and ev_a > 0:
        hi = r["anch_ev"][1]
        at = 2 if (hi is not None and ev_a >= hi) else (1 if ev_a >= r["anch_ev"][0] else 0)
    modes = (["pure"] if pure else []) + (["anchored"] if at else [])
    if not modes:
        return 0, []
    t = 2 if (at == 2 or (pure and at and r.get("both_upgrade", True))) else 1
    return t, modes


# --------------------------------------------------------------------------------------
# Model-filtered 6-point teasers (Wong legs + model agreement)
# --------------------------------------------------------------------------------------
TEASER_RULES = {
    "points": 6.0,
    "fav_range": [7.5, 8.5],     # favorite lines teased through 7 and 3 (-7.5..-8.5 -> -1.5..-2.5)
    "dog_range": [1.5, 2.5],     # underdog lines teased through 3 and 7 (+1.5..+2.5 -> +7.5..+8.5)
    "total_max": 51.0,           # only games with a total at or under this
    "edge_min": 1.0,             # pure-model margin must beat the line by at least this
    "price": -120,               # 2-team price (DraftKings / FanDuel)
    "price3": 160,               # 3-team price
    "units": 1.0,                # risk per teaser
}


def teaser_leg_ok(point: float, total, gap, rules=TEASER_RULES) -> tuple[bool, str | None]:
    """point = the team's handicap at a book (-7.5 = favored by 7.5). gap = model edge vs that line."""
    fav_by = -point
    if rules["fav_range"][0] <= fav_by <= rules["fav_range"][1]:
        kind = "fav"
    elif rules["dog_range"][0] <= point <= rules["dog_range"][1]:
        kind = "dog"
    else:
        return False, None
    if total is None or (isinstance(total, float) and np.isnan(total)) or total > rules["total_max"]:
        return False, kind
    if gap is None or gap < rules["edge_min"]:
        return False, kind
    return True, kind


def pair_teasers(legs: list, size: int = 2) -> list:
    """Disjoint teasers from the best legs (highest edge first), never two legs from one game."""
    legs = sorted(legs, key=lambda x: -x["gap"])
    out, used = [], set()
    cur = []
    for lg in legs:
        if lg["game_id"] in used or any(lg["game_id"] == c["game_id"] for c in cur):
            continue
        cur.append(lg)
        if len(cur) == size:
            out.append(cur)
            used |= {c["game_id"] for c in cur}
            cur = []
    return out


def grade_teaser_leg(margin_side: float, point: float, pts: float = 6.0) -> float:
    """1 win, 0.5 push, 0 loss for one leg at the teased line."""
    v = margin_side + point + pts
    return 1.0 if v > 0 else (0.5 if v == 0 else 0.0)


def grade_teaser(leg_results: list, price: float, units: float = 1.0) -> tuple[int, float]:
    """Any loss = loss; pushes drop out; fewer than 2 live legs = push (most US books)."""
    if any(r == 0.0 for r in leg_results):
        return -1, -units
    live = [r for r in leg_results if r == 1.0]
    if len(live) < 2:
        return 0, 0.0
    return 1, units * (am_to_dec(price) - 1)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_weather_hist() -> dict:
    try:
        with open(os.path.join(DATA_DIR, "weather_hist.json")) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}
