"""Historical kickoff precipitation for outdoor games (Open-Meteo archive, free, no key).
Runs inside the refit (GitHub Actions). Writes data/weather_hist.json: {game_id: mm per hour}."""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import nflmodel as M  # noqa: E402

URL = "https://archive-api.open-meteo.com/v1/archive"
ET = ZoneInfo("America/New_York")


def kick_utc(r):
    t = str(r["gametime"]) if pd.notna(r["gametime"]) else "13:00"
    hh, mm = (int(x) for x in t.split(":")[:2])
    return pd.Timestamp(r["gameday"]).tz_localize(ET).replace(hour=hh, minute=mm).tz_convert("UTC")


def backfill(games: pd.DataFrame, first_season: int = 2013, max_calls: int = 600) -> dict:
    path = os.path.join(M.DATA_DIR, "weather_hist.json")
    hist = M.load_weather_hist()
    g = games[(games["season"] >= first_season) & games["result"].notna()].copy()
    g = g[g["stadium_id"].map(lambda s: M.STADIUMS.get(s, (0, 0, ""))[2] == "outdoors")]
    g = g[~g["game_id"].isin(hist.keys())]
    if not len(g):
        return hist
    g["kick"] = g.apply(kick_utc, axis=1)
    calls = 0
    for (sid, season), grp in g.groupby(["stadium_id", "season"]):
        if calls >= max_calls:
            break
        lat, lon, _ = M.STADIUMS[sid]
        q = {"latitude": lat, "longitude": lon, "hourly": "precipitation", "timezone": "UTC",
             "start_date": grp["kick"].min().strftime("%Y-%m-%d"),
             "end_date": (grp["kick"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}
        try:
            with urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(q), timeout=60) as r:
                d = json.loads(r.read())["hourly"]
        except Exception as e:  # noqa: BLE001
            print(f"WARN weather archive {sid} {season}: {e}")
            if calls == 0:
                return hist  # host unreachable; skip quietly
            continue
        calls += 1
        times = pd.to_datetime(d["time"]).tz_localize("UTC")
        pr = pd.Series(d["precipitation"], index=times).astype(float)
        for _, r in grp.iterrows():
            k = r["kick"].floor("h")
            w = pr[(pr.index >= k) & (pr.index < k + pd.Timedelta(hours=3))]
            if len(w) and w.notna().any():
                hist[r["game_id"]] = round(float(np.nanmean(w.values)), 2)
    with open(path, "w") as f:
        json.dump(hist, f, separators=(",", ":"))
    print(f"weather_hist: {len(hist)} games ({calls} archive calls)")
    return hist


if __name__ == "__main__":
    backfill(M.load_games(12))
