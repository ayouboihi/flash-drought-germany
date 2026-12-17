"""Kreis x year x crop feature table: drought, heat and rain per crop stage.

Soil moisture under wheat drives the winter crops, under maize the maize crops. For each stage
(between consecutive boundaries of data/stages.csv) and for the whole season:
  fd     mean share of cropland in flash drought            slow   mean share in slow drought
  pmin   lowest soil-moisture percentile                    pmean  mean percentile
  tmax   mean daily maximum temperature                     hot    days with Tmax >= 30 °C
  pr     precipitation sum
plus fd_onset_share: share of cropland where a flash drought started in the season.
Output: data/features.csv (one row per ags, year, crop with yield anomaly as target).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

CROPS = {"ww": ("wheat", "ww"), "wb": ("wheat", "wb"), "wrape": ("wheat", "wrape"),
         "silage_maize": ("maize", "maize"), "grain_maize": ("maize", "maize")}
STAGE_NAMES = {"ww": ["tiller", "stem", "flower", "fill"], "wb": ["tiller", "stem", "fill"],
               "wrape": ["veg", "flower", "pod"], "maize": ["veg", "stem", "flower", "fill"]}


def stage_stats(kp, wx, i, k, a, b):
    sl = slice(a, max(b, a + 1))
    return {"fd": kp["flash"][i, sl, k].mean(), "slow": kp["slow"][i, sl, k].mean(),
            "pmin": kp["pct"][i, sl, k].min(), "pmean": kp["pct"][i, sl, k].mean(),
            "tmax": wx["tmax"][i][sl, k].mean(), "hot": wx["hot"][i][sl, k].sum(), "pr": wx["pr"][i][sl, k].sum()}


def main():
    y = pd.read_csv(C.ROOT / "data" / "yields.csv", dtype={"ags": str})
    y = y[y.year.isin(C.YEARS) & y.crop.isin(list(CROPS))]
    st = pd.read_csv(C.ROOT / "data" / "stages.csv", dtype={"ags": str}).set_index(["ags", "year", "group"])
    wx = {v: [np.load(C.GRID / "weather" / f"{v}_{yr}.npy") for yr in C.YEARS] for v in ("tmax", "hot", "pr")}
    kps = {s: np.load(C.GRID / "fd" / f"{s}_kreis_pentad.npz") for s in ("wheat", "maize")}
    yearly = {s: np.load(C.GRID / "fd" / f"{s}_yearly.npz") for s in ("wheat", "maize")}
    cells = {s: np.load(C.GRID / "fd" / f"{s}_cells.npz") for s in ("wheat", "maize")}
    ags = list(kps["wheat"]["ags"]); kidx = {a: j + 1 for j, a in enumerate(ags)}
    # share of cropland with a flash-drought onset in the season, per Kreis and year
    onset_share = {}
    for s in ("wheat", "maize"):
        kid, w = cells[s]["kreis"], cells[s]["crop"] + 1e-3
        ev = yearly[s]["events"] > 0
        onset_share[s] = np.stack([np.bincount(kid, w * e, len(ags) + 1) for e in ev]) / np.bincount(kid, w, len(ags) + 1)

    rows = []
    for r in y.itertuples():
        if r.ags not in kidx:
            continue
        sm, grp = CROPS[r.crop]
        i, k = C.YEARS.index(r.year), kidx[r.ags]
        b = st.loc[(r.ags, r.year, grp)].dropna().astype(int).tolist()
        kp = {n: kps[sm][n] for n in ("pct", "flash", "slow")}
        f = {"ags": r.ags, "year": r.year, "crop": r.crop, "anom": r.anom, "yield": r[4],   # 'yield' is a keyword: positional field
             "area": r.area, "fd_onset_share": onset_share[sm][i, k]}
        for name, a0, a1 in zip(STAGE_NAMES[grp], b[:-1], b[1:]):
            for key, v in stage_stats(kp, wx, i, k, a0, a1).items():
                f[f"{key}_{name}"] = v
        for key, v in stage_stats(kp, wx, i, k, b[0], b[-1]).items():
            f[f"{key}_season"] = v
        f["pmean_start"] = kp["pct"][i, b[0], k]
        rows.append(f)
    d = pd.DataFrame(rows)
    d.to_csv(C.ROOT / "data" / "features.csv", index=False)
    print(d.shape, d.groupby("crop").size().to_dict())
    print(d[d.crop == "ww"].groupby("year")[["fd_season", "slow_season", "anom"]].mean().loc[[2003, 2018, 2019, 2022]].round(3))


if __name__ == "__main__":
    main()
