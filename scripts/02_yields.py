"""Kreis crop yields 1979-2025 and yield anomalies.

Sources: Thünen harmonised yields 1979-2021 (397 Kreise, 2020 boundaries; Duden et al., 2024) and
Regionalstatistik table 41241-01-03-4 for 2022-2025 (dt/ha -> t/ha). Eisenach (16056, merged into the
Wartburgkreis in 2021) and Hanau (06415, kreisfrei since 2026) are dropped: tiny cropland, so the units
stay comparable over time (396 Kreise).

Anomaly = yield / robust trend - 1 (relative), trend = Huber-weighted quadratic in year per Kreis and crop,
fitted on 1979-2025 with >= 25 years. Output: data/yields.csv (ags, year, crop, yield, area, trend, anom).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

RS_COLS = ["year", "ags", "name", "ww", "rye", "wb", "sb", "oats", "triticale", "potat_tot", "sugarbeet", "wrape",
           "silage_maize"]
DROP = {"16056", "06415"}


def thuenen():
    t = pd.read_csv(C.RAW / "thuenen" / "Final_data.csv", dtype={"district_no": str})
    t = t[t["var"].isin(C.YIELD_CROPS) & (t.outlier == 0)]
    w = t.pivot_table(index=["district_no", "year", "var"], columns="measure", values="value").reset_index()
    w.columns.name = None
    return w.rename(columns={"district_no": "ags", "var": "crop", "yield": "yield"})


def regionalstatistik(keep):
    raw = open(C.RAW / "regionalstatistik" / "41241-01-03-4_2022-2025.csv", encoding="latin1").read().splitlines()
    d = pd.DataFrame([l.split(";") for l in raw if l[:4].isdigit()], columns=RS_COLS)
    d = d[d.ags.isin(keep)]
    d = d.melt(id_vars=["year", "ags"], value_vars=RS_COLS[3:], var_name="crop", value_name="yield")
    d["yield"] = pd.to_numeric(d["yield"].str.replace(",", "."), errors="coerce") / 10
    d["year"] = d.year.astype(int)
    return d.dropna(subset=["yield"])


def huber_trend(x, y, it=20, k=1.345):
    X = np.c_[np.ones_like(x), x, x ** 2]
    w = np.ones_like(y)
    for _ in range(it):
        b = np.linalg.lstsq(X * w[:, None] ** .5, y * w ** .5, rcond=None)[0]
        r = y - X @ b
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = np.minimum(1, k * s / np.maximum(np.abs(r), 1e-12))
    return X @ b


def main():
    t = thuenen()
    keep = set(t.ags) - DROP
    t = t[t.ags.isin(keep)]
    r = regionalstatistik(keep)
    # area for 2022-2025: mean of the census years 2016-2021 (only used as a weight)
    a = t[t.year >= 2016].groupby(["ags", "crop"]).area.mean().rename("area").reset_index()
    r = r.merge(a, on=["ags", "crop"], how="left")
    d = pd.concat([t[["ags", "year", "crop", "yield", "area"]], r[["ags", "year", "crop", "yield", "area"]]])
    d = d[d["yield"] > 0].sort_values(["crop", "ags", "year"]).reset_index(drop=True)
    # areas exist only in census years (every 2-4 years): interpolate within each Kreis and crop
    d["area"] = d.groupby(["crop", "ags"]).area.transform(
        lambda a: a.interpolate(limit_direction="both"))

    d["trend"] = np.nan
    for (_, _), g in d.groupby(["crop", "ags"]):
        if len(g) >= 25:
            x = (g.year.values - 2000) / 10.
            d.loc[g.index, "trend"] = huber_trend(x, g["yield"].values)
    d["anom"] = d["yield"] / d.trend - 1
    d.to_csv(C.ROOT / "data" / "yields.csv", index=False)

    print(d.groupby("crop").agg(kreise=("ags", "nunique"), years=("year", "nunique"), n=("anom", "count")))
    # national area-weighted anomaly per year for the main crops
    m = d.dropna(subset=["anom", "area"])
    nat = m.groupby(["crop", "year"]).apply(lambda g: np.average(g.anom, weights=g.area)).unstack(0)
    print((nat[["ww", "wb", "wrape", "silage_maize"]].loc[2000:] * 100).round(1))


if __name__ == "__main__":
    main()
