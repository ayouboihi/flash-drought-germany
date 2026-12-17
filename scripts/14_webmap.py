"""Web map data (docs/): 1 km flash-drought layers as Web-Mercator PNGs, Kreis GeoJSON with statistics, meta.json.

Layers
  fdl_<crop>   flash-drought frequency 2008-2025 (% of seasons), cropland only
  fdc_<crop>   change vs 1991-2007 (percentage points)
Kreis properties: name, frequencies, yield anomaly 2018 and 2022, mean drought-related loss (SHAP), outlook 2050.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

DOCS = C.DOCS; (DOCS / "layers").mkdir(parents=True, exist_ok=True); (DOCS / "data").mkdir(exist_ok=True)
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_B = [10, 20, 30, 40, 50, 60]
DIV = ["#1757ac", "#6aabf1", "#b6d5f8", "#efefef", "#f8c3a6", "#f18a59", "#dc3c3d"]
DIV_B = [-20, -10, -3, 3, 10, 20]
LOSS = ["#fde0d0", "#f8c3a6", "#f4a37e", "#f18a59", "#e5643f", "#dc3c3d", "#a8282a"]
LOSS_B = [1, 2, 3, 4, 5, 7]
LAYERS = {"fdl": dict(colors=SEQ, breaks=SEQ_B, label="Seasons with a flash drought 2008–2025, % of years"),
          "fdc": dict(colors=DIV, breaks=DIV_B, label="Change vs 1991–2007, percentage points"),
          "loss": dict(colors=LOSS, breaks=LOSS_B, label="Mean drought-related yield loss 1991–2025, %"),
          "a2018": dict(colors=DIV[::-1], breaks=[-20, -10, -3, 3, 10, 20], label="Yield anomaly 2018, %"),
          "a2022": dict(colors=DIV[::-1], breaks=[-20, -10, -3, 3, 10, 20], label="Yield anomaly 2022, %"),
          "o2050": dict(colors=DIV, breaks=DIV_B, label="Severe dryness in the sensitive stage, change by 2050 (SSP2-4.5), pp")}


def rgba(hexes):
    return np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] + [255] for h in hexes], "uint8")


def png(arr, breaks, colors, name, src_tr):
    dst_crs = "EPSG:3857"
    h, w = arr.shape
    tr, W, H = calculate_default_transform(C.DWD_CRS, dst_crs, w, h, *rasterio_bounds(src_tr, w, h), resolution=1000)
    out = np.full((H, W), np.nan, "float32")
    reproject(arr, out, src_transform=src_tr, src_crs=C.DWD_CRS, dst_transform=tr, dst_crs=dst_crs,
              resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    idx = np.digitize(out, breaks)
    img = rgba(colors)[np.clip(idx, 0, len(colors) - 1)]
    img[~np.isfinite(out)] = 0
    Image.fromarray(img, "RGBA").save(DOCS / "layers" / f"{name}.png", optimize=True)
    from pyproj import Transformer
    t = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
    x0, y0 = t.transform(tr.c, tr.f + tr.e * H); x1, y1 = t.transform(tr.c + tr.a * W, tr.f)
    return [[round(y0, 5), round(x0, 5)], [round(y1, 5), round(x1, 5)]]


def rasterio_bounds(tr, w, h):
    return tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f


def main():
    g = np.load(C.GRID / "grid.npz")
    tr = from_origin(g["x"][0] - 500, g["y"][0] + 500, 1000, 1000)
    bounds = None
    kstats = {}
    for crop in C.CROPS:
        t = np.load(C.GRID / "fd" / f"{crop}_trend.npz"); c = np.load(C.GRID / "fd" / f"{crop}_cells.npz")
        for key, v in (("fdl", 100 * t["freq_late"]), ("fdc", 100 * (t["freq_late"] - t["freq_early"]))):
            a = np.full(g["kreis"].size, np.nan, "float32"); a[c["cells"]] = v
            a = a.reshape(g["kreis"].shape); a[np.nan_to_num(g["crop"]) < 0.1] = np.nan
            bounds = png(a, LAYERS[key]["breaks"], LAYERS[key]["colors"], f"{key}_{crop}", tr)
        w = c["crop"] + 1e-3; K = len(g["ags"]) + 1
        ws = np.bincount(c["kreis"], w, K)
        kstats[f"fe_{crop}"] = np.bincount(c["kreis"], w * t["freq_early"], K) / ws * 100
        kstats[f"fl_{crop}"] = np.bincount(c["kreis"], w * t["freq_late"], K) / ws * 100

    k = gpd.read_file(C.VG250, layer="vg250_krs", columns=["AGS", "GEN", "BEZ", "GF"])
    k = k[k.GF == 4].dissolve("AGS", aggfunc="first").reset_index()
    k.loc[k.AGS == "06415", "AGS"] = "06435"
    k = k.dissolve("AGS", aggfunc="first").reset_index().set_index("AGS").loc[g["ags"]].reset_index()
    for key, v in kstats.items():
        k[key] = np.round(v[1:], 1)
    y = pd.read_csv(C.ROOT / "data" / "yields.csv", dtype={"ags": str})
    for yr in (2018, 2022):
        for crop, short in (("ww", "w"), ("silage_maize", "m")):
            m = y[(y.year == yr) & (y.crop == crop)].set_index("ags").anom * 100
            k[f"a{yr}_{short}"] = k.AGS.map(m).round(1)
    s = pd.read_csv(C.OUT / "shap_groups.csv", dtype={"ags": str})
    s["dry"] = np.minimum(s.soil + s.rain + s.flash + s.slow, 0)
    for crop, short in (("ww", "w"), ("silage_maize", "m")):
        k[f"loss_{short}"] = k.AGS.map(-100 * s[s.crop == crop].groupby("ags").dry.mean()).round(1)
    o = C.OUT / "outlook_kreis.csv"
    if o.exists():
        o = pd.read_csv(o, dtype={"ags": str})
        for crop, short in (("ww", "w"), ("silage_maize", "m")):
            x = o[(o.crop == crop) & (o.scenario == "ssp245") & (o.period == 2050)]
            d = x.groupby("ags").apply(lambda q: 100 * (q.severe_fut.median() - q.severe_base.median()))
            k[f"o2050_{short}"] = k.AGS.map(d).round(1)
    k["name"] = k.GEN + np.where(k.BEZ.str.contains("Stadt"), " (Stadt)", "")
    k = k.drop(columns=["GEN", "BEZ", "GF"]).to_crs("EPSG:4326")
    k["geometry"] = k.geometry.simplify(0.004, preserve_topology=True)
    k.to_file(DOCS / "data" / "kreise.geojson", driver="GeoJSON", COORDINATE_PRECISION=4)

    nat = pd.read_csv(C.OUT / "national_share.csv")
    trend = pd.read_csv(C.OUT / "trend_summary.csv").set_index("crop")
    skill = pd.read_csv(C.OUT / "skill.csv")
    sk = skill[(skill.model == "xgb") & (skill.cv == "loyo")].set_index("crop")
    eff = pd.read_csv(C.OUT / "flash_effect.csv").set_index("crop")
    meta = dict(bounds=bounds, layers=LAYERS,
                national=dict(years=nat.year.tolist(), wheat=(100 * nat.wheat).round(1).tolist(),
                              maize=(100 * nat.maize).round(1).tolist()),
                trend={c: dict(early=round(100 * trend.loc[c, "freq_1991_2007"], 1),
                               late=round(100 * trend.loc[c, "freq_2008_2025"], 1),
                               pent_early=round(float(trend.loc[c, "pentads_1991_2007"]), 1),
                               pent_late=round(float(trend.loc[c, "pentads_2008_2025"]), 1)) for c in C.CROPS},
                skill={c: dict(r2=round(sk.loc[c, "r2"], 2), r_nat=round(sk.loc[c, "r_national"], 2))
                       for c in sk.index},
                effect={c: dict(d=round(eff.loc[c, "diff_pct"], 1), lo=round(eff.loc[c, "lo"], 1),
                                hi=round(eff.loc[c, "hi"], 1)) for c in eff.index},
                has_outlook="o2050_m" in k.columns)
    (DOCS / "data" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("Kreise", len(k), "layers", sorted(p.name for p in (DOCS / "layers").glob("*.png")))


if __name__ == "__main__":
    main()
