"""HYRAS daily Tmax and precipitation (1 km, EPSG:3035) -> cropland-weighted Kreis values per pentad, 1991-2025.

Each yearly file (~50-80 MB) is downloaded, reduced and deleted. Per Kreis, year and pentad:
  tmax   mean daily maximum temperature (°C)
  hot    mean number of days with Tmax >= 30 °C (share of cropland-weighted cells x days)
  pr     precipitation sum (mm)
Kreis and cropland weights come from the DWD 1 km grid (nearest cell to each HYRAS cell centre).
Output: data/grid/weather/<var>_<year>.npy  [73, K+1] float32, resumable.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

OUT = C.GRID / "weather"
TMP = C.RAW / "tmp"
FILES = {"tasmax": "air_temperature_max/tasmax_hyras_1_{y}_v6-1_de.nc",
         "pr": "precipitation/pr_hyras_1_{y}_v6-1_de.nc"}


def weights(ds):
    g = np.load(C.GRID / "grid.npz")
    X, Y = np.meshgrid(ds.x.values, ds.y.values)
    gx, gy = Transformer.from_crs("EPSG:3035", C.DWD_CRS, always_xy=True).transform(X, Y)
    ix = np.round((gx - g["x"][0]) / 1000).astype(int); iy = np.round((g["y"][0] - gy) / 1000).astype(int)
    ok = (ix >= 0) & (ix < len(g["x"])) & (iy >= 0) & (iy < len(g["y"]))
    kreis = np.zeros(X.shape, "int32"); crop = np.zeros(X.shape, "float32")
    kreis[ok] = g["kreis"][iy[ok], ix[ok]]; crop[ok] = np.nan_to_num(g["crop"][iy[ok], ix[ok]])
    return kreis.ravel(), crop.ravel() + 1e-3 * (kreis.ravel() > 0), int(g["kreis"].max())


def one(var, year, W):
    outs = [OUT / f"{v}_{year}.npy" for v in (["tmax", "hot"] if var == "tasmax" else ["pr"])]
    if all(o.exists() for o in outs):
        return "skip", W
    f = TMP / f"{var}_{year}.nc"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(f"{C.DWD}/hyras_de/" + FILES[var].format(y=year), f)
            break
        except Exception as e:
            print(var, year, "retry", e, flush=True)
            # older years may carry another version tag
            if "404" in str(e):
                FILES[var] = FILES[var].replace("v6-1", "v6-0")
    else:
        return "error", W
    with xr.open_dataset(f) as ds:
        if W is None:
            W = weights(ds)
        kreis, w, K = W
        a = ds[var].values.reshape(ds.sizes["time"], -1)
    f.unlink()
    a = np.where(np.isfinite(a), a, 0)
    m = kreis > 0
    kid, wm = kreis[m], w[m]
    wsum = np.bincount(kid, wm, K + 1)
    pent = np.minimum(np.arange(a.shape[0]) // 5, C.PENTADS - 1)
    daily = np.stack([np.bincount(kid, wm * d[m], K + 1) / np.maximum(wsum, 1e-9) for d in a])
    res = {}
    if var == "tasmax":
        hot = np.stack([np.bincount(kid, wm * (d[m] >= 30), K + 1) / np.maximum(wsum, 1e-9) for d in a])
        res["tmax"] = np.stack([daily[pent == p].mean(0) for p in range(C.PENTADS)])
        res["hot"] = np.stack([hot[pent == p].sum(0) for p in range(C.PENTADS)])
    else:
        res["pr"] = np.stack([daily[pent == p].sum(0) for p in range(C.PENTADS)])
    for k, v in res.items():
        np.save(OUT / f"{k}_{year}.npy", v.astype("float32"))
    return "ok", W


def main():
    OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    W = None
    for var in sys.argv[1:] or FILES:
        for y in C.YEARS:
            s, W = one(var, y, W)
            print(var, y, s, flush=True)


if __name__ == "__main__":
    main()
