"""Monthly climate change signals from NEX-GDDP-CMIP6 (0.25°, bias-adjusted, Planetary Computer, no login).

Six models spanning low to high climate sensitivity; tasmax (monthly mean) and pr (monthly sum) over Germany for
baseline 2010-2014 (historical) and the periods 2029-2033 ("2030") and 2049-2053 ("2050") under SSP2-4.5 and
SSP5-8.5. Deltas per Kreis and month: additive for Tmax, ratio for precipitation (capped 0.5-2).
Output: data/grid/cmip6/<model>_<scenario>_<year>.npz (resumable), data/cmip6_deltas.csv
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import aiohttp
import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

MODELS = ["ACCESS-CM2", "EC-Earth3", "GFDL-ESM4", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
PERIODS = {"base": range(2005, 2015), "2030": range(2026, 2036), "2050": range(2046, 2056)}
# downloads are slow (~2 min per model-year): only the 5 central years of each period are fetched; the deltas
# use every year present in the period (at least 4)
CORE = {"base": range(2010, 2015), "2030": range(2029, 2034), "2050": range(2049, 2054)}
SCEN = ("ssp245", "ssp585")
OUTDIR = C.GRID / "cmip6"
BOX = dict(lat=slice(47.0, 55.25), lon=slice(5.75, 15.25))


def jobs():
    for m in MODELS:
        for y in CORE["base"]:
            yield m, "historical", y
        for s in SCEN:
            for p in ("2030", "2050"):
                for y in CORE[p]:
                    yield m, s, y


def run(job):
    m, s, y = job
    out = OUTDIR / f"{m}_{s}_{y}.npz"
    if out.exists():
        return "skip"
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    items = list(cat.search(collections=["nasa-nex-gddp-cmip6"], query={
        "cmip6:model": {"eq": m}, "cmip6:scenario": {"eq": s}, "cmip6:year": {"eq": y}}).items())
    if not items:
        return "missing"
    res = {}
    for var in ("tasmax", "pr"):
        for attempt in range(3):
            try:
                to = aiohttp.ClientTimeout(total=900, sock_read=120)
                with fsspec.filesystem("https", client_kwargs={"timeout": to}).open(items[0].assets[var].href) as f:
                    a = xr.open_dataset(f, engine="h5netcdf")[var].sel(**BOX).load()
                break
            except Exception as e:
                if attempt == 2:
                    return f"error {e}"[:120]
                time.sleep(15)
        mon = a.time.dt.month
        if var == "tasmax":
            res[var] = (a - 273.15).groupby(mon).mean().values.astype("float32")
        else:
            res[var] = (a * 86400).groupby(mon).sum().values.astype("float32")
        res["lat"], res["lon"] = a.lat.values, a.lon.values
    np.savez_compressed(out, **res)
    return "ok"


def deltas():
    g = np.load(C.GRID / "grid.npz")
    k = gpd.read_file(C.VG250, layer="vg250_krs", columns=["AGS", "GF"])
    k = k[k.GF == 4].dissolve("AGS").reset_index()
    k.loc[k.AGS == "06415", "AGS"] = "06435"
    k = k.dissolve("AGS").reset_index().set_index("AGS").loc[g["ags"]].to_crs(C.DWD_CRS)
    cen = k.geometry.centroid.to_crs("EPSG:4326")
    rows = []
    for m in MODELS:
        def mean(scen, years):
            fs = [np.load(OUTDIR / f"{m}_{scen}_{y}.npz") for y in years if (OUTDIR / f"{m}_{scen}_{y}.npz").exists()]
            if len(fs) < 4:
                return None
            return {v: np.mean([f[v] for f in fs], 0) for v in ("tasmax", "pr")}, fs[0]["lat"], fs[0]["lon"]
        b = mean("historical", PERIODS["base"])
        if b is None:
            continue
        (bv, lat, lon) = b
        # nearest land cell (NEX-GDDP is land only: coastal centroids may fall on sea cells)
        vy, vx = np.where(np.isfinite(bv["tasmax"][6]))
        d2 = ((lat[vy][:, None] - cen.y.values[None]) ** 2
              + ((lon[vx][:, None] - cen.x.values[None]) * np.cos(np.radians(51))) ** 2)
        j = d2.argmin(0)
        iy, ix = vy[j], vx[j]
        for s in SCEN:
            for p in ("2030", "2050"):
                f = mean(s, PERIODS[p])
                if f is None:
                    continue
                fv = f[0]
                dt = fv["tasmax"][:, iy, ix] - bv["tasmax"][:, iy, ix]
                rp = np.clip(fv["pr"][:, iy, ix] / np.maximum(bv["pr"][:, iy, ix], 1e-3), 0.5, 2.0)
                for mo in range(12):
                    rows.append(pd.DataFrame({"ags": g["ags"], "model": m, "scenario": s, "period": p,
                                              "month": mo + 1, "dtmax": dt[mo], "rpr": rp[mo]}))
    d = pd.concat(rows)
    d.to_csv(C.ROOT / "data" / "cmip6_deltas.csv", index=False)
    print(d.groupby(["scenario", "period"])[["dtmax", "rpr"]].median().round(2))
    js = d[d.month.isin([6, 7, 8])].groupby(["scenario", "period"])[["dtmax", "rpr"]].median().round(2)
    print("summer (JJA)\n", js)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if "deltas" not in sys.argv:
        js = list(jobs())
        with ThreadPoolExecutor(int(os.environ.get("THREADS", 4))) as ex:
            futs = {ex.submit(run, j): j for j in js}
            for f in as_completed(futs):
                print(*futs[f], f.result(), flush=True)
    deltas()


if __name__ == "__main__":
    main()
