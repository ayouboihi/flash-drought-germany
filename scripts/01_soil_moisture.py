"""DWD daily soil moisture under winter wheat and maize (1 km, % plant-available water, 0-60 cm), 1991-2025.

Each yearly file is ~133 MB; it is downloaded, reduced to 73 pentad means (5-day steps, the last one 5-6 days)
stored as uint8 (% nFK, 255 = no data), and deleted, so the whole record needs well under 1 GB.
Output: data/grid/sm/<crop>_<year>.npz (sm [73, y, x] uint8), data/grid/sm/grid.npz (x, y), resumable.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

OUT = C.GRID / "sm"
TMP = C.RAW / "tmp"


def pentad_index(n_days):
    p = np.minimum(np.arange(n_days) // 5, C.PENTADS - 1)
    return p


def one(crop, year):
    out = OUT / f"{crop}_{year}.npz"
    if out.exists():
        return "skip"
    url = f"{C.DWD}/soil_moisture/{crop}/{year}/grids_germany_daily_soil_moisture_{crop}_{year}_{C.DEPTH}_v1.nc"
    f = TMP / f"{crop}_{year}.nc"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, f)
            break
        except Exception as e:
            print(crop, year, "retry", attempt, e, flush=True)
    else:
        return "error"
    with xr.open_dataset(f) as ds:
        v = ds["paws"]
        p = pentad_index(v.sizes["time"])
        sm = np.full((C.PENTADS, v.sizes["y"], v.sizes["x"]), 255, "uint8")
        for k in range(C.PENTADS):
            a = v.isel(time=np.where(p == k)[0]).mean("time").values
            sm[k] = np.where(np.isfinite(a), np.clip(np.round(a), 0, 254), 255).astype("uint8")
        if not (OUT / "grid.npz").exists():
            np.savez(OUT / "grid.npz", x=ds.x.values, y=ds.y.values)
    np.savez_compressed(out, sm=sm)
    f.unlink()
    return "ok"


def main():
    OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    crops = sys.argv[1:] or C.CROPS
    for crop in crops:
        for y in C.YEARS:
            print(crop, y, one(crop, y), flush=True)


if __name__ == "__main__":
    main()
