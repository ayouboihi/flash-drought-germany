"""Kreis index and cropland fraction on the DWD 1 km grid (EPSG:31467).

- Kreis: VG250 Kreise rasterised by cell centre (Kreise with < 5 cells also take touched cells).
- Cropland: ESA WorldCover 2021 class 40, sampled at 100 m (Planetary Computer, no login) in 50 km strips,
  fraction per 1 km cell.
Output: data/grid/grid.npz (x, y, kreis int index, ags list, crop fraction float32).
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import stackstac
from pyproj import Transformer
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
STRIP = 50          # km per strip


def main():
    g = np.load(C.GRID / "sm" / "grid.npz"); x, y = g["x"], g["y"]
    ny, nx = len(y), len(x)
    tr = from_origin(x[0] - 500, y[0] + 500, 1000, 1000)

    k = gpd.read_file(C.VG250, layer="vg250_krs", columns=["AGS", "GF"])
    k = k[k.GF == 4].dissolve("AGS").reset_index().to_crs(C.DWD_CRS)      # land area only
    k.loc[k.AGS == "06415", "AGS"] = "06435"                                 # Hanau back into Main-Kinzig
    k = k.dissolve("AGS").reset_index()
    ags = list(k.AGS)
    kreis = features.rasterize(((geom, i + 1) for i, geom in enumerate(k.geometry)), (ny, nx), transform=tr,
                               fill=0, dtype="int16")
    cnt = np.bincount(kreis.ravel(), minlength=len(ags) + 1)
    for i in np.where(cnt[1:] < 5)[0]:
        t = features.rasterize([(k.geometry[i], 1)], (ny, nx), transform=tr, all_touched=True, dtype="uint8")
        kreis[(t == 1) & (kreis == 0)] = i + 1
    print("Kreise", len(ags), "cells", (kreis > 0).sum())

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    crop = np.full((ny, nx), np.nan, "float32")
    to_ll = Transformer.from_crs(C.DWD_CRS, "EPSG:4326", always_xy=True)
    for r0 in range(0, ny, STRIP):
        r1 = min(ny, r0 + STRIP)
        b = (x[0] - 500, y[r1 - 1] - 500, x[-1] + 500, y[r0] + 500)
        xs, ys = to_ll.transform([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]])
        items = cat.search(collections=["esa-worldcover"], bbox=[min(xs), min(ys), max(xs), max(ys)],
                           datetime="2021").item_collection()
        da = stackstac.stack(items, assets=["map"], epsg=31467, resolution=100, bounds=b, dtype="float32",
                             fill_value=np.float32(np.nan), rescale=False, snap_bounds=False,
                             resampling=Resampling.nearest)
        a = stackstac.mosaic(da, dim="time").isel(band=0).values
        h, w = (r1 - r0) * 10, nx * 10
        a = a[:h, :w].reshape(r1 - r0, 10, nx, 10)
        n = np.isfinite(a).sum((1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            crop[r0:r1] = np.where(n > 0, (a == 40).sum((1, 3)) / n, np.nan)
        print("rows", r0, r1, "crop mean", np.nanmean(crop[r0:r1]).round(3), flush=True)

    np.savez_compressed(C.GRID / "grid.npz", x=x, y=y, kreis=kreis, ags=np.array(ags), crop=crop)
    inside = kreis > 0
    print("Germany cropland share", np.nanmean(crop[inside]).round(3))


if __name__ == "__main__":
    main()
