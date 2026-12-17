"""Crop stages per Kreis and year from DWD phenology (annual reporters), 1991-2025.

Phase dates (day of year) per station are averaged over the stations within 60 km of the Kreis centroid
(median, >= 3 stations); otherwise the national median of that year plus the Kreis's mean offset.
Stage boundaries (pentad index 0-72) per crop group:
  winter cereals (ww; wb uses its own file):  1 Mar | shooting 15 | heading 18 | milk 19 (wb: midpoint) | yellow 21
  rapeseed:                                    1 Mar | buds 17 | flowering 5 | full ripeness 22
  maize (silage, grain):                       emergence 12 | growth in height 67 | tassel 65 | milk 19 | wax 20
Output: data/stages.csv (ags, year, group, b0..bk as pentads).
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

R = C.RAW / "phenology"
GROUPS = {"ww": ("Winterweizen", [15, 18, 19, 21]),
          "wb": ("Wintergerste", [15, 18, 21]),
          "wrape": ("Winterraps", [17, 5, 22]),
          "maize": ("Mais", [12, 67, 65, 19, 20])}
MAR1 = 59 // 5      # pentad of 1 March


def load(name):
    files = sorted(R.glob(f"PH_Jahresmelder_Landwirtschaft_Kulturpflanze_{name}_*.txt"))
    d = pd.concat(pd.read_csv(f, sep=";", skipinitialspace=True,
                              usecols=["Stations_id", "Referenzjahr", "Phase_id", "Jultag"]) for f in files)
    d = d[d.Referenzjahr.isin(C.YEARS)].drop_duplicates(["Stations_id", "Referenzjahr", "Phase_id"])
    return d


def main():
    st = pd.read_csv(R / "PH_Beschreibung_Phaenologie_Stationen_Jahresmelder.txt", sep=";", encoding="latin1",
                     skipinitialspace=True)
    st.columns = [c.strip() for c in st.columns]
    st = gpd.GeoDataFrame(st[["Stations_id"]], geometry=gpd.points_from_xy(st["geograph.Laenge"],
                          st["geograph.Breite"]), crs="EPSG:4326").to_crs(C.DWD_CRS)
    g = np.load(C.GRID / "grid.npz")
    k = gpd.read_file(C.VG250, layer="vg250_krs", columns=["AGS", "GF"])
    k = k[k.GF == 4].dissolve("AGS").reset_index().to_crs(C.DWD_CRS)
    k.loc[k.AGS == "06415", "AGS"] = "06435"
    k = k.dissolve("AGS").reset_index().set_index("AGS").loc[g["ags"]]
    cen = k.geometry.centroid
    sx, sy = st.geometry.x.values, st.geometry.y.values
    near = {a: set(st.Stations_id.values[np.hypot(sx - p.x, sy - p.y) < 60_000]) for a, p in cen.items()}

    rows = []
    for grp, (name, phases) in GROUPS.items():
        d = load(name)
        d = d[d.Phase_id.isin(phases)]
        nat = d.groupby(["Referenzjahr", "Phase_id"]).Jultag.median()
        for a, ids in near.items():
            loc = d[d.Stations_id.isin(ids)]
            agg = loc.groupby(["Referenzjahr", "Phase_id"]).Jultag.agg(["median", "count"])
            agg = agg[agg["count"] >= 3]["median"]
            off = (agg - nat.reindex(agg.index)).groupby(level=1).mean()       # Kreis offset per phase
            for yr in C.YEARS:
                doy = []
                for ph in phases:
                    if (yr, ph) in agg.index:
                        v = agg[(yr, ph)]
                    elif (yr, ph) in nat.index:
                        v = nat[(yr, ph)] + off.get(ph, 0)
                    else:   # 2025 not yet in the files for some phases: long-term Kreis mean
                        v = nat.xs(ph, level=1).median() + off.get(ph, 0)
                    doy.append(v)
                b = [min(72, int(v - 1) // 5) for v in doy]
                if grp != "maize":
                    b = [MAR1] + b
                b = list(np.maximum.accumulate(b))
                rows.append([a, yr, grp] + b)
    cols = max(len(r) for r in rows) - 3
    out = pd.DataFrame([r + [np.nan] * (cols + 3 - len(r)) for r in rows],
                       columns=["ags", "year", "group"] + [f"b{i}" for i in range(cols)])
    out.to_csv(C.ROOT / "data" / "stages.csv", index=False)
    print(out.groupby("group")[[f"b{i}" for i in range(cols)]].median())
    print(out[(out.group == "ww")].groupby("year").b2.median().loc[[2003, 2018, 2022, 2025]])


if __name__ == "__main__":
    main()
