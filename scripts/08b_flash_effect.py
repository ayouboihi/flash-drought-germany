"""Does the speed of drought onset matter for yields, beyond how dry the soil gets?

1. Ablation: leave-one-year-out XGBoost skill with and without the flash/slow drought features.
2. Matched comparison: Kreis-years whose soil-moisture minimum in the sensitive stage is below the 10th
   percentile, split by whether a flash drought occurred in that stage; yield anomalies compared within
   bins of the stage minimum percentile and the stage Tmax (so the comparison is at equal dryness and heat).
Output: outputs/flash_effect.csv, outputs/flash_ablation.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

s = importlib.util.spec_from_file_location("m", C.ROOT / "scripts" / "08_models.py")
M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
STAGE = {"ww": "flower", "wb": "fill", "wrape": "flower", "silage_maize": "flower"}


def main():
    d = pd.read_csv(C.ROOT / "data" / "features.csv", dtype={"ags": str})
    d = d[d.anom.between(-0.8, 0.8)]
    abl, eff = [], []
    for crop in M.CROPS:
        c = d[d.crop == crop].dropna(axis=1, how="all").dropna().reset_index(drop=True)
        feats = [f for f in c.columns if f not in ("ags", "year", "crop", "anom", "yield", "area")]
        nofd = [f for f in feats if not f.startswith(("fd_", "slow_"))]
        for name, fs in {"all": feats, "no_onset_speed": nofd}.items():
            p = M.cv(c[fs].values.astype("float32"), c.anom.values, c.year.values, lambda: xgb.XGBRegressor(**M.XGB))
            r = M.skill(c.anom.values, p); r.update(crop=crop, features=name); abl.append(r)
            print(crop, name, round(r["r2"], 3), round(r["hit"], 3), flush=True)
        st = STAGE[crop]
        x = c[c[f"pmin_{st}"] <= 10].copy()
        x["flash"] = x[f"fd_{st}"] >= 0.3
        x["pbin"] = pd.cut(x[f"pmin_{st}"], [-1, 3, 6, 10])
        x["tbin"] = pd.qcut(x[f"tmax_{st}"], 3, labels=False, duplicates="drop")
        g = x.groupby(["pbin", "tbin", "flash"], observed=True).anom.agg(["mean", "count"]).unstack("flash")
        g = g.dropna()
        g = g[(g[("count", True)] >= 20) & (g[("count", False)] >= 20)]
        wts = np.minimum(g[("count", True)], g[("count", False)])
        diff = np.average(g[("mean", True)] - g[("mean", False)], weights=wts)
        # bootstrap over years for an interval
        yrs = x.year.unique(); rng = np.random.default_rng(0); bs = []
        for _ in range(500):
            xb = pd.concat([x[x.year == y] for y in rng.choice(yrs, len(yrs))])
            gb = xb.groupby(["pbin", "tbin", "flash"], observed=True).anom.mean().unstack("flash").dropna()
            gb = gb.loc[gb.index.intersection(g.index)]
            if len(gb):
                bs.append(np.average(gb[True] - gb[False], weights=wts.loc[gb.index]))
        eff.append(dict(crop=crop, stage=st, n_flash=int(x.flash.sum()), n_slow=int((~x.flash).sum()),
                        diff_pct=100 * diff, lo=100 * np.percentile(bs, 5), hi=100 * np.percentile(bs, 95)))
        print(eff[-1], flush=True)
    pd.DataFrame(abl).to_csv(C.OUT / "flash_ablation.csv", index=False)
    pd.DataFrame(eff).to_csv(C.OUT / "flash_effect.csv", index=False)


if __name__ == "__main__":
    main()
