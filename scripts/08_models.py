"""Yield-anomaly models per crop: XGBoost (+ SHAP) and ridge baseline, validated out of sample.

Validation
  LOYO  leave-one-year-out: the model for year t never sees year t (e.g. 2018 is predicted blind)
  LORO  leave-region-out: one Bundesland at a time
Skill: R², RMSE of the relative anomaly, and detection of loss years (anomaly < -10 %): hit rate and
false-alarm ratio with the same threshold on the prediction.
Attribution: grouped SHAP values (flash drought, slow drought, soil moisture level, heat, rain) of the final
model, per Kreis and year; the "flash-drought loss" is the negative part of the flash-drought group.
Output: outputs/skill.csv, outputs/predictions.csv, outputs/shap_groups.csv, outputs/shap_<crop>.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7,
           min_child_weight=10, reg_lambda=2.0, n_jobs=8, tree_method="hist")
GROUPS = {"flash": ("fd_",), "slow": ("slow_",), "soil": ("pmin_", "pmean_"), "heat": ("tmax_", "hot_"),
          "rain": ("pr_",)}
CROPS = ("ww", "wb", "wrape", "silage_maize")


def group_of(col):
    for g, pre in GROUPS.items():
        if col.startswith(pre):
            return g
    return "other"


def skill(y, p):
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    loss, ploss = y < -0.10, p < -0.10
    hit = (loss & ploss).sum() / max(loss.sum(), 1)
    far = (ploss & ~loss).sum() / max(ploss.sum(), 1)
    return dict(r2=r2, rmse=np.sqrt(((y - p) ** 2).mean()), hit=hit, far=far, n=len(y), n_loss=int(loss.sum()))


def cv(X, y, groups, make):
    p = np.full(len(y), np.nan)
    for gval in np.unique(groups):
        te = groups == gval
        m = make().fit(X[~te], y[~te])
        p[te] = m.predict(X[te])
    return p


def main():
    d = pd.read_csv(C.ROOT / "data" / "features.csv", dtype={"ags": str})
    d = d[d.anom.between(-0.8, 0.8)]                    # drop a few reporting errors
    res, preds, shap_rows = [], [], []
    for crop in CROPS:
        c = d[d.crop == crop].dropna(axis=1, how="all").dropna().reset_index(drop=True)
        feats = [f for f in c.columns if f not in ("ags", "year", "crop", "anom", "yield", "area")]
        X, y = c[feats].values.astype("float32"), c.anom.values
        land = c.ags.str[:2].values
        out = c[["ags", "year", "crop", "anom"]].copy()
        for name, make in {"xgb": lambda: xgb.XGBRegressor(**XGB),
                           "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 12)))}.items():
            for scheme, grp in {"loyo": c.year.values, "loro": land}.items():
                p = cv(X, y, grp, make)
                out[f"{name}_{scheme}"] = p
                s = skill(y, p); s.update(crop=crop, model=name, cv=scheme); res.append(s)
                # year-level skill: area-weighted national anomaly
                nat = pd.DataFrame({"y": y, "p": p, "w": c.area.fillna(1).values, "year": c.year.values})
                nat = nat.groupby("year").apply(lambda g: pd.Series({"y": np.average(g.y, weights=g.w),
                                                                     "p": np.average(g.p, weights=g.w)}))
                res[-1]["r_national"] = np.corrcoef(nat.y, nat.p)[0, 1]
                print(crop, name, scheme, {k: round(v, 3) for k, v in s.items() if isinstance(v, float)},
                      "r_nat", round(res[-1]["r_national"], 3), flush=True)
        preds.append(out)

        m = xgb.XGBRegressor(**XGB).fit(X, y)
        sv = shap.TreeExplainer(m).shap_values(X)
        np.savez_compressed(C.OUT / f"shap_{crop}.npz", shap=sv.astype("float32"), feats=np.array(feats),
                            base=np.float32(np.mean(m.predict(X)) - sv.sum(1).mean()))
        gs = pd.DataFrame({g: sv[:, [group_of(f) == g for f in feats]].sum(1) for g in list(GROUPS) + ["other"]})
        gs = pd.concat([c[["ags", "year", "crop", "anom", "area"]], gs], axis=1)
        shap_rows.append(gs)
        imp = pd.Series(np.abs(sv).mean(0), feats).sort_values(ascending=False)
        print(crop, "top features", imp.head(8).round(4).to_dict(), flush=True)

    C.OUT.mkdir(exist_ok=True)
    pd.DataFrame(res).to_csv(C.OUT / "skill.csv", index=False)
    pd.concat(preds).to_csv(C.OUT / "predictions.csv", index=False)
    pd.concat(shap_rows).to_csv(C.OUT / "shap_groups.csv", index=False)


if __name__ == "__main__":
    main()
