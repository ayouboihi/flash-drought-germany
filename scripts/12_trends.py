"""Are flash droughts becoming more frequent? 1991-2025, per 1 km cell and nationally.

Per cell: Mann-Kendall test on the yearly number of flash-drought pentads (Apr-Oct), p-values corrected with the
Benjamini-Hochberg false-discovery rate (alpha 0.05, Wilks 2016). Frequency 1991-2007 vs 2008-2025.
National: cropland-weighted share of cropland with a flash drought per year, Mann-Kendall and Sen slope.
Output: data/grid/fd/<crop>_trend.npz, outputs/trend_summary.csv, outputs/national_share.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C


def mann_kendall(x):
    """x [Y, n] -> S, p (two-sided, tie-corrected normal approximation), Sen slope per year."""
    Y, n = x.shape
    s = np.zeros(n); sl = []
    for i in range(Y - 1):
        d = x[i + 1:] - x[i]
        s += np.sign(d).sum(0)
        sl.append(d / np.arange(1, Y - i)[:, None])
    sen = np.median(np.concatenate(sl), 0)
    var = np.full(n, Y * (Y - 1) * (2 * Y + 5) / 18.)
    for j in range(n):   # tie correction
        _, t = np.unique(x[:, j], return_counts=True)
        var[j] -= (t * (t - 1) * (2 * t + 5)).sum() / 18.
    z = np.where(s > 0, s - 1, np.where(s < 0, s + 1, 0)) / np.sqrt(np.maximum(var, 1e-9))
    return s, 2 * stats.norm.sf(np.abs(z)), sen


def fdr(p, alpha=0.05):
    o = np.argsort(p); m = len(p)
    ok = p[o] <= alpha * np.arange(1, m + 1) / m
    k = np.where(ok)[0].max() + 1 if ok.any() else 0
    sig = np.zeros(m, bool); sig[o[:k]] = True
    return sig


def main():
    rows, nat = [], {}
    for crop in C.CROPS:
        y = np.load(C.GRID / "fd" / f"{crop}_yearly.npz"); c = np.load(C.GRID / "fd" / f"{crop}_cells.npz")
        x = y["fd"].astype("float32"); w = c["crop"] + 1e-3
        s, p, sen = mann_kendall(x)
        sig = fdr(p)
        early, late = x[:17].mean(0), x[17:].mean(0)
        ev = (y["events"] > 0)
        fe, fl = ev[:17].mean(0), ev[17:].mean(0)
        np.savez_compressed(C.GRID / "fd" / f"{crop}_trend.npz", sen=sen.astype("float32"), p=p.astype("float32"),
                            sig=sig, freq_early=fe.astype("float32"), freq_late=fl.astype("float32"))
        share = (ev * w).sum(1) / w.sum()
        nat[crop] = share
        S, P_, SEN = mann_kendall(share[:, None])
        crop_w = w > 0.3
        rows.append(dict(crop=crop, freq_1991_2007=np.average(fe, weights=w), freq_2008_2025=np.average(fl, weights=w),
                         pentads_1991_2007=np.average(early, weights=w), pentads_2008_2025=np.average(late, weights=w),
                         cropland_increasing_pct=100 * np.average((sen > 0) & sig, weights=w),
                         cropland_decreasing_pct=100 * np.average((sen < 0) & sig, weights=w),
                         cropland_positive_slope_pct=100 * np.average(sen > 0, weights=w),
                         national_share_sen_per_decade=10 * SEN[0], national_share_p=P_[0]))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(C.OUT / "trend_summary.csv", index=False)
    pd.DataFrame(nat, index=C.YEARS).rename_axis("year").to_csv(C.OUT / "national_share.csv")


if __name__ == "__main__":
    main()
