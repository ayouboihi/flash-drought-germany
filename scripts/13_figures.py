"""Paper figures (static PNG). Colours: reference data-viz palette (categorical slots in fixed order,
one-hue blue sequential, blue-gray-red diverging). FIG_OUT / FIG_DPI env vars as in urban-heat-2030.
fig1  national flash-drought share and yield anomalies 1991-2025
fig2  maps: flash-drought frequency 1991-2007, 2008-2025 and the change (maize and wheat)
fig3  does onset speed matter? matched comparison and model ablation
fig4  drivers of the yield anomaly in key years (grouped SHAP)
fig5  outlook 2030 / 2050 (if outputs/outlook_kreis.csv exists)
figS1 emulator validation
"""
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

FIG = Path(os.environ.get("FIG_OUT", C.OUT)); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"savefig.dpi": int(os.environ.get("FIG_DPI", 150)), "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.family": "DejaVu Sans"})
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f18a59", "#dc3c3d"])
CROP_NAME = {"ww": "Winter wheat", "wb": "Winter barley", "wrape": "Rapeseed", "silage_maize": "Silage maize"}
SM_NAME = {"wheat": "under winter wheat", "maize": "under maize"}


def kreise():
    k = gpd.read_file(C.VG250, layer="vg250_krs", columns=["AGS", "GF"])
    k = k[k.GF == 4].dissolve("AGS").reset_index()
    k.loc[k.AGS == "06415", "AGS"] = "06435"
    return k.dissolve("AGS").reset_index().to_crs(C.DWD_CRS)


def to_grid(crop, values):
    g = np.load(C.GRID / "grid.npz"); c = np.load(C.GRID / "fd" / f"{crop}_cells.npz")
    a = np.full(g["kreis"].size, np.nan, "float32"); a[c["cells"]] = values
    a = a.reshape(g["kreis"].shape)
    a[np.nan_to_num(g["crop"]) < 0.1] = np.nan        # show cropland cells only
    ext = (g["x"][0] - 500, g["x"][-1] + 500, g["y"][-1] - 500, g["y"][0] + 500)
    return a, ext


def outline(ax, k, lan):
    lan.boundary.plot(ax=ax, color="#9c9c9c", lw=0.4)
    ax.set_axis_off(); ax.set_aspect("equal")


def fig1():
    nat = pd.read_csv(C.OUT / "national_share.csv")
    y = pd.read_csv(C.ROOT / "data" / "yields.csv", dtype={"ags": str}).dropna(subset=["anom", "area"])
    y = y[y.year.between(1991, 2025)]
    ya = y.groupby(["crop", "year"]).apply(lambda g: np.average(g.anom, weights=g.area)).unstack(0) * 100
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, gridspec_kw={"hspace": .25})
    for i, c in enumerate(["wheat", "maize"]):
        ax[0].plot(nat.year, 100 * nat[c], color=S[i], lw=2, marker="o", ms=3.5, label=f"Soil {SM_NAME[c]}")
    ax[0].set_ylabel("Cropland with a flash\ndrought (Apr–Oct), %")
    ax[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0)
    for yr in (2003, 2007, 2018):
        ax[0].annotate(str(yr), (yr, 100 * nat.set_index("year").loc[yr].max()), xytext=(0, 5),
                       textcoords="offset points", ha="center", fontsize=8, color=TXT2)
    w = 0.38
    for i, c in enumerate(["ww", "silage_maize"]):
        ax[1].bar(ya.index + (i - .5) * w, ya[c], width=w - .04, color=S[i], label=CROP_NAME[c])
    ax[1].axhline(0, color=TXT2, lw=.8)
    ax[1].set_ylabel("Yield anomaly vs trend, %")
    ax[1].legend(frameon=False, loc="lower left", ncol=2)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    ax[0].set_title("a  Flash droughts on German cropland", loc="left", fontsize=10, color=TXT, pad=26)
    ax[1].set_title("b  National yield anomalies (area-weighted)", loc="left", fontsize=10, color=TXT)
    fig.savefig(FIG / "fig1_timeseries.png", bbox_inches="tight"); plt.close(fig)


def fig2():
    k = kreise(); lan = k.assign(L=k.AGS.str[:2]).dissolve("L")
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 6.6), gridspec_kw={"wspace": .02, "hspace": .08})
    freq_cmap = ListedColormap(SEQ); freq_norm = BoundaryNorm([0, 10, 20, 30, 40, 50, 60, 80], len(SEQ))
    dnorm = BoundaryNorm([-30, -20, -10, -3, 3, 10, 20, 30], DIV.N, extend="both")
    for r, crop in enumerate(["maize", "wheat"]):
        t = np.load(C.GRID / "fd" / f"{crop}_trend.npz")
        for j, (v, title) in enumerate([(t["freq_early"], "1991–2007"), (t["freq_late"], "2008–2025")]):
            a, ext = to_grid(crop, 100 * v)
            im = ax[r, j].imshow(a, extent=ext, cmap=freq_cmap, norm=freq_norm, interpolation="nearest")
            outline(ax[r, j], k, lan)
            ax[r, j].set_title(f"{title}", fontsize=9, color=TXT)
        a, ext = to_grid(crop, 100 * (t["freq_late"] - t["freq_early"]))
        im2 = ax[r, 2].imshow(a, extent=ext, cmap=DIV, norm=dnorm, interpolation="nearest")
        outline(ax[r, 2], k, lan); ax[r, 2].set_title("Change", fontsize=9, color=TXT)
        ax[r, 0].text(-0.02, .5, f"Soil {SM_NAME[crop]}", transform=ax[r, 0].transAxes, rotation=90,
                      va="center", ha="right", fontsize=9, color=TXT)
    c1 = fig.colorbar(im, ax=ax[:, :2], orientation="horizontal", fraction=.035, pad=.02, aspect=40)
    c1.set_label("Seasons with a flash drought, % of years", color=TXT)
    c2 = fig.colorbar(im2, ax=ax[:, 2], orientation="horizontal", fraction=.035, pad=.02, aspect=20)
    c2.set_ticks([-30, -10, 10, 30]); c2.set_label("Change, percentage points", color=TXT)
    fig.savefig(FIG / "fig2_frequency_maps.png", bbox_inches="tight"); plt.close(fig)


def fig3():
    e = pd.read_csv(C.OUT / "flash_effect.csv"); a = pd.read_csv(C.OUT / "flash_ablation.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": .45, "width_ratios": [1.2, 1]})
    yy = np.arange(len(e))[::-1]
    ax[0].axvline(0, color=TXT2, lw=.8)
    ax[0].errorbar(e.diff_pct, yy, xerr=[e.diff_pct - e.lo, e.hi - e.diff_pct], fmt="o", color=S[0], ms=6,
                   capsize=3, lw=1.5)
    ax[0].set_yticks(yy, [f"{CROP_NAME[c]}\n(flash n={nf}, slow n={ns})" for c, nf, ns in
                          zip(e.crop, e.n_flash, e.n_slow)], fontsize=8)
    ax[0].set_xlabel("Yield anomaly, flash minus slow drought\n(same dryness and heat), percentage points")
    ax[0].set_title("a  Fast vs slow onset", loc="left", fontsize=10, color=TXT)
    p = a.pivot(index="crop", columns="features", values="r2").loc[e.crop]
    w = .36; xx = np.arange(len(p))
    ax[1].bar(xx - w / 2, p["all"], w - .03, color=S[0], label="All predictors")
    ax[1].bar(xx + w / 2, p["no_onset_speed"], w - .03, color=S[1], label="Without onset-speed predictors")
    ax[1].axhline(0, color=TXT2, lw=.8)
    ax[1].set_xticks(xx, [CROP_NAME[c].replace(" ", "\n") for c in p.index], fontsize=8)
    ax[1].set_ylabel("R², leave-one-year-out")
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=1)
    ax[1].set_title("b  Model skill", loc="left", fontsize=10, color=TXT)
    for x in ax:
        x.grid(axis="x" if x is ax[0] else "y", color=GRID, lw=.6); x.set_axisbelow(True)
    fig.savefig(FIG / "fig3_onset_speed.png", bbox_inches="tight"); plt.close(fig)


def fig4():
    s = pd.read_csv(C.OUT / "shap_groups.csv", dtype={"ags": str})
    G = [("rain", "Rain"), ("soil", "Soil moisture level"), ("heat", "Heat"), ("slow", "Slow drought"),
         ("flash", "Flash drought")]
    years = [2003, 2006, 2007, 2010, 2018, 2019, 2022, 2023]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True, gridspec_kw={"wspace": .08})
    for a, crop in zip(ax, ["ww", "silage_maize"]):
        d = s[(s.crop == crop) & s.year.isin(years)]
        m = d.groupby("year").apply(lambda g: pd.Series({k: np.average(g[k], weights=g.area.fillna(1)) * 100
                                                          for k, _ in G + [("anom", "")]}))
        x = np.arange(len(m)); pos = np.zeros(len(m)); neg = np.zeros(len(m))
        for i, (key, lab) in enumerate(G):
            v = m[key].values
            a.bar(x, np.where(v > 0, v, 0), bottom=pos, color=S[i], width=.62, label=lab, edgecolor="white", lw=.8)
            a.bar(x, np.where(v < 0, v, 0), bottom=neg, color=S[i], width=.62, edgecolor="white", lw=.8)
            pos += np.where(v > 0, v, 0); neg += np.where(v < 0, v, 0)
        a.scatter(x, m.anom, marker="D", color=TXT, s=16, zorder=5, label="Observed anomaly")
        a.axhline(0, color=TXT2, lw=.8)
        a.set_xticks(x, m.index, fontsize=8)
        a.set_title(CROP_NAME[crop], loc="left", fontsize=10, color=TXT)
        a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    ax[0].set_ylabel("Contribution to yield anomaly, %")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.06))
    fig.savefig(FIG / "fig4_drivers.png", bbox_inches="tight"); plt.close(fig)


def fig5():
    f = C.OUT / "outlook_kreis.csv"
    if not f.exists():
        return
    o = pd.read_csv(f, dtype={"ags": str})
    oa = o; o = o[o.crop.isin(["ww", "silage_maize"])]
    fig = plt.figure(figsize=(7.4, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], hspace=.3, wspace=.05)
    for i, (crop, smn) in enumerate([("ww", "wheat"), ("silage_maize", "maize")]):
        a = fig.add_subplot(gs[0, i])
        d = o[o.crop == crop].groupby(["scenario", "period", "model"]).agg(f0=("freq_base", "mean"), f1=("freq_fut", "mean"),
                                                                          v0=("severe_base", "mean"), v1=("severe_fut", "mean")).reset_index()
        cats = [("ssp245", 2030), ("ssp245", 2050), ("ssp585", 2030), ("ssp585", 2050)]
        xs = np.arange(len(cats))
        for j, (col0, col1, lab) in enumerate([("f0", "f1", "Flash drought"), ("v0", "v1", "Severe dryness in\nsensitive stage")]):
            base = 100 * d[col0].median()
            vals = [100 * d[(d.scenario == s) & (d.period == p)][col1] for s, p in cats]
            off = (j - .5) * .32
            for x, v in zip(xs, vals):
                a.plot([x + off] * len(v), v, "o", color=S[j], ms=3, alpha=.45)
                a.plot([x + off - .1, x + off + .1], [v.median()] * 2, color=S[j], lw=2.5)
            a.axhline(base, color=S[j], lw=1, ls="--")
            a.plot([], [], "o", color=S[j], label=lab)
        a.set_xticks(xs, ["SSP2-4.5\n2030", "SSP2-4.5\n2050", "SSP5-8.5\n2030", "SSP5-8.5\n2050"], fontsize=7.5)
        a.set_ylabel("Seasons affected, % of years" if i == 0 else "")
        a.set_title(f"{'ab'[i]}  {CROP_NAME[crop]}", loc="left", fontsize=10, color=TXT)
        a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
        if i == 0:
            a.legend(frameon=False, fontsize=7, loc="upper left")
    # map: change of severe dryness for maize, SSP2-4.5 2050, model median
    k = kreise()
    m = o[(o.crop == "silage_maize") & (o.scenario == "ssp245") & (o.period == 2050)]
    m = m.groupby("ags").apply(lambda g: 100 * (g.severe_fut.median() - g.severe_base.median())).rename("d")
    a = fig.add_subplot(gs[0, 2])
    k.merge(m, left_on="AGS", right_index=True).plot(column="d", ax=a, cmap=DIV, vmin=-30, vmax=30,
                                                     edgecolor="white", lw=.1, legend=True,
                                                     legend_kwds={"shrink": .7, "label": "pp"})
    a.set_axis_off(); a.set_title("c  Maize, SSP2-4.5 2050:\nsevere dryness change", loc="left", fontsize=9, color=TXT)
    # loss bars
    a = fig.add_subplot(gs[1, :])
    L = oa.groupby(["crop", "scenario", "period", "model"]).apply(
        lambda g: pd.Series({"b": np.average(g.loss_base, weights=None), "f": g.loss_fut.mean()})).reset_index()
    crops = ["ww", "wb", "wrape", "silage_maize"]
    xs = np.arange(len(crops))
    for j, (s_, p_) in enumerate([("base", "base")] + cats):
        if s_ == "base":
            v = [100 * L[L.crop == c].b.median() for c in crops]; lo = hi = v
        else:
            q = [100 * L[(L.crop == c) & (L.scenario == s_) & (L.period == p_)].f for c in crops]
            v = [x.median() for x in q]; lo = [x.min() for x in q]; hi = [x.max() for x in q]
        col = "#9c9c9c" if j == 0 else S[[0, 0, 1, 1][j - 1]]
        a.bar(xs + (j - 2) * .16, v, .14, color=col, alpha=1 if j in (0, 2, 4) else .55,
              label="1991–2020" if j == 0 else f"{'SSP2-4.5' if s_ == 'ssp245' else 'SSP5-8.5'} {p_}")
        if j:
            a.errorbar(xs + (j - 2) * .16, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], fmt="none",
                       color=TXT2, lw=.8, capsize=1.5)
    a.set_xticks(xs, [CROP_NAME[c] for c in crops]); a.axhline(0, color=TXT2, lw=.8)
    a.set_ylabel("Mean yearly drought-related\nyield loss, %")
    a.legend(frameon=False, ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.12))
    a.set_title("d  Drought-related yield loss (model median, bars: range of 6 CMIP6 models)", loc="left",
                fontsize=10, color=TXT)
    a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    fig.savefig(FIG / "fig5_outlook.png", bbox_inches="tight"); plt.close(fig)


def figS1():
    e = pd.read_csv(C.OUT / "emulator_skill.csv")
    print(e.round(3).to_string())


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5"]:
        globals()[f]()
        print(f, "done", flush=True)
