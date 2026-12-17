"""Flash-drought frequency and flash-drought yield losses around 2030 and 2050 (delta method, CMIP6).

1. The fitted Kreis emulator (09) is run on the observed 1991-2020 weather ("baseline") and on the same weather
   with each model's monthly CMIP6 change applied (Tmax + delta, rain x ratio) for SSP2-4.5 / SSP5-8.5,
   2026-2035 and 2046-2055.
2. Flash droughts are detected on the emulated Kreis series with the same rules as on the 1 km data;
   percentiles are always relative to the emulated baseline, so emulator bias largely cancels.
3. Frequencies: share of seasons with at least one flash drought, and with severe dryness in the sensitive
   stage (>= 3 pentads below the 10th percentile). The change in severe dryness (future / baseline) scales the
   mean drought-related yield loss of each Kreis from the SHAP attribution (08: soil moisture, rain and drought
   groups) — a first-order estimate that holds yield sensitivity fixed.
A check on the method: flash droughts detected on the observed DWD Kreis series vs on the emulated baseline.
Run with ENV=torchenv. Output: outputs/outlook_kreis.csv, outputs/outlook_summary.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C


def mod(name):
    s = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / name)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


EM, FD = mod("09_emulator.py"), mod("04_flash_drought.py")
P = C.PENTADS
BASE = [y for y in C.YEARS if C.CLIM[0] <= y <= C.CLIM[1]]
MONTH = np.minimum((np.arange(P) * 5 + 2) // 30.44, 11).astype(int)          # month index of each pentad
SM_OF = {"ww": "wheat", "wb": "wheat", "wrape": "wheat", "silage_maize": "maize"}


def simulate(crop, pr, tx):
    p = np.load(C.ROOT / "data" / f"emulator_{crop}.npz")
    K = len(p["ags"])
    m = EM.Bucket(K)
    m.load_state_dict({k: torch.tensor(p[k]) for k in m.state_dict()})
    ra = np.tile(EM.ra_pentad(p["lat"]), (len(pr) // P, 1))
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    with torch.no_grad():
        # one spin-up year (the first year repeated) so the start state is in balance
        s0 = m(T(pr[:P]), T(tx[:P]), T(ra[:P]), torch.full((K,), 80.))[-1]
        return m(T(pr), T(tx), T(ra), s0).numpy()


SENS = {"wheat": (28, 40), "maize": (36, 48)}     # pentads: wheat heading-grain fill, maize flowering-milk


def flash_freq(s, ref, sens=(28, 40)):
    """s, ref [Y*P, K] emulated soil moisture -> per Kreis: share of seasons with a flash drought, share with
    severe dryness in the sensitive stage (>= 3 pentads below the 10th percentile), and the yearly flags."""
    K = s.shape[1]
    q = lambda a: np.clip(np.round(a), 0, 254).astype("uint8").reshape(-1, P, K)
    pct = FD.percentiles(q(s), ref_sm=q(ref))
    ev = np.stack([FD.classify(pct[i].astype("int16"))[1] > 0 for i in range(pct.shape[0])])
    sev = (pct[:, sens[0]:sens[1]] <= 10).sum(1) >= 3
    return ev.mean(0), ev, sev.mean(0)


def main():
    deltas = pd.read_csv(C.ROOT / "data" / "cmip6_deltas.csv", dtype={"ags": str})
    shap = pd.read_csv(C.OUT / "shap_groups.csv", dtype={"ags": str})
    shap = shap[shap.year.isin(BASE)]
    # mean flash-drought loss per Kreis and crop (only the negative contributions count as loss)
    # mean drought loss per Kreis and crop: negative SHAP of soil moisture, rain and drought groups
    dry = shap.soil + shap.rain + shap.flash + shap.slow
    loss = shap.assign(fl=np.minimum(dry, 0)).groupby(["crop", "ags"]).fl.mean()
    rows, check = [], []
    for sm_crop in C.CROPS:
        ags = np.load(C.ROOT / "data" / f"emulator_{sm_crop}.npz")["ags"]
        iy = [C.YEARS.index(y) for y in BASE]
        pr = np.concatenate([np.load(C.GRID / "weather" / f"pr_{y}.npy")[:, 1:] for y in BASE])
        tx = np.concatenate([np.load(C.GRID / "weather" / f"tmax_{y}.npy")[:, 1:] for y in BASE])
        base = simulate(sm_crop, pr, tx)
        f0, ev0, v0 = flash_freq(base, base, SENS[sm_crop])

        # check: detection on the observed DWD Kreis means
        obs = np.load(C.GRID / "fd" / f"{sm_crop}_kreis_pentad.npz")["sm"][iy][:, :, 1:].reshape(-1, len(ags))
        fo, evo, vo = flash_freq(obs, obs, SENS[sm_crop])
        agree = (ev0 == evo).mean()
        r_year = np.corrcoef(ev0.mean(1), evo.mean(1))[0, 1]
        check.append(dict(crop=sm_crop, freq_obs=fo.mean(), freq_emulated=f0.mean(), agreement=agree,
                          r_yearly_share=r_year, severe_obs=vo.mean(), severe_emulated=v0.mean()))
        print(check[-1], flush=True)

        for (m, s, per), dd in deltas.groupby(["model", "scenario", "period"]):
            dd = dd.set_index(["month", "ags"])
            dt = np.stack([dd.loc[mo + 1].loc[ags].dtmax.values for mo in range(12)])     # [12, K]
            rp = np.stack([dd.loc[mo + 1].loc[ags].rpr.values for mo in range(12)])
            dtp, rpp = np.tile(dt[MONTH], (len(BASE), 1)), np.tile(rp[MONTH], (len(BASE), 1))
            fut = simulate(sm_crop, pr * rpp, tx + dtp)
            f1, _, v1 = flash_freq(fut, base, SENS[sm_crop])
            for k, a in enumerate(ags):
                rows.append(dict(sm=sm_crop, model=m, scenario=s, period=per, ags=a, freq_base=f0[k],
                                 freq_fut=f1[k], severe_base=v0[k], severe_fut=v1[k]))
            print(sm_crop, m, s, per, "flash", round(f0.mean(), 3), "->", round(f1.mean(), 3),
                  "severe", round(v0.mean(), 3), "->", round(v1.mean(), 3), flush=True)
    k = pd.DataFrame(rows)
    pd.DataFrame(check).to_csv(C.OUT / "outlook_check.csv", index=False)
    # yield: loss x frequency ratio (frequency ratio smoothed with +1 season in 30 to avoid 0/0)
    k["ratio"] = (k.severe_fut * 30 + 1) / (k.severe_base * 30 + 1)
    out = []
    for crop, sm in SM_OF.items():
        x = k[k.sm == sm].copy(); x["crop"] = crop
        x["loss_base"] = x.ags.map(loss.get(crop, pd.Series(dtype=float))).fillna(0)
        x["loss_fut"] = x.loss_base * x.ratio
        out.append(x)
    k = pd.concat(out)
    k.to_csv(C.OUT / "outlook_kreis.csv", index=False)
    summ = k.groupby(["crop", "scenario", "period", "model"]).agg(
        freq_base=("freq_base", "mean"), freq_fut=("freq_fut", "mean"), severe_base=("severe_base", "mean"),
        severe_fut=("severe_fut", "mean"), loss_base=("loss_base", "mean"),
        loss_fut=("loss_fut", "mean")).reset_index()
    summ = summ.groupby(["crop", "scenario", "period"]).agg(
        freq_base=("freq_base", "median"), freq_fut=("freq_fut", "median"), freq_fut_min=("freq_fut", "min"),
        freq_fut_max=("freq_fut", "max"), severe_base=("severe_base", "median"),
        severe_fut=("severe_fut", "median"), severe_fut_min=("severe_fut", "min"),
        severe_fut_max=("severe_fut", "max"), loss_base=("loss_base", "median"), loss_fut=("loss_fut", "median"),
        loss_fut_min=("loss_fut", "min"), loss_fut_max=("loss_fut", "max")).reset_index()
    summ.to_csv(C.OUT / "outlook_summary.csv", index=False)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
