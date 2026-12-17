"""Kreis-level soil-moisture emulator: a pentad bucket model driven by rain and Tmax, fitted to DWD soil moisture.

CMIP6 gives no soil moisture comparable to the DWD model, so a simple water balance is calibrated per Kreis
on 1991-2020 and tested on 2021-2025:
    PET_t = c * Kc(pentad) * Ra(pentad, lat) * softplus(Tmax_t - T0)          (Hargreaves-type demand)
    ET_t  = PET_t * sigmoid((S_{t-1} - s50) / s_w)                           (water stress)
    S_t   = min(Smax, S_{t-1} + a * P_t - ET_t)                               (% plant-available water)
Kc is a smooth seasonal crop coefficient (two harmonics) shared by all Kreise; a, c, T0, s50, s_w, Smax are
fitted per Kreis with Adam (PyTorch, all Kreise at once). Run with ENV=torchenv.
Output: data/emulator_<crop>.npz (parameters), outputs/emulator_skill.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

P = C.PENTADS
torch.set_num_threads(8)


def ra_pentad(lat_deg):
    """Mean extraterrestrial radiation (MJ m-2 d-1) per pentad and latitude [P, K]."""
    doy = np.arange(P) * 5 + 3
    lat = np.radians(lat_deg)[None]
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)[:, None]
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)[:, None]
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(dec), -1, 1))
    return 37.6 * dr * (ws * np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.sin(ws))


class Bucket(torch.nn.Module):
    def __init__(self, K):
        super().__init__()
        z = lambda v: torch.nn.Parameter(torch.full((K,), float(v)))
        self.la, self.lc, self.t0, self.s50, self.lsw, self.smax = z(0.0), z(-4.0), z(0.0), z(40.), z(2.5), z(110.)
        self.kc = torch.nn.Parameter(torch.zeros(4))

    def forward(self, pr, tx, ra, s0):
        """pr, tx [T, K] (pentads in a row), ra [T, K]; returns S [T, K]."""
        T = pr.shape[0]
        ph = torch.arange(T) % P * 2 * np.pi / P
        kc = torch.exp(self.kc[0] * torch.sin(ph) + self.kc[1] * torch.cos(ph) + self.kc[2] * torch.sin(2 * ph)
                       + self.kc[3] * torch.cos(2 * ph))[:, None]
        pet = torch.exp(self.lc) * kc * ra * torch.nn.functional.softplus(tx - self.t0)
        a, sw = torch.exp(self.la), torch.exp(self.lsw)
        s, out = s0, []
        for t in range(T):
            et = pet[t] * torch.sigmoid((s - self.s50) / sw)
            s = torch.minimum(self.smax, torch.clamp(s + a * pr[t] - et, min=0.0))
            out.append(s)
        return torch.stack(out)


def load(crop):
    kp = np.load(C.GRID / "fd" / f"{crop}_kreis_pentad.npz")
    sm = kp["sm"][:, :, 1:].reshape(-1, kp["sm"].shape[2] - 1)                  # [Y*P, K]
    pr = np.concatenate([np.load(C.GRID / "weather" / f"pr_{y}.npy")[:, 1:] for y in C.YEARS])
    tx = np.concatenate([np.load(C.GRID / "weather" / f"tmax_{y}.npy")[:, 1:] for y in C.YEARS])
    return kp["ags"], sm, pr, tx


def kreis_lat(ags):
    import geopandas as gpd
    k = gpd.read_file(C.VG250, layer="vg250_krs", columns=["AGS", "GF"])
    k = k[k.GF == 4].dissolve("AGS").reset_index()
    k.loc[k.AGS == "06415", "AGS"] = "06435"
    k = k.dissolve("AGS").reset_index().set_index("AGS").loc[ags].to_crs(C.DWD_CRS)
    return k.geometry.centroid.to_crs("EPSG:4326").y.values


def fit(crop, iters=int(sys.argv[2]) if len(sys.argv) > 2 else 400):
    ags, sm, pr, tx = load(crop)
    K = len(ags)
    lat = kreis_lat(ags)
    ra = np.tile(ra_pentad(lat), (len(C.YEARS), 1))
    n_cal = (C.CLIM[1] - C.YEARS[0] + 1) * P
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    prt, txt, rat, smt = T(pr), T(tx), T(ra), T(sm)
    m = Bucket(K)
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    for it in range(iters):
        opt.zero_grad()
        s = m(prt[:n_cal], txt[:n_cal], rat[:n_cal], smt[0])
        loss = ((s[P:] - smt[P:n_cal]) ** 2).mean()      # first year = spin-up
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print(crop, it, "rmse", round(loss.item() ** .5, 2), flush=True)
    with torch.no_grad():
        s = m(prt, txt, rat, smt[0]).numpy()
    np.savez(C.ROOT / "data" / f"emulator_{crop}.npz", ags=ags, lat=lat,
             **{k: v.detach().numpy() for k, v in m.state_dict().items()})
    rows = []
    for name, sl in {"calibration 1992-2020": slice(P, n_cal), "test 2021-2025": slice(n_cal, None)}.items():
        o, e = sm[sl], s[sl]
        r = [np.corrcoef(o[:, k], e[:, k])[0, 1] for k in range(K)]
        # anomaly correlation (seasonal cycle removed) in the growing season
        oa = o.reshape(-1, P, K); ea = e.reshape(-1, P, K)
        oa = oa - sm[P:n_cal].reshape(-1, P, K).mean(0); ea = ea - s[P:n_cal].reshape(-1, P, K).mean(0)
        g = slice(18, 61)
        ra_ = [np.corrcoef(oa[:, g, k].ravel(), ea[:, g, k].ravel())[0, 1] for k in range(K)]
        rows.append(dict(crop=crop, period=name, rmse=np.sqrt(((o - e) ** 2).mean()), r_median=np.median(r),
                         r_anom_season_median=np.median(ra_)))
        print(rows[-1], flush=True)
    return rows, s


def main():
    crops = [sys.argv[1]] if len(sys.argv) > 1 else list(C.CROPS)
    rows = []
    for c in crops:
        r, _ = fit(c)
        rows += r
    f = C.OUT / "emulator_skill.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[~old.crop.isin(crops)]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(f, index=False)


if __name__ == "__main__":
    main()
