"""Flash-drought detection on the 1 km DWD soil-moisture pentads (per crop: wheat, maize), 1991-2025.

1. Percentiles: each cell, pentad and year against 1991-2020 at the same pentad +-1 (90 values),
   mid-rank percentile 0-100.
2. Flash drought (Ford and Labosier, 2017; Yuan et al., 2019, pentad form): the percentile falls from >= 40 to
   <= 20 within at most 4 pentads (so >= 5 points per pentad), and stays <= 20 for at least 3 pentads in all.
   The event lasts until the percentile is above 20 again. Onset (first pentad <= 20) in April-October.
   Any other pentad <= 20 counts as slow (conventional) drought.
3. Outputs (data/grid/fd/<crop>_*):
   pct.npy       uint8  [years, 73, cells]  percentiles (memmap)
   state.npy     uint8  [years, 73, cells]  0 none, 1 slow drought, 2 flash-drought onset phase, 3 flash drought
   cells.npz     flat index of the cells used (inside Germany, valid every year), Kreis id, cropland fraction
   yearly.npz    per cell and year: number of events, flash-drought pentads, first onset pentad (255 none),
                 slow-drought pentads (Apr-Oct)
   kreis_pentad.npz  cropland-weighted Kreis means per year and pentad: percentile, flash share, slow share,
                     soil moisture (% nFK)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

P = C.PENTADS
SEASON = (18, 60)            # pentads 19-61 = 1 April - 31 October (0-based)
CHUNK = 8000


def build_stack(crop, cells, out):
    a = np.lib.format.open_memmap(out, "w+", "uint8", (len(C.YEARS), P, len(cells)))
    for i, yr in enumerate(C.YEARS):
        a[i] = np.load(C.GRID / "sm" / f"{crop}_{yr}.npz")["sm"].reshape(P, -1)[:, cells]
    a.flush()
    return np.load(out, mmap_mode="r")


def percentiles(sm, ref_sm=None):
    """sm [Y, P, n] uint8 -> pct [Y, P, n] uint8 (mid-rank vs reference years, pentad +-1).
    ref_sm: reference sample [R, P, n]; default = the 1991-2020 years of sm itself."""
    Y, _, n = sm.shape
    if ref_sm is None:
        ref = np.array([C.YEARS.index(y) for y in range(C.CLIM[0], C.CLIM[1] + 1)])
        ref_sm = sm[ref]
    r = ref_sm.astype("int32")                                          # [30, P, n]
    win = np.concatenate([np.roll(r, s, axis=1) for s in (-1, 0, 1)])   # [90, P, n], circular in the year
    m = win.shape[0]
    base = (np.arange(P)[:, None] * n + np.arange(n)[None, :]) * 256    # [P, n]
    keys = np.sort((base[None] + win).ravel())
    start = np.searchsorted(keys, base.ravel(), "left").reshape(P, n)[None]   # first key of each group
    q = base[None] + sm.astype("int32")
    lo = np.searchsorted(keys, q.ravel(), "left").reshape(q.shape) - start
    hi = np.searchsorted(keys, q.ravel(), "right").reshape(q.shape) - start
    pct = (lo + hi) / 2 / m * 100
    return np.clip(np.round(pct), 0, 100).astype("uint8").reshape(Y, P, n)


def classify(pct):
    """pct [P, n] for one year -> state [P, n], events, flash pentads, onset, slow pentads."""
    _, n = pct.shape
    low = pct <= 20
    state = np.where(low, 1, 0).astype("uint8")
    events = np.zeros(n, "uint8"); onset = np.full(n, 255, "uint8")
    for e in range(SEASON[0], SEASON[1] + 1):
        new = low[e] & ~low[e - 1] if e > 0 else low[e]
        if not new.any():
            continue
        # fell from >= 40 within 1-4 pentads before e
        fast = np.zeros(n, bool)
        for k in range(1, 5):
            if e - k >= 0:
                fast |= pct[e - k] >= 40
        # stays <= 20 for >= 3 pentads
        stay = low[e: e + 3].all(0) if e + 3 <= P else np.zeros(n, bool)
        ok = new & fast & stay
        if not ok.any():
            continue
        idx = np.where(ok)[0]
        events[idx] += 1
        onset[idx] = np.minimum(onset[idx], e)
        # mark the decline phase and the drought until recovery
        for k in range(1, 5):
            if e - k >= 0:
                dec = ok & (pct[e - k] < 40) & (pct[e - k] > 20)
                state[e - k][dec & (state[e - k] == 0)] = 2
        run = ok.copy()
        for t in range(e, P):
            run &= low[t]
            if not run.any():
                break
            state[t][run] = 3
    s0, s1 = SEASON
    fd = (state[s0: s1 + 1] == 3).sum(0).astype("uint8")
    slow = (state[s0: s1 + 1] == 1).sum(0).astype("uint8")
    return state, events, fd, onset, slow


def main(crop):
    out = C.GRID / "fd"; out.mkdir(parents=True, exist_ok=True)
    g = np.load(C.GRID / "grid.npz")
    kreis, crop_frac = g["kreis"].ravel(), np.nan_to_num(g["crop"].ravel())
    valid = kreis > 0
    for yr in C.YEARS:
        valid &= np.load(C.GRID / "sm" / f"{crop}_{yr}.npz")["sm"][20].ravel() < 255
    cells = np.where(valid)[0]
    np.savez(out / f"{crop}_cells.npz", cells=cells, kreis=kreis[cells], crop=crop_frac[cells])
    print(crop, "cells", len(cells), flush=True)

    sm = build_stack(crop, cells, out / f"{crop}_sm.npy")
    Y, n = len(C.YEARS), len(cells)
    pct = np.lib.format.open_memmap(out / f"{crop}_pct.npy", "w+", "uint8", (Y, P, n))
    state = np.lib.format.open_memmap(out / f"{crop}_state.npy", "w+", "uint8", (Y, P, n))
    yearly = {k: np.zeros((Y, n), "uint8") for k in ("events", "fd", "onset", "slow")}
    for c0 in range(0, n, CHUNK):
        c1 = min(n, c0 + CHUNK)
        p = percentiles(np.asarray(sm[:, :, c0:c1]))
        pct[:, :, c0:c1] = p
        for i in range(Y):
            s, ev, fd, on, sl = classify(p[i].astype("int16"))
            state[i, :, c0:c1] = s
            yearly["events"][i, c0:c1], yearly["fd"][i, c0:c1] = ev, fd
            yearly["onset"][i, c0:c1], yearly["slow"][i, c0:c1] = on, sl
        if c0 // CHUNK % 10 == 0:
            print(crop, c1, "/", n, flush=True)
    pct.flush(); state.flush()
    np.savez_compressed(out / f"{crop}_yearly.npz", years=np.array(C.YEARS), **yearly)

    # Kreis x year x pentad, cropland-weighted
    kid = kreis[cells]; w = crop_frac[cells] + 1e-3
    K = int(kreis.max())
    wsum = np.bincount(kid, w, K + 1)
    kp = {k: np.zeros((Y, P, K + 1), "float32") for k in ("pct", "flash", "slow", "sm")}
    for i in range(Y):
        pi = np.asarray(pct[i], "float32"); si = np.asarray(state[i]); mi = np.asarray(sm[i], "float32")
        for t in range(P):
            kp["sm"][i, t] = np.bincount(kid, w * mi[t], K + 1) / wsum
            kp["pct"][i, t] = np.bincount(kid, w * pi[t], K + 1) / wsum
            kp["flash"][i, t] = np.bincount(kid, w * (si[t] == 3), K + 1) / wsum
            kp["slow"][i, t] = np.bincount(kid, w * (si[t] == 1), K + 1) / wsum
    del sm
    import gc; gc.collect()
    try:
        (out / f"{crop}_sm.npy").unlink(missing_ok=True)
    except PermissionError:      # Windows keeps a mapped file open
        pass
    np.savez_compressed(out / f"{crop}_kreis_pentad.npz", years=np.array(C.YEARS), ags=g["ags"], **kp)

    fd_any = (yearly["events"] > 0)
    share = (fd_any * w).sum(1) / w.sum()
    for yr, s in zip(C.YEARS, share):
        print(crop, yr, "cropland with flash drought", round(100 * s, 1), "%")


if __name__ == "__main__":
    for c in sys.argv[1:] or C.CROPS:
        main(c)
