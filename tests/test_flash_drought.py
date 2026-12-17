"""Checks of the percentile and flash-drought rules on synthetic data. Run: ./run.sh -m pytest tests"""
import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("fd", Path(__file__).resolve().parents[1] / "scripts" / "04_flash_drought.py")
fd = importlib.util.module_from_spec(_s); _s.loader.exec_module(fd)
P = fd.P


def test_percentile_matches_brute_force():
    rng = np.random.default_rng(0)
    sm = rng.integers(40, 120, (len(fd.C.YEARS), P, 5)).astype("uint8")
    pct = fd.percentiles(sm)
    ref = [fd.C.YEARS.index(y) for y in range(fd.C.CLIM[0], fd.C.CLIM[1] + 1)]
    for i, t, c in [(0, 0, 0), (31, 30, 2), (34, 72, 4)]:
        w = np.concatenate([sm[ref, (t + d) % P, c] for d in (-1, 0, 1)]).astype(int)
        v = int(sm[i, t, c])
        assert pct[i, t, c] == round(((w < v).sum() + 0.5 * (w == v).sum()) / len(w) * 100)


def test_fast_decline_is_flash_and_slow_is_not():
    p = np.full((P, 2), 60, "int16")
    p[36, 0] = 30; p[37:43, 0] = 10                       # 60 -> 10 in two pentads, stays low
    p[10:20, 1] = np.linspace(55, 22, 10); p[20:60, 1] = 15   # gradual decline
    state, events, fdp, onset, slow = fd.classify(p)
    assert events.tolist() == [1, 0]
    assert onset[0] == 37 and onset[1] == 255
    assert fdp[0] == 6 and slow[1] > 30 and fdp[1] == 0


def test_short_dip_is_not_a_drought():
    p = np.full((P, 1), 60, "int16"); p[40:42, 0] = 10    # only 2 pentads low
    assert fd.classify(p)[1][0] == 0
