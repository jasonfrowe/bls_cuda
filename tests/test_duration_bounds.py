"""Box-duration bounds (tdur_min_hours, tdur_max_hours): the same rule in every engine.

Run: python -m pytest tests/test_duration_bounds.py
"""
import numpy as np
import pytest

from pytfit5 import bls_c, bls_cpu, bls_gpu
from pytfit5.transitPy5 import tpy5_inputs_class

H = 1.0 / 24.0


def synthetic_lc(days=80.0, cadence_min=29.4, seed=42, transits=((3.217, 1.3, 0.12, 5e-4),)):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, days, cadence_min / 1440.0)
    t = t[rng.random(t.size) > 0.05]
    f = rng.normal(0.0, 2e-4, t.size)
    for per, t0, dur, depth in transits:
        f[((t - t0) % per) < dur] -= depth
    return t, f - np.median(f)


def grid(t, nbins=500):
    nb = min(nbins, t.size - 1)
    nyq = bls_cpu.nyquest_cpu(t)
    f1, f2, ofac = 2.0 / t.max(), 2.0, 8.0
    df0 = (f2 - f1) / int(ofac * (f2 - f1) * t.size / nyq)
    n = bls_cpu.calc_nsteps_cpu(1.0, 1.0, f1, f2, nyq, ofac, t.size, df0, nb, 5)
    freqs = bls_cpu.calc_freqs_cpu(n, 1.0, 1.0, f1, f2, nyq, ofac, t.size, df0, nb, 5)
    return freqs, np.full(freqs.size, nb, dtype=np.int64)


def numba_loop(freqs, nbs, t, f, dmin, dmax, smax=np.inf):
    out = np.array([bls_cpu.bls_kernel(fr, t, f, nb, 1.0, 1.0, smax, dmin, dmax) for fr, nb in zip(freqs, nbs)])
    return out[:, 0], out[:, 1].astype(np.int32), out[:, 2].astype(np.int32)


def widths(j1, j2, nbs):
    return np.where(j2 >= j1, j2 - j1, j2 + nbs - j1)        # box width in bins (as peak_ephemeris)


def test_duration_limits_rule():
    f = 0.1                                                  # P = 10 d
    assert bls_cpu.duration_limits(0.01, 0.04, f, 0.0, 0.0) == (0.01, 0.04)
    qmi, qma = bls_cpu.duration_limits(0.01, 0.04, f, 2 * H, 6 * H)
    assert qmi == pytest.approx(2 * H * f) and qma == pytest.approx(6 * H * f)
    qmi, qma = bls_cpu.duration_limits(0.01, 0.04, f, 12 * H, 0.0)   # above the prior's maximum
    assert qmi == qma == pytest.approx(12 * H * f)
    qmi, qma = bls_cpu.duration_limits(0.01, 0.04, f, 0.0, 1 * H)    # below the prior's minimum
    assert qmi == qma == pytest.approx(1 * H * f)
    assert bls_cpu.duration_limits(0.01, 0.04, 2.0, 0.0, 15 * H)[1] == 0.25   # capped at P / 4


def test_no_bounds_unchanged():
    t, f = synthetic_lc()
    freqs, nbs = grid(t)
    ref = numba_loop(freqs, nbs, t, f, 0.0, 0.0)
    old = np.array([bls_cpu.bls_kernel_reference(fr, t, f, nb, 1.0, 1.0) for fr, nb in zip(freqs, nbs)])
    np.testing.assert_array_equal(ref[0], old[:, 0])


@pytest.mark.parametrize("dmin,dmax", [(2.0, 0.0), (0.0, 3.0), (1.5, 4.0), (5.0, 15.0)])
def test_boxes_stay_in_bounds(dmin, dmax):
    t, f = synthetic_lc()
    freqs, nbs = grid(t)
    p, j1, j2 = numba_loop(freqs, nbs, t, f, dmin * H, dmax * H)
    w = widths(j1, j2, nbs) / nbs / freqs                    # days (bin edges: +- 1 bin)
    ok = p > 0
    binw = 1.0 / nbs[ok] / freqs[ok]
    if dmin:                                                 # widths are capped at P / 4
        assert np.all(w[ok] + binw >= np.minimum(dmin * H, 0.25 / freqs[ok]))
    if dmax:
        assert np.all(w[ok] - binw <= dmax * H)


@pytest.mark.skipif(not bls_c.available(), reason="C kernel not built")
@pytest.mark.parametrize("dmin,dmax", [(2.0, 0.0), (0.0, 3.0), (1.5, 4.0), (5.0, 15.0)])
def test_c_matches_numba(dmin, dmax):
    t, f = synthetic_lc()
    freqs, nbs = grid(t)
    for dips in (False, True):
        ref = numba_loop(freqs, nbs, t, f, dmin * H, dmax * H, 0.0 if dips else np.inf)
        got = bls_c.scan(freqs, nbs, t, f, dips_only=dips, nthreads=2, tdur_min=dmin * H, tdur_max=dmax * H)
        for r, g in zip(ref, got):
            np.testing.assert_array_equal(g, r)


@pytest.mark.skipif(not bls_gpu.available(), reason="no CUDA GPU")
@pytest.mark.parametrize("dmin,dmax", [(2.0, 0.0), (1.5, 4.0)])
def test_gpu_limits_match_cpu(dmin, dmax):
    t, f = synthetic_lc()
    freqs, nbs = grid(t)
    p, j1, j2 = bls_gpu.scan(freqs, nbs, t, f, dips_only=True, tdur_min=dmin * H, tdur_max=dmax * H)
    pc, j1c, j2c = numba_loop(freqs, nbs, t, f, dmin * H, dmax * H, 0.0)
    same = (j1 == j1c) & (j2 == j2c)
    assert same.mean() > 0.999
    np.testing.assert_allclose(p, pc, rtol=1e-6, atol=0)


def test_bands_find_their_own_transit():
    """A short (1.5 h) and a long (9 h) transit: each duration band finds its own."""
    t, f = synthetic_lc(days=120.0, transits=((3.217, 1.3, 1.5 * H, 6e-4), (11.83, 4.0, 9 * H, 4e-4)))
    out = {}
    for name, lo, hi in (("short", 0.5, 3.0), ("long", 5.0, 15.0)):
        inp = tpy5_inputs_class()
        inp.plots, inp.multipro, inp.nbins, inp.bls_engine, inp.dips_only = 0, 0, 1000, "numba", True
        inp.tdur_min_hours, inp.tdur_max_hours = lo, hi
        a = bls_cpu.bls(inp, time=t.copy(), flux=f.copy())
        out[name] = a
        assert lo * H - 0.05 <= a.tdur <= hi * H + 0.05
    assert abs(out["short"].bper - 3.217) < 0.01
    assert abs(out["long"].bper - 11.83) < 0.05
