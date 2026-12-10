"""Spectrum normalisation helpers of bls_cpu."""
import numpy as np
import pytest

from pytfit5 import bls_cpu


def _naive_rolling_nanmedian(x, width):
    n = x.size
    width = min(width, n)
    out = np.empty(n)
    for i in range(n):
        start = max(0, min(i - width // 2, n - width))
        w = x[start:start + width]
        w = w[np.isfinite(w)]
        out[i] = np.median(w) if w.size else np.nan
    return out


@pytest.mark.parametrize("n, width, frac_nan", [(500, 31, 0.0), (500, 31, 0.3), (300, 101, 0.9),
                                                (50, 81, 0.2), (400, 4, 0.1), (5000, 777, 0.25)])
def test_rolling_nanmedian_matches_naive(n, width, frac_nan):
    rng = np.random.default_rng(n + width)
    x = rng.standard_normal(n)
    x[rng.random(n) < frac_nan] = np.nan
    x[::17] = 1.0                       # ties
    np.testing.assert_array_equal(bls_cpu._rolling_nanmedian(x, width), _naive_rolling_nanmedian(x, width))


def test_block_rolling_median_follows_slow_trend():
    rng = np.random.default_rng(1)
    n = 20000
    trend = 1 + np.linspace(0, 3, n) ** 2
    x = trend * np.abs(rng.standard_normal(n))
    x[rng.random(n) < 0.2] = np.nan
    got = bls_cpu._block_rolling_median(x, 2001, 50)
    ref = _naive_rolling_nanmedian(x, 2001)
    truth = 0.6745 * trend                               # median of |N(0, trend)|
    assert got.shape == (n,) and np.all(np.isfinite(got))
    inner = slice(1000, -1000)
    err, err_ref = np.abs(got / truth - 1)[inner], np.abs(ref / truth - 1)[inner]
    assert np.median(err) < 0.03 and err.max() < 1.5 * err_ref.max() + 0.01


def _spectrum(n=60000, seed=2):
    """sqrt(power)-like spectrum whose level and spread both rise toward low frequency, plus peaks."""
    rng = np.random.default_rng(seed)
    freqs = np.linspace(1 / 700, 2.0, n)
    level = 1 + 3 * np.exp(-freqs / 0.05)
    spread = 0.1 * (1 + 4 * np.exp(-freqs / 0.05))
    sqrtp = level + spread * rng.standard_normal(n)
    return freqs, level, spread, sqrtp


def test_local_scatter_is_a_local_z_score():
    freqs, level, spread, sqrtp = _spectrum()
    width, swidth = 201, 1005
    base, scat, mask = bls_cpu._baseline_and_scatter(sqrtp, width, swidth)
    z = (sqrtp - base) / scat
    lo, hi = slice(300, 1500), slice(30000, 60000)       # wide-spread end, narrow-spread end
    for part in (lo, hi):
        s = 1.4826 * np.median(np.abs(z[part] - np.median(z[part])))
        assert abs(s - 1) < 0.1
    # a global scatter leaves the noisy end with ~3x larger excursions
    zg = (sqrtp - base) / (1.4826 * np.median(np.abs(sqrtp - base)))
    assert np.std(zg[lo]) > 2.5 * np.std(zg[hi])


def test_local_scatter_keeps_peaks():
    freqs, level, spread, sqrtp = _spectrum()
    i = 40000
    sqrtp[i - 5:i + 6] += 10 * spread[i]                  # a 10-sigma peak, 11 points wide
    base, scat, mask = bls_cpu._baseline_and_scatter(sqrtp, 201, 1005)
    assert not mask[i]                                     # masked as a peak
    assert (sqrtp[i] - base[i]) / scat[i] > 8


def test_top_peaks_separate_and_skip_harmonics():
    freqs = np.linspace(0.01, 2.0, 20000)
    p = np.zeros_like(freqs)
    def bump(f0, h):
        j = np.searchsorted(freqs, f0)
        p[j - 2:j + 3] = np.maximum(p[j - 2:j + 3], h)  # narrower than sep
    bump(0.10, 10)    # strongest
    bump(0.20, 9)     # its harmonic: skipped
    bump(0.37, 8)     # a different signal
    bump(1.30, 7)
    got = bls_cpu.top_peaks(p, freqs, 3, sep=5)
    assert [round(freqs[i], 2) for i in got] == [0.10, 0.37, 1.30]
    assert bls_cpu.top_peaks(p, freqs, 1, sep=5) == [int(np.argmax(p))]


def test_bls_npeaks_first_is_best_and_local_scatter_finds_transit():
    from pytfit5.transitPy5 import tpy5_inputs_class
    rng = np.random.default_rng(3)
    t = np.arange(0, 200, 0.0204)
    f = 1 + 1e-4 * rng.standard_normal(t.size)
    P, t0, dur = 7.3, 1.1, 0.15
    f[np.abs((t - t0 + 0.5 * P) % P - 0.5 * P) < dur / 2] -= 6e-4
    for mode in ("iterative_baseline", "local_scatter"):
        inp = tpy5_inputs_class()
        inp.plots, inp.multipro, inp.bls_engine, inp.dips_only = 0, 0, "numba", True
        inp.freq1, inp.freq2 = 1 / 50, 1 / 0.5
        inp.normalize, inp.npeaks = mode, 4
        a = bls_cpu.bls(inp, t, f)
        assert abs(a.bper / P - 1) < 2e-3, mode
        assert len(a.peaks) == 4 and a.peaks[0]["period"] == a.bper and a.peaks[0]["epo"] == a.epo
        assert all(a.peaks[k]["power"] >= a.peaks[k + 1]["power"] for k in range(3))
