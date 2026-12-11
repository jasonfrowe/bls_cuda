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


def _spectrum(n=60000, seed=2):
    """sqrt(power)-like spectrum whose level and spread both rise smoothly toward low frequency."""
    rng = np.random.default_rng(seed)
    freqs = np.geomspace(1 / 700, 2.0, n)
    x = np.log10(freqs)
    level = 1 + 0.5 * (x - x.max()) ** 2
    spread = 0.1 * (1 + 0.4 * (x - x.max()) ** 2)
    sqrtp = level + spread * rng.standard_normal(n)
    return freqs, level, spread, sqrtp


def test_smooth_scatter_is_a_z_score_at_all_frequencies():
    freqs, level, spread, sqrtp = _spectrum()
    base, scat, mask = bls_cpu._baseline_smooth_scatter(sqrtp, freqs, 201)
    assert np.max(np.abs(scat / spread - 1)[300:-300]) < 0.1
    z = (sqrtp - base) / scat
    for part in (slice(300, 3000), slice(28000, 32000), slice(55000, 59700)):
        s = 1.4826 * np.median(np.abs(z[part] - np.median(z[part])))
        assert abs(s - 1) < 0.1
    zg = (sqrtp - base) / (1.4826 * np.median(np.abs(sqrtp - base)))       # one global value
    assert np.std(zg[300:3000]) > 2.5 * np.std(zg[55000:59700])


def test_smooth_scatter_ignores_a_sidelobe_forest():
    """A strong signal's sidelobes raise the spectrum around it; the noise level must not follow."""
    freqs, level, spread, sqrtp = _spectrum()
    rng = np.random.default_rng(9)
    i0 = 30000
    forest = np.zeros_like(sqrtp)
    for j in rng.integers(i0 - 3000, i0 + 3000, 150):
        forest[j - 3:j + 4] += rng.uniform(2, 10) * spread[j]
    forest[i0 - 5:i0 + 6] += 200 * spread[i0]                            # the signal itself
    base, scat, mask = bls_cpu._baseline_smooth_scatter(sqrtp + forest, freqs, 201)
    assert np.max(np.abs(scat / spread - 1)[i0 - 3000:i0 + 3000]) < 0.15
    z = (sqrtp + forest - base) / scat
    assert np.argmax(z) in range(i0 - 5, i0 + 6) and not mask[i0]


def test_smooth_scatter_few_points_falls_back_to_global():
    rng = np.random.default_rng(4)
    freqs = np.linspace(0.1, 1, 300)
    r = rng.standard_normal(300)
    s = bls_cpu._smooth_scatter(r, np.ones(300, bool), freqs, block=101)
    assert np.all(s == s[0]) and abs(s[0] - 1) < 0.2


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


def test_bls_npeaks_first_is_best_and_smooth_scatter_finds_transit():
    from pytfit5.transitPy5 import tpy5_inputs_class
    rng = np.random.default_rng(3)
    t = np.arange(0, 200, 0.0204)
    f = 1 + 1e-4 * rng.standard_normal(t.size)
    P, t0, dur = 7.3, 1.1, 0.15
    f[np.abs((t - t0 + 0.5 * P) % P - 0.5 * P) < dur / 2] -= 6e-4
    for mode in ("iterative_baseline", "smooth_scatter"):
        inp = tpy5_inputs_class()
        inp.plots, inp.multipro, inp.bls_engine, inp.dips_only = 0, 0, "numba", True
        inp.freq1, inp.freq2 = 1 / 50, 1 / 0.5
        inp.normalize, inp.npeaks = mode, 4
        a = bls_cpu.bls(inp, t, f)
        assert abs(a.bper / P - 1) < 2e-3, mode
        assert len(a.peaks) == 4 and a.peaks[0]["period"] == a.bper and a.peaks[0]["epo"] == a.epo
        assert all(a.peaks[k]["power"] >= a.peaks[k + 1]["power"] for k in range(3))
