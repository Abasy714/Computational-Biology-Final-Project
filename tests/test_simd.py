import numpy as np
import pytest

import simd

needs_c = pytest.mark.skipif(simd._simd is None, reason="the _simd extension is not built")
needs_avx2 = pytest.mark.skipif(not simd.simd_available(), reason="AVX2 is not available")
CASES = [(1, 200, 100, 50, 4), (123, 2001, 700, 300, 3), (5, 64, 0, 10, 2), (5, 64, 64, 10, 2), (99, 13, 5, 500, 5)]


@needs_c
@pytest.mark.parametrize("args", CASES)
def test_c_matches_plain_numpy(args):
    plain = simd.drift_plain(*args)
    assert np.array_equal(plain, simd.drift_c(*args, use_avx2=False))


@needs_avx2
@pytest.mark.parametrize("args", CASES)
def test_avx2_matches_plain_numpy(args):
    plain = simd.drift_plain(*args)
    assert np.array_equal(plain, simd.drift_c(*args, use_avx2=True))


@needs_c
def test_native_dispatch_and_output_validation():
    args = (1, 17, 8, 3, 2)
    out = np.zeros((4, 2), dtype=np.int64)
    assert simd._simd.drift(*args, out, False) is False
    assert simd._simd.drift(*args, out, True) is simd.simd_available()
    assert np.array_equal(out, simd.drift_plain(*args))
    with pytest.raises(ValueError):
        simd._simd.drift(1, 0, 0, 3, 2, out, False)
    with pytest.raises(ValueError):
        simd._simd.drift(*args, np.zeros((4, 2), dtype=np.float64), False)
    with pytest.raises(ValueError):
        simd._simd.drift(*args, np.zeros((2, 4), dtype=np.int64), False)


@pytest.mark.parametrize("changes", [
    {"N": 0}, {"p0": 1.1}, {"generations": -1}, {"replicates": 0},
    {"ploidy": 0}, {"seed": -1}, {"seed": 2**32}, {"N": 2**32},
])
def test_bad_parameters_are_rejected(changes):
    options = dict(N=20, p0=0.5, generations=10, replicates=2, seed=1)
    options.update(changes)
    with pytest.raises(ValueError):
        simd.wright_fisher_simd(**options)


def test_works_without_the_extension(monkeypatch):
    with_c = simd.wright_fisher_simd(N=100, p0=0.5, generations=50, replicates=3, seed=4)
    monkeypatch.setattr(simd, "_simd", None)
    without_c = simd.wright_fisher_simd(N=100, p0=0.5, generations=50, replicates=3, seed=4)
    assert np.array_equal(with_c.freqs, without_c.freqs)


def test_fixation_probability_is_p0():
    result = simd.wright_fisher_simd(N=20, p0=0.3, generations=2000, replicates=400, seed=11)
    fixed = result.outcome.count("fixed") / result.replicates
    assert abs(fixed - 0.3) < 0.07


def test_mean_frequency_stays_at_p0():
    result = simd.wright_fisher_simd(N=500, p0=0.4, generations=20, replicates=300, seed=2)
    assert abs(result.freqs[-1].mean() - 0.4) < 0.02
