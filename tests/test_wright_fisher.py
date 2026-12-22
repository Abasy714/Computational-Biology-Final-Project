import numpy as np
import pytest

from wright_fisher import wright_fisher


def test_same_seed_gives_same_result():
    a = wright_fisher(N=50, p0=0.5, generations=100, replicates=5, seed=7)
    b = wright_fisher(N=50, p0=0.5, generations=100, replicates=5, seed=7)
    c = wright_fisher(N=50, p0=0.5, generations=100, replicates=5, seed=8)
    assert np.array_equal(a.freqs, b.freqs)
    assert not np.array_equal(a.freqs, c.freqs)


def test_frequencies_are_counts_over_2N():
    result = wright_fisher(N=30, p0=0.4, generations=200, replicates=10, seed=1)
    counts = result.freqs * 60
    assert result.freqs.shape == (201, 10)
    assert np.all((result.freqs >= 0) & (result.freqs <= 1))
    assert np.allclose(counts, np.round(counts))


def test_start_at_zero_or_one():
    lost = wright_fisher(N=20, p0=0.0, generations=10, seed=1)
    fixed = wright_fisher(N=20, p0=1.0, generations=10, seed=1)
    assert lost.outcome == ["lost"] and lost.end_generation == [0]
    assert fixed.outcome == ["fixed"] and fixed.end_generation == [0]


def test_outcome_matches_final_frequency():
    result = wright_fisher(N=10, p0=0.5, generations=300, replicates=20, seed=3)
    for rep, outcome in enumerate(result.outcome):
        final = result.freqs[-1, rep]
        if outcome == "fixed":
            assert final == 1.0
        elif outcome == "lost":
            assert final == 0.0
        else:
            assert 0 < final < 1
        # once an allele is fixed or lost it stays that way
        end = result.end_generation[rep]
        if end is not None:
            assert np.all(result.freqs[end:, rep] == final)


def test_fixation_probability_is_p0():
    # under pure drift an allele fixes with probability p0
    result = wright_fisher(N=20, p0=0.3, generations=2000, replicates=400, seed=11)
    fixed = result.outcome.count("fixed") / result.replicates
    assert abs(fixed - 0.3) < 0.07


def test_csv_has_one_row_per_generation(tmp_path):
    result = wright_fisher(N=10, p0=0.5, generations=25, replicates=3, seed=1)
    path = tmp_path / "out.csv"
    result.to_csv(path)
    lines = path.read_text().splitlines()
    assert lines[0] == "generation,rep0,rep1,rep2"
    assert len(lines) == 27


def test_bad_input_raises():
    with pytest.raises(ValueError):
        wright_fisher(N=0, p0=0.5, generations=10)
    with pytest.raises(ValueError):
        wright_fisher(N=10, p0=1.5, generations=10)
