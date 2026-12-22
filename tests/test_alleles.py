from pathlib import Path

import numpy as np
import pytest

from alleles import Allele, load_alleles, selection_value, simulate_alleles

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_selection_presets_and_numbers():
    assert selection_value("beneficial") == 0.01
    assert selection_value("neutral") == 0.0
    assert selection_value("0.02") == 0.02
    with pytest.raises(ValueError):
        selection_value("very_good")


def test_load_example_allele_file():
    alleles = load_alleles(EXAMPLES / "alleles_selection.yaml")
    assert [a.name for a in alleles] == ["beneficial", "neutral", "deleterious"]
    assert [a.s for a in alleles] == [0.01, 0.0, -0.01]


def test_duplicate_names_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("alleles:\n  - name: x\n  - name: x\n")
    with pytest.raises(ValueError):
        load_alleles(path)


def test_frequencies_add_up_to_one():
    alleles = [Allele("a", s=0.01, initial_frequency=0.2), Allele("b", s=-0.01, initial_frequency=0.3)]
    result = simulate_alleles(200, 100, alleles, replicates=4, seed=1)
    assert np.allclose(result.freqs.sum(axis=3), 1.0)


def test_same_seed_gives_same_result():
    alleles = [Allele("a", s=0.01, initial_frequency=0.2)]
    a = simulate_alleles(200, 50, alleles, replicates=3, seed=5)
    b = simulate_alleles(200, 50, alleles, replicates=3, seed=5)
    assert np.array_equal(a.freqs, b.freqs)


def test_selection_order():
    # same start, so after 300 generations: beneficial > neutral > deleterious
    alleles = load_alleles(EXAMPLES / "alleles_selection.yaml")
    result = simulate_alleles(1000, 300, alleles, replicates=10, seed=1)
    final = result.freqs[-1, :, 0, :].mean(axis=0)
    beneficial, neutral, deleterious = final[1], final[2], final[3]
    assert beneficial > neutral > deleterious


def test_allele_appears_at_its_start_generation():
    late = Allele("late", start_generation=50, initial_count=10)
    result = simulate_alleles(500, 60, [late], replicates=2, seed=1)
    assert np.all(result.freqs[49, :, 0, 1] == 0)
    assert np.all(result.freqs[50, :, 0, 1] == 10 / 1000)


def test_mutation_equilibrium():
    # created only by mutation, so it settles near u / (u + v) = 0.002 / 0.010 = 0.2
    allele = Allele("m", initial_count=0, mutation_from_wildtype=0.002, mutation_to_wildtype=0.008)
    result = simulate_alleles(2000, 1000, [allele], replicates=5, seed=2)
    late_mean = result.freqs[800:, :, 0, 1].mean()
    assert abs(late_mean - 0.2) < 0.05
