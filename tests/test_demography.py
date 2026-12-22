from pathlib import Path

import numpy as np
import pytest

from alleles import load_alleles
from demography import DemesModel, simulate_demography

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_constant_bottleneck_and_exponential_sizes():
    model = DemesModel(EXAMPLES / "bottleneck_growth.yaml")
    assert model.n_generations == 300
    assert model.sizes(0)[0] == 2000      # before the bottleneck
    assert model.sizes(50)[0] == 100      # inside the bottleneck
    assert model.sizes(300)[0] == pytest.approx(5000)
    # halfway through the growth: 100 * (5000 / 100) ** 0.5
    assert model.sizes(200)[0] == pytest.approx(100 * 50 ** 0.5)


def test_split_takes_parents_from_the_ancestor():
    model = DemesModel(EXAMPLES / "split_migration.yaml")
    a, b = model.deme_names.index("A"), model.deme_names.index("B")
    sizes = model.sizes(1)
    assert sizes[0] == 0 and sizes[a] == 500
    # B starts its growth 200 -> 2000 right away
    assert sizes[b] == pytest.approx(200 * 10 ** (1 / 400))
    mixing = model.mixing(1)
    assert mixing[a, 0] == 1 and mixing[b, 0] == 1


def test_continuous_migration():
    model = DemesModel(EXAMPLES / "split_migration.yaml")
    a, b = model.deme_names.index("A"), model.deme_names.index("B")
    before = model.mixing(100)   # 300 generations ago, no migration yet
    during = model.mixing(300)   # 100 generations ago
    assert before[a, b] == 0
    assert during[a, b] == pytest.approx(1e-3)
    assert during[a, a] == pytest.approx(1 - 1e-3)


def test_pulse_and_merge():
    model = DemesModel(EXAMPLES / "pulse_merge.yaml")
    names = model.deme_names
    a, b, c = names.index("A"), names.index("B"), names.index("C")
    pulse = model.mixing(351)    # the pulse 150 generations ago
    assert pulse[b, a] == pytest.approx(0.2) and pulse[b, b] == pytest.approx(0.8)
    merge = model.mixing(451)    # C is formed 50 generations ago
    assert merge[c, a] == pytest.approx(0.5) and merge[c, b] == pytest.approx(0.5)
    sizes = model.sizes(451)
    assert sizes[a] == 0 and sizes[b] == 0 and sizes[c] == 1500


def test_mixing_rows_add_up_to_one():
    model = DemesModel(EXAMPLES / "pulse_merge.yaml")
    for gen in range(1, model.n_generations + 1):
        alive = model.sizes(gen) > 0
        assert np.allclose(model.mixing(gen)[alive].sum(axis=1), 1.0)


def test_marker_reaches_B_only_through_the_pulse():
    alleles = load_alleles(EXAMPLES / "alleles_demes.yaml")
    result = simulate_demography(EXAMPLES / "pulse_merge.yaml", alleles, replicates=5, seed=1)
    b = result.deme_names.index("B")
    marker = result.allele_names.index("markerA")
    assert np.all(result.freqs[1:351, :, b, marker] == 0)
    assert np.all(result.freqs[351, :, b, marker] > 0)


def test_start_time_before_the_oldest_event_is_rejected():
    with pytest.raises(ValueError):
        DemesModel(EXAMPLES / "pulse_merge.yaml", start_time=100)
