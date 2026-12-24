"""Feature preservation measured against the naive baseline."""

import pytest
from helpers import SHARP, compared, mesh, shuffled

from qemdec import analyze_topology, decimate


@pytest.mark.parametrize("name", SHARP)
def test_sharp_parts_are_4k_to_11k_faces(name):
    assert 4_000 <= len(mesh(name)[1]) <= 11_000


@pytest.mark.parametrize("name", ["slotted_bracket", "slotted_block"])
def test_prismatic_parts_are_exact_at_10x_where_naive_is_not(name):
    naive, feature = compared(name, "naive_qem")[0], compared(name, "feature_qem")[0]
    assert max(feature.hausdorff, feature.crease_max, feature.spurious_crease_max) < 1e-10
    assert feature.volume_error_pct < 1e-10 and feature.defects == 0
    assert naive.hausdorff > 0.1 and naive.spurious_crease_max > 0.1
    assert naive.inverted_faces > 10


@pytest.mark.parametrize("name", SHARP)
def test_feature_mode_beats_naive_on_creases_at_20x(name):
    naive, feature = compared(name, "naive_qem")[1], compared(name, "feature_qem")[1]
    assert feature.crease_max < naive.crease_max
    assert feature.spurious_crease_max < naive.spurious_crease_max
    assert feature.hausdorff < naive.hausdorff
    assert feature.volume_error_pct < 0.1


def test_feature_mode_beats_naive_on_chamfers_in_every_respect():
    # 45 degree chamfers: the adjacent planes alone constrain the crease weakly
    pairs = zip(
        compared("chamfered_flange", "naive_qem"),
        compared("chamfered_flange", "feature_qem"),
        strict=True,
    )
    for naive, feature in pairs:
        assert feature.crease_rms < 0.8 * naive.crease_rms
        assert feature.volume_error_pct < 0.7 * naive.volume_error_pct


def test_naive_mode_breaks_manifoldness_on_the_bracket():
    """At 10x, for the native ordering and for most random ones; feature mode never does."""
    v, f = mesh("slotted_bracket")
    target, broken = len(f) // 10, 0
    assert not compared("slotted_bracket", "naive_qem")[0].topology_preserved
    for seed in range(5):
        naive = decimate(*shuffled(v, f, seed), target, mode="naive_qem")
        feature = decimate(*shuffled(v, f, seed), target, mode="feature_qem")
        broken += not analyze_topology(naive.faces).is_manifold
        assert analyze_topology(feature.faces).is_manifold
    assert broken >= 3


def test_boundary_quadrics_hold_open_rims():
    naive = compared("hemisphere_with_cutout", "naive_qem")[1]
    feature = compared("hemisphere_with_cutout", "feature_qem")[1]
    assert feature.crease_max < 0.15 * naive.crease_max
