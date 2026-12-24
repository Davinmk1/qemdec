import numpy as np
import pytest
import trimesh
from helpers import SHARP, TETRAHEDRON, mesh, shuffled, swept

from qemdec import (
    MODES,
    Decimator,
    analyze_topology,
    compare_meshes,
    decimate,
    decimate_sweep,
    shapes,
)
from qemdec.metrics import inverted_faces

CHECKED = ("topology_qem", "feature_qem")
SMOOTH = ("icosphere", "torus", "double_torus", "cylinder_patch")


@pytest.mark.parametrize("mode", CHECKED)
@pytest.mark.parametrize("name", [*SMOOTH, *SHARP, "bumped_sphere", "hemisphere_with_cutout"])
def test_topology_is_preserved_down_to_five_percent(name, mode):
    _, f = mesh(name)
    before = analyze_topology(f)
    for result in swept(name, mode):
        after = analyze_topology(result.faces)
        assert result.reached_target
        assert after.euler == before.euler and after.genus == before.genus
        assert after.signature == before.signature
        assert after.nonmanifold_edges == after.nonmanifold_vertices == 0
        assert after.duplicate_faces == after.misoriented_edges == 0
        assert inverted_faces(*mesh(name), result.vertices, result.faces) == 0


@pytest.mark.parametrize("mode", CHECKED)
@pytest.mark.parametrize("name", ["torus", "double_torus", "slotted_bracket"])
def test_guarantees_do_not_depend_on_input_order(name, mode):
    v, f = mesh(name)
    before = analyze_topology(f)
    for seed in range(3):
        for r in decimate_sweep(*shuffled(v, f, seed), [len(f) // 10, len(f) // 20], mode):
            after = analyze_topology(r.faces)
            assert after.is_manifold and after.signature == before.signature
            assert inverted_faces(v, f, r.vertices, r.faces) == 0


def test_result_agrees_with_trimesh():
    r = swept("slotted_bracket", "feature_qem")[1]
    ref = trimesh.Trimesh(r.vertices, r.faces, process=False)
    assert ref.is_watertight and ref.is_winding_consistent and ref.euler_number == -4


@pytest.mark.parametrize("mode", CHECKED)
@pytest.mark.parametrize("n", [5, 16])
def test_cube_collapses_to_twelve_triangles_without_error(n, mode):
    v, f = shapes.subdivided_cube(n)
    r = decimate(v, f, 12, mode=mode)
    assert len(r.faces) == 12 and len(r.vertices) == 8
    c = compare_meshes(v, f, r.vertices, r.faces)
    assert c.hausdorff < 1e-10
    assert c.crease_max < 1e-10
    assert c.volume_error_pct < 1e-10
    assert c.inverted_faces == 0 and c.topology_preserved
    corners = {tuple(p) for p in np.round(r.vertices, 10) + 0.0}
    assert corners == {(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)}


# --- queue mechanics and API ------------------------------------------------------------------ #


def test_resumed_run_equals_fresh_run():
    v, f = mesh("torus")
    resumed = decimate_sweep(v, f, [2000, 1000, 400])[-1]
    fresh = decimate(v, f, 400)
    np.testing.assert_array_equal(resumed.faces, fresh.faces)
    np.testing.assert_array_equal(resumed.vertices, fresh.vertices)


def test_error_bound_is_respected():
    v, f = shapes.subdivided_cube(10)
    r = decimate(v, f, max_qem_error=1e-12)
    assert len(r.faces) == 12 and r.max_error <= 1e-12
    v, f = mesh("torus")
    loose, tight = (decimate(v, f, max_qem_error=e) for e in (1.0, 1e-2))
    assert tight.max_error <= 1e-2 < loose.max_error <= 1.0
    assert len(loose.faces) < len(tight.faces) < len(f)


def test_scale_and_translation_do_not_change_the_result():
    v, f = mesh("chamfered_flange")
    a = decimate(v, f, 1000)
    b = decimate(v * 1024.0, f, 1000)  # power of two: scaling is exact in floating point
    np.testing.assert_array_equal(a.faces, b.faces)
    np.testing.assert_allclose(b.vertices, a.vertices * 1024.0, rtol=1e-9, atol=1e-6)
    assert b.max_error == pytest.approx(a.max_error * 1024.0**4, rel=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_no_op_returns_the_input_exactly(mode):
    v, f = mesh("torus")
    r = decimate(v, f, len(f), mode=mode)
    np.testing.assert_array_equal(r.vertices, v)
    np.testing.assert_array_equal(r.faces, f)
    assert r.collapses == 0


def test_checked_modes_stop_at_the_smallest_legal_mesh():
    r = decimate(*TETRAHEDRON, 2)
    assert len(r.faces) == 4 and not r.reached_target
    v, f = shapes.torus(16, 8)
    r = decimate(v, f, 0, mode="topology_qem", max_flip_deg=180.0, min_quality=0.0)
    assert not r.reached_target and analyze_topology(r.faces).genus == 1


def test_disconnected_components_and_unused_vertices():
    v, f = shapes.icosphere(2)
    vv = np.concatenate([v, v + 5.0, [[9.0, 9.0, 9.0]]])
    ff = np.concatenate([f, f + len(v)])
    t = analyze_topology(decimate(vv, ff, 100).faces)
    assert t.components == 2 and t.euler == 4 and t.is_watertight


def test_bad_arguments():
    v, f = TETRAHEDRON
    with pytest.raises(ValueError, match="mode"):
        Decimator(v, f, "fast")
    with pytest.raises(ValueError, match="target_faces"):
        decimate(v, f)
