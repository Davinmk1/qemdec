import json

import numpy as np
import pytest
import trimesh
from helpers import OCTAHEDRON

from qemdec import compare_meshes, export_webgl, shapes
from qemdec.metrics import (
    closest_point_on_triangle,
    crease_deviation,
    inverted_faces,
    point_mesh_distance,
    sample_faces,
    signed_volume,
    surface_distance,
    triangle_quality,
)


def test_point_triangle_projection_matches_trimesh():
    rng = np.random.default_rng(1)
    tri, p = rng.normal(size=(5000, 3, 3)), 2 * rng.normal(size=(5000, 3))
    ours = closest_point_on_triangle(p, tri[:, 0], tri[:, 1], tri[:, 2])
    np.testing.assert_allclose(ours, trimesh.triangles.closest_point(tri, p), atol=1e-9)


@pytest.mark.parametrize("make", [shapes.slotted_bracket, lambda: shapes.subdivided_cube(1)])
def test_accelerated_distance_equals_brute_force(make):
    v, f = make()
    rng = np.random.default_rng(2)
    lo, hi = v.min(axis=0), v.max(axis=0)
    points = lo + (hi - lo) * rng.uniform(-0.3, 1.3, size=(150, 3))
    tri = v[f]
    brute = [
        np.linalg.norm(
            p - closest_point_on_triangle(np.broadcast_to(p, (len(f), 3)), *tri.swapaxes(0, 1)),
            axis=1,
        ).min()
        for p in points
    ]
    distance, owner = point_mesh_distance(points, v, f)
    np.testing.assert_allclose(distance, brute, atol=1e-12)
    projected = closest_point_on_triangle(points, *tri[owner].swapaxes(0, 1))
    np.testing.assert_allclose(np.linalg.norm(points - projected, axis=1), distance, atol=1e-12)


def test_hausdorff_of_concentric_spheres():
    v, f = shapes.icosphere(3)
    peak, rms = surface_distance(v, f, 1.1 * v, f)
    assert peak == pytest.approx(0.1, abs=5e-3)
    assert rms == pytest.approx(0.1, abs=5e-3)


def test_hausdorff_is_symmetric_and_sees_missing_parts():
    v, f = shapes.subdivided_cube(8)
    half = f[v[f][:, :, 0].max(axis=1) <= 0.5]
    a, b = surface_distance(v, f, v, half), surface_distance(v, half, v, f)
    assert a == pytest.approx(b)
    assert a[0] == pytest.approx(0.5, abs=0.02) or a[0] > 0.5


def test_volume_quality_and_sampling_weights():
    v, f = shapes.slotted_bracket()
    assert signed_volume(v, f) == pytest.approx(trimesh.Trimesh(v, f, process=False).volume)
    _, weight = sample_faces(v, f, 1.0)
    assert weight.sum() == pytest.approx(trimesh.Trimesh(v, f, process=False).area)
    quality, angle = triangle_quality(*OCTAHEDRON)
    np.testing.assert_allclose(quality, 1.0)
    np.testing.assert_allclose(angle, 60.0)


def test_inverted_faces_are_counted():
    v, f = shapes.icosphere(3)
    assert inverted_faces(v, f, v, f) == 0
    g = f.copy()
    g[[3, 70, 500]] = g[[3, 70, 500], ::-1]
    assert inverted_faces(v, f, v, g) == 3


def test_crease_deviation_measures_a_displaced_edge():
    v, f = shapes.subdivided_cube(1)
    moved = v.copy()
    moved[(v[:, 0] == 1) & (v[:, 2] == 1), 2] = 0.9
    assert crease_deviation(v, f, moved, f)[0] == pytest.approx(0.1, abs=2e-3)
    sphere = shapes.icosphere(3)
    assert np.isnan(crease_deviation(*sphere, *sphere)[0])
    assert crease_deviation(v, f, *sphere)[0] == np.inf


def test_identity_comparison_is_perfect():
    v, f = shapes.slotted_block()
    c = compare_meshes(v, f, v, f)
    assert max(c.hausdorff, c.rms, c.crease_max, c.spurious_crease_max) < 1e-12
    assert c.volume_error_pct == 0 and c.defects == 0 and c.topology_preserved


def test_webgl_export(tmp_path):
    v, f = shapes.icosphere(2, radius=10.0)
    coarse = shapes.icosphere(1, radius=11.0)
    (tmp_path / "viewer").mkdir()
    out = tmp_path / "out" / "mesh.json"
    export_webgl(out, *coarse, v, f, meta={"mode": "x"}, copy_to=tmp_path / "viewer")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert (tmp_path / "viewer" / "mesh.json").read_bytes() == out.read_bytes()
    assert len(data["vertices"]) == len(data["scalar"]) == len(coarse[0])
    assert data["faces"] == coarse[1].tolist()
    assert np.allclose(data["scalar"], 1.0, atol=1e-6)  # vertices coincide radially
    assert data["meta"]["mode"] == "x" and data["is_watertight"]
