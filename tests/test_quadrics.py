import numpy as np
import pytest
from helpers import flat_annulus

from qemdec import shapes
from qemdec.quadrics import (
    boundary_quadrics,
    crease_quadrics,
    evaluate,
    face_quadrics,
    optimal_target,
    pack,
    plane_quadric,
    vertex_quadrics,
)
from qemdec.topology import crease_edges


def quad(q, x):
    h = np.append(x, 1.0)
    return h @ q @ h


def test_plane_quadric_is_squared_distance():
    rng = np.random.default_rng(0)
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    q = plane_quadric(np.append(n, -0.7))
    x = rng.normal(size=3)
    assert q.shape == (4, 4) and np.array_equal(q, q.T)
    assert quad(q, x) == pytest.approx((n @ x - 0.7) ** 2)
    assert evaluate(pack(q[None])[0], tuple(x)) == pytest.approx(quad(q, x))


def test_face_quadrics_vanish_on_their_face_and_scale_with_area():
    v, f = shapes.icosphere(1)
    weighted, unit = face_quadrics(v, f), face_quadrics(v, f, area_weighted=False)
    for i, tri in enumerate(f):
        assert abs(quad(unit[i], v[tri].mean(axis=0))) < 1e-15
        area = 0.5 * np.linalg.norm(np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]]))
        np.testing.assert_allclose(weighted[i], area * unit[i], atol=1e-15)


def test_vertex_quadrics_are_the_sum_over_incident_faces():
    v, f = shapes.icosphere(1)
    q, per_vertex = face_quadrics(v, f), vertex_quadrics(v, f)
    np.testing.assert_allclose(per_vertex[5], q[(f == 5).any(axis=1)].sum(axis=0))


def test_boundary_quadrics_only_resist_leaving_the_border():
    v, f = flat_annulus(4, rings=2)  # square rims, so vertex 0 sits at a corner
    q = boundary_quadrics(v, f, weight=3.0)
    assert np.allclose(q[4:8], 0)  # middle ring
    x = v[0]
    assert quad(q[0], x) == pytest.approx(0, abs=1e-14)
    assert quad(q[0], x + [0, 0, 1]) == pytest.approx(0, abs=1e-14)  # surface planes handle z
    # both rim edges have length^2 = 2 and are inclined by 45 degrees to the x axis
    assert quad(q[0], x + [0.1, 0, 0]) == pytest.approx(3.0 * 2 * 2 * 0.01 * 0.5)


def test_crease_quadrics_leave_sliding_along_the_crease_free():
    v, f = shapes.subdivided_cube(4)
    q = crease_quadrics(v, f, crease_edges(v, f), weight=1.0)
    i = np.flatnonzero((v == [0.5, 0, 0]).all(axis=1))[0]
    assert quad(q[i], v[i] + [0.2, 0, 0]) == pytest.approx(0, abs=1e-15)
    assert quad(q[i], v[i] + [0, 0.1, 0]) > 1e-4
    assert quad(q[i], v[i] + [0, 0, 0.1]) > 1e-4
    flat = np.flatnonzero((v == [0.5, 0.5, 0]).all(axis=1))[0]
    assert np.allclose(q[flat], 0)


def test_optimal_target_solves_the_full_rank_system():
    corner = np.array([0.3, -0.2, 0.5])
    planes = np.c_[np.eye(3), -corner]
    q = plane_quadric(planes, np.array([1.0, 2.0, 5.0])).sum(axis=0)
    error, x = optimal_target(q, corner - 0.1, corner + [0.2, 0, 0.1])
    np.testing.assert_allclose(x, corner, atol=1e-14)
    assert error < 1e-28


def test_optimal_target_falls_back_to_the_segment():
    # Rank 2: planes x = 0 and y = 0 meet in the z axis, so A is singular.
    q = plane_quadric([1.0, 0, 0, 0]) + plane_quadric([0, 1.0, 0, 0])
    pu, pv = np.array([1.0, 0, 0]), np.array([-1.0, 1, 1])
    error, x = optimal_target(q, pu, pv)
    t = np.linspace(0, 1, 100_001)[:, None]
    line = pu + t * (pv - pu)
    best = (line[:, 0] ** 2 + line[:, 1] ** 2).argmin()
    np.testing.assert_allclose(x, line[best], atol=1e-5)
    assert error == pytest.approx(quad(q, x))
    # minimum beyond the end of the segment
    np.testing.assert_array_equal(optimal_target(q, pu * 2, pu)[1], pu)
    # flat along the segment
    np.testing.assert_allclose(optimal_target(q, [1, 0, 0], [1, 0, 4])[1], [1, 0, 2])
    np.testing.assert_allclose(optimal_target(np.zeros((4, 4)), pu, pv)[1], (pu + pv) / 2)


def test_near_singular_optimum_does_not_run_away():
    tilt = 1e-3
    normals = np.array([[0, 0, 1], [tilt, 0, 1], [0, tilt, 1]])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    apex = np.array([50.0, 50.0, 0.0])
    q = sum(plane_quadric(np.append(n, -n @ apex)) for n in normals)
    _, x = optimal_target(q, [0, 0, 0], [1, 0, 0])
    assert np.linalg.norm(x) <= 2.5
