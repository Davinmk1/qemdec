"""Deterministic test meshes with known topology and sharp features (units: mm)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.sparse import coo_matrix, diags

from .topology import edge_table

Mesh = tuple[np.ndarray, np.ndarray]


def _weld(points: np.ndarray, faces: np.ndarray, decimals: int = 9) -> Mesh:
    _, first, inverse = np.unique(
        np.round(points, decimals) + 0.0, axis=0, return_index=True, return_inverse=True
    )
    return points[first], inverse.reshape(-1)[faces]


def _split_quads(points: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Triangulate quads along their shorter diagonal."""
    a, b, c, d = quads.T
    ac = np.linalg.norm(points[a] - points[c], axis=1)
    bd = np.linalg.norm(points[b] - points[d], axis=1)
    use_ac = (ac <= bd * (1 + 1e-9))[:, None]
    first = np.where(use_ac, np.stack([a, b, c], 1), np.stack([a, b, d], 1))
    second = np.where(use_ac, np.stack([a, c, d], 1), np.stack([b, c, d], 1))
    return np.concatenate([first, second])


def _grid_quads(nu: int, nv: int, wrap_u: bool = False, wrap_v: bool = False) -> np.ndarray:
    """Quads over an (nu, nv) node lattice, index ``i * nv + j``, oriented u x v."""
    i, j = np.meshgrid(
        np.arange(nu if wrap_u else nu - 1), np.arange(nv if wrap_v else nv - 1), indexing="ij"
    )
    i, j = i.ravel(), j.ravel()
    i1, j1 = (i + 1) % nu, (j + 1) % nv
    return np.stack([i * nv + j, i1 * nv + j, i1 * nv + j1, i * nv + j1], axis=1)


# --------------------------------------------------------------------------- #
# Smooth and simple shapes
# --------------------------------------------------------------------------- #


def subdivided_cube(n: int = 16, size: float = 1.0) -> Mesh:
    """Axis-aligned cube with ``12 n^2`` faces."""
    t = np.linspace(0.0, size, n + 1)
    u, v = (g.ravel() for g in np.meshgrid(t, t, indexing="ij"))
    quads = _grid_quads(n + 1, n + 1)
    points, faces = [], []
    for axis in range(3):
        for value, flip in ((0.0, True), (size, False)):
            p = np.empty((len(u), 3))
            p[:, axis], p[:, (axis + 1) % 3], p[:, (axis + 2) % 3] = value, u, v
            faces.append((quads[:, ::-1] if flip else quads) + len(points) * len(u))
            points.append(p)
    pts = np.concatenate(points)
    return _weld(pts, _split_quads(pts, np.concatenate(faces)))


def icosphere(subdivisions: int = 4, radius: float = 1.0) -> Mesh:
    """Subdivided icosahedron with ``20 * 4^subdivisions`` faces."""
    g = (1 + 5**0.5) / 2
    v = np.array(
        [
            [-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0],
            [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g],
            [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1],
        ]
    )  # fmt: skip
    f = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ]
    )  # fmt: skip
    for _ in range(subdivisions):
        table = edge_table(f)
        mid = len(v) + table.half_edge.reshape(-1, 3)
        v = np.concatenate([v, v[table.edges].mean(axis=1)])
        a, b, c = f.T
        ab, bc, ca = mid.T
        f = np.concatenate(
            [np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        )
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return radius * v / np.linalg.norm(v, axis=1, keepdims=True), f


def bumped_sphere(subdivisions: int = 4, radius: float = 30.0, amplitude: float = 0.18) -> Mesh:
    """Closed organic blob: a sphere with smooth multi-frequency radial displacement."""
    v, f = icosphere(subdivisions)
    x, y, z = v.T
    bump = (
        np.sin(3.1 * x + 1.0) * np.cos(2.7 * y)
        + 0.6 * np.sin(4.3 * z + 2.0 * x)
        + 0.35 * np.cos(6.1 * y - 3.0 * z)
    )
    return radius * (1.0 + amplitude * bump)[:, None] * v, f


def torus(n_major: int = 80, n_minor: int = 32, major: float = 30.0, minor: float = 10.0) -> Mesh:
    """Genus-1 torus with ``2 n_major n_minor`` faces."""
    a = 2 * np.pi * np.arange(n_major) / n_major
    b = 2 * np.pi * np.arange(n_minor) / n_minor
    a, b = (g.ravel() for g in np.meshgrid(a, b, indexing="ij"))
    r = major + minor * np.cos(b)
    p = np.stack([r * np.cos(a), r * np.sin(a), minor * np.sin(b)], axis=1)
    return p, _split_quads(p, _grid_quads(n_major, n_minor, True, True))


def double_torus(
    n: int = 9, major: float = 20.0, minor: float = 7.5, iterations: int = 150
) -> Mesh:
    """Genus-2 surface: the smooth union of two tori, meshed from a relaxed voxel ring pair.

    ``n`` is the subdivision of each voxel; the mesh has ``100 n^2`` faces.
    """
    solid = np.ones((5, 3, 1), dtype=bool)
    solid[1, 1, 0] = solid[3, 1, 0] = False
    padded = np.pad(solid, 1)
    t = np.arange(n + 1)
    u, v = (g.ravel() for g in np.meshgrid(t, t, indexing="ij"))
    quads = _grid_quads(n + 1, n + 1)
    points, faces = [], []
    for cell in np.argwhere(solid):
        for axis in range(3):
            for side in (0, 1):
                step = np.zeros(3, dtype=int)
                step[axis] = 2 * side - 1
                if padded[tuple(cell + 1 + step)]:
                    continue
                p = np.empty((len(u), 3))
                p[:, axis], p[:, (axis + 1) % 3], p[:, (axis + 2) % 3] = side * n, u, v
                faces.append((quads if side else quads[:, ::-1]) + len(points) * len(u))
                points.append(p + cell * n)
    p, q = _weld(np.concatenate(points), np.concatenate(faces))
    p = p / n - np.array([2.5, 1.5, 0.5])

    ratio = minor / major

    def implicit(x: np.ndarray) -> np.ndarray:
        d = [np.hypot(np.hypot(x[:, 0] - s, x[:, 1]) - 1.0, x[:, 2]) - ratio for s in (-1.0, 1.0)]
        return -np.logaddexp(-12.0 * d[0], -12.0 * d[1]) / 12.0

    def project(x: np.ndarray, steps: int) -> np.ndarray:
        h = 1e-5
        for _ in range(steps):
            g = np.stack([implicit(x + h * e) - implicit(x - h * e) for e in np.eye(3)], axis=1)
            g = g / (2 * h)
            x = x - (implicit(x) / np.maximum((g * g).sum(1), 0.1))[:, None] * g
        return x

    rows, cols = q.reshape(-1), np.roll(q, -1, axis=1).reshape(-1)
    link = coo_matrix(
        (np.ones(2 * len(rows)), (np.r_[rows, cols], np.r_[cols, rows])), shape=(len(p),) * 2
    ).tocsr()
    average = diags(1.0 / np.asarray(link.sum(axis=1)).ravel()) @ link
    for _ in range(iterations):
        p = project(0.5 * p + 0.5 * (average @ p), 1)
    p = project(p, 6) * major
    return p, _split_quads(p, q)


def cylinder_patch(
    n_arc: int = 60, n_axial: int = 30, radius: float = 20.0, height: float = 30.0,
    arc_deg: float = 200.0,
) -> Mesh:  # fmt: skip
    """Open cylindrical sheet (one boundary loop), ``2 n_arc n_axial`` faces."""
    a, z = np.meshgrid(
        np.radians(np.linspace(0, arc_deg, n_arc + 1)),
        np.linspace(0, height, n_axial + 1),
        indexing="ij",
    )
    p = np.stack([radius * np.cos(a).ravel(), radius * np.sin(a).ravel(), z.ravel()], axis=1)
    return p, _split_quads(p, _grid_quads(n_arc + 1, n_axial + 1))


def hemisphere_with_cutout(
    n_around: int = 96, n_rings: int = 26, radius: float = 30.0, cutout: float = 0.22,
    offset: float = 0.35,
) -> Mesh:  # fmt: skip
    """Open hemispherical shell with an off-axis circular hole (two boundary loops).

    A polar annulus is moved by a Moebius map of the unit disk and lifted by inverse
    stereographic projection; both maps send circles to circles, so the rims are exact.
    """
    a = 2 * np.pi * np.arange(n_around) / n_around
    r = np.geomspace(cutout, 1.0, n_rings + 1)
    rr, aa = np.meshgrid(r, a, indexing="ij")
    z = (rr * np.exp(1j * aa)).ravel()
    w = (z + offset) / (1 + offset * z)
    s = np.abs(w) ** 2
    p = radius * np.stack([2 * w.real, 2 * w.imag, 1 - s], axis=1) / (1 + s)[:, None]
    p[-n_around:, 2] = 0.0
    return p, _split_quads(p, _grid_quads(n_rings + 1, n_around, wrap_v=True))


# --------------------------------------------------------------------------- #
# Sharp-edged parts
# --------------------------------------------------------------------------- #


def _stadium(x: np.ndarray, y: np.ndarray, half: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Project boundary points radially onto a slot of half-length ``half`` and radius ``r``."""
    s = np.clip(x, -half, half)
    d = np.hypot(x - s, y)
    return s + r * (x - s) / d, r * y / d


def _plate(
    xs: np.ndarray, ys: np.ndarray, slots: Sequence[tuple[int, int, int, int, float, float]],
    rings: int = 4,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Planar triangulation of a grid whose cell blocks ``(i0, i1, j0, j1)`` hold a slot each."""
    nx, ny = len(xs), len(ys)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    points = [np.stack([gx.ravel(), gy.ravel()], axis=1)]
    keep = np.ones((nx - 1, ny - 1), dtype=bool)
    ring_quads, total = [], nx * ny
    for i0, i1, j0, j1, half, r in slots:
        keep[i0:i1, j0:j1] = False
        path = (
            [(i, j0) for i in range(i0, i1)] + [(i1, j) for j in range(j0, j1)]
            + [(i, j1) for i in range(i1, i0, -1)] + [(i0, j) for j in range(j1, j0, -1)]
        )  # fmt: skip
        outer_id = np.array([i * ny + j for i, j in path])
        outer = points[0][outer_id]
        center = 0.5 * (np.array([xs[i0], ys[j0]]) + np.array([xs[i1], ys[j1]]))
        inner = np.stack(_stadium(*(outer - center).T, half, r), axis=1) + center
        m = len(path)
        ids = [outer_id]
        for k in range(1, rings + 1):
            points.append(outer + (inner - outer) * k / rings)
            ids.append(total + np.arange(m))
            total += m
        lattice = np.stack(ids).ravel()
        ring_quads.append(lattice[_grid_quads(rings + 1, m, wrap_v=True)][:, ::-1])
    quads = np.concatenate([_grid_quads(nx, ny)[keep.ravel()], *ring_quads])
    pts = np.concatenate(points)
    return pts, _split_quads(pts, quads)


def _extrude(points: np.ndarray, tri: np.ndarray, zs: np.ndarray) -> Mesh:
    """Closed prism over a CCW planar triangulation."""
    n, layers = len(points), len(zs)
    p = np.concatenate([np.c_[points, np.full(n, z)] for z in zs])
    table = edge_table(tri)
    directed = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    a, b = directed[table.count[table.half_edge] == 1].T
    quads = np.concatenate(
        [np.stack([a, b, b + n, a + n], axis=1) + k * n for k in range(layers - 1)]
    )
    f = np.concatenate([tri[:, ::-1], tri + (layers - 1) * n, _split_quads(p, quads)])
    used, flat = np.unique(f, return_inverse=True)
    return p[used], flat.reshape(-1, 3)


def slotted_block(refine: int = 1) -> Mesh:
    """80 x 40 x 10 mm plate with a through slot and two bolt holes (genus 3)."""
    k = refine
    xs, ys = np.linspace(0, 80, 40 * k + 1), np.linspace(0, 40, 20 * k + 1)
    slots = [
        (2 * k, 10 * k, 6 * k, 14 * k, 0.0, 5.0),
        (12 * k, 28 * k, 6 * k, 14 * k, 9.0, 5.0),
        (30 * k, 38 * k, 6 * k, 14 * k, 0.0, 5.0),
    ]
    return _extrude(*_plate(xs, ys, slots, 4 * k), np.linspace(0, 10, 5 * k + 1))


def slotted_bracket(refine: int = 1) -> Mesh:
    """L-bracket, 8 mm thick: slot in the base, two bolt holes in the upright (genus 3)."""
    k = refine
    base, upright, width, thick, blend = 64.0, 48.0, 40.0, 8.0, 16.0
    xs = np.linspace(-upright, base, 56 * k + 1)
    ys = np.linspace(0, width, 20 * k + 1)
    slots = [
        (4 * k, 12 * k, 1 * k, 9 * k, 0.0, 5.0),
        (4 * k, 12 * k, 11 * k, 19 * k, 0.0, 5.0),
        (34 * k, 52 * k, 6 * k, 14 * k, 11.0, 5.0),
    ]
    flat, f = _extrude(*_plate(xs, ys, slots, 4 * k), np.linspace(0, thick, 4 * k + 1))
    s, y, t = flat.T

    def along(q: np.ndarray) -> np.ndarray:
        # mitre the fold: near the corner, stretch [0, blend] onto [t, blend]
        return np.where(q >= blend, q, t + q / blend * (blend - t))

    on_base = s >= 0
    return np.stack([np.where(on_base, along(s), t), y, np.where(on_base, t, along(-s))], axis=1), f


def vented_cover() -> Mesh:
    """60 x 36 x 1.5 mm sheet with 15 vent holes (r = 1.2) and two bolt holes (genus 17)."""
    vents = [(i, i + 4, j, j + 4, 0.0, 1.2) for i in (14, 21, 28, 35, 42) for j in (6, 16, 26)]
    bolts = [(2, 10, 14, 22, 0.0, 2.5), (50, 58, 14, 22, 0.0, 2.5)]
    xs, ys = np.linspace(0, 60, 61), np.linspace(0, 36, 37)
    return _extrude(*_plate(xs, ys, vents + bolts, 2), np.linspace(0, 1.5, 3))


def chamfered_flange(n_around: int = 96, step: float = 2.0) -> Mesh:
    """Stepped pipe flange with 45 degree chamfers, turned about z (genus 1)."""
    profile = np.array(
        [[10, 0], [38, 0], [40, 2], [40, 8], [38, 10], [20, 10], [20, 24], [18, 26], [10, 26]],
        dtype=float,
    )
    pts = []
    for p, q in zip(profile, np.roll(profile, -1, axis=0), strict=True):
        m = max(int(np.ceil(np.linalg.norm(q - p) / step)), 1)
        pts.append(p + (q - p) * (np.arange(m) / m)[:, None])
    loop = np.concatenate(pts)
    a = 2 * np.pi * np.arange(n_around) / n_around
    p = np.stack(
        [
            np.outer(np.cos(a), loop[:, 0]).ravel(),
            np.outer(np.sin(a), loop[:, 0]).ravel(),
            np.tile(loop[:, 1], n_around),
        ],
        axis=1,
    )
    return p, _split_quads(p, _grid_quads(n_around, len(loop), True, True))


BENCHMARK_MESHES: dict[str, Callable[[], Mesh]] = {
    "slotted_bracket": slotted_bracket,
    "hemisphere_cutout": hemisphere_with_cutout,
    "torus": torus,
    "double_torus": double_torus,
    "bumped_blob": bumped_sphere,
}
