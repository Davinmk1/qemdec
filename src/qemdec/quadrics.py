"""Error quadrics and optimal contraction targets.

A plane ``p = (a, b, c, d)`` with unit normal contributes ``Q = w p p^T``; the summed squared
distance of ``x`` to all accumulated planes is ``[x 1] Q [x 1]^T``.  With area weighting every
term carries units of length^4, so boundary and crease planes are weighted by ``edge_length^2``
to match; relative weights are then independent of model scale and tessellation density.

Array functions work on ``(..., 4, 4)`` matrices.  The scalar kernels in the collapse loop use
the upper triangle packed row-wise as a 10-tuple.
"""

from __future__ import annotations

import numpy as np

from .topology import EdgeTable, edge_table, face_normals

Point = tuple[float, float, float]
Packed = tuple[float, ...]

_ROWS, _COLS = np.triu_indices(4)

# det(A) / (tr(A) / 3)^3 lies in [0, 1] for PSD A and equals 1 only for A ~ I.
DET_TOL = 1e-7
# Relative curvature of the quadric along the edge below which it counts as flat.
SEGMENT_TOL = 1e-10
# An unconstrained optimum further than this many edge lengths from the midpoint is rejected.
MAX_TRAVEL = 2.0


def plane_quadric(plane: np.ndarray, weight: np.ndarray | float = 1.0) -> np.ndarray:
    """``weight * p p^T`` for one plane ``(4,)`` or a batch ``(n, 4)``."""
    plane = np.asarray(plane, dtype=np.float64)
    return np.asarray(weight)[..., None, None] * plane[..., :, None] * plane[..., None, :]


def _through(normals: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.concatenate([normals, -np.einsum("ij,ij->i", normals, points)[:, None]], axis=1)


def face_quadrics(
    vertices: np.ndarray, faces: np.ndarray, area_weighted: bool = True
) -> np.ndarray:
    """Fundamental quadric of every face, shape ``(m, 4, 4)``."""
    normals, areas = face_normals(vertices, faces)
    planes = _through(normals, vertices[faces[:, 0]])
    return plane_quadric(planes, areas if area_weighted else np.ones(len(faces)))


def _scatter(n: int, index: np.ndarray, quadrics: np.ndarray) -> np.ndarray:
    out = np.zeros((n, 4, 4))
    np.add.at(out, index, quadrics)
    return out


def _edge_constraints(
    vertices: np.ndarray,
    edges: np.ndarray,
    normals: np.ndarray,
    weight: float,
    area_weighted: bool,
) -> np.ndarray:
    """Planes that contain each edge and are perpendicular to the given face normals."""
    p, q = vertices[edges[:, 0]], vertices[edges[:, 1]]
    d = q - p
    length2 = np.einsum("ij,ij->i", d, d)
    n = np.cross(d, normals)
    norm = np.linalg.norm(n, axis=1)
    n = n / np.where(norm > 0, norm, 1.0)[:, None]
    w = weight * (length2 if area_weighted else np.ones(len(edges)))
    quadrics = plane_quadric(_through(n, p), w)
    return _scatter(len(vertices), edges[:, 0], quadrics) + _scatter(
        len(vertices), edges[:, 1], quadrics
    )


def boundary_quadrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    weight: float,
    area_weighted: bool = True,
    table: EdgeTable | None = None,
) -> np.ndarray:
    """Per-vertex quadrics that pin open borders to their original curve."""
    table = table or edge_table(faces)
    mask = table.count == 1
    normals, _ = face_normals(vertices, faces)
    return _edge_constraints(
        vertices, table.edges[mask], normals[table.face_pair[mask, 0]], weight, area_weighted
    )


def crease_quadrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_mask: np.ndarray,
    weight: float,
    area_weighted: bool = True,
    table: EdgeTable | None = None,
) -> np.ndarray:
    """Per-vertex quadrics that pin sharp edges: one constraint plane per adjacent face."""
    table = table or edge_table(faces)
    normals, _ = face_normals(vertices, faces)
    edges, pair = table.edges[crease_mask], table.face_pair[crease_mask]
    return sum(
        _edge_constraints(vertices, edges, normals[pair[:, side]], weight, area_weighted)
        for side in (0, 1)
    )


def vertex_quadrics(
    vertices: np.ndarray, faces: np.ndarray, area_weighted: bool = True
) -> np.ndarray:
    """Sum of incident face quadrics at every vertex, shape ``(n, 4, 4)``."""
    q = face_quadrics(vertices, faces, area_weighted)
    return _scatter(len(vertices), faces.reshape(-1), np.repeat(q, 3, axis=0))


# --------------------------------------------------------------------------- #
# Scalar kernels
# --------------------------------------------------------------------------- #


def pack(quadrics: np.ndarray) -> list[Packed]:
    """``(n, 4, 4)`` symmetric matrices -> list of 10-tuples."""
    return [tuple(row) for row in quadrics[..., _ROWS, _COLS].reshape(-1, 10).tolist()]


def evaluate(q: Packed, p: Point) -> float:
    """Quadric error at ``p``; rounding below zero is clamped."""
    a, b, c, d, e, f, g, h, i, j = q
    x, y, z = p
    r = (
        x * (a * x + 2.0 * (b * y + c * z + d))
        + y * (e * y + 2.0 * (f * z + g))
        + z * (h * z + 2.0 * i)
        + j
    )
    return r if r > 0.0 else 0.0


def contraction_target(q: Packed, pu: Point, pv: Point) -> tuple[float, Point]:
    """Minimiser of ``q`` for the edge ``(pu, pv)`` as ``(error, position)``.

    Solves ``A x = -b`` when ``A`` is well conditioned and the solution stays near the edge;
    otherwise minimises over the segment, or takes the midpoint if the error is flat along it.
    """
    a, b, c, d, e, f, g, h, i, _ = q
    ux, uy, uz = pu
    hx, hy, hz = pv[0] - ux, pv[1] - uy, pv[2] - uz
    len2 = hx * hx + hy * hy + hz * hz
    trace = a + e + h

    # cofactors of the symmetric 3x3 block
    c00, c01, c02 = e * h - f * f, c * f - b * h, b * f - c * e
    det = a * c00 + b * c01 + c * c02
    if trace > 0.0 and det > DET_TOL * trace * trace * trace / 27.0:
        # solve for the offset from the midpoint: smaller numbers, less cancellation
        mx, my, mz = ux + 0.5 * hx, uy + 0.5 * hy, uz + 0.5 * hz
        gx = a * mx + b * my + c * mz + d
        gy = b * mx + e * my + f * mz + g
        gz = c * mx + f * my + h * mz + i
        c11, c12, c22 = a * h - c * c, b * c - a * f, a * e - b * b
        dx = -(c00 * gx + c01 * gy + c02 * gz) / det
        dy = -(c01 * gx + c11 * gy + c12 * gz) / det
        dz = -(c02 * gx + c12 * gy + c22 * gz) / det
        if dx * dx + dy * dy + dz * dz <= MAX_TRAVEL * MAX_TRAVEL * len2:
            p = (mx + dx, my + dy, mz + dz)
            return evaluate(q, p), p

    ax = a * hx + b * hy + c * hz
    ay = b * hx + e * hy + f * hz
    az = c * hx + f * hy + h * hz
    alpha = hx * ax + hy * ay + hz * az
    if alpha > SEGMENT_TOL * trace * len2:
        beta = ux * ax + uy * ay + uz * az + d * hx + g * hy + i * hz
        t = -beta / alpha
        if t <= 0.0:
            return evaluate(q, pu), pu
        if t >= 1.0:
            return evaluate(q, pv), pv
    else:
        t = 0.5
    p = (ux + t * hx, uy + t * hy, uz + t * hz)
    return evaluate(q, p), p


def fallback_targets(q: Packed, pu: Point, pv: Point) -> list[tuple[float, Point]]:
    """Endpoints and midpoint by increasing error, for when the optimum would fold a face."""
    mid = (0.5 * (pu[0] + pv[0]), 0.5 * (pu[1] + pv[1]), 0.5 * (pu[2] + pv[2]))
    return sorted((evaluate(q, p), p) for p in (pu, pv, mid))


def optimal_target(quadric: np.ndarray, pu: np.ndarray, pv: np.ndarray) -> tuple[float, np.ndarray]:
    """NumPy front end to :func:`contraction_target` for a ``(4, 4)`` quadric."""
    q = pack(np.asarray(quadric, dtype=np.float64)[None])[0]
    error, p = contraction_target(q, tuple(map(float, pu)), tuple(map(float, pv)))
    return error, np.array(p)
