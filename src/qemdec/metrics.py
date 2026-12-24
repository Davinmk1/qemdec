"""Geometric and topological verification of a simplified mesh against its original.

Distances use exact point-to-triangle projection.  The surfaces themselves are sampled
(vertices, points along every edge, and a regular lattice inside every face), so the reported
Hausdorff distance is a lower bound that converges as ``n_samples`` grows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from .topology import analyze_topology, crease_edges, edge_table, face_normals

_CHUNK = 400_000


def closest_point_on_triangle(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Row-wise exact projection of points onto triangles (degenerate triangles allowed)."""
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = np.einsum("ij,ij->i", n, n)
    safe = np.where(nn > 0, nn, 1.0)
    # barycentric coordinates of the projection onto the supporting plane
    v = np.einsum("ij,ij->i", np.cross(ap, ac), n) / safe
    w = np.einsum("ij,ij->i", np.cross(ab, ap), n) / safe
    inside = (nn > 0) & (v >= 0) & (w >= 0) & (v + w <= 1)
    out = a + v[:, None] * ab + w[:, None] * ac
    rest = np.flatnonzero(~inside)
    if len(rest):
        pr = p[rest]
        best = np.full(len(rest), np.inf)
        for s, e in ((a, b), (b, c), (c, a)):
            q = closest_point_on_segment(pr, s[rest], e[rest])
            d = np.einsum("ij,ij->i", pr - q, pr - q)
            better = d < best
            best[better] = d[better]
            out[rest[better]] = q[better]
    return out


def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    t = np.einsum("ij,ij->i", p - a, d) / np.where(dd > 0, dd, 1.0)
    return a + np.clip(t, 0.0, 1.0)[:, None] * d


def _bisect(corners: np.ndarray, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Halve elements at their longest edge until each fits in a ball of radius ``limit``."""
    owner = np.arange(len(corners))
    done, done_owner = [], []
    while len(corners):
        center = corners.mean(axis=1, keepdims=True)
        big = np.linalg.norm(corners - center, axis=2).max(axis=1) > limit
        done.append(corners[~big])
        done_owner.append(owner[~big])
        corners, owner = corners[big], owner[big]
        k, row = corners.shape[1], np.arange(len(corners))
        edge = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).argmax(axis=1)
        mid = 0.5 * (corners[row, edge] + corners[row, (edge + 1) % k])
        first, second = corners.copy(), corners.copy()
        first[row, (edge + 1) % k] = mid
        second[row, edge] = mid
        corners, owner = np.concatenate([first, second]), np.concatenate([owner, owner])
    return np.concatenate(done), np.concatenate(done_owner)


def _nearest(
    points: np.ndarray, corners: np.ndarray, limit: float, project
) -> tuple[np.ndarray, np.ndarray]:
    """Exact nearest element for each point; ``corners`` is ``(m, k, 3)``.

    Candidates come from a k-d tree over the centroids of pieces with radius ``r <= limit``.
    A piece outside the k nearest is at least ``d_k - r`` away, so the search widens until that
    exceeds the best distance found.  Projection always uses the original, unsplit element.
    """
    n = len(points)
    best, owner = np.full(n, np.inf), np.full(n, -1, dtype=np.int64)
    pieces, piece_owner = _bisect(corners, limit)
    centers = pieces.mean(axis=1)
    radius = np.linalg.norm(pieces - centers[:, None], axis=2).max(axis=1)
    tree, r_max = cKDTree(centers), radius.max()
    active, done, k = np.arange(n), 0, min(8, len(pieces))
    while len(active):
        again = []
        step = max(_CHUNK // k, 1)
        for s in range(0, len(active), step):
            act = active[s : s + step]
            dist, idx = tree.query(points[act], k=k)
            dist, idx = dist.reshape(-1, k), idx.reshape(-1, k)
            near = dist - radius[idx] < best[act][:, None]
            near[:, :done] = False  # already examined in an earlier round
            row, col = np.nonzero(near)
            if len(row):
                p, element = points[act[row]], piece_owner[idx[row, col]]
                d = np.full(idx.shape, np.inf)
                d[row, col] = np.linalg.norm(p - project(p, corners[element]), axis=1)
                j = d.argmin(axis=1)
                dj = d[np.arange(len(act)), j]
                better = np.flatnonzero(dj < best[act])
                best[act[better]] = dj[better]
                owner[act[better]] = piece_owner[idx[better, j[better]]]
            if k < len(pieces):
                again.append(act[best[act] > dist[:, -1] - r_max])
        active = np.concatenate(again) if again else np.zeros(0, dtype=int)
        done, k = k, min(4 * k, len(pieces))
    return best, owner


def point_mesh_distance(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unsigned distance from each point to the surface, and the closest face."""
    if len(faces) == 0:
        return np.full(len(points), np.inf), np.full(len(points), -1)
    limit = float(np.sqrt(face_normals(vertices, faces)[1].sum() / 4_000)) or 1.0
    return _nearest(
        np.asarray(points, dtype=np.float64),
        vertices[faces],
        limit,
        lambda p, t: closest_point_on_triangle(p, t[:, 0], t[:, 1], t[:, 2]),
    )


def point_segments_distance(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Exact distance from each point to the nearest of ``(m, 2, 3)`` segments."""
    if len(segments) == 0:
        return np.full(len(points), np.inf)
    limit = float(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum()) / 2_000 or 1.0
    return _nearest(
        points, segments, limit, lambda p, s: closest_point_on_segment(p, s[:, 0], s[:, 1])
    )[0]


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #


def sample_segments(segments: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint-rule samples along segments and the length each one represents."""
    length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    n = np.maximum(np.ceil(length / spacing).astype(int), 1)
    owner = np.repeat(np.arange(len(segments)), n)
    local = np.arange(len(owner)) - np.repeat(np.cumsum(n) - n, n)
    t = ((local + 0.5) / n[owner])[:, None]
    return segments[owner, 0] * (1 - t) + segments[owner, 1] * t, (length / n)[owner]


def sample_faces(
    vertices: np.ndarray, faces: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    """Centroids of a uniform n^2 subdivision of every face, with their areas."""
    tri = vertices[faces]
    longest = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(axis=1)
    n = np.maximum(np.ceil(longest / spacing).astype(int), 1)
    _, area = face_normals(vertices, faces)
    points, weights = [np.zeros((0, 3))], [np.zeros(0)]
    for k in np.unique(n):
        ids = np.flatnonzero(n == k)
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        up, down = i + j < k, i + j < k - 1
        u = np.concatenate([(i[up] + 1 / 3), (i[down] + 2 / 3)]) / k
        v = np.concatenate([(j[up] + 1 / 3), (j[down] + 2 / 3)]) / k
        bary = np.stack([1 - u - v, u, v], axis=1)
        points.append(np.einsum("sk,fkd->fsd", bary, tri[ids]).reshape(-1, 3))
        weights.append(np.repeat(area[ids] / k**2, k**2))
    return np.concatenate(points), np.concatenate(weights)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Enclosed volume by the divergence theorem (meaningful for closed meshes)."""
    if len(faces) == 0:
        return 0.0
    v = vertices - vertices.mean(axis=0)
    a, b, c = (v[faces[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def surface_distance(
    va: np.ndarray, fa: np.ndarray, vb: np.ndarray, fb: np.ndarray, n_samples: int = 10_000
) -> tuple[float, float]:
    """Symmetric (Hausdorff, RMS) distance between two surfaces.

    RMS is area weighted over both directions pooled.  ``n_samples`` sets the lattice spacing.
    """
    peak, total, mass = 0.0, 0.0, 0.0
    for v, f, w, g in ((va, fa, vb, fb), (vb, fb, va, fa)):
        if len(f) == 0 or len(g) == 0:
            return float("inf"), float("inf")
        spacing = np.sqrt(2.0 * face_normals(v, f)[1].sum() / n_samples)
        inner, weight = sample_faces(v, f, spacing)
        rim, _ = sample_segments(v[edge_table(f).edges], spacing)
        d, _ = point_mesh_distance(np.concatenate([inner, rim, v[np.unique(f)]]), w, g)
        peak = max(peak, float(d.max()))
        total += float((weight * d[: len(inner)] ** 2).sum())
        mass += float(weight.sum())
    return peak, float(np.sqrt(total / mass))


def feature_segments(
    vertices: np.ndarray, faces: np.ndarray, crease_angle_deg: float = 30.0
) -> np.ndarray:
    """Sharp creases and open borders as ``(m, 2, 3)`` segments."""
    table = edge_table(faces)
    mask = crease_edges(vertices, faces, crease_angle_deg, table) | (table.count == 1)
    return vertices[table.edges[mask]]


def crease_deviation(
    va: np.ndarray,
    fa: np.ndarray,
    vb: np.ndarray,
    fb: np.ndarray,
    crease_angle_deg: float = 30.0,
    n_samples: int = 4_000,
) -> tuple[float, float]:
    """(max, RMS) distance from the feature curves of mesh ``a`` to those of mesh ``b``.

    With ``a`` the original this measures features that were lost or displaced.  With the
    arguments swapped it measures spurious creases: folds, but also facets of a smooth bore once
    it is so coarse that they exceed the crease angle.  NaN if ``a`` has no features, infinite
    if only ``b`` has none.
    """
    source = feature_segments(va, fa, crease_angle_deg)
    if len(source) == 0:
        return float("nan"), float("nan")
    total = np.linalg.norm(source[:, 1] - source[:, 0], axis=1).sum()
    points, weight = sample_segments(source, total / n_samples)
    d = point_segments_distance(points, feature_segments(vb, fb, crease_angle_deg))
    return float(d.max()), float(np.sqrt((weight * d**2).sum() / weight.sum()))


def triangle_quality(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per face: shape quality ``4 sqrt(3) A / sum(l^2)`` in [0, 1], and minimum angle in deg."""
    tri = vertices[faces]
    e = np.roll(tri, -1, axis=1) - tri
    l2 = np.einsum("ijk,ijk->ij", e, e)
    _, area = face_normals(vertices, faces)
    total = l2.sum(axis=1)
    quality = 4 * np.sqrt(3) * area / np.where(total > 0, total, 1.0)
    dot = -np.einsum("ijk,ijk->ij", e, np.roll(e, 1, axis=1))
    angles = np.degrees(np.arctan2(2 * area[:, None], dot))
    return quality, angles.min(axis=1)


def inverted_faces(
    va: np.ndarray, fa: np.ndarray, vb: np.ndarray, fb: np.ndarray, tol: float = 0.005
) -> int:
    """Number of simplified faces that point against the original surface below them.

    A face counts if its normal has a negative dot product with *every* original face that is
    within ``tol`` (fraction of the bounding-box diagonal) of being closest to its centroid, so
    faces next to a sharp edge are not misjudged.  Zero-area faces are not counted.
    """
    if len(fb) == 0:
        return 0
    normals_a, _ = face_normals(va, fa)
    normals_b, area_b = face_normals(vb, fb)
    centroid = vb[fb].mean(axis=1)
    nearest, owner = point_mesh_distance(centroid, va, fa)
    suspects = np.flatnonzero(
        (area_b > 0) & (np.einsum("ij,ij->i", normals_b, normals_a[owner]) < 0)
    )
    slack = tol * np.linalg.norm(np.ptp(va, axis=0))
    tri = va[fa]
    count = 0
    for i in suspects:
        p = np.broadcast_to(centroid[i], (len(tri), 3))
        q = closest_point_on_triangle(p, tri[:, 0], tri[:, 1], tri[:, 2])
        close = np.linalg.norm(p - q, axis=1) <= nearest[i] + slack
        count += bool((normals_a[close] @ normals_b[i] < 0).all())
    return count


@dataclass(frozen=True)
class MeshComparison:
    n_faces: int
    hausdorff: float
    rms: float
    crease_max: float
    crease_rms: float
    spurious_crease_max: float
    spurious_crease_rms: float
    volume_error_pct: float
    """NaN unless the original is closed."""
    area_error_pct: float
    min_angle_deg: float
    median_angle_deg: float
    min_quality: float
    inverted_faces: int
    nonmanifold_edges: int
    nonmanifold_vertices: int
    duplicate_faces: int
    euler: int
    euler_original: int
    topology_preserved: bool

    @property
    def defects(self) -> int:
        """Non-manifold edges and vertices, duplicate faces and inverted faces."""
        return (
            self.nonmanifold_edges
            + self.nonmanifold_vertices
            + self.duplicate_faces
            + self.inverted_faces
        )

    def to_dict(self) -> dict:
        return {**asdict(self), "defects": self.defects}


def compare_meshes(
    va: np.ndarray,
    fa: np.ndarray,
    vb: np.ndarray,
    fb: np.ndarray,
    crease_angle_deg: float = 30.0,
    n_samples: int = 10_000,
) -> MeshComparison:
    """Full report for a simplified mesh ``(vb, fb)`` against the original ``(va, fa)``."""
    before, after = analyze_topology(fa), analyze_topology(fb)
    hausdorff, rms = surface_distance(va, fa, vb, fb, n_samples)
    crease_max, crease_rms = crease_deviation(va, fa, vb, fb, crease_angle_deg)
    if np.isnan(crease_max):  # a smooth original has no feature curves to compare with
        spurious_max = spurious_rms = float("nan")
    else:
        spurious_max, spurious_rms = crease_deviation(vb, fb, va, fa, crease_angle_deg)
    volume = signed_volume(va, fa)
    area_a, area_b = face_normals(va, fa)[1].sum(), face_normals(vb, fb)[1].sum()
    quality, angle = triangle_quality(vb, fb)
    return MeshComparison(
        n_faces=len(fb),
        hausdorff=hausdorff,
        rms=rms,
        crease_max=crease_max,
        crease_rms=crease_rms,
        spurious_crease_max=spurious_max,
        spurious_crease_rms=spurious_rms,
        volume_error_pct=(
            100.0 * abs(signed_volume(vb, fb) - volume) / abs(volume)
            if before.is_watertight
            else float("nan")
        ),
        area_error_pct=float(100.0 * abs(area_b - area_a) / area_a),
        min_angle_deg=float(angle.min(initial=180.0)),
        median_angle_deg=float(np.median(angle)) if len(angle) else float("nan"),
        min_quality=float(quality.min(initial=1.0)),
        inverted_faces=inverted_faces(va, fa, vb, fb),
        nonmanifold_edges=after.nonmanifold_edges,
        nonmanifold_vertices=after.nonmanifold_vertices,
        duplicate_faces=after.duplicate_faces,
        euler=after.euler,
        euler_original=before.euler,
        topology_preserved=after.is_manifold and after.signature == before.signature,
    )
