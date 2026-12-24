"""Triangle-mesh connectivity: global invariants, a dynamic adjacency structure,
and the two predicates (link condition, foldover guard) that make an edge collapse safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_SQRT3 = sqrt(3.0)


# --------------------------------------------------------------------------- #
# Whole-mesh (vectorised) queries
# --------------------------------------------------------------------------- #


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (zero for degenerate faces) and areas."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    return n / np.where(length > 0, length, 1.0)[:, None], 0.5 * length


@dataclass(frozen=True)
class EdgeTable:
    """Unique undirected edges with their incident faces.

    ``half_edge[i]`` is the edge id of corner pair ``i = 3 * face + k`` joining local
    vertices ``k`` and ``(k + 1) % 3``.  ``face_pair`` lists two incident faces and is only
    meaningful where ``count == 2`` (for ``count == 1`` both entries are the single face).
    """

    edges: np.ndarray
    count: np.ndarray
    half_edge: np.ndarray
    face_pair: np.ndarray


def edge_table(faces: np.ndarray) -> EdgeTable:
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, inverse, count = np.unique(
        np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    first = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    owner = order // 3
    if len(edges):
        pair = np.stack([owner[first], owner[first + count - 1]], axis=1)
    else:
        pair = np.zeros((0, 2), dtype=np.int64)
    return EdgeTable(edges, count, inverse, pair)


def crease_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float = 30.0,
    table: EdgeTable | None = None,
) -> np.ndarray:
    """Boolean mask over ``edge_table(faces).edges``: dihedral deviation above the threshold.

    The angle is measured between oriented face normals, so 0 deg is flat.
    """
    table = table or edge_table(faces)
    normals, _ = face_normals(vertices, faces)
    dot = np.einsum("ij,ij->i", normals[table.face_pair[:, 0]], normals[table.face_pair[:, 1]])
    return (table.count == 2) & (dot < np.cos(np.radians(crease_angle_deg)))


@dataclass(frozen=True)
class TopologyReport:
    n_vertices: int
    n_edges: int
    n_faces: int
    euler: int
    components: int
    boundary_loops: int
    boundary_edges: int
    nonmanifold_edges: int
    nonmanifold_vertices: int
    duplicate_faces: int
    misoriented_edges: int

    @property
    def is_manifold(self) -> bool:
        """2-manifold (possibly with boundary) that is also a valid simplicial complex."""
        return (
            self.n_faces > 0
            and self.nonmanifold_edges == 0
            and self.nonmanifold_vertices == 0
            and self.duplicate_faces == 0
        )

    @property
    def is_watertight(self) -> bool:
        return self.is_manifold and self.boundary_edges == 0

    @property
    def genus(self) -> int | None:
        """Total genus, from ``chi = 2C - 2g - b``; ``None`` if the mesh is not manifold."""
        if not self.is_manifold:
            return None
        return (2 * self.components - self.boundary_loops - self.euler) // 2

    @property
    def signature(self) -> tuple[int, int, int]:
        """(chi, components, boundary loops): classifies oriented surfaces, given manifoldness."""
        return self.euler, self.components, self.boundary_loops


def _n_components(n: int, i: np.ndarray, j: np.ndarray) -> tuple[int, np.ndarray]:
    graph = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)


def analyze_topology(faces: np.ndarray) -> TopologyReport:
    """Exact combinatorial invariants. Vertices not referenced by any face are ignored."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        return TopologyReport(*([0] * 11))
    used, flat = np.unique(faces, return_inverse=True)
    faces = flat.reshape(-1, 3)
    nv, nf = len(used), len(faces)
    table = edge_table(faces)
    ne = len(table.edges)

    components, _ = _n_components(nv, table.edges[:, 0], table.edges[:, 1])

    boundary = table.edges[table.count == 1]
    if len(boundary):
        loop_ids, loop_flat = np.unique(boundary, return_inverse=True)
        pairs = loop_flat.reshape(-1, 2)
        loops, _ = _n_components(len(loop_ids), pairs[:, 0], pairs[:, 1])
    else:
        loops = 0

    # A vertex is manifold iff its incident corners form one fan.  Link the corners that sit at
    # the same vertex on either side of every shared edge, then count fans per vertex.
    half = np.arange(3 * nf)
    face, k = half // 3, half % 3
    start, end = half, 3 * face + (k + 1) % 3
    flip = faces.reshape(-1)[start] > faces.reshape(-1)[end]
    low, high = np.where(flip, end, start), np.where(flip, start, end)
    order = np.argsort(table.half_edge, kind="stable")
    same = table.half_edge[order][1:] == table.half_edge[order][:-1]
    a, b = order[:-1][same], order[1:][same]
    _, fan = _n_components(
        3 * nf, np.concatenate([low[a], high[a]]), np.concatenate([low[b], high[b]])
    )
    _, representative = np.unique(fan, return_index=True)
    fans_per_vertex = np.bincount(faces.reshape(-1)[representative], minlength=nv)

    distinct = len(np.unique(np.sort(faces, axis=1), axis=0))
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    forward = np.bincount(table.half_edge, weights=directed[:, 0] < directed[:, 1], minlength=ne)
    misoriented = (table.count == 2) & (forward != 1)

    return TopologyReport(
        n_vertices=nv,
        n_edges=ne,
        n_faces=nf,
        euler=nv - ne + nf,
        components=int(components),
        boundary_loops=int(loops),
        boundary_edges=len(boundary),
        nonmanifold_edges=int((table.count > 2).sum()),
        nonmanifold_vertices=int((fans_per_vertex > 1).sum()),
        duplicate_faces=nf - distinct,
        misoriented_edges=int(misoriented.sum()),
    )


# --------------------------------------------------------------------------- #
# Dynamic structure used while collapsing
# --------------------------------------------------------------------------- #


class DynamicMesh:
    """Indexed triangle mesh with vertex->face incidence sets.

    All local queries cost O(deg).  Coordinates and indices are plain Python scalars: at
    valence ~6 this is several times faster than calling NumPy on tiny arrays.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (m, 3)")
        if not np.isfinite(vertices).all():
            raise ValueError("vertices contain non-finite coordinates")
        if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("face index out of range")
        s = np.sort(faces, axis=1)
        if (s[:, 1:] == s[:, :-1]).any():
            raise ValueError("faces must reference three distinct vertices")
        self.pos: list[tuple[float, float, float]] = [tuple(p) for p in vertices.tolist()]
        self.faces: list[tuple[int, int, int] | None] = [tuple(f) for f in faces.tolist()]
        self.vertex_faces: list[set[int]] = [set() for _ in self.pos]
        for i, (a, b, c) in enumerate(self.faces):
            self.vertex_faces[a].add(i)
            self.vertex_faces[b].add(i)
            self.vertex_faces[c].add(i)
        self.n_faces = len(self.faces)

    # -- local queries ------------------------------------------------------ #

    def neighbors(self, v: int) -> set[int]:
        out: set[int] = set()
        for f in self.vertex_faces[v]:
            out.update(self.faces[f])
        out.discard(v)
        return out

    def edge_faces(self, u: int, v: int) -> set[int]:
        return self.vertex_faces[u] & self.vertex_faces[v]

    def is_boundary_edge(self, u: int, v: int) -> bool:
        return len(self.edge_faces(u, v)) == 1

    def is_boundary_vertex(self, v: int) -> bool:
        """True if some edge at ``v`` has exactly one incident face."""
        seen: set[int] = set()
        shared: set[int] = set()
        for f in self.vertex_faces[v]:
            for w in self.faces[f]:
                if w != v:
                    (shared if w in seen else seen).add(w)
        return len(seen) > len(shared)

    # -- collapse predicates ------------------------------------------------ #

    def satisfies_link_condition(self, u: int, v: int) -> bool:
        """Exact link condition Lk(u) & Lk(v) == Lk(uv) for a 2-manifold with boundary.

        Boundaries are handled by coning every boundary loop to a virtual vertex ``w*``, which
        gives the following complete case split:

        * interior edge: not both ends on the boundary, common neighbours are exactly the two
          opposite vertices, and those do not span a link edge shared by ``u`` and ``v``
          (this last clause is what rejects a tetrahedron);
        * boundary edge: exactly one common neighbour ``w``, and ``uw``, ``vw`` are not both
          boundary edges (that would be an isolated triangle).
        """
        faces = self.faces
        shared = self.edge_faces(u, v)
        opposite = {w for f in shared for w in faces[f]}
        opposite.discard(u)
        opposite.discard(v)
        if len(shared) not in (1, 2) or len(opposite) != len(shared):
            return False
        if self.neighbors(u) & self.neighbors(v) != opposite:
            return False
        if len(shared) == 1:
            (w,) = opposite
            return not (self.is_boundary_edge(u, w) and self.is_boundary_edge(v, w))
        w1, w2 = opposite
        across = self.edge_faces(w1, w2)
        if across & self.vertex_faces[u] and across & self.vertex_faces[v]:
            return False
        return not (self.is_boundary_vertex(u) and self.is_boundary_vertex(v))

    def collapse_folds(
        self,
        u: int,
        v: int,
        target: tuple[float, float, float],
        cos_max_flip: float,
        min_quality: float,
    ) -> bool:
        """Would moving ``u`` and ``v`` to ``target`` fold or degenerate a surviving face?

        A face folds if ``dot(n_old, n_new) <= cos_max_flip``.  It degenerates if its shape
        quality ``4 sqrt(3) A / (a^2 + b^2 + c^2)`` drops below ``min_quality`` (faces already
        below the limit may only improve).
        """
        faces, pos = self.faces, self.pos
        fu, fv = self.vertex_faces[u], self.vertex_faces[v]
        for center, ring in ((u, fu - fv), (v, fv - fu)):
            ox, oy, oz = pos[center]
            for f in ring:
                a, b, c = faces[f]
                # rotate so that the moving vertex comes first; orientation is unchanged
                if b == center:
                    b, c = c, a
                elif c == center:
                    b, c = a, b
                bx, by, bz = pos[b]
                cx, cy, cz = pos[c]
                ex, ey, ez = cx - bx, cy - by, cz - bz
                # area vector: (b - p) x (c - b)
                px, py, pz = bx - ox, by - oy, bz - oz
                n0x, n0y, n0z = py * ez - pz * ey, pz * ex - px * ez, px * ey - py * ex
                qx, qy, qz = bx - target[0], by - target[1], bz - target[2]
                n1x, n1y, n1z = qy * ez - qz * ey, qz * ex - qx * ez, qx * ey - qy * ex
                l0 = sqrt(n0x * n0x + n0y * n0y + n0z * n0z)
                l1 = sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
                if l1 == 0.0:
                    return True
                if l0 > 0.0 and n0x * n1x + n0y * n1y + n0z * n1z <= cos_max_flip * l0 * l1:
                    return True
                ee = ex * ex + ey * ey + ez * ez
                rx, ry, rz = qx + ex, qy + ey, qz + ez
                s1 = ee + qx * qx + qy * qy + qz * qz + rx * rx + ry * ry + rz * rz
                if 2.0 * _SQRT3 * l1 < min_quality * s1:
                    rx, ry, rz = px + ex, py + ey, pz + ez
                    s0 = ee + px * px + py * py + pz * pz + rx * rx + ry * ry + rz * rz
                    if l1 * s0 <= l0 * s1:
                        return True
        return False

    # -- mutation ----------------------------------------------------------- #

    def collapse(self, u: int, v: int, target: tuple[float, float, float]) -> None:
        """Merge ``v`` into ``u`` at ``target``. Performs no validity check."""
        faces, vf = self.faces, self.vertex_faces
        for f in list(vf[v]):
            tri = faces[f]
            if u in tri:
                for w in tri:
                    vf[w].discard(f)
                faces[f] = None
                self.n_faces -= 1
            else:
                a, b, c = tri
                faces[f] = (u if a == v else a, u if b == v else b, u if c == v else c)
                vf[u].add(f)
        vf[v] = set()
        self.pos[u] = target

    # -- global views ------------------------------------------------------- #

    def face_array(self) -> np.ndarray:
        """Live faces in terms of the original vertex numbering."""
        return np.array([f for f in self.faces if f is not None], dtype=np.int64).reshape(-1, 3)

    def compact(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vertices, faces, original vertex ids) with dead elements removed."""
        faces = self.face_array()
        used, flat = np.unique(faces, return_inverse=True)
        vertices = np.array([self.pos[i] for i in used], dtype=np.float64).reshape(-1, 3)
        return vertices, flat.reshape(-1, 3), used

    def boundary_edges(self) -> np.ndarray:
        table = edge_table(self.face_array())
        return table.edges[table.count == 1]

    def crease_edges(self, crease_angle_deg: float = 30.0) -> np.ndarray:
        faces = self.face_array()
        table = edge_table(faces)
        mask = crease_edges(np.array(self.pos), faces, crease_angle_deg, table)
        return table.edges[mask]

    def topology(self) -> TopologyReport:
        return analyze_topology(self.face_array())

    def euler_characteristic(self) -> int:
        return self.topology().euler

    def connected_components(self) -> int:
        return self.topology().components

    def is_manifold(self) -> bool:
        return self.topology().is_manifold

    def is_watertight(self) -> bool:
        return self.topology().is_watertight
