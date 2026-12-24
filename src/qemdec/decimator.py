"""Greedy edge-collapse simplification driven by a lazily invalidated priority queue."""

from __future__ import annotations

import heapq
import time
from collections.abc import Iterable
from dataclasses import dataclass
from math import cos, radians

import numpy as np

from .quadrics import (
    boundary_quadrics,
    contraction_target,
    crease_quadrics,
    fallback_targets,
    pack,
    vertex_quadrics,
)
from .topology import DynamicMesh, crease_edges, edge_table

MODES = ("naive_qem", "topology_qem", "feature_qem")

# Default for ``tie_weight`` in the checked modes.
TIE_WEIGHT = 1e-9


@dataclass(frozen=True)
class DecimationResult:
    vertices: np.ndarray
    faces: np.ndarray
    mode: str
    n_input_faces: int
    collapses: int
    rejected_link: int
    rejected_fold: int
    max_error: float
    """Largest quadric error of any collapse performed, in input units."""
    runtime_s: float
    reached_target: bool

    @property
    def reduction(self) -> float:
        return self.n_input_faces / max(len(self.faces), 1)


class Decimator:
    """Resumable simplifier.

    The collapse sequence does not depend on the stopping criterion, so calling :meth:`run`
    with successively smaller targets yields the same meshes as separate runs.

    Parameters
    ----------
    mode:
        ``naive_qem``     plain Garland-Heckbert, no validity checks;
        ``topology_qem``  adds the link condition and the foldover guard;
        ``feature_qem``   adds boundary and crease quadrics on top.
    crease_angle_deg:
        Edges whose adjacent normals differ by more than this are features.
    boundary_weight, crease_weight:
        Weight of the constraint planes relative to the face quadrics.
    max_flip_deg:
        Largest rotation of a face normal allowed in one collapse.
    min_quality:
        Shape quality (1 = equilateral, 0 = degenerate) below which no new face may fall.
    tie_weight:
        Adds ``tie_weight * |uv|^2`` to the queue key, but not to the error.  This only decides
        between collapses that are otherwise free, e.g. inside flat faces, where taking short
        edges first keeps the triangulation even.  Lengths are relative to the bounding-box
        diagonal.  Defaults to 0 (the textbook ordering) for ``naive_qem``, else ``1e-9``.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        mode: str = "feature_qem",
        *,
        crease_angle_deg: float = 30.0,
        boundary_weight: float = 10.0,
        crease_weight: float = 10.0,
        max_flip_deg: float = 45.0,
        min_quality: float = 0.01,
        area_weighted: bool = True,
        tie_weight: float | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        start = time.perf_counter()
        self.mode = mode
        self.input_vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        DynamicMesh(self.input_vertices, faces[:0])  # validates vertices before normalising
        if len(self.input_vertices):
            lo, hi = self.input_vertices.min(axis=0), self.input_vertices.max(axis=0)
        else:
            lo = hi = np.zeros(3)
        self._origin = 0.5 * (lo + hi)
        self._scale = float(np.linalg.norm(hi - lo)) or 1.0
        self._error_unit = self._scale ** (4 if area_weighted else 2)
        verts = (self.input_vertices - self._origin) / self._scale

        self.mesh = DynamicMesh(verts, faces)
        self.n_input_faces = len(faces)
        self._checked = mode != "naive_qem"
        self._cos_max_flip = cos(radians(max_flip_deg))
        self._min_quality = min_quality
        self._tie = tie_weight if tie_weight is not None else TIE_WEIGHT * self._checked

        table = edge_table(faces)
        quadrics = vertex_quadrics(verts, faces, area_weighted)
        if mode == "feature_qem":
            quadrics += boundary_quadrics(verts, faces, boundary_weight, area_weighted, table)
            mask = crease_edges(verts, faces, crease_angle_deg, table)
            quadrics += crease_quadrics(verts, faces, mask, crease_weight, area_weighted, table)
        self._q = pack(quadrics)

        self._n = len(verts)
        self._counter = 0
        self._heap: list[tuple] = []
        self._stamp: dict[int, int] = {}
        self._blocked: list[set[int]] = [set() for _ in range(self._n)]
        self._moved = np.zeros(self._n, dtype=bool)
        self.collapses = self.rejected_link = self.rejected_fold = 0
        self._max_error = 0.0
        for u, v in table.edges.tolist():
            self._push(u, v)
        self._elapsed = time.perf_counter() - start

    # -- queue -------------------------------------------------------------- #

    def _key(self, u: int, v: int) -> int:
        return u * self._n + v if u < v else v * self._n + u

    def _push(self, u: int, v: int) -> None:
        """(Re)queue an edge; any entry already in the heap becomes stale."""
        pu, pv = self.mesh.pos[u], self.mesh.pos[v]
        q = tuple([a + b for a, b in zip(self._q[u], self._q[v], strict=True)])
        error, target = contraction_target(q, pu, pv)
        dx, dy, dz = pu[0] - pv[0], pu[1] - pv[1], pu[2] - pv[2]
        tie = self._tie * (dx * dx + dy * dy + dz * dz)
        self._counter += 1
        self._stamp[self._key(u, v)] = self._counter
        heapq.heappush(self._heap, (error + tie, self._counter, u, v, error, target, 0))

    def _forget(self, u: int, v: int) -> None:
        self._stamp.pop(self._key(u, v), None)
        self._blocked[u].discard(v)
        self._blocked[v].discard(u)

    def _block(self, u: int, v: int) -> None:
        """Park an illegal edge until something in its neighbourhood changes."""
        self._blocked[u].add(v)
        self._blocked[v].add(u)

    # -- main loop ---------------------------------------------------------- #

    def run(
        self, target_faces: int | None = None, max_qem_error: float | None = None
    ) -> DecimationResult:
        """Collapse edges until ``target_faces`` is reached or the next error is too large."""
        if target_faces is None and max_qem_error is None:
            raise ValueError("give target_faces, max_qem_error, or both")
        if target_faces is not None and target_faces < 0:
            raise ValueError("target_faces must be non-negative")
        start = time.perf_counter()
        target = 0 if target_faces is None else int(target_faces)
        limit = float("inf") if max_qem_error is None else max_qem_error / self._error_unit
        mesh, heap, stamp = self.mesh, self._heap, self._stamp

        while heap and mesh.n_faces > target:
            entry = heapq.heappop(heap)
            key, count, u, v, error, position, attempt = entry
            if stamp.get(self._key(u, v)) != count:
                continue
            if error > limit:
                heapq.heappush(heap, entry)
                break
            if self._checked:
                if not mesh.satisfies_link_condition(u, v):
                    self.rejected_link += 1
                    self._block(u, v)
                    continue
                if mesh.collapse_folds(u, v, position, self._cos_max_flip, self._min_quality):
                    self.rejected_fold += 1
                    q = tuple([a + b for a, b in zip(self._q[u], self._q[v], strict=True)])
                    options = fallback_targets(q, mesh.pos[u], mesh.pos[v])
                    if attempt < len(options):
                        alt_error, alt = options[attempt]
                        alt_error = max(alt_error, error)
                        alt_key = alt_error + (key - error)
                        heapq.heappush(heap, (alt_key, count, u, v, alt_error, alt, attempt + 1))
                    else:
                        self._block(u, v)
                    continue
            self._collapse(u, v, position, error)

        self._elapsed += time.perf_counter() - start
        return self._result(target_faces)

    def _collapse(self, u: int, v: int, position: tuple, error: float) -> None:
        mesh = self.mesh
        for w in mesh.neighbors(u):
            self._forget(u, w)
        for w in mesh.neighbors(v):
            self._forget(v, w)
        self._q[u] = tuple([a + b for a, b in zip(self._q[u], self._q[v], strict=True)])
        mesh.collapse(u, v, position)
        self._moved[u] = True
        self.collapses += 1
        self._max_error = max(self._max_error, error)

        ring = mesh.neighbors(u)
        for w in ring:
            self._push(u, w)
        # Legality of edges between ring vertices and their neighbours may have changed.
        for a in ring:
            for b in list(self._blocked[a]):
                self._blocked[a].discard(b)
                self._blocked[b].discard(a)
                self._push(a, b)

    def _result(self, target_faces: int | None) -> DecimationResult:
        vertices, faces, ids = self.mesh.compact()
        vertices = vertices * self._scale + self._origin
        kept = ~self._moved[ids]
        vertices[kept] = self.input_vertices[ids[kept]]  # untouched vertices stay bit-exact
        return DecimationResult(
            vertices=vertices,
            faces=faces,
            mode=self.mode,
            n_input_faces=self.n_input_faces,
            collapses=self.collapses,
            rejected_link=self.rejected_link,
            rejected_fold=self.rejected_fold,
            max_error=self._max_error * self._error_unit,
            runtime_s=self._elapsed,
            reached_target=target_faces is None or len(faces) <= target_faces,
        )


def decimate(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: int | None = None,
    max_qem_error: float | None = None,
    mode: str = "feature_qem",
    **options,
) -> DecimationResult:
    """Simplify a triangle mesh. See :class:`Decimator` for the options."""
    return Decimator(vertices, faces, mode, **options).run(target_faces, max_qem_error)


def decimate_sweep(
    vertices: np.ndarray,
    faces: np.ndarray,
    targets: Iterable[int],
    mode: str = "feature_qem",
    **options,
) -> list[DecimationResult]:
    """One result per target (processed in decreasing order) for the cost of a single run."""
    decimator = Decimator(vertices, faces, mode, **options)
    return [decimator.run(t) for t in sorted(targets, reverse=True)]
