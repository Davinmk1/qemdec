"""Small hand-built meshes and utilities shared by the tests."""

from functools import cache

import numpy as np

from qemdec import DynamicMesh, analyze_topology, compare_meshes, decimate_sweep, shapes

TETRAHEDRON = (
    np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
    np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
)
SHARP = ("slotted_bracket", "slotted_block", "chamfered_flange")
OCTAHEDRON = (
    np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float),
    np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    ),
)


def flat_annulus(n=8, rings=1):
    """Planar ring; with ``rings=1`` every radial edge is a chord between the two borders."""
    a = 2 * np.pi * np.arange(n) / n
    r = np.linspace(1.0, 2.0, rings + 1)
    v = np.concatenate([np.c_[k * np.cos(a), k * np.sin(a), 0 * a] for k in r])
    f = []
    for k in range(rings):
        for i in range(n):
            j = (i + 1) % n
            p, q, s, t = k * n + i, (k + 1) * n + i, (k + 1) * n + j, k * n + j
            f += [[p, q, s], [p, s, t]]
    return v, np.array(f)


def shuffled(vertices, faces, seed):
    """Same surface, random vertex and face order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(vertices))
    inverse = np.argsort(order)
    return vertices[order], inverse[faces][rng.permutation(len(faces))]


def collapsed(vertices, faces, u, v):
    """Topology report after unconditionally collapsing ``uv`` to its midpoint."""
    mesh = DynamicMesh(vertices, faces)
    mid = tuple(0.5 * (np.array(mesh.pos[u]) + np.array(mesh.pos[v])))
    mesh.collapse(u, v, mid)
    return analyze_topology(mesh.face_array())


@cache
def mesh(name):
    return getattr(shapes, name)()


@cache
def swept(name, mode, fractions=(0.10, 0.05)):
    v, f = mesh(name)
    return decimate_sweep(v, f, [int(len(f) * x) for x in fractions], mode)


@cache
def compared(name, mode, fractions=(0.10, 0.05)):
    v, f = mesh(name)
    return [compare_meshes(v, f, r.vertices, r.faces) for r in swept(name, mode, fractions)]
