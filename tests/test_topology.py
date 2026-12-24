import numpy as np
import pytest
import trimesh
from helpers import OCTAHEDRON, TETRAHEDRON, collapsed, flat_annulus, mesh

from qemdec import DynamicMesh, analyze_topology, shapes
from qemdec.topology import crease_edges, edge_table

EXPECTED = {  # name: (chi, genus, boundary loops)
    "subdivided_cube": (2, 0, 0),
    "icosphere": (2, 0, 0),
    "bumped_sphere": (2, 0, 0),
    "torus": (0, 1, 0),
    "double_torus": (-2, 2, 0),
    "cylinder_patch": (1, 0, 1),
    "hemisphere_with_cutout": (0, 0, 2),
    "slotted_block": (-4, 3, 0),
    "slotted_bracket": (-4, 3, 0),
    "chamfered_flange": (0, 1, 0),
    "vented_cover": (-32, 17, 0),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_shapes_have_expected_topology_and_agree_with_trimesh(name):
    v, f = mesh(name)
    t = analyze_topology(f)
    assert (t.euler, t.genus, t.boundary_loops) == EXPECTED[name]
    assert t.is_manifold and t.components == 1 and t.misoriented_edges == 0
    ref = trimesh.Trimesh(v, f, process=False)
    assert ref.euler_number == t.euler
    assert ref.is_watertight == t.is_watertight
    if t.is_watertight:
        assert ref.volume > 0


def test_defects_are_detected():
    v, f = TETRAHEDRON
    # two tetrahedra sharing one vertex, then sharing one edge
    vertex_glue = np.concatenate([f, np.where(f == 0, 0, f + 3)])
    t = analyze_topology(vertex_glue)
    assert (t.nonmanifold_vertices, t.nonmanifold_edges, t.is_manifold) == (1, 0, False)
    edge_glue = np.concatenate([f, np.where(f <= 1, f, f + 2)])
    assert analyze_topology(edge_glue).nonmanifold_edges == 1
    assert analyze_topology(np.concatenate([f, f[:1]])).duplicate_faces == 1
    assert analyze_topology(np.concatenate([f[:3], f[3:, ::-1]])).misoriented_edges == 3
    assert analyze_topology(np.concatenate([f, f + 4])).components == 2


def test_dynamic_mesh_queries():
    v, f = flat_annulus(8, rings=2)
    m = DynamicMesh(v, f)
    boundary = {v for v in range(len(v)) if m.is_boundary_vertex(v)}
    assert boundary == set(range(8)) | set(range(16, 24))
    assert len(m.boundary_edges()) == 16
    assert m.is_boundary_edge(0, 1) and not m.is_boundary_edge(0, 8)
    assert (m.euler_characteristic(), m.connected_components()) == (0, 1)
    assert m.is_manifold() and not m.is_watertight()
    adjacency = {i: set() for i in range(len(v))}
    for a, b in edge_table(f).edges.tolist():
        adjacency[a].add(b)
        adjacency[b].add(a)
    assert all(m.neighbors(i) == adjacency[i] for i in adjacency)


def test_crease_edges_of_a_cube_are_its_twelve_edges():
    v, f = shapes.subdivided_cube(6)
    edges = edge_table(f).edges[crease_edges(v, f, 30.0)]
    assert len(edges) == 12 * 6
    on_faces = ((v[edges] == 0) | (v[edges] == 1)).all(axis=1).sum(axis=1)
    assert (on_faces >= 2).all()


@pytest.mark.parametrize(
    "v, f",
    [
        (np.zeros((3, 2)), np.array([[0, 1, 2]])),
        (np.eye(3), np.array([[0, 1, 3]])),
        (np.eye(3), np.array([[0, 1, 1]])),
        (np.full((3, 3), np.nan), np.array([[0, 1, 2]])),
    ],
)
def test_invalid_input_is_rejected(v, f):
    with pytest.raises(ValueError):
        DynamicMesh(v, f)


# --- link condition ------------------------------------------------------------------------- #


def test_link_condition_rejects_every_tetrahedron_edge():
    v, f = TETRAHEDRON
    m = DynamicMesh(v, f)
    for a, b in edge_table(f).edges.tolist():
        # the vertex-only test N(u) & N(v) == {w1, w2} passes here; the link edge w1w2 does not
        assert len(m.neighbors(a) & m.neighbors(b)) == 2
        assert not m.satisfies_link_condition(a, b)
        assert collapsed(v, f, a, b).duplicate_faces == 1


def test_link_condition_rejects_pinch_across_a_bridge():
    # Tube with triangular cross-section: a ring edge closes a 3-cycle that bounds no face.
    v, f = shapes.torus(8, 3)
    m = DynamicMesh(v, f)
    assert not m.satisfies_link_condition(0, 1)
    assert not collapsed(v, f, 0, 1).is_manifold
    assert m.satisfies_link_condition(0, 3)
    assert collapsed(v, f, 0, 3).signature == analyze_topology(f).signature


def test_link_condition_rejects_chord_between_boundary_loops():
    v, f = flat_annulus(8)
    m = DynamicMesh(v, f)
    chords = [e for e in edge_table(f).edges.tolist() if not m.is_boundary_edge(*e)]
    assert len(chords) == 16
    for a, b in chords:
        assert len(m.neighbors(a) & m.neighbors(b)) == 2  # only the boundary rule catches this
        assert not m.satisfies_link_condition(a, b)
        after = collapsed(v, f, a, b)
        assert after.nonmanifold_vertices == 1 and not after.is_manifold
    assert m.satisfies_link_condition(0, 1)


def test_link_condition_rejects_closing_a_triangular_hole_and_single_triangle():
    v, f = OCTAHEDRON
    m = DynamicMesh(v, f[1:])
    a, b, _ = f[0]
    assert not m.satisfies_link_condition(a, b)
    single = DynamicMesh(np.eye(3), np.array([[0, 1, 2]]))
    assert not single.satisfies_link_condition(0, 1)


@pytest.mark.parametrize(
    "v, f",
    [
        TETRAHEDRON,
        OCTAHEDRON,
        (OCTAHEDRON[0], OCTAHEDRON[1][1:]),
        (OCTAHEDRON[0], OCTAHEDRON[1][2:]),
        flat_annulus(3),
        flat_annulus(5, 2),
        shapes.torus(3, 3),
        shapes.torus(4, 3),
        shapes.torus(5, 4),
        shapes.icosphere(1),
        shapes.cylinder_patch(3, 2),
    ],
)
def test_link_condition_is_exact(v, f):
    """Accepted if and only if the collapsed complex is still the same surface.

    The vertex count matters: cutting off an ear leaves its tip without faces, i.e. dangling.
    """
    m, before = DynamicMesh(v, f), analyze_topology(f)
    for a, b in edge_table(f).edges.tolist():
        after = collapsed(v, f, a, b)
        same = (
            after.is_manifold
            and after.signature == before.signature
            and after.n_vertices == before.n_vertices - 1
        )
        assert m.satisfies_link_condition(a, b) == same, (a, b)


@pytest.mark.parametrize("seed", range(4))
def test_random_legal_collapses_preserve_the_surface(seed):
    rng = np.random.default_rng(seed)
    cases = [shapes.torus(12, 8), shapes.double_torus(2, iterations=5), flat_annulus(10, 3)]
    for v, f in cases:
        m, before = DynamicMesh(v, f), analyze_topology(f)
        while True:
            edges = edge_table(m.face_array()).edges
            legal = [e for e in edges.tolist() if m.satisfies_link_condition(*e)]
            if not legal:
                break
            for a, b in rng.permutation(legal)[:5].tolist():
                if m.edge_faces(a, b) and m.satisfies_link_condition(a, b):
                    m.collapse(a, b, m.pos[a])
            after = m.topology()
            assert after.is_manifold and after.signature == before.signature


# --- foldover guard ------------------------------------------------------------------------- #


def test_fold_guard():
    # hexagonal fan around vertex 0; moving 0 past the rim inverts triangles
    a = np.pi / 3 * np.arange(6)
    v = np.concatenate([[[0, 0, 0]], np.c_[np.cos(a), np.sin(a), 0 * a]])
    f = np.array([[0, i + 1, (i + 1) % 6 + 1] for i in range(6)])
    m = DynamicMesh(v, f)
    assert not m.collapse_folds(0, 1, (0.2, 0.0, 0.0), 0.7, 0.01)
    assert m.collapse_folds(0, 1, (-1.5, 0.0, 0.0), 0.7, 0.01)  # inverted
    height = np.sqrt(0.75)
    assert m.collapse_folds(0, 1, (0.0, height, 0.0), -1.1, 0.01)  # exactly degenerate
    assert m.collapse_folds(0, 1, (0.0, 0.0, 3.0), 0.7, 0.01)  # rotated by more than the limit
    assert not m.collapse_folds(0, 1, (0.0, 0.0, 3.0), 0.0, 0.01)
