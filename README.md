# qemdec

Quadric error metric (QEM) mesh simplification that keeps topology and sharp features intact.
Written from first principles in Python with NumPy and SciPy, aimed at CAD and architectural
triangle meshes.

![Benchmark](figures/qemdec_benchmark.png)

## Install and use

```bash
pip install -e ".[dev]"
```

```python
from qemdec import compare_meshes, decimate, shapes

v, f = shapes.slotted_bracket()                # (n, 3) float, (m, 3) int
r = decimate(v, f, target_faces=len(f) // 10)  # and/or max_qem_error=...
print(compare_meshes(v, f, r.vertices, r.faces))
```

Input faces must be consistently oriented. `r.reached_target` is false if no legal collapse was
left before the target.

## Method

Edges are collapsed in order of quadric error (Garland and Heckbert 1997) from a binary heap.
Entries carry a version stamp, so stale ones are skipped in O(1).

| Mode | Link condition | Foldover guard | Boundary and crease quadrics |
|---|:-:|:-:|:-:|
| `naive_qem` | | | |
| `topology_qem` | yes | yes | |
| `feature_qem` (default) | yes | yes | yes |

**Link condition** (Dey et al. 1999). An edge `uv` may collapse only if `Lk(u) ∩ Lk(v) = Lk(uv)`.
For an interior edge the common neighbours must be exactly the two opposite vertices, these must
not span a link edge shared by `u` and `v` (the tetrahedron case, which the vertex test alone
misses), and `u`, `v` must not both lie on the boundary. A boundary edge needs exactly one common
neighbour. The tests check on small meshes that the predicate holds if and only if the collapse
leaves the surface type unchanged.

**Foldover guard.** A collapse is refused if a surviving face would rotate by more than
`max_flip_deg` (45°) or become degenerate. Endpoints and midpoint are tried before the edge is
parked; parked edges are retried when their neighbourhood changes.

**Quadrics.** Each face adds `A p pᵀ`. Each boundary or crease edge (dihedral angle above
`crease_angle_deg`, 30°) adds planes through the edge and perpendicular to its faces, weighted by
squared edge length, so the weights do not depend on scale or mesh density.

**Placement.** Solve `A x = -b` if `det(A)` is well conditioned and the solution stays near the
edge, else minimise `v(t)ᵀ Q v(t)` over the segment, else take the midpoint.

## Results

Regenerate with `python benchmarks/run_benchmarks.py`; all rows are in `benchmarks/results.json`.

Error against the original, in mm. *Crease* is the maximum distance between feature curves
(creases and open borders), taken over both directions.

| Mesh (input faces) | Kept | Mode | Hausdorff | Crease | Volume error | Inverted faces | Topology |
|---|--:|---|--:|--:|--:|--:|---|
| Slotted bracket (7,392) | 10% | naive | 3.50 | 7.38 | < 1e-13 % | 60 | χ = -1, not -4 |
| | | feature | 4e-14 | 4e-14 | < 1e-13 % | 0 | preserved |
| | 5% | naive | 5.00 | 9.95 | 0.0057 % | 57 | χ = -2, not -4 |
| | | feature | 0.047 | 0.050 | 0.0051 % | 0 | preserved |
| Hemisphere with cutout (4,992) | 5% | naive | 4.82 | 4.92 | open | 0 | preserved |
| | | feature | 0.40 | 0.32 | open | 0 | preserved |
| Torus (5,120) | 5% | naive | 1.30 | none | 2.96 % | 0 | preserved |
| | | feature | 1.20 | none | 2.64 % | 0 | preserved |
| Double torus (8,100) | 5% | naive | 1.81 | none | 2.42 % | 4 | preserved |
| | | feature | 0.94 | none | 2.75 % | 0 | preserved |
| Bumped blob (5,120) | 5% | naive | 0.80 | none | 1.16 % | 0 | preserved |
| | | feature | 0.80 | none | 1.20 % | 0 | preserved |

Naive QEM leaves the order of zero-cost collapses open, so its failures depend on how the input is
numbered. Ten random numberings per part, at 10% of the faces:

| Part | Naive: topology broken | Naive: mean inverted faces | Topology and feature modes |
|---|--:|--:|---|
| Slotted bracket | 10/10 | 63.6 | 0 broken, 0 inverted |
| Slotted block | 8/10 | 51.0 | 0 broken, 0 inverted |
| Vented cover | 0/10 | 139.7 | 0 broken, 0 inverted |
| Chamfered flange | 0/10 | 14.3 | 0 broken, 0 inverted |

A cube with 3,072 faces reduces to exactly 12 with a Hausdorff distance of 2e-16.

Simplifying 46,080 faces to 10% takes 3.0 s in `feature_qem` and 2.3 s in `naive_qem` on a desktop
PC, single-threaded.

### What the numbers do not show

- **Foldovers are the main failure of naive QEM.** Breaking ties by edge length, as the checked
  modes do, removes its non-manifold output on these parts (0/10 everywhere) but still leaves
  26 to 111 inverted faces per run.
- **Crease quadrics matter most where face planes constrain an edge weakly:** open borders and
  shallow creases such as 45° chamfers. On the flange at 5% they cut the maximum crease error from
  0.33 to 0.23 mm and the volume error from 0.135 to 0.082 % compared with `topology_qem`. On 90°
  prismatic parts both modes perform alike, and naive QEM can match them on volume and on one-way
  crease RMS, because in-plane folds change neither.
- On smooth closed surfaces `feature_qem` and `topology_qem` are identical, and naive QEM has
  similar average error.
- Past about 30x, bore facets of the bracket exceed the crease angle and count as crease error.
- Hausdorff distances come from dense samples with exact point-to-triangle projection, so they are
  lower bounds. The guard limits rotation per collapse; the absence of inverted faces is measured,
  not proven. Self-intersections are not checked.

## Layout

| Path | Contents |
|---|---|
| `src/qemdec/topology.py` | invariants, `DynamicMesh`, link condition, foldover guard |
| `src/qemdec/quadrics.py` | face, boundary and crease quadrics, target placement |
| `src/qemdec/decimator.py` | collapse loop and modes |
| `src/qemdec/metrics.py` | distances, crease deviation, volume, quality, defects |
| `src/qemdec/export.py` | WebGL JSON with per-vertex deviation |
| `src/qemdec/shapes.py` | parametric test meshes |

## Development

```bash
ruff check .
pytest -v
```

## References

- M. Garland, P. Heckbert. *Surface Simplification Using Quadric Error Metrics.* SIGGRAPH 1997.
- H. Hoppe. *New Quadric Metric for Simplifying Meshes with Appearance Attributes.* IEEE
  Visualization 1999.
- T. Dey, H. Edelsbrunner, S. Guha, D. Nekhayev. *Topology Preserving Edge Contraction.*
  Publications de l'Institut Mathématique 66, 1999.

MIT License, Davin Kaufmann.
