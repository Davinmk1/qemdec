"""WebGL-friendly JSON export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .metrics import point_mesh_distance
from .topology import analyze_topology


def export_webgl(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    original_vertices: np.ndarray,
    original_faces: np.ndarray,
    meta: dict | None = None,
    copy_to: str | Path | None = None,
    decimals: int = 4,
) -> dict:
    """Write ``{vertices, faces, scalar, meta}`` and return it.

    ``scalar`` is the exact distance (mm) of each vertex to the original surface.  ``copy_to``
    is an optional second destination: a file, or an existing directory.
    """
    deviation, _ = point_mesh_distance(vertices, original_vertices, original_faces)
    topology = analyze_topology(faces)
    payload = {
        "vertices": (np.round(vertices, decimals) + 0.0).tolist(),
        "faces": np.asarray(faces).tolist(),
        "scalar": np.round(deviation, 6).tolist(),
        "scalar_name": "Deviation from original (mm)",
        "is_watertight": topology.is_watertight,
        "meta": {
            "n_faces": len(faces),
            "n_faces_original": len(original_faces),
            "euler_characteristic": topology.euler,
            "genus": topology.genus,
            "nonmanifold_edges": topology.nonmanifold_edges,
            "max_vertex_deviation_mm": float(deviation.max(initial=0.0)),
            **(meta or {}),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    if copy_to is not None:
        shutil.copyfile(path, Path(copy_to) / path.name if Path(copy_to).is_dir() else copy_to)
    return payload
