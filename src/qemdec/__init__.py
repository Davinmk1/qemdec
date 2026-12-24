"""Topology- and feature-preserving quadric error metric mesh simplification."""

from .decimator import MODES, DecimationResult, Decimator, decimate, decimate_sweep
from .export import export_webgl
from .metrics import MeshComparison, compare_meshes
from .topology import DynamicMesh, TopologyReport, analyze_topology

__version__ = "0.1.0"

__all__ = [
    "MODES",
    "DecimationResult",
    "Decimator",
    "DynamicMesh",
    "MeshComparison",
    "TopologyReport",
    "analyze_topology",
    "compare_meshes",
    "decimate",
    "decimate_sweep",
    "export_webgl",
]
