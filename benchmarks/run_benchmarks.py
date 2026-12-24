"""Decimation sweeps, input-order study, runtime scaling, and the summary figure.

    python benchmarks/run_benchmarks.py [--viewer-dir DIR] [--workers N]

Writes ``benchmarks/results.json``, ``benchmarks/qemdec_decimated.json`` and
``figures/qemdec_benchmark.png``.  ``--viewer-dir`` also copies the WebGL JSON there.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from figure import draw

from qemdec import MODES, analyze_topology, compare_meshes, decimate, export_webgl, shapes
from qemdec.decimator import TIE_WEIGHT, decimate_sweep
from qemdec.metrics import inverted_faces

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (0.50, 0.25, 0.10, 0.05)
CURVE_FRACTIONS = (0.50, 0.25, 0.10, 0.075, 0.05, 0.03, 0.02)
HERO = "slotted_bracket"
EXPORT_PART = "chamfered_flange"
ORDER_PARTS = ("slotted_bracket", "slotted_block", "vented_cover", "chamfered_flange")
ORDER_FRACTION = 0.10
ORDER_SEEDS = 10
SCALING = ((40, 16), (80, 32), (160, 64), (240, 96))


def sweep_job(args: tuple[str, str]) -> list[dict]:
    name, mode = args
    v, f = shapes.BENCHMARK_MESHES[name]()
    fractions = CURVE_FRACTIONS if name == HERO else FRACTIONS
    rows = []
    results = decimate_sweep(v, f, [int(len(f) * x) for x in fractions], mode)
    for x, r in zip(fractions, results, strict=True):
        report = compare_meshes(v, f, r.vertices, r.faces).to_dict()
        rows.append(
            {
                "mesh": name, "mode": mode, "n_input": len(f), "fraction": x,
                "reached_target": r.reached_target, "runtime_s": r.runtime_s, **report,
            }
        )  # fmt: skip
    return rows


def order_job(args: tuple[str, str, float | None, int]) -> dict:
    """One run on a randomly renumbered copy of the mesh."""
    name, mode, tie_weight, seed = args
    v, f = getattr(shapes, name)()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(v))
    faces = np.argsort(order)[f][rng.permutation(len(f))]
    target = int(len(f) * ORDER_FRACTION)
    r = decimate(v[order], faces, target, mode=mode, tie_weight=tie_weight)
    before, after = analyze_topology(f), analyze_topology(r.faces)
    return {
        "mesh": name,
        "mode": mode if tie_weight is None else f"{mode}+tie",
        "seed": seed,
        "inverted": inverted_faces(v, f, r.vertices, r.faces),
        "nonmanifold": after.nonmanifold_edges + after.nonmanifold_vertices + after.duplicate_faces,
        "topology_broken": not (after.is_manifold and after.signature == before.signature),
    }


def scaling(repeats: int = 2) -> list[dict]:
    """Single-process wall time to 10% of the faces, best of ``repeats``."""
    rows = []
    for size in SCALING:
        v, f = shapes.torus(*size)
        for mode in MODES:
            times = [decimate(v, f, len(f) // 10, mode=mode).runtime_s for _ in range(repeats)]
            rows.append({"mode": mode, "n_input": len(f), "runtime_s": min(times)})
    return rows


def summarise_orders(rows: list[dict]) -> list[dict]:
    out = []
    for name in ORDER_PARTS:
        for mode in ("naive_qem", "naive_qem+tie", "topology_qem", "feature_qem"):
            sub = [r for r in rows if r["mesh"] == name and r["mode"] == mode]
            out.append(
                {
                    "mesh": name,
                    "mode": mode,
                    "runs": len(sub),
                    "topology_broken": sum(r["topology_broken"] for r in sub),
                    "mean_inverted": float(np.mean([r["inverted"] for r in sub])),
                    "mean_nonmanifold": float(np.mean([r["nonmanifold"] for r in sub])),
                }
            )
    return out


def finite(value):
    """JSON has no NaN or infinity."""
    return None if isinstance(value, float) and not math.isfinite(value) else value


def print_tables(sweep: list[dict], orders: list[dict], times: list[dict]) -> None:
    head = "mesh,mode,faces,Hausdorff,crease,spurious,vol err %,inv,nonman,chi,time s".split(",")
    print(("{:<18}{:<13}{:>6}" + "{:>10}" * 4 + "{:>5}{:>7}{:>8}{:>8}").format(*head))
    for r in sweep:
        nonmanifold = r["nonmanifold_edges"] + r["nonmanifold_vertices"] + r["duplicate_faces"]
        print(
            f"{r['mesh']:<18}{r['mode']:<13}{r['n_faces']:>6}{r['hausdorff']:>10.2g}"
            f"{r['crease_max']:>10.2g}{r['spurious_crease_max']:>10.2g}"
            f"{r['volume_error_pct']:>10.2g}{r['inverted_faces']:>5}{nonmanifold:>7}"
            f"{r['euler']:>4}/{r['euler_original']:<3}{r['runtime_s']:>8.2f}"
        )
    print(f"\n{ORDER_SEEDS} random input orderings at {ORDER_FRACTION:.0%} of the faces")
    for r in orders:
        print(
            f"{r['mesh']:<18}{r['mode']:<15}topology broken {r['topology_broken']:>2}/{r['runs']}"
            f"   mean inverted {r['mean_inverted']:6.1f}   mean non-manifold "
            f"{r['mean_nonmanifold']:5.1f}"
        )
    print("\nruntime to 10% of the faces (torus, single process)")
    for r in times:
        print(f"{r['mode']:<13}{r['n_input']:>7} faces {r['runtime_s']:7.2f} s")


def export_example(viewer_dir: Path | None) -> None:
    """Flange rather than bracket: its simplified vertices do leave the original surface."""
    v, f = getattr(shapes, EXPORT_PART)()
    r = decimate(v, f, len(f) // 20)
    report = compare_meshes(v, f, r.vertices, r.faces)
    meta = {
        "mesh": EXPORT_PART,
        "mode": r.mode,
        "reduction": round(r.reduction, 2),
        "hausdorff_mm": report.hausdorff,
        "crease_max_mm": report.crease_max,
        "volume_error_pct": report.volume_error_pct,
    }
    path = ROOT / "benchmarks" / "qemdec_decimated.json"
    export_webgl(path, r.vertices, r.faces, v, f, meta=meta, copy_to=viewer_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--viewer-dir", type=Path, help="also copy the WebGL JSON here")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) * 3 // 4))
    args = parser.parse_args()

    sweep_args = [(name, mode) for name in shapes.BENCHMARK_MESHES for mode in MODES]
    variants = [("naive_qem", None), ("naive_qem", TIE_WEIGHT)] + [(m, None) for m in MODES[1:]]
    order_args = [
        (name, mode, tie, seed)
        for name in ORDER_PARTS for mode, tie in variants for seed in range(ORDER_SEEDS)
    ]  # fmt: skip
    with ProcessPoolExecutor(args.workers) as pool:
        sweep_future = pool.map(sweep_job, sweep_args)
        orders = summarise_orders(list(pool.map(order_job, order_args)))
        sweep = [row for rows in sweep_future for row in rows]
    times = scaling()  # after the pool has drained, so timings are not contended
    print_tables([r for r in sweep if r["fraction"] in FRACTIONS], orders, times)

    v, f = shapes.BENCHMARK_MESHES[HERO]()
    hero = {mode: decimate(v, f, len(f) // 20, mode=mode) for mode in MODES}
    export_example(args.viewer_dir)

    payload = {
        "sweep": [{k: finite(x) for k, x in r.items()} for r in sweep],
        "input_order_study": orders,
        "scaling": times,
    }
    path = ROOT / "benchmarks" / "results.json"
    path.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    draw(ROOT / "figures" / "qemdec_benchmark.png", (v, f), hero, sweep, orders, times, HERO)


if __name__ == "__main__":
    main()
