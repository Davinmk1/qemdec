"""Benchmark figure: mesh renders, error curves, defect counts, runtime scaling."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from qemdec.metrics import point_mesh_distance
from qemdec.topology import face_normals

COLORS = {"naive_qem": "#f47230", "topology_qem": "#00b894", "feature_qem": "#257de0"}
MARKERS = {"naive_qem": "s", "topology_qem": "^", "feature_qem": "o"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
INVERTED = np.array([0.83, 0.13, 0.15])
FLOOR = 1e-3  # mm; anything smaller is drawn on the floor


def render(v, f, highlight=None, width=1500, height=1150, eye=(1.0, -0.95, 0.85)) -> np.ndarray:
    """Orthographic z-buffer render with mesh edges, supersampled 2x."""
    w, h = 2 * width, 2 * height
    back = np.array(eye) / np.linalg.norm(eye)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    p = v @ np.stack([right, up, back], axis=1)
    lo, hi = p.min(axis=0), p.max(axis=0)
    scale = min(0.96 * w / (hi[0] - lo[0]), 0.96 * h / (hi[1] - lo[1]))
    center = 0.5 * (lo + hi)
    x = (p[:, 0] - center[0]) * scale + w / 2
    y = h / 2 - (p[:, 1] - center[1]) * scale
    normals, area = face_normals(v, f)
    light = np.array([0.35, -0.45, 0.82]) / np.linalg.norm([0.35, -0.45, 0.82])
    shade = 0.52 + 0.45 * np.abs(normals @ light)
    image, depth = np.ones((h, w, 3)), np.full((h, w), -np.inf)
    marked = np.zeros(len(f), dtype=bool) if highlight is None else highlight
    for i, tri in enumerate(f):
        tx, ty, tz = x[tri], y[tri], p[tri, 2]
        det = (tx[1] - tx[0]) * (ty[2] - ty[0]) - (tx[2] - tx[0]) * (ty[1] - ty[0])
        if abs(det) < 1e-9:
            continue
        x0, x1 = max(int(tx.min()), 0), min(int(tx.max()) + 2, w)
        y0, y1 = max(int(ty.min()), 0), min(int(ty.max()) + 2, h)
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        b1 = ((gx - tx[0]) * (ty[2] - ty[0]) - (tx[2] - tx[0]) * (gy - ty[0])) / det
        b2 = ((tx[1] - tx[0]) * (gy - ty[0]) - (gx - tx[0]) * (ty[1] - ty[0])) / det
        b0 = 1 - b1 - b2
        z = b0 * tz[0] + b1 * tz[1] + b2 * tz[2] + (0.05 if marked[i] else 0.0)
        z0 = depth[y0:y1, x0:x1]
        hit = (b0 >= 0) & (b1 >= 0) & (b2 >= 0) & (z > z0)
        if not hit.any():
            continue
        sides = [np.hypot(tx[j] - tx[k], ty[j] - ty[k]) for j, k in ((1, 2), (2, 0), (0, 1))]
        border = np.min(
            [b * abs(det) / s for b, s in zip((b0, b1, b2), sides, strict=True)], axis=0
        )
        base = INVERTED if marked[i] else np.array([0.80, 0.85, 0.91]) * shade[i]
        line = np.clip(1.6 - border, 0, 1)[..., None] * 0.72
        color = base * (1 - line) + np.array([0.10, 0.13, 0.20]) * line
        z0[hit] = z[hit]
        image[y0:y1, x0:x1][hit] = color[hit]
    return image.reshape(height, 2, width, 2, 3).mean(axis=(1, 3))


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10, fontweight="bold")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9, length=3)


def _meshes(axes, original, hero, rows):
    v, f = original
    panels = [("Original", v, f, None)]
    for mode in ("naive_qem", "feature_qem"):
        r = hero[mode]
        normals, _ = face_normals(r.vertices, r.faces)
        reference, _ = face_normals(v, f)
        _, owner = point_mesh_distance(r.vertices[r.faces].mean(axis=1), v, f)
        flipped = np.einsum("ij,ij->i", normals, reference[owner]) < -0.5
        panels.append((mode, r.vertices, r.faces, flipped))
    for ax, (label, pv, pf, flipped) in zip(axes, panels, strict=True):
        ax.imshow(render(pv, pf, flipped), interpolation="antialiased")
        ax.axis("off")
        ax.set_title(f"{label}: {len(pf):,} faces", fontsize=11, color=INK, pad=4)
        if label in rows:
            r = rows[label]
            note = (
                f"Hausdorff {r['hausdorff']:.3f} mm,  spurious creases up to "
                f"{r['spurious_crease_max']:.3f} mm,  {r['inverted_faces']} inverted faces"
            )
        else:
            note = "L-bracket, 64 x 48 x 40 mm, genus 3"
        ax.text(0.5, -0.03, note, transform=ax.transAxes, ha="center", fontsize=9, color=MUTED)


def _curves(axes, sweep, hero_name):
    rows = [r for r in sweep if r["mesh"] == hero_name]
    fields = (
        ("Hausdorff distance (mm)", lambda r: r["hausdorff"]),
        ("Crease deviation, both ways (mm)",
         lambda r: max(r["crease_max"], r["spurious_crease_max"])),
    )  # fmt: skip
    for ax, (label, get) in zip(axes, fields, strict=True):
        for mode, color in COLORS.items():
            sub = sorted((r for r in rows if r["mode"] == mode), key=lambda r: -r["fraction"])
            ax.plot(
                [1 / r["fraction"] for r in sub], [max(get(r), FLOOR) for r in sub],
                color=color, marker=MARKERS[mode], ms=6 if mode != "topology_qem" else 8.5,
                lw=2, mec="white", mew=0.8, label=mode,
                zorder={"naive_qem": 2, "topology_qem": 3, "feature_qem": 4}[mode],
            )  # fmt: skip
        ax.set(xscale="log", yscale="log", ylim=(FLOOR * 0.7, 30), xlim=(1.8, 56))
        ax.xaxis.set_major_locator(FixedLocator([2, 4, 10, 20, 50]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}x"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda y, _: "≤0.001" if y <= FLOOR * 1.01 else f"{y:g}")
        )
        ax.set_xlabel("Face reduction", fontsize=9.5, color=MUTED)
        ax.set_ylabel(label, fontsize=9.5, color=MUTED)


def _defects(ax, orders):
    names = list(dict.fromkeys(r["mesh"] for r in orders))
    width = 0.26
    top = max(r["mean_inverted"] + r["mean_nonmanifold"] for r in orders)
    for k, (mode, color) in enumerate(COLORS.items()):
        for i, name in enumerate(names):
            r = next(r for r in orders if r["mesh"] == name and r["mode"] == mode)
            x = i + (k - 1) * width
            bad, inverted = r["mean_nonmanifold"], r["mean_inverted"]
            ax.bar(x, inverted, width * 0.9, color=color)
            ax.bar(x, bad, width * 0.9, bottom=inverted, color=INK, edgecolor="white", lw=1)
            total = inverted + bad
            ax.text(
                x, total + 0.025 * top, f"{total:.0f}" if total == 0 else f"{total:.1f}",
                ha="center", va="bottom", fontsize=9, color=INK,
            )  # fmt: skip
    broken = {r["mesh"]: r for r in orders if r["mode"] == "naive_qem"}
    ax.set_xticks(
        range(len(names)),
        [
            f"{n.replace('_', ' ')}\n{broken[n]['topology_broken']}/{broken[n]['runs']}"
            for n in names
        ],
    )
    ax.set_xlabel(
        "second line: naive_qem runs whose topology is broken (other modes: always 0)",
        fontsize=9, color=MUTED,
    )  # fmt: skip
    ax.set_ylabel("Mean defects per run", fontsize=9.5, color=MUTED)
    ax.set_ylim(0, top * 1.15)
    ax.grid(False, axis="x")
    handles = [Patch(color=c, label=f"{m}: inverted faces") for m, c in COLORS.items()]
    handles.append(Patch(color=INK, label="non-manifold elements"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")


def _runtime(ax, times):
    for mode, color in COLORS.items():
        sub = [r for r in times if r["mode"] == mode]
        x, y = [r["n_input"] for r in sub], [r["runtime_s"] for r in sub]
        ax.plot(x, y, color=color, marker=MARKERS[mode], ms=6, lw=2, mec="white", mew=0.8,
                label=mode)  # fmt: skip
    n = np.array([r["n_input"] for r in times if r["mode"] == "feature_qem"], dtype=float)
    t = np.array([r["runtime_s"] for r in times if r["mode"] == "feature_qem"])
    slope = np.polyfit(np.log(n), np.log(t), 1)[0]
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Input triangles (torus)", fontsize=9.5, color=MUTED)
    ax.set_ylabel("Seconds to 10% of faces", fontsize=9.5, color=MUTED)
    ax.xaxis.set_major_locator(FixedLocator(n))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.3g}k"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 10, 30]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_ylim(min(r["runtime_s"] for r in times) * 0.6, t.max() * 1.8)
    ax.text(0.97, 0.05, f"feature_qem ~ n^{slope:.2f}", transform=ax.transAxes, ha="right",
            fontsize=9, color=MUTED)  # fmt: skip
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")


def draw(path: Path, original, hero, sweep, orders, times, hero_name: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(17, 10.9), facecolor="white")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1], hspace=0.2, left=0.055, right=0.985,
                             top=0.94, bottom=0.08)  # fmt: skip
    top = outer[0].subgridspec(1, 3, wspace=0.03)
    bottom = outer[1].subgridspec(1, 4, width_ratios=[1, 1, 1.75, 1], wspace=0.3)
    rows = {
        r["mode"]: r for r in sweep if r["mesh"] == hero_name and abs(r["fraction"] - 0.05) < 1e-9
    }
    _meshes([fig.add_subplot(top[i]) for i in range(3)], original, hero, rows)
    fig.text(0.055, 0.968, "a  Slotted bracket at 5% of the faces", fontsize=11, fontweight="bold")
    fig.legend(handles=[Patch(color=INVERTED, label="inverted face")], frameon=False, fontsize=9,
               loc="upper right", bbox_to_anchor=(0.985, 0.985))  # fmt: skip

    axes = [fig.add_subplot(bottom[i]) for i in range(4)]
    _style(axes[0], "b  Surface error, bracket")
    _style(axes[1], "    Crease error, bracket")
    _curves(axes[:2], sweep, hero_name)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    runs = orders[0]["runs"]
    _style(axes[2], f"c  Defects at 10% of the faces, {runs} random input orders")
    _defects(axes[2], orders)
    _style(axes[3], "d  Runtime scaling")
    _runtime(axes[3], times)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
