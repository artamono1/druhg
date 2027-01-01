#!/usr/bin/env python3
"""Map DRUHG edge values and clustering for three points.

Fixed points are A=[0,0] and B=[1,0]. The third point C=[x,y] sweeps
0 <= x <= 7 and 0 <= y <= 6. The script records MST edge values and
cluster partitions, draws heatmaps with clustering borders, and reports
continuity breaks. Algorithm code is not modified.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-druhg-topology")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from druhg import DRUHG


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "topology"

A = np.array([0.0, 0.0])
B = np.array([1.0, 0.0])

PART_NOISE = 0
PART_AB = 1
PART_AC = 2
PART_BC = 3
PART_ALL = 4
PART_OTHER = 5
PART_COINCIDENT = 6

PART_NAMES = {
    PART_NOISE: "all noise",
    PART_AB: "AB cluster",
    PART_AC: "AC cluster",
    PART_BC: "BC cluster",
    PART_ALL: "all together",
    PART_OTHER: "other",
    PART_COINCIDENT: "coincident",
}

PART_COLORS = [
    "#bdbdbd",  # noise
    "#1f77b4",  # AB
    "#ff7f0e",  # AC
    "#2ca02c",  # BC
    "#9467bd",  # all
    "#d62728",  # other
    "#111111",  # coincident
]


def version_if_exists(path: Path) -> Path | None:
    if not path.exists():
        return None
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    backup = path.with_name(f"{path.stem}.prev-{stamp}{path.suffix}")
    n = 1
    while backup.exists():
        backup = path.with_name(f"{path.stem}.prev-{stamp}-{n}{path.suffix}")
        n += 1
    shutil.copy2(path, backup)
    return backup


def save_figure(fig: plt.Figure, path: Path) -> None:
    version_if_exists(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_text(path: Path, text: str) -> None:
    version_if_exists(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_npz(path: Path, **arrays) -> None:
    version_if_exists(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def partition_of(labels: np.ndarray, coincident: bool) -> int:
    if coincident:
        return PART_COINCIDENT
    a, b, c = (int(v) for v in labels)
    if a == b == c == -1:
        return PART_NOISE
    if a == b >= 0 and c < 0:
        return PART_AB
    if a == c >= 0 and b < 0:
        return PART_AC
    if b == c >= 0 and a < 0:
        return PART_BC
    if a == b == c >= 0:
        return PART_ALL
    return PART_OTHER


def fit_point(x: float, y: float) -> dict:
    coincident = (x == 0.0 and y == 0.0) or (x == 1.0 and y == 0.0)
    X = np.array([[0.0, 0.0], [1.0, 0.0], [float(x), float(y)]], dtype=np.float64)
    clusterer = DRUHG(verbose=False, do_edges=True, progress_interval=0)
    clusterer.fit(X)
    n_edges = int(clusterer.num_edges_)
    values = np.asarray(clusterer.values_[:n_edges], dtype=np.float64)
    pairs = np.asarray(clusterer.mst_[: 2 * n_edges], dtype=np.int64).reshape(-1, 2)
    labels = np.asarray(clusterer.labels_, dtype=np.int64)
    v0 = float(values[0]) if n_edges > 0 else np.nan
    v1 = float(values[1]) if n_edges > 1 else np.nan
    return {
        "v0": v0,
        "v1": v1,
        "pairs": pairs,
        "labels": labels,
        "partition": partition_of(labels, coincident),
        "coincident": coincident,
        "n_edges": n_edges,
        "dAC": float(np.hypot(x - A[0], y - A[1])),
        "dBC": float(np.hypot(x - B[0], y - B[1])),
    }


def sweep_grid(xs: np.ndarray, ys: np.ndarray, progress_every: int = 40) -> dict:
    ny, nx = len(ys), len(xs)
    v0 = np.full((ny, nx), np.nan)
    v1 = np.full((ny, nx), np.nan)
    partition = np.zeros((ny, nx), dtype=np.int16)
    labels = np.zeros((ny, nx, 3), dtype=np.int16)
    pairs = np.full((ny, nx, 2, 2), -1, dtype=np.int16)
    coincident = np.zeros((ny, nx), dtype=bool)
    dAC = np.zeros((ny, nx))
    dBC = np.zeros((ny, nx))

    total = ny * nx
    done = 0
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            rec = fit_point(float(x), float(y))
            v0[iy, ix] = rec["v0"]
            v1[iy, ix] = rec["v1"]
            partition[iy, ix] = rec["partition"]
            labels[iy, ix] = rec["labels"]
            coincident[iy, ix] = rec["coincident"]
            dAC[iy, ix] = rec["dAC"]
            dBC[iy, ix] = rec["dBC"]
            if rec["n_edges"] >= 1:
                pairs[iy, ix, 0] = rec["pairs"][0]
            if rec["n_edges"] >= 2:
                pairs[iy, ix, 1] = rec["pairs"][1]
            done += 1
        if progress_every and (iy % progress_every == 0 or iy == ny - 1):
            print(f"grid row {iy + 1}/{ny}  y={y:.3f}  ({done}/{total})", flush=True)

    return {
        "xs": xs,
        "ys": ys,
        "v0": v0,
        "v1": v1,
        "partition": partition,
        "labels": labels,
        "pairs": pairs,
        "coincident": coincident,
        "dAC": dAC,
        "dBC": dBC,
    }


def mark_fixed_points(ax) -> None:
    ax.scatter([0.0, 1.0], [0.0, 0.0], c="black", s=28, zorder=5)
    ax.annotate("A [0,0]", (0.0, 0.0), textcoords="offset points", xytext=(6, 8), fontsize=8)
    ax.annotate("B [1,0]", (1.0, 0.0), textcoords="offset points", xytext=(6, 8), fontsize=8)
    ax.set_xlim(0.0, 7.0)
    ax.set_ylim(0.0, 6.0)
    ax.set_xlabel("x of third point")
    ax.set_ylabel("y of third point")
    ax.set_aspect("equal", adjustable="box")


def draw_partition_borders(ax, xs, ys, partition, color="black", lw=0.8) -> None:
    # Contour halfway between integer partition codes draws region borders.
    xx, yy = np.meshgrid(xs, ys)
    levels = np.arange(-0.5, PART_COINCIDENT + 1.0, 1.0)
    ax.contour(xx, yy, partition.astype(float), levels=levels, colors=color, linewidths=lw)


def original_edge_distances(xs, ys, pairs) -> tuple[np.ndarray, np.ndarray]:
    """Euclidean length of each stored MST pair on the (x, y) grid."""
    ny, nx = len(ys), len(xs)
    xx, yy = np.meshgrid(xs, ys)
    coords = np.stack(
        [
            np.zeros((ny, nx, 2)),
            np.stack([np.ones_like(xx), np.zeros_like(yy)], axis=-1),
            np.stack([xx, yy], axis=-1),
        ],
        axis=0,
    )

    def lengths(edge_pairs):
        out = np.full((ny, nx), np.nan)
        for iy in range(ny):
            for ix in range(nx):
                a, b = int(edge_pairs[iy, ix, 0]), int(edge_pairs[iy, ix, 1])
                if a < 0 or b < 0:
                    continue
                pa = coords[a, iy, ix]
                pb = coords[b, iy, ix]
                out[iy, ix] = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
        return out

    return lengths(pairs[:, :, 0, :]), lengths(pairs[:, :, 1, :])


def normalize_by_original(values: np.ndarray, distances: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(distances) & (distances > 0.0)
    out[valid] = values[valid] / distances[valid]
    return out


def plot_value_map(xs, ys, values, title, path: Path, cmap="viridis",
                   colorbar_label="edge value", vmin=None, vmax=None) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    mesh = ax.pcolormesh(xs, ys, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(mesh, ax=ax, label=colorbar_label)
    mark_fixed_points(ax)
    ax.set_title(title)
    save_figure(fig, path)


def plot_normalized_maps(xs, ys, n0, n1, partition, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.2), sharex=True, sharey=True)
    panels = (
        (axes[0], n0, "First edge / original distance"),
        (axes[1], n1, "Second edge / original distance"),
    )
    for ax, values, title in panels:
        mesh = ax.pcolormesh(
            xs, ys, values, shading="auto", cmap="viridis", vmin=1.0, vmax=2.0,
        )
        draw_partition_borders(ax, xs, ys, partition, color="black", lw=0.7)
        mark_fixed_points(ax)
        ax.set_title(title)
        fig.colorbar(mesh, ax=ax, label="edge value / original distance")
    fig.suptitle("Edge values normalized by original Euclidean distance", y=1.02)
    save_figure(fig, path)


def plot_partition_map(xs, ys, partition, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    cmap = ListedColormap(PART_COLORS)
    bounds = np.arange(-0.5, len(PART_COLORS) + 0.5, 1.0)
    norm = BoundaryNorm(bounds, cmap.N)
    ax.pcolormesh(xs, ys, partition, shading="auto", cmap=cmap, norm=norm)
    draw_partition_borders(ax, xs, ys, partition, color="black", lw=0.9)
    mark_fixed_points(ax)
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PART_COLORS[k],
               markersize=10, label=PART_NAMES[k])
        for k in sorted(PART_NAMES)
        if np.any(partition == k)
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.92, fontsize=8)
    ax.set_title("Clustering partition and border lines")
    save_figure(fig, path)


def plot_combined(xs, ys, v1, partition, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    mesh = ax.pcolormesh(xs, ys, v1, shading="auto", cmap="magma")
    fig.colorbar(mesh, ax=ax, label="second edge value")
    draw_partition_borders(ax, xs, ys, partition, color="cyan", lw=0.9)
    mark_fixed_points(ax)
    ax.set_title("Second-edge values with clustering borders")
    save_figure(fig, path)


def neighbor_jumps(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = np.abs(np.diff(values, axis=1))
    dy = np.abs(np.diff(values, axis=0))
    return dx, dy


def top_jumps(xs, ys, values, dx, dy, n=12):
    rows = []
    if dx.size:
        flat = np.argsort(dx.ravel())[::-1][:n]
        for idx in flat:
            iy, ix = np.unravel_index(idx, dx.shape)
            rows.append({
                "axis": "x",
                "jump": float(dx[iy, ix]),
                "x0": float(xs[ix]),
                "y0": float(ys[iy]),
                "x1": float(xs[ix + 1]),
                "y1": float(ys[iy]),
                "v0": float(values[iy, ix]),
                "v1": float(values[iy, ix + 1]),
            })
    if dy.size:
        flat = np.argsort(dy.ravel())[::-1][:n]
        for idx in flat:
            iy, ix = np.unravel_index(idx, dy.shape)
            rows.append({
                "axis": "y",
                "jump": float(dy[iy, ix]),
                "x0": float(xs[ix]),
                "y0": float(ys[iy]),
                "x1": float(xs[ix]),
                "y1": float(ys[iy + 1]),
                "v0": float(values[iy, ix]),
                "v1": float(values[iy + 1, ix]),
            })
    rows.sort(key=lambda r: r["jump"], reverse=True)
    return rows[:n]


def tie_tags(x: float, y: float, dAC: float, dBC: float, tol: float = 1e-3) -> list[str]:
    tags = []
    if (x == 0.0 and y == 0.0) or (x == 1.0 and y == 0.0):
        tags.append("coincident")
    if abs(dAC - dBC) <= tol:
        tags.append("bisector")
    if abs(dAC - 1.0) <= tol:
        tags.append("AC=AB")
    if abs(dBC - 1.0) <= tol:
        tags.append("BC=AB")
    if abs(dAC - dBC) <= tol and abs(dAC - 1.0) <= tol:
        tags.append("equilateral")
    return tags


def classified_jumps(xs, ys, values, dAC, dBC, jump_tol: float) -> dict:
    open_jumps = []
    tie_jumps = []
    dx = np.abs(np.diff(values, axis=1))
    dy = np.abs(np.diff(values, axis=0))
    for iy, ix in zip(*np.where(dx > jump_tol)):
        tags = set(tie_tags(xs[ix], ys[iy], dAC[iy, ix], dBC[iy, ix]))
        tags.update(tie_tags(xs[ix + 1], ys[iy], dAC[iy, ix + 1], dBC[iy, ix + 1]))
        row = {
            "axis": "x",
            "x0": float(xs[ix]), "y0": float(ys[iy]),
            "x1": float(xs[ix + 1]), "y1": float(ys[iy]),
            "v0": float(values[iy, ix]), "v1": float(values[iy, ix + 1]),
            "jump": float(dx[iy, ix]),
            "tags": sorted(tags) if tags else ["open"],
        }
        (tie_jumps if tags else open_jumps).append(row)
    for iy, ix in zip(*np.where(dy > jump_tol)):
        tags = set(tie_tags(xs[ix], ys[iy], dAC[iy, ix], dBC[iy, ix]))
        tags.update(tie_tags(xs[ix], ys[iy + 1], dAC[iy + 1, ix], dBC[iy + 1, ix]))
        row = {
            "axis": "y",
            "x0": float(xs[ix]), "y0": float(ys[iy]),
            "x1": float(xs[ix]), "y1": float(ys[iy + 1]),
            "v0": float(values[iy, ix]), "v1": float(values[iy + 1, ix]),
            "jump": float(dy[iy, ix]),
            "tags": sorted(tags) if tags else ["open"],
        }
        (tie_jumps if tags else open_jumps).append(row)
    return {"open": open_jumps, "tie": tie_jumps}


def isolated_partition_cells(partition: np.ndarray) -> list[tuple[int, int]]:
    ny, nx = partition.shape
    isolated = []
    for iy in range(ny):
        for ix in range(nx):
            here = partition[iy, ix]
            neigh = []
            if ix > 0:
                neigh.append(partition[iy, ix - 1])
            if ix + 1 < nx:
                neigh.append(partition[iy, ix + 1])
            if iy > 0:
                neigh.append(partition[iy - 1, ix])
            if iy + 1 < ny:
                neigh.append(partition[iy + 1, ix])
            if neigh and all(n != here for n in neigh):
                isolated.append((iy, ix))
    return isolated


def slice_records(points: list[tuple[float, float]]) -> list[dict]:
    rows = []
    for x, y in points:
        rec = fit_point(x, y)
        rows.append({
            "x": x,
            "y": y,
            "v0": rec["v0"],
            "v1": rec["v1"],
            "partition": rec["partition"],
            "labels": rec["labels"].tolist(),
            "pairs": rec["pairs"].tolist(),
            "dAC": rec["dAC"],
            "dBC": rec["dBC"],
        })
    return rows


def format_slice(title: str, rows: list[dict]) -> str:
    lines = [title, "-" * len(title)]
    for r in rows:
        lines.append(
            f"  ({r['x']:.6g}, {r['y']:.6g})  "
            f"v=({r['v0']:.6g}, {r['v1']:.6g})  "
            f"part={PART_NAMES[r['partition']]}  "
            f"labels={r['labels']}  "
            f"AC={r['dAC']:.6g} BC={r['dBC']:.6g}  "
            f"pairs={r['pairs']}"
        )
    lines.append("")
    return "\n".join(lines)


def continuity_report(grid: dict, jump_tol: float) -> str:
    xs, ys = grid["xs"], grid["ys"]
    v0, v1 = grid["v0"], grid["v1"]
    partition = grid["partition"]
    dx0, dy0 = neighbor_jumps(v0)
    dx1, dy1 = neighbor_jumps(v1)

    lines = []
    lines.append("Three-point topology continuity report")
    lines.append("=====================================")
    lines.append("")
    lines.append("Points: A=[0,0], B=[1,0], C=[x,y] with 0<=x<=7, 0<=y<=6.")
    lines.append("DRUHG defaults: max_ranking=2, limitL=1, limitH=2.")
    lines.append(f"Grid: {len(xs)} x-samples, {len(ys)} y-samples, "
                 f"dx={xs[1]-xs[0]:.6g}, dy={ys[1]-ys[0]:.6g}.")
    lines.append("")

    lines.append("Partition counts")
    lines.append("----------------")
    for code, name in PART_NAMES.items():
        count = int(np.sum(partition == code))
        if count:
            lines.append(f"  {name}: {count}")
    lines.append("")

    def jump_block(name, values, dx, dy):
        block = [f"{name} neighbor jumps", "-" * (len(name) + 15)]
        block.append(f"  max |dv| along x: {float(dx.max()):.6g}")
        block.append(f"  max |dv| along y: {float(dy.max()):.6g}")
        n_big_x = int(np.sum(dx > jump_tol))
        n_big_y = int(np.sum(dy > jump_tol))
        block.append(f"  jumps > {jump_tol:g} along x: {n_big_x}")
        block.append(f"  jumps > {jump_tol:g} along y: {n_big_y}")
        block.append("  largest jumps:")
        for row in top_jumps(xs, ys, values, dx, dy, n=10):
            block.append(
                f"    {row['axis']} ({row['x0']:.4g},{row['y0']:.4g})->"
                f"({row['x1']:.4g},{row['y1']:.4g})  "
                f"{row['v0']:.6g} -> {row['v1']:.6g}  jump={row['jump']:.6g}"
            )
        block.append("")
        return block

    lines.extend(jump_block("First-edge", v0, dx0, dy0))
    lines.extend(jump_block("Second-edge", v1, dx1, dy1))

    isolated = isolated_partition_cells(partition)
    lines.append("Isolated partition cells")
    lines.append("------------------------")
    lines.append(f"  count: {len(isolated)}")
    for iy, ix in isolated[:40]:
        lines.append(
            f"  ({xs[ix]:.4g}, {ys[iy]:.4g})  {PART_NAMES[int(partition[iy, ix])]}"
        )
    if len(isolated) > 40:
        lines.append(f"  ... {len(isolated) - 40} more")
    lines.append("")

    # Horizontal / vertical partition changes.
    part_dx = int(np.sum(partition[:, 1:] != partition[:, :-1]))
    part_dy = int(np.sum(partition[1:, :] != partition[:-1, :]))
    lines.append("Partition neighbor changes")
    lines.append("--------------------------")
    lines.append(f"  horizontal changes: {part_dx}")
    lines.append(f"  vertical changes: {part_dy}")
    lines.append("")

    h = float(np.sqrt(3.0) / 2.0)
    slices = []
    slices.append(format_slice(
        "Slice: perpendicular bisector x=0.5",
        slice_records([(0.5, y) for y in np.linspace(0.0, 2.0, 21)]),
    ))
    slices.append(format_slice(
        "Slice: just left of bisector x=0.49",
        slice_records([(0.49, y) for y in np.linspace(0.0, 2.0, 21)]),
    ))
    slices.append(format_slice(
        "Slice: just right of bisector x=0.51",
        slice_records([(0.51, y) for y in np.linspace(0.0, 2.0, 21)]),
    ))
    slices.append(format_slice(
        "Slice: baseline y=0",
        slice_records([(x, 0.0) for x in np.linspace(0.0, 3.0, 31)]),
    ))
    slices.append(format_slice(
        "Slice: far bisector y=6 around x=0.5",
        slice_records([(x, 6.0) for x in np.linspace(0.40, 0.60, 21)]),
    ))
    slices.append(format_slice(
        "Neighborhood of equilateral point [0.5, sqrt(3)/2]",
        slice_records([
            (0.5, h),
            (0.49, h), (0.51, h),
            (0.5, h - 0.01), (0.5, h + 0.01),
            (0.5, h - 0.05), (0.5, h + 0.05),
            (0.45, h), (0.55, h),
        ]),
    ))
    lines.append("Refined slices")
    lines.append("--------------")
    lines.extend(slices)

    dAC, dBC = grid["dAC"], grid["dBC"]
    v0_class = classified_jumps(xs, ys, v0, dAC, dBC, jump_tol)
    v1_class = classified_jumps(xs, ys, v1, dAC, dBC, jump_tol)
    max_edge = np.maximum(v0, v1)
    dxm, dym = neighbor_jumps(max_edge)

    d0, d1 = original_edge_distances(xs, ys, grid["pairs"])
    n0 = normalize_by_original(v0, d0)
    n1 = normalize_by_original(v1, d1)
    lines.append("Normalized edge values")
    lines.append("----------------------")
    lines.append("  Normalization: MST edge value / original Euclidean length of that pair.")
    lines.append(f"  first normalized min/median/max: "
                 f"{np.nanmin(n0):.6g} / {np.nanmedian(n0):.6g} / {np.nanmax(n0):.6g}")
    lines.append(f"  second normalized min/median/max: "
                 f"{np.nanmin(n1):.6g} / {np.nanmedian(n1):.6g} / {np.nanmax(n1):.6g}")
    lines.append(f"  coincident first-edge cells left undefined: {int(np.sum(~np.isfinite(n0)))}")
    lines.append("")

    lines.append("Jump classification")
    lines.append("-------------------")
    lines.append(f"  first-edge jumps > {jump_tol:g} on tie loci: {len(v0_class['tie'])}")
    lines.append(f"  first-edge jumps > {jump_tol:g} off tie loci: {len(v0_class['open'])}")
    lines.append(f"  second-edge jumps > {jump_tol:g} on tie loci: {len(v1_class['tie'])}")
    lines.append(f"  second-edge jumps > {jump_tol:g} off tie loci: {len(v1_class['open'])}")
    lines.append(f"  max(v0,v1) max neighbor jump: {max(float(dxm.max()), float(dym.max())):.6g}")
    if v0_class["tie"]:
        lines.append("  first-edge tie-locus examples:")
        for row in sorted(v0_class["tie"], key=lambda r: r["jump"], reverse=True)[:8]:
            lines.append(
                f"    {row['axis']} ({row['x0']:.4g},{row['y0']:.4g})->"
                f"({row['x1']:.4g},{row['y1']:.4g})  "
                f"{row['v0']:.6g} -> {row['v1']:.6g}  tags={row['tags']}"
            )
    if v0_class["open"]:
        lines.append("  first-edge open-set examples:")
        for row in v0_class["open"][:8]:
            lines.append(
                f"    {row['axis']} ({row['x0']:.4g},{row['y0']:.4g})->"
                f"({row['x1']:.4g},{row['y1']:.4g})  "
                f"{row['v0']:.6g} -> {row['v1']:.6g}"
            )
    lines.append("")

    isolated_notes = []
    for iy, ix in isolated:
        tags = tie_tags(float(xs[ix]), float(ys[iy]), float(dAC[iy, ix]), float(dBC[iy, ix]))
        isolated_notes.append((float(xs[ix]), float(ys[iy]), PART_NAMES[int(partition[iy, ix])], tags or ["open"]))

    lines.append("Verdict")
    lines.append("-------")
    open_value_breaks = bool(v0_class["open"] or v1_class["open"])
    open_label_breaks = any(note[3] == ["open"] for note in isolated_notes)
    if not open_value_breaks and not open_label_breaks:
        lines.append(
            "On this grid, second-edge values and max(v0,v1) vary continuously. "
            "Clustering forms contiguous regions with border lines."
        )
        lines.append(
            "The remaining breaks sit on measure-zero tie loci: coincidences at "
            "A and B, the perpendicular bisector inside the near field, the "
            "circles AC=AB and BC=AB, and the collinear tie at [2,0]."
        )
        if v0_class["tie"]:
            lines.append(
                f"  First-edge values jump across those tie loci "
                f"({len(v0_class['tie'])} neighbor pairs above {jump_tol:g})."
            )
        if isolated_notes:
            lines.append("  Isolated partition cells:")
            for x, y, name, tags in isolated_notes:
                lines.append(f"    ({x:.4g}, {y:.4g})  {name}  tags={tags}")
    else:
        lines.append("Edge values and/or clustering have open-set discontinuities.")
        if v0_class["open"] or v1_class["open"]:
            lines.append("  Neighbor jumps in edge values occur off the tie loci.")
        if open_label_breaks:
            lines.append("  Clustering has isolated partition cells off the tie loci.")
        lines.append("  Tie lines, coincidences, and the equilateral neighborhood "
                     "are listed in the slices above.")
    lines.append("")
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dx", type=float, default=0.02, help="grid spacing")
    p.add_argument("--jump-tol", type=float, default=0.25,
                   help="neighbor jump treated as a continuity break")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--report-only", action="store_true",
                   help="rebuild figures and the report from an existing grid.npz")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    grid_path = out / "grid.npz"
    if args.report_only:
        loaded = np.load(grid_path)
        grid = {key: loaded[key] for key in loaded.files}
        xs, ys = grid["xs"], grid["ys"]
        print(f"loaded grid {len(xs)} x {len(ys)} from {grid_path}", flush=True)
    else:
        xs = np.round(np.arange(0.0, 7.0 + args.dx * 0.5, args.dx), 10)
        ys = np.round(np.arange(0.0, 6.0 + args.dx * 0.5, args.dx), 10)
        print(f"sweeping {len(xs)} x {len(ys)} = {len(xs) * len(ys)} points", flush=True)

        grid = sweep_grid(xs, ys)
        save_npz(
            grid_path,
            xs=grid["xs"], ys=grid["ys"],
            v0=grid["v0"], v1=grid["v1"],
            partition=grid["partition"], labels=grid["labels"],
            pairs=grid["pairs"], coincident=grid["coincident"],
            dAC=grid["dAC"], dBC=grid["dBC"],
        )

    plot_value_map(xs, ys, grid["v0"], "First MST edge value", out / "edge_value_first.png")
    plot_value_map(xs, ys, grid["v1"], "Second MST edge value", out / "edge_value_second.png")
    plot_partition_map(xs, ys, grid["partition"], out / "clustering_partition.png")
    plot_combined(xs, ys, grid["v1"], grid["partition"], out / "edge_value_second_with_borders.png")

    d0, d1 = original_edge_distances(xs, ys, grid["pairs"])
    n0 = normalize_by_original(grid["v0"], d0)
    n1 = normalize_by_original(grid["v1"], d1)
    plot_normalized_maps(xs, ys, n0, n1, grid["partition"], out / "edge_value_normalized.png")

    report = continuity_report(grid, jump_tol=args.jump_tol)
    write_text(out / "continuity_report.txt", report)
    print(report)
    print(f"wrote figures and report under {out}")


if __name__ == "__main__":
    main()
