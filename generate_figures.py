"""Generate publication-quality 600 dpi vector PDF figures for Letter and Supplementary Material."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
CLEAN_ROOT = BASE_DIR.parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _shade_dos(ax, intervals: np.ndarray, alpha: float = 0.16) -> None:
    for idx, (a, b) in enumerate(intervals):
        ax.axvspan(a, b, color="#d95f02", alpha=alpha, lw=0, label="DoS" if idx == 0 else None)


def _uav_positions_12() -> np.ndarray:
    """Wide clustered coordinates filling a symmetric ~3.1:1 panel box for Mode-3 components."""
    coords = np.zeros((12, 2))
    # Cluster 1 (wide upper staggered zig-zag spanning [-2.55, 2.55])
    coords[0] = (-2.55,  0.58)  # 1
    coords[1] = (-1.53,  0.14)  # 2
    coords[2] = (-0.51,  0.58)  # 3
    coords[3] = ( 0.51,  0.14)  # 4
    coords[4] = ( 1.53,  0.58)  # 5
    coords[5] = ( 2.55,  0.14)  # 6
    # Cluster 2 (lower-right triangle)
    coords[6] = ( 2.72, -0.32)  # 7
    coords[7] = ( 1.88, -0.78)  # 8
    coords[8] = ( 0.88, -0.40)  # 9
    # Cluster 3 (lower-left triangle)
    coords[9]  = (-0.88, -0.40)  # 10
    coords[10] = (-1.88, -0.78)  # 11
    coords[11] = (-2.72, -0.32)  # 12
    return coords


def _uav_positions_20() -> np.ndarray:
    """Clustered coordinates matching 20-node Mode-3 components {1..10}, {11..15}, {16..20}."""
    coords = np.zeros((20, 2))
    # Cluster 1 (top staggered zig-zag strip, nodes 1..10)
    coords[0] = (-1.40,  0.86)  # 1
    coords[1] = (-1.05,  0.38)  # 2
    coords[2] = (-0.70,  0.86)  # 3
    coords[3] = (-0.35,  0.38)  # 4
    coords[4] = ( 0.00,  0.86)  # 5
    coords[5] = ( 0.35,  0.38)  # 6
    coords[6] = ( 0.70,  0.86)  # 7
    coords[7] = ( 1.05,  0.38)  # 8
    coords[8] = ( 1.40,  0.86)  # 9
    coords[9] = ( 1.40,  0.24)  # 10
    # Cluster 2 (lower-right staggered strip, nodes 11..15)
    coords[10] = ( 1.42, -0.30)  # 11
    coords[11] = ( 1.00, -0.46)  # 12
    coords[12] = ( 1.24, -0.86)  # 13
    coords[13] = ( 0.72, -0.96)  # 14
    coords[14] = ( 0.36, -0.60)  # 15
    # Cluster 3 (lower-left staggered strip, nodes 16..20)
    coords[15] = (-0.36, -0.60)  # 16
    coords[16] = (-0.72, -0.96)  # 17
    coords[17] = (-1.24, -0.86)  # 18
    coords[18] = (-1.00, -0.46)  # 19
    coords[19] = (-1.42, -0.30)  # 20
    return coords


def _edge_curve(p0: np.ndarray, p1: np.ndarray, bend: float = 0.0, t_x: float = 0.5):
    """Return curve coordinates (xs, ys) and mark location (mx, my) on a quadratic Bezier arc."""
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    perp = np.array([-d[1], d[0]])
    ctrl = mid + bend * perp
    ts = np.linspace(0.0, 1.0, 29)
    pts = ((1.0 - ts) ** 2)[:, None] * p0 + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl + (ts ** 2)[:, None] * p1
    mx = ((1.0 - t_x) ** 2) * p0[0] + 2.0 * (1.0 - t_x) * t_x * ctrl[0] + (t_x ** 2) * p1[0]
    my = ((1.0 - t_x) ** 2) * p0[1] + 2.0 * (1.0 - t_x) * t_x * ctrl[1] + (t_x ** 2) * p1[1]
    return pts[:, 0], pts[:, 1], float(mx), float(my)


def _draw_dos_x(ax, x: float, y: float, half: float = 0.052, lw: float = 1.55) -> None:
    """Draw a bold dark-red 'X' blocking mark matching original Draw.io style."""
    ax.plot([x - half, x + half], [y - half, y + half], color="#B00000", lw=lw, solid_capstyle="round", zorder=6)
    ax.plot([x - half, x + half], [y + half, y - half], color="#B00000", lw=lw, solid_capstyle="round", zorder=6)


def _draw_uav_node(ax, x: float, y: float, r: float, label: str, badge_fs: float = 4.9) -> None:
    """Draw dashed circle + black UAV silhouette + red numbered badge (matching original structure.png)."""
    circ = Circle((x, y), r, facecolor="white", edgecolor="#181818", lw=0.85, linestyle=(0, (2.4, 1.6)), zorder=7)
    ax.add_patch(circ)

    # Swept-wing UAV silhouette normalized inside radius r (nose pointing +y)
    uav_poly = np.array([
        [ 0.00,  0.56],
        [ 0.08,  0.34],
        [ 0.08,  0.14],
        [ 0.56, -0.14],
        [ 0.56, -0.24],
        [ 0.08, -0.08],
        [ 0.07, -0.34],
        [ 0.23, -0.47],
        [ 0.23, -0.54],
        [ 0.00, -0.44],
        [-0.23, -0.54],
        [-0.23, -0.47],
        [-0.07, -0.34],
        [-0.08, -0.08],
        [-0.56, -0.24],
        [-0.56, -0.14],
        [-0.08,  0.14],
        [-0.08,  0.34],
    ]) * r * 1.05
    uav_poly[:, 0] += x
    uav_poly[:, 1] += y
    ax.add_patch(Polygon(uav_poly, closed=True, facecolor="#111111", edgecolor="#111111", lw=0.2, zorder=8))

    # Red numbered badge at top-left of dashed ring
    bx, by = x - 0.68 * r, y + 0.68 * r
    br = 0.36 * r
    ax.add_patch(Circle((bx, by), br, facecolor="#CC0000", edgecolor="white", lw=0.35, zorder=9))
    ax.text(bx, by - 0.01 * r, label, color="white", fontsize=badge_fs, fontweight="bold",
            ha="center", va="center", zorder=10)


def make_letter_fig1(data: np.lib.npyio.NpzFile, summary: dict) -> Path:
    """Create the single 2x2 symmetric multipanel figure for the SCIS Letter."""
    fig = plt.figure(figsize=(18.4 / 2.54, 6.50 / 2.54), dpi=600)
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.0, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.34, hspace=0.52, left=0.072, right=0.986, top=0.985, bottom=0.158
    )

    # --- Panel (a): 12-Node Switching Topology (Symmetric Width Matching Panel b/c/d) ---
    ax_a = fig.add_subplot(gs[0, 0])
    adj0 = data["adj12_0"]
    adj3 = data["adj12_3"]
    N = adj0.shape[0]
    coords = _uav_positions_12()

    # Subtle shaded cluster enclosures filling the panel cleanly left-to-right
    cluster_boxes = [
        ((-3.02, -0.08), 6.04, 0.88, "Cluster 1 (1–6)"),
        (( 0.52, -0.96), 2.54, 0.78, "Cluster 2 (7–9)"),
        ((-3.06, -0.96), 2.54, 0.78, "Cluster 3 (10–12)"),
    ]
    for (bx, by), bw, bh, cname in cluster_boxes:
        box = FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.09",
            facecolor="#f2f7fd", edgecolor="#9ab8db", lw=0.75, ls=":", zorder=1
        )
        ax_a.add_patch(box)

    # Custom edge bends (only where needed to avoid crossing unrelated nodes/edges)
    bends_12 = {
        (0, 6):  -0.08,  # (1, 7) curves gently through open middle gap
        (0, 10): -0.34,  # (1, 11) swings cleanly left outside node 12
        (4, 6):   0.38,  # (5, 7) swings cleanly right outside node 6
        (5, 7):  -0.16,  # (6, 8) curves cleanly left of node 7
        (7, 9):   0.14,  # (8, 10) bows downward below (9, 10)
        (8, 10):  0.14,  # (9, 11) bows cleanly downward below node 10
    }
    tx_12 = {(0, 6): 0.68, (0, 10): 0.24, (0, 11): 0.62, (3, 9): 0.56, (4, 6): 0.76, (5, 7): 0.64, (7, 9): 0.44, (8, 10): 0.56}

    for i in range(N):
        for j in range(i + 1, N):
            if adj0[i, j] > 0:
                bend = bends_12.get((i, j), 0.0)
                t_x = tx_12.get((i, j), 0.50)
                ex, ey, mx, my = _edge_curve(coords[i], coords[j], bend=bend, t_x=t_x)
                if adj3[i, j] > 0:
                    ax_a.plot(ex, ey, color="#0066CC", lw=1.45, alpha=0.92, zorder=3)
                else:
                    ax_a.plot(ex, ey, color="#7aa6d6", ls="--", lw=1.05, alpha=0.82, zorder=3)
                    _draw_dos_x(ax_a, mx, my, half=0.064, lw=1.75)

    for i in range(N):
        _draw_uav_node(ax_a, coords[i, 0], coords[i, 1], r=0.215, label=str(i + 1), badge_fs=5.2)

    ax_a.set_xlim(-3.22, 3.22)
    ax_a.set_ylim(-1.02, 1.08)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.axis("off")
    handles_a = [
        Line2D([0], [0], color="#0066CC", lw=1.5, label="Healthy link"),
        Line2D([0], [0], color="#7aa6d6", ls="--", lw=1.1, marker="x", mec="#B00000", mew=1.6, ms=5.5, label="DoS cut link"),
    ]
    ax_a.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.5, 1.03),
                frameon=True, framealpha=0.95, ncol=2, borderpad=0.22, fontsize=6.4)

    # --- Panel (b): Global Synchronization Error Across 5 Baselines ---
    ax_b = fig.add_subplot(gs[0, 1])
    t12 = data["t12"]
    _shade_dos(ax_b, data["dos12_intervals"], alpha=0.14)
    ax_b.semilogy(t12, np.maximum(data["E12_prop"], 1e-6), color="#1f77b4", lw=1.6, label="Proposed")
    ax_b.semilogy(t12, np.maximum(data["E12_nom"], 1e-6), color="#111111", ls="-.", lw=1.2, label="Nominal LQR")
    ax_b.semilogy(t12, np.maximum(data["E12_lmi"], 1e-6), color="#2ca02c", ls=":", lw=1.35, label="Switched LMI")
    ax_b.semilogy(t12, np.maximum(data["E12_mix"], 1e-6), color="#d62728", ls="--", lw=1.2, label="Mixed training")
    ax_b.semilogy(t12, np.maximum(data["E12_ung"], 1e-6), color="#9467bd", ls="-", lw=1.0, alpha=0.85, label="Unguarded OLS")
    ax_b.set_xlim(0, t12[-1])
    ax_b.set_ylim(6e-4, 1e3)
    ax_b.set_xlabel("Time (s)", labelpad=2)
    ax_b.set_ylabel(r"$\|E(t)\|_2$")
    ax_b.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)
    ax_b.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.9,
                borderpad=0.18, labelspacing=0.22, columnspacing=1.0, fontsize=6.0)

    # --- Panel (c): PE Rank-Guard Ablation & Bellman Convergence ---
    ax_c = fig.add_subplot(gs[1, 0])
    cp = data["ab_checkpoints"]
    g_dK = np.maximum(data["ab_guarded_dK"], 1e-5)
    u_dK = np.maximum(data["ab_unguarded_dK"], 1e-5)
    act = data["ab_guarded_active"]

    ax_c.semilogy(cp, u_dK, color="#d62728", marker="s", ms=3, ls="--", lw=1.2, label=r"Unguarded $\Delta K^q$")
    ax_c.semilogy(cp, g_dK, color="#1f77b4", marker="o", ms=3, lw=1.5, label=r"Rank-guarded $\Delta K^q$")
    # Highlight guard-frozen checkpoints
    for idx_c in range(len(cp)):
        if act[idx_c]:
            ax_c.axvspan(cp[idx_c] - 0.22, cp[idx_c] + 0.22, color="#cccccc", alpha=0.35, lw=0,
                         label="Guard frozen" if idx_c == int(np.where(act)[0][0]) else None)

    ax_c.set_xlim(0.2, cp[-1] + 0.2)
    ax_c.set_xlabel("Learning Horizon Checkpoint (s)", labelpad=2)
    ax_c.set_ylabel(r"Gain Jump $\|\Delta K^q\|_F$")
    ax_c.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.9, borderpad=0.15, fontsize=6.1)

    # Inset showing Bellman residual convergence
    ax_ins = ax_c.inset_axes([0.55, 0.27, 0.41, 0.30])
    be_hist = np.maximum(data["be_hist12"], 1e-22)
    ax_ins.semilogy(np.arange(1, len(be_hist) + 1), be_hist, color="#1f77b4", marker="o", ms=2.2, lw=1.0)
    ax_ins.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, numticks=3))
    ax_ins.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_ins.set_xlabel("Iter $q$", fontsize=5.8, labelpad=0.5)
    ax_ins.set_ylabel(r"$r_{\mathrm{BE}}$", fontsize=5.8, labelpad=1)
    ax_ins.tick_params(labelsize=5.5, pad=1)
    ax_ins.grid(True, ls=":", lw=0.3, alpha=0.6)

    # --- Panel (d): 20-Seed Monte Carlo Across tau0 + 12/20 Scaling (no gray background lines) ---
    ax_d = fig.add_subplot(gs[1, 1])
    tau_vals = [0.2, 0.4, 0.6, 0.7]
    box_data = [
        np.maximum(data["tau02_err"], 1e-6),
        np.maximum(data["tau04_err"], 1e-6),
        np.maximum(data["tau06_err"], 1e-6),
        np.maximum(data["tau07_err"], 1e-6),
    ]
    bp = ax_d.boxplot(box_data, positions=np.arange(len(tau_vals)), widths=0.45, patch_artist=True,
                      medianprops=dict(color="#111111", lw=1.1), flierprops=dict(marker=".", ms=3))
    for patch in bp["boxes"]:
        patch.set_facecolor("#a6cee3")
        patch.set_edgecolor("#1f78b4")
        patch.set_linewidth(0.8)

    ax_d.set_yscale("log")
    ax_d.set_ylim(4e-3, 1.8e1)
    ax_d.set_xticks(np.arange(len(tau_vals)))
    ax_d.set_xticklabels([r"$\tau_0=0.2$", r"$\tau_0=0.4$", r"$\tau_0=0.6$", r"$\tau_0=0.7$"])
    ax_d.set_ylabel(r"Final $\|E(T)\|_2$ (20 seeds)")

    t12_ms = np.mean(data["n12_time_ms"])
    t20_ms = np.mean(data["n20_time_ms"])
    e12_m = np.mean(data["n12_final_err"])
    e20_m = np.mean(data["n20_final_err"])
    ax_d.text(
        0.03, 0.96,
        f"N=12: {t12_ms:.2f} ms/iter, E={e12_m:.2e}\nN=20: {t20_ms:.2f} ms/iter, E={e20_m:.2e}",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    )

    # Align subfigure labels (a), (b), (c), (d) centered directly BELOW each panel
    fig.canvas.draw()
    pos_a, pos_b = ax_a.get_position(), ax_b.get_position()
    pos_c, pos_d = ax_c.get_position(), ax_d.get_position()
    y_row1 = pos_b.y0 - 0.115
    y_row2 = pos_c.y0 - 0.108
    fig.text(0.5 * (pos_a.x0 + pos_a.x1), y_row1, "(a)", ha="center", va="top", fontsize=8.5)
    fig.text(0.5 * (pos_b.x0 + pos_b.x1), y_row1, "(b)", ha="center", va="top", fontsize=8.5)
    fig.text(0.5 * (pos_c.x0 + pos_c.x1), y_row2, "(c)", ha="center", va="top", fontsize=8.5)
    fig.text(0.5 * (pos_d.x0 + pos_d.x1), y_row2, "(d)", ha="center", va="top", fontsize=8.5)

    out_path = FIG_DIR / "fig1.pdf"
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    shutil.copy2(out_path, CLEAN_ROOT / "Letter_EN" / "fig1.pdf")
    shutil.copy2(out_path, CLEAN_ROOT / "Letter_CN" / "fig1.pdf")
    shutil.copy2(out_path, CLEAN_ROOT / "Full_Manuscript_CN" / "fig1.pdf")
    return out_path


def _draw_graph(ax, adj: np.ndarray, title: str, ref_adj: np.ndarray | None = None, draw_x: bool = True) -> None:
    """Draw 20-node clustered UAV topology in the original Draw.io dashed-circle + aircraft style."""
    N = adj.shape[0]
    coords = _uav_positions_20() if N == 20 else _uav_positions_12()

    # Subtle cluster outlines matching Mode-3 partition {1..10}, {11..15}, {16..20}
    if N == 20:
        for (bx, by), bw, bh in [((-1.62, 0.04), 3.24, 1.04), ((0.16, -1.16), 1.48, 1.04), ((-1.64, -1.16), 1.48, 1.04)]:
            ax.add_patch(FancyBboxPatch(
                (bx, by), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.09",
                facecolor="#f5f9fe", edgecolor="#b2cbe6", lw=0.55, ls=":", zorder=1
            ))

    bends_20 = {
        (0, 10):  0.14,  # (1, 11) diagonal chord
        (5, 15):  0.12,  # (6, 16) diagonal chord
        (0, 18): -0.24,  # (1, 19) swings cleanly left outside node 20
        (9, 11): -0.24,  # (10, 12) swings cleanly inner-left away from node 11
        (12, 14): -0.22, # (13, 15) bows downward away from node 14
        (13, 15):  0.20, # (14, 16) bows downward across bottom gap
        (14, 16): -0.20, # (15, 17) bows downward symmetrically
        (15, 17): -0.22, # (16, 18) bows cleanly away from node 17
    }

    for i in range(N):
        for j in range(i + 1, N):
            bend = bends_20.get((i, j), 0.0) if N == 20 else 0.0
            if adj[i, j] > 0:
                ex, ey, _, _ = _edge_curve(coords[i], coords[j], bend=bend)
                if adj[i, j] >= 0.99:
                    ax.plot(ex, ey, color="#0066CC", lw=1.05, alpha=0.90, zorder=3)
                else:
                    ax.plot(ex, ey, color="#E67E22", lw=0.95, ls="--", alpha=0.92, zorder=3)
            elif ref_adj is not None and ref_adj[i, j] > 0:
                ex, ey, mx, my = _edge_curve(coords[i], coords[j], bend=bend)
                ax.plot(ex, ey, color="#9ab8db", lw=0.70, ls="--", alpha=0.65, zorder=2)
                if draw_x:
                    _draw_dos_x(ax, mx, my, half=0.038, lw=1.10)

    r_node = 0.145 if N == 20 else 0.165
    for i in range(N):
        _draw_uav_node(ax, coords[i, 0], coords[i, 1], r=r_node, label=str(i + 1), badge_fs=3.6 if N == 20 else 4.6)

    ax.set_xlim(-1.72, 1.72)
    ax.set_ylim(-1.24, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7.8, pad=3)


def make_supp_figures(data: np.lib.npyio.NpzFile, summary: dict) -> None:
    """Create Figs. F1-F4 for Supplementary Material."""
    # --- Fig. F1: 20-node Normal & 4 DoS Attack Topologies (2x3 clustered UAV style) ---
    fig1, axes = plt.subplots(2, 3, figsize=(16.8 / 2.54, 9.2 / 2.54), dpi=600)
    adj0 = data["adj20_0"]
    _draw_graph(axes[0, 0], adj0, "(a) Normal Mode 0 (42 links, 1 comp.)")
    _draw_graph(axes[0, 1], data["adj20_1"], "(b) Mode 1: Weight Drop (w=0.25/0.40)", adj0)
    _draw_graph(axes[0, 2], data["adj20_2"], "(c) Mode 2: Edge Loss (22 links, conn.)", adj0, draw_x=True)
    _draw_graph(axes[1, 0], data["adj20_3"], "(d) Mode 3: Partition (31 links, 3 comps.)", adj0, draw_x=True)
    _draw_graph(axes[1, 1], data["adj20_4"], "(e) Mode 4: Full Isolation (0 links)", adj0, draw_x=True)

    # Panel (f): Clean visual legend & topology specification box
    ax_leg = axes[1, 2]
    ax_leg.axis("off")
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.set_title("(f) Topology Symbols & Mode Summary", fontsize=7.8, pad=3)
    ax_leg.add_patch(FancyBboxPatch((0.03, 0.03), 0.94, 0.92, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="#fafafa", edgecolor="#cccccc", lw=0.8))
    leg_handles = [
        Line2D([0], [0], color="#0066CC", lw=1.4, label=r"Healthy link ($w_{ij}=1.0$)"),
        Line2D([0], [0], color="#E67E22", lw=1.2, ls="--", label=r"Degraded link ($w_{ij}\in\{0.25,0.40\}$)"),
        Line2D([0], [0], color="#9ab8db", lw=0.9, ls="--", marker="x", mec="#B00000", mew=1.4, ms=5.2,
               label="DoS-blocked link (cut edge)"),
    ]
    ax_leg.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.93),
                  frameon=False, fontsize=6.6, handlelength=2.2, labelspacing=0.60)
    ax_leg.text(0.08, 0.47,
                "Cluster Partition under Mode 3:\n"
                "  • Cluster 1: UAVs {1–10}\n"
                "  • Cluster 2: UAVs {11–15}\n"
                "  • Cluster 3: UAVs {16–20}\n"
                "Nominal & DoS attacks retain $N=20$\n"
                "with orthogonal $T_{hg}$ decomposition.",
                va="top", ha="left", fontsize=6.2, linespacing=1.32, color="#222222")

    fig1.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.02, wspace=0.05, hspace=0.14)
    fig1.savefig(FIG_DIR / "fig_F1.pdf", dpi=600)
    plt.close(fig1)

    # --- Fig. F2: 12-Agent Component-Wise Synchronization Errors (n=4, e_i = x_i - s) ---
    fig2, axes2 = plt.subplots(2, 2, figsize=(16.5 / 2.54, 8.6 / 2.54), dpi=600, sharex=True)
    t12 = data["t12"]
    e12 = data["e12"]
    labels = [r"$e_{i,1}$", r"$e_{i,2}$", r"$e_{i,3}$", r"$e_{i,4}$"]
    for comp in range(4):
        ax = axes2[comp // 2, comp % 2]
        _shade_dos(ax, data["dos12_intervals"], alpha=0.14)
        for i in range(e12.shape[1]):
            ax.plot(t12, e12[:, i, comp], lw=0.85, alpha=0.85)
        ax.set_ylabel(labels[comp])
        ax.grid(True, ls=":", lw=0.4, alpha=0.5)
        if comp >= 2:
            ax.set_xlabel("Time (s)")
    fig2.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.10, wspace=0.22, hspace=0.16)
    fig2.savefig(FIG_DIR / "fig_F2.pdf", dpi=600)
    plt.close(fig2)

    # --- Fig. F3: 20-Node Scalability Trajectory & Runtime Comparison ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16.5 / 2.54, 5.2 / 2.54), dpi=600)
    _shade_dos(ax3a, data["dos20_intervals"], alpha=0.15)
    ax3a.semilogy(data["t20"], np.maximum(data["E20_prop"], 1e-6), color="#1f77b4", lw=1.5, label="Proposed (N=20)")
    ax3a.set_xlabel("Time (s)")
    ax3a.set_ylabel(r"Global Error $\|E(t)\|_2$")
    ax3a.set_title("(a) 20-Node Network Synchronization Under DoS")
    ax3a.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)
    ax3a.legend(loc="upper right")

    cats = ["Proposed\n(N=12)", "Proposed\n(N=20)", "Mixed\n(N=12)", "Nominal LQR\n(N=12)"]
    means = [
        summary["n12"]["proposed"]["time_ms"]["mean"],
        summary["n20"]["proposed"]["time_ms"]["mean"],
        summary["n12"]["mixed"]["time_ms"]["mean"],
        summary["n12"]["nominal_lqr"]["time_ms"]["mean"],
    ]
    stds = [
        summary["n12"]["proposed"]["time_ms"]["std"],
        summary["n20"]["proposed"]["time_ms"]["std"],
        summary["n12"]["mixed"]["time_ms"]["std"],
        summary["n12"]["nominal_lqr"]["time_ms"]["std"],
    ]
    bars = ax3b.bar(cats, means, yerr=stds, capsize=3, color=["#1f77b4", "#2ca02c", "#d62728", "#7f7f7f"], width=0.55)
    ax3b.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.18)
    ax3b.set_ylabel("Per-Update Time (ms)")
    ax3b.set_title("(b) Computational Cost Scaling (20 Seeds)")
    ax3b.grid(True, axis="y", ls=":", lw=0.4, alpha=0.5)
    for b, m_val, s_val in zip(bars, means, stds):
        ax3b.text(b.get_x() + b.get_width() / 2, m_val + s_val + 0.6, f"{m_val:.2f}", ha="center", va="bottom", fontsize=6.5)
    fig3.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.16, wspace=0.25)
    fig3.savefig(FIG_DIR / "fig_F3.pdf", dpi=600)
    plt.close(fig3)

    # --- Fig. F4: Hyperparameter Sensitivity (Q x R, K0, gamma x Delta_t) ---
    sens = summary["sensitivity"]
    qr = sens["qr_grid"]
    q_vals = [0.1, 1.0, 10.0]
    r_vals = [1.0, 10.0, 100.0]
    mat_err = np.zeros((3, 3))
    for item in qr:
        i = q_vals.index(item["q_scale"])
        j = r_vals.index(item["r_scale"])
        mat_err[i, j] = np.log10(max(item["final_error"], 1e-8))

    fig4, (ax4a, ax4b, ax4c) = plt.subplots(1, 3, figsize=(17.6 / 2.54, 5.0 / 2.54), dpi=600)
    im1 = ax4a.imshow(mat_err, cmap="viridis_r", aspect="auto")
    ax4a.set_xticks(range(3))
    ax4a.set_xticklabels(["I", "10I", "100I"])
    ax4a.set_yticks(range(3))
    ax4a.set_yticklabels(["0.1I", "I", "10I"])
    ax4a.set_xlabel("R")
    ax4a.set_ylabel("Q")
    ax4a.set_title(r"(a) $\log_{10}\|E(T)\|_2$ ($Q \times R$)")
    for i in range(3):
        for j in range(3):
            ax4a.text(j, i, f"{mat_err[i, j]:.2f}", ha="center", va="center", color="white", fontsize=6.5)
    fig4.colorbar(im1, ax=ax4a, fraction=0.046, pad=0.04)

    k0s = sens["k0_sens"]
    pcts = [f"{int(round(x['pct']*100)):+d}%" for x in k0s]
    k_errs = [x["final_error"] for x in k0s]
    ax4b.bar(pcts, k_errs, color="#1f77b4", width=0.52)
    ax4b.set_ylim(0, max(k_errs) * 1.28)
    ax4b.set_xlabel(r"$K^0$ Perturbation")
    ax4b.set_ylabel(r"Final $\|E(T)\|_2$")
    ax4b.set_title(r"(b) Sensitivity to $K^0$")
    ax4b.grid(True, axis="y", ls=":", lw=0.4, alpha=0.5)
    for idx_b, val_b in enumerate(k_errs):
        ax4b.text(idx_b, val_b + 0.001, f"{val_b:.4f}", ha="center", va="bottom", fontsize=5.5)

    gts = sens["gt_sens"]
    g_vals = [0.05, 0.1, 0.2]
    dt_vals = [0.01, 0.02, 0.05]
    mat_rho = np.zeros((3, 3))
    for item in gts:
        i = g_vals.index(item["gamma"])
        j = dt_vals.index(item["delta_t"])
        mat_rho[i, j] = np.log10(max(item["rho_M"], 1e-12))
    im2 = ax4c.imshow(mat_rho, cmap="plasma", aspect="auto")
    ax4c.set_xticks(range(3))
    ax4c.set_xticklabels(["0.01", "0.02", "0.05"])
    ax4c.set_yticks(range(3))
    ax4c.set_yticklabels(["0.05", "0.1", "0.2"])
    ax4c.set_xlabel(r"$\Delta t$ (s)")
    ax4c.set_ylabel(r"$\gamma$")
    ax4c.set_title(r"(c) $\log_{10}\rho_M$ ($\gamma \times \Delta t$)")
    for i in range(3):
        for j in range(3):
            ax4c.text(j, i, f"{mat_rho[i, j]:.2f}", ha="center", va="center", color="white", fontsize=6.5)
    fig4.colorbar(im2, ax=ax4c, fraction=0.046, pad=0.04)

    fig4.subplots_adjust(left=0.06, right=0.94, top=0.86, bottom=0.18, wspace=0.55)
    fig4.savefig(FIG_DIR / "fig_F4.pdf", dpi=600)
    plt.close(fig4)

    for fname in ["fig_F1.pdf", "fig_F2.pdf", "fig_F3.pdf", "fig_F4.pdf"]:
        shutil.copy2(FIG_DIR / fname, CLEAN_ROOT / "Supplement_EN" / fname)
        shutil.copy2(FIG_DIR / fname, CLEAN_ROOT / "Supplement_CN" / fname)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(RESULTS_DIR / "plot_data.npz")
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    make_letter_fig1(data, summary)
    make_supp_figures(data, summary)
    print("Generated all vector PDF figures successfully.")


if __name__ == "__main__":
    main()
