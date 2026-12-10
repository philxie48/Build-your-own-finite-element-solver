"""Run every solver and regenerate the website figures and data.

    python -m solvers.run_all        (from the repository root)

Outputs
  docs/assets/img/solvers/*.png, *.gif
  docs/assets/data/convergence.json
"""

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch, ConnectionPatch

from . import benchmark as bm
from . import fdm, fvm, fem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "solvers")
DATA = os.path.join(ROOT, "docs", "assets", "data")

C_FDM, C_FVM, C_FEM = "#138a8a", "#c4532f", "#4652c9"
CMAP, ERR_CMAP = "viridis", "inferno"
DPI = 130

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False,
})


def out(name):
    return os.path.join(IMG, name)


def save(fig, name):
    fig.savefig(out(name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Solve the benchmark with the three methods
# ---------------------------------------------------------------------------

def solve_all(N):
    """Run FDM, FVM and FEM on the benchmark at resolution N (h = 1/N)."""
    X, Y, U, A = fdm.solve_poisson(N)
    XC, YC, V, xe, B = fvm.solve_poisson(N)
    nodes, tris, u, K = fem.solve_poisson(N)
    return {
        "fdm": dict(X=X, Y=Y, U=U, A=A,
                    err=bm.evaluate(U, X, Y, fdm.node_weights(N))),
        "fvm": dict(X=XC, Y=YC, U=V, xe=xe, A=B,
                    err=bm.evaluate(V, XC, YC, fvm.cell_weights(N))),
        "fem": dict(nodes=nodes, tris=tris, U=u, A=K,
                    err=bm.evaluate(u, nodes[:, 0], nodes[:, 1],
                                    fem.lumped_weights(nodes, tris))),
    }


def square_axes(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("x")


def three_panel_fields(res, N, name, error=False):
    """compare_solutions.png / compare_errors.png in each method's own representation."""
    d1, d2, d3 = res["fdm"], res["fvm"], res["fem"]
    if error:
        f1 = np.abs(d1["U"] - bm.exact(d1["X"], d1["Y"]))
        f2 = np.abs(d2["U"] - bm.exact(d2["X"], d2["Y"]))
        f3 = np.abs(d3["U"] - bm.exact(d3["nodes"][:, 0], d3["nodes"][:, 1]))
        vmin, vmax, cmap = 0.0, max(f1.max(), f2.max(), f3.max()), ERR_CMAP
        label = "$|u_h - u|$"
    else:
        f1, f2, f3 = d1["U"], d2["U"], d3["U"]
        vmin, vmax, cmap, label = 0.0, 1.0, CMAP, "$u_h$"

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)
    x = d1["X"][:, 0]
    # FDM: values live on grid NODES
    ax = axes[0]
    for xv in x:
        ax.axhline(xv, color="0.85", lw=0.5, zorder=0); ax.axvline(xv, color="0.85", lw=0.5, zorder=0)
    ax.scatter(d1["X"].ravel(), d1["Y"].ravel(), c=f1.ravel(), s=14, cmap=cmap,
               vmin=vmin, vmax=vmax, edgecolors="none", zorder=2)
    ax.set_title("FDM — nodes", color=C_FDM, fontweight="bold")
    # FVM: one constant value per CELL
    ax = axes[1]
    xe = d2["xe"]
    ax.pcolormesh(xe, xe, f2.T, cmap=cmap, vmin=vmin, vmax=vmax,
                  edgecolors="white", linewidth=0.3)
    ax.set_title("FVM — cells", color=C_FVM, fontweight="bold")
    # FEM: linear field on triangular ELEMENTS, mesh edges drawn
    ax = axes[2]
    tri = mtri.Triangulation(d3["nodes"][:, 0], d3["nodes"][:, 1], d3["tris"])
    pc = ax.tripcolor(tri, f3, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.triplot(tri, color="white", lw=0.35, alpha=0.8)
    ax.set_title("FEM — elements", color=C_FEM, fontweight="bold")
    for ax in axes:
        square_axes(ax)
    axes[0].set_ylabel("y")
    cb = fig.colorbar(pc, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label(label)
    if error:
        cb.formatter.set_powerlimits((-2, 2)); cb.update_ticks()
    save(fig, name)


def fig_convergence(Ns, errs):
    h = 1.0 / np.array(Ns, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    style = {"fdm": (C_FDM, "o", "FDM (5-point stencil)"),
             "fvm": (C_FVM, "s", "FVM (two-point flux)"),
             "fem": (C_FEM, "^", "FEM (P1 triangles)")}
    for k, (c, m, lab) in style.items():
        rate = bm.convergence_rate(h, errs[k])
        ms = 9 if k == "fdm" else 6     # FDM and FVM coincide: draw FDM bigger
        ax.loglog(h, errs[k], marker=m, color=c, ms=ms, lw=1.6,
                  mfc="white" if k == "fdm" else c, mew=1.5,
                  label=f"{lab}, rate {rate:.2f}")
    # slope-2 reference triangle
    x0, x1 = h[-1] * 1.6, h[-1] * 1.6 * 4
    y0 = min(min(v) for v in errs.values()) * 0.35
    y1 = y0 * (x1 / x0) ** 2
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color="0.3", lw=1)
    ax.text(x1 * 1.08, np.sqrt(y0 * y1), "2", va="center", color="0.2")
    ax.text(np.sqrt(x0 * x1), y0 * 0.88, "1", ha="center", va="top", color="0.2")
    ax.set_xlabel("mesh size h")
    ax.set_ylabel("discrete L2 error  $\\|u_h - u\\|$")
    ax.set_title("Grid convergence on  −∇²u = f,  u = sin(πx) sin(πy)")
    ax.grid(True, which="both", color="0.92", lw=0.6)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "convergence.png")


def fig_sparsity(N=6):
    _, _, _, A = fdm.solve_poisson(N)
    *_, B = fvm.solve_poisson(N)
    _, _, _, K = fem.solve_poisson(N, perturb=0.4, seed=3)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    for ax, M, c, lab in zip(axes, (A, B, K), (C_FDM, C_FVM, C_FEM),
                             ("FDM", "FVM", "FEM (perturbed mesh)")):
        ax.spy(M, markersize=2.6, color=c)
        n = M.shape[0]
        ax.set_title(f"{lab}\n{n}×{n}, {M.nnz} nonzeros", color=c, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("0.7")
    save(fig, "sparsity.png")


# ---------------------------------------------------------------------------
# Method diagrams
# ---------------------------------------------------------------------------

def fig_fdm_stencil():
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    n = 5
    for k in range(n):
        ax.plot([0, n - 1], [k, k], color="0.82", lw=1, zorder=0)
        ax.plot([k, k], [0, n - 1], color="0.82", lw=1, zorder=0)
    X, Y = np.meshgrid(range(n), range(n))
    ax.scatter(X, Y, s=22, color="0.65", zorder=1)
    c = (2, 2)
    nbrs = {(1, 2): "(i−1, j)", (3, 2): "(i+1, j)", (2, 1): "(i, j−1)", (2, 3): "(i, j+1)"}
    for (i, j) in nbrs:
        ax.plot([c[0], i], [c[1], j], color=C_FDM, lw=3, zorder=2)
    ax.scatter(*c, s=900, color=C_FDM, zorder=3)
    ax.text(*c, "4", color="white", ha="center", va="center", fontsize=15, fontweight="bold", zorder=4)
    box = dict(fc="white", ec="none", pad=0.6)
    for (i, j), lab in nbrs.items():
        ax.scatter(i, j, s=650, color="white", edgecolors=C_FDM, linewidths=2.5, zorder=3)
        ax.text(i, j, "−1", color=C_FDM, ha="center", va="center", fontsize=13, fontweight="bold", zorder=4)
        if j == c[1]:     # left / right neighbour: label above the node
            ax.text(i, j + 0.36, lab, ha="center", va="bottom", fontsize=9, color="0.25", bbox=box, zorder=5)
        else:             # top / bottom neighbour: label to the right
            ax.text(i + 0.33, j, lab, ha="left", va="center", fontsize=9, color="0.25", bbox=box, zorder=5)
    ax.text(c[0] + 0.3, c[1] - 0.3, "(i, j)", ha="left", va="top", fontsize=9, color="0.25", bbox=box, zorder=5)
    # spacing h
    ax.annotate("", xy=(4, -0.35), xytext=(3, -0.35),
                arrowprops=dict(arrowstyle="<->", color="0.3", lw=1))
    ax.text(3.5, -0.55, "h", ha="center", va="top", fontsize=11, color="0.2")
    ax.text(2, 4.55, "(4u$_{i,j}$ − u$_{i-1,j}$ − u$_{i+1,j}$ − u$_{i,j-1}$ − u$_{i,j+1}$) / h² = f$_{i,j}$",
            ha="center", fontsize=10.5)
    ax.text(2, -1.05, "weights × 1/h²", ha="center", fontsize=9.5, color=C_FDM)
    ax.set_xlim(-0.5, 4.6); ax.set_ylim(-1.3, 4.9)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fdm_stencil.png")


def fig_fvm_cell():
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    h = 1.0
    cells = {"P": (0, 0), "W": (-1, 0), "E": (1, 0), "S": (0, -1), "N": (0, 1)}
    for x0 in (-1.5, -0.5, 0.5):
        for y0 in (-1.5, -0.5, 0.5):
            ax.add_patch(Rectangle((x0, y0), h, h, fill=False, ec="0.85", lw=1))
    for name, (cx, cy) in cells.items():
        main = name == "P"
        ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), h, h,
                               fc=(C_FVM + "33") if main else "#f6efe9",
                               ec=C_FVM if main else "0.6", lw=2.2 if main else 1))
        ax.plot(cx, cy, "o", color=C_FVM if main else "0.35", ms=8 if main else 6)
        ax.text(cx + 0.08, cy + 0.08, name, fontsize=13 if main else 11,
                fontweight="bold" if main else "normal", color=C_FVM if main else "0.25")
    # face labels and flux arrows
    faces = {"e": ((0.5, 0), (1, 0)), "w": ((-0.5, 0), (-1, 0)),
             "n": ((0, 0.5), (0, 1)), "s": ((0, -0.5), (0, -1))}
    flux_c = "#7a2e16"
    face_lab = {"e": (0.44, 0.40), "w": (-0.44, -0.40), "n": (-0.40, 0.44), "s": (0.40, -0.44)}
    for f, ((fx, fy), (nx, ny)) in faces.items():
        # outward flux arrow straddling the face
        ax.add_patch(FancyArrowPatch((fx - 0.17 * nx, fy - 0.17 * ny), (fx + 0.17 * nx, fy + 0.17 * ny),
                                     arrowstyle="-|>", mutation_scale=16, color=flux_c, lw=2))
        if nx:   # east / west: label under the arrow tip
            ax.text(fx + 0.12 * nx, fy - 0.07, f"F$_{f}$", fontsize=11, color=flux_c,
                    ha="center", va="top")
        else:    # north / south: label right of the arrow tip
            ax.text(fx + 0.07, fy + 0.12 * ny, f"F$_{f}$", fontsize=11, color=flux_c,
                    ha="left", va="center")
        # face name, written just inside cell P next to the face
        lx, ly = face_lab[f]
        ax.text(lx, ly, f, fontsize=9, style="italic", color="0.35", ha="center", va="center")
    # distance P->E
    ax.annotate("", xy=(1, 0.27), xytext=(0, 0.27),
                arrowprops=dict(arrowstyle="<->", color="0.3", lw=1))
    ax.text(0.78, 0.3, "d = h", ha="center", va="bottom", fontsize=9, color="0.25")
    ax.text(0, 1.55, "faces e, w, n, s of cell P (length |face| = h)", ha="center",
            va="bottom", fontsize=9, color="0.35")
    ax.text(0, -1.95, "Balance on cell P:   F$_e$ + F$_w$ + F$_n$ + F$_s$ = ∫$_P$ f dA\n"
                      "F$_e$ = |face| (u$_P$ − u$_E$) / d     (wall: d = h/2, u$_{wall}$ = 0)",
            ha="center", va="top", fontsize=9.5)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-2.55, 1.75)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fvm_cell.png")


def fig_fem_mesh():
    nodes, tris, _ = fem.structured_mesh(6, perturb=0.45, seed=7)
    fig = plt.figure(figsize=(7.4, 3.6))
    ax1 = fig.add_axes([0.02, 0.06, 0.46, 0.86])
    ax2 = fig.add_axes([0.60, 0.16, 0.36, 0.66])
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)
    ax1.triplot(tri, color="0.55", lw=0.8)
    ax1.plot(nodes[:, 0], nodes[:, 1], "o", color="0.45", ms=2.5)
    e = 2 * (3 + 2 * 6) + 0                    # a lower-right triangle near the middle
    te = tris[e]
    xy = nodes[te]
    ax1.add_patch(Polygon(xy, closed=True, fc=C_FEM + "55", ec=C_FEM, lw=2.2))
    cen = xy.mean(axis=0)
    for a in range(3):
        p = xy[a]
        ax1.plot(*p, "o", color=C_FEM, ms=7)
        d = (p - cen) / np.linalg.norm(p - cen)
        ax1.text(p[0] + 0.07 * d[0], p[1] + 0.07 * d[1], f"{a + 1}",
                 color=C_FEM, fontsize=11, fontweight="bold", ha="center", va="center")
    ax1.text(cen[0], cen[1], "e", ha="center", va="center", fontsize=11, style="italic", color="0.15")
    ax1.set_title("Physical mesh (x, y)", fontsize=10.5)
    ax1.set_aspect("equal"); ax1.axis("off")

    ref = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    ax2.add_patch(Polygon(ref, closed=True, fc=C_FEM + "33", ec=C_FEM, lw=2.2))
    ax2.annotate("", xy=(1.35, 0), xytext=(-0.08, 0), arrowprops=dict(arrowstyle="->", color="0.3"))
    ax2.annotate("", xy=(0, 1.35), xytext=(0, -0.08), arrowprops=dict(arrowstyle="->", color="0.3"))
    ax2.text(1.38, -0.02, "ξ", fontsize=13, va="center")
    ax2.text(-0.02, 1.4, "η", fontsize=13, ha="center")
    labels = ["1  (0, 0)", "2  (1, 0)", "3  (0, 1)"]
    offs = [(-0.1, -0.13), (0.0, -0.13), (0.07, 0.0)]
    for p, lab, o in zip(ref, labels, offs):
        ax2.plot(*p, "o", color=C_FEM, ms=7)
        ax2.text(p[0] + o[0], p[1] + o[1], lab, color=C_FEM, fontsize=9.5, fontweight="bold",
                 ha="left" if o[0] >= 0 else "right" if o[1] == 0 else "left", va="center")
    ax2.text(0.62, 0.78, "N₁ = 1 − ξ − η\nN₂ = ξ\nN₃ = η", fontsize=9, va="center")
    ax2.set_title("Reference triangle (ξ, η)", fontsize=10.5)
    ax2.set_xlim(-0.25, 1.5); ax2.set_ylim(-0.25, 1.5)
    ax2.set_aspect("equal"); ax2.axis("off")

    con = ConnectionPatch(xyA=(0.25, 0.3), coordsA=ax2.transData, xyB=tuple(cen + [0.05, 0.02]),
                          coordsB=ax1.transData, arrowstyle="-|>", mutation_scale=18,
                          color="0.25", lw=1.4, connectionstyle="arc3,rad=0.25")
    fig.add_artist(con)
    fig.text(0.575, 0.30, "map\nx(ξ, η) = Σ N$_a$ x$_a$\nJ$_{ij}$ = ∂x$_i$/∂ξ$_j$",
             ha="center", va="center", fontsize=9.5, color="0.15", linespacing=1.5)
    save(fig, "fem_mesh.png")


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------

def gif_heat(r, name, nsteps, save_every, N=32):
    X, Y, frames, times = fdm.heat_transient_explicit(N, r, nsteps, save_every)
    xe = np.linspace(-0.5 / N, 1 + 0.5 / N, N + 2)    # node-centred pixels
    fig, ax = plt.subplots(figsize=(4.0, 3.5), constrained_layout=True)
    im = ax.pcolormesh(xe, xe, frames[0].T, cmap="inferno", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="temperature u", shrink=0.9)
    ax.set_aspect("equal"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    stable = "stable" if r <= 0.25 else "UNSTABLE"
    title = ax.set_title("")

    def update(k):
        im.set_array(frames[k].T.ravel())
        title.set_text(f"explicit FDM, r = {r}  ({stable})\n"
                       f"step {k * save_every},  max|u| = {np.abs(frames[k]).max():.3g}")
        return im, title

    anim = FuncAnimation(fig, update, frames=len(frames))
    anim.save(out(name), writer=PillowWriter(fps=10), dpi=80)
    plt.close(fig)


def gif_advection(nx=100, cfl=0.1, save_every=20):
    # CFL = 0.1 keeps the FTCS growth gradual enough to watch (at CFL = 0.5 it
    # explodes within a few frames); upwind / Lax-Wendroff are stable for CFL <= 1.
    nsteps = int(round(1.0 / (cfl / nx)))          # one full period (a = 1)
    schemes = [("upwind", "Upwind (1st order): smeared"),
               ("central", "Central / FTCS: oscillates and blows up"),
               ("lax-wendroff", "Lax–Wendroff (2nd order): dispersive wiggles")]
    runs = {s: fvm.advection_1d(s, nx, cfl, nsteps, save_every=save_every) for s, _ in schemes}
    x, times = runs["upwind"][0], runs["upwind"][1]
    colors = [C_FVM, "#8a5a00", "#6b3fa0"]
    fig, axes = plt.subplots(3, 1, figsize=(5.6, 5.2), sharex=True, constrained_layout=True)
    lines, exact_lines, notes = [], [], []
    for ax, (s, lab), c in zip(axes, schemes, colors):
        el, = ax.plot(x, fvm.exact_advection(x, 0), "--", color="0.4", lw=1.2, label="exact")
        ln, = ax.step(x, runs[s][2][0], where="mid", color=c, lw=1.8, label=s)
        ax.set_ylim(-0.8, 1.8); ax.set_yticks([0, 1])
        ax.set_title(lab, fontsize=9.5, loc="left", color=c)
        notes.append(ax.text(0.99, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                             color="0.3", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1)))
        lines.append(ln); exact_lines.append(el)
    axes[0].legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    axes[-1].set_xlabel("x  (periodic)"); axes[-1].set_xlim(0, 1)
    sup = fig.suptitle("", fontsize=10)

    def update(k):
        t = times[k]
        for (s, _), ln, el, nt in zip(schemes, lines, exact_lines, notes):
            u = runs[s][2][k]
            ln.set_ydata(u); el.set_ydata(fvm.exact_advection(x, t))
            mass = runs[s][3][k * save_every]
            big = np.abs(u).max()
            nt.set_text(f"mass = {mass:.4f}" + (f",  max|u| = {big:.3g}" if s == "central" else ""))
        sup.set_text(f"1D advection, CFL = {cfl},  t = {t:.2f}")
        return lines + exact_lines + notes + [sup]

    anim = FuncAnimation(fig, update, frames=len(times))
    anim.save(out("fvm_advection.gif"), writer=PillowWriter(fps=12), dpi=72)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FEM geometry flexibility
# ---------------------------------------------------------------------------

def fig_plate_hole():
    res = fem.solve_plate_hole_heat(L=1.0, a=0.35, n_theta=64, n_r=12)
    nodes, tris, T = res["nodes"], res["tris"], res["T"]
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    pc = ax.tripcolor(tri, T, shading="gouraud", cmap="plasma", vmin=0, vmax=1)
    ax.triplot(tri, color="white", lw=0.3, alpha=0.55)
    # flux arrows on a subset of elements (every other ring, every other angle)
    n_r = 12
    e = np.arange(len(tris))
    ring = (e // 2) % n_r
    col = (e // 2) // n_r
    pick = (e % 2 == 0) & (ring % 2 == 1) & (col % 2 == 0)
    c, q = res["centroids"][pick], res["q"][pick]
    ax.quiver(c[:, 0], c[:, 1], q[:, 0], q[:, 1], color="white", scale=14, width=0.0035,
              headwidth=3.5, alpha=0.95)
    ax.add_patch(plt.Circle((0, 0), 0.35, fc="white", ec="0.3", lw=1))
    ax.text(0, 0, "hole\n(insulated)", ha="center", va="center", fontsize=8.5, color="0.3")
    ax.text(-1.06, 0, "T = 1", rotation=90, ha="right", va="center", fontsize=10, color="#b0006b")
    ax.text(1.06, 0, "T = 0", rotation=90, ha="left", va="center", fontsize=10, color="#3b0f70")
    ax.text(0, 1.04, "insulated", ha="center", va="bottom", fontsize=9, color="0.35")
    ax.text(0, -1.04, "insulated", ha="center", va="top", fontsize=9, color="0.35")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1.2, 1.25); ax.set_ylim(-1.15, 1.15)
    cb = fig.colorbar(pc, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label("temperature T")
    ax.set_title(f"P1 FEM, plate with a hole: {len(nodes)} nodes, {len(tris)} triangles\n"
                 "arrows: heat flux q = −∇T (element centroids)", fontsize=10)
    save(fig, "fem_plate_hole.png")
    return res


# ---------------------------------------------------------------------------

def main():
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)

    # 1. Convergence study
    Ns = [8, 16, 32, 64, 128]
    errs = {"fdm": [], "fvm": [], "fem": []}
    errs_max = {"fdm": [], "fvm": [], "fem": []}
    matrix = {}
    print(f"{'N':>5} {'h':>9} {'FDM L2':>11} {'FVM L2':>11} {'FEM L2':>11}")
    for N in Ns:
        res = solve_all(N)
        for k in errs:
            errs[k].append(res[k]["err"]["l2"]); errs_max[k].append(res[k]["err"]["max"])
        if N == 32:
            matrix = {k: {"n": int(res[k]["A"].shape[0]), "nnz": int(res[k]["A"].nnz)} for k in res}
        print(f"{N:5d} {1 / N:9.5f} {errs['fdm'][-1]:11.3e} {errs['fvm'][-1]:11.3e} {errs['fem'][-1]:11.3e}")
    h = [1.0 / N for N in Ns]
    rates = {k: round(bm.convergence_rate(h, v), 4) for k, v in errs.items()}
    print("observed L2 rates (two finest meshes):", rates)

    *_, Kp = fem.solve_poisson(32, perturb=0.4, seed=3)
    matrix["fem_perturbed"] = {"n": int(Kp.shape[0]), "nnz": int(Kp.nnz)}
    data = {
        "problem": "-laplace(u) = f on the unit square, u = 0 on the boundary, "
                   "u = sin(pi x) sin(pi y), f = 2 pi^2 sin(pi x) sin(pi y)",
        "N": Ns, "h": h,
        "fdm": errs["fdm"], "fvm": errs["fvm"], "fem": errs["fem"],
        "rates": rates,
        "max_error": errs_max,
        "matrix": matrix,
        "notes": {
            "error_norm": "discrete L2: sqrt(sum w_i (u_h - u)^2), w = h^2 per FDM node / FVM cell, "
                          "lumped nodal area for FEM",
            "fvm_source": "midpoint rule f(x_P) h^2",
            "fem_source": "3-point degree-2 triangle quadrature",
            "matrix": "at N = 32; FDM and FEM keep interior nodes only (Dirichlet eliminated); "
                      "FEM on the unperturbed mesh has the same 5-point pattern as FDM, "
                      "fem_perturbed uses a randomly perturbed mesh (7-point pattern)",
        },
    }
    with open(os.path.join(DATA, "convergence.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)

    # 2. Figures
    res16 = solve_all(16)
    three_panel_fields(res16, 16, "compare_solutions.png")
    three_panel_fields(res16, 16, "compare_errors.png", error=True)
    fig_convergence(Ns, errs)
    fig_sparsity(6)
    fig_fdm_stencil()
    fig_fvm_cell()
    fig_fem_mesh()
    fig_plate_hole()

    # 3. Animations
    gif_heat(0.24, "fdm_heat_explicit.gif", nsteps=300, save_every=6)
    gif_heat(0.26, "fdm_heat_unstable.gif", nsteps=250, save_every=5)
    gif_advection()

    print("\nwritten:")
    for folder in (IMG, DATA):
        for fn in sorted(os.listdir(folder)):
            if fn in OUTPUTS:
                p = os.path.join(folder, fn)
                print(f"  {os.path.relpath(p, ROOT)}  ({os.path.getsize(p) / 1024:.1f} KB)")


OUTPUTS = {"compare_solutions.png", "compare_errors.png", "convergence.png", "sparsity.png",
           "fdm_stencil.png", "fvm_cell.png", "fem_mesh.png", "fdm_heat_explicit.gif",
           "fdm_heat_unstable.gif", "fvm_advection.gif", "fem_plate_hole.png",
           "convergence.json"}

if __name__ == "__main__":
    main()
