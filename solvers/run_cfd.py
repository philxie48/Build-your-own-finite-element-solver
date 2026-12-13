"""Project 6 demonstrations: the lid-driven cavity with a projection method on a staggered grid.

    python -m solvers.run_cfd        (from the repository root, about 5 minutes; --quick skips the 256 x 256 run)

Outputs (docs/assets/img/projects/)
  cfd_steps.png         one time step: divergence of the predicted velocity, the pressure, divergence after correction
  cfd_streamlines.png   steady flow at Re = 100, 400 and 1000
  cfd_profiles.png      centreline velocities against Ghia, Ghia & Shin (1982)
  cfd_convergence.png   order of accuracy: Taylor-Green vortex and the primary cavity vortex
  cfd_cavity.webp       start-up at Re = 1000: tracer particles, vorticity and the centreline profile
"""

import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates

from . import cfd
from .anim import WebPWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "projects")
DPI = 130
BLUE, GREEN, ORANGE, RED, INK, FAINT = "#2f6db5", "#2e9a4f", "#d9822b", "#c4532f", "#1d2330", "#8a92a3"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e5dd", "grid.linewidth": 0.6,
})


def save(fig, name):
    path = os.path.join(IMG, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name} ({os.path.getsize(path) / 1024:.0f} kB)")


def box(ax, title=None, y=None):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.grid(False)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    for s in ax.spines.values():
        s.set_visible(True)
    if title:
        ax.set_title(title, loc="left", y=y)


def one_step():
    """Redo a single step by hand at t = 2 and show what the pressure does."""
    f = cfd.Cavity(64, 400).run(2.0)
    ru, rv = cfd.momentum_rhs(f.u, f.v, f.h, f.nu)
    us, vs = f.u.copy(), f.v.copy()
    us[1:-1, :] += f.dt * (1.5 * ru - 0.5 * f.old[0])
    vs[:, 1:-1] += f.dt * (1.5 * rv - 0.5 * f.old[1])
    before = cfd.divergence(us, vs, f.h)
    f.step()
    after = f.max_divergence()
    print(f"  Re = 400, N = 64, t = 2: max |div| {np.abs(before).max():.2e} after the prediction, {after:.1e} after the correction")
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.7))
    m = np.percentile(np.abs(before), 98)
    a = ax[0].imshow(before.T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-m, vmax=m)
    box(ax[0], "1. predicted: ∇·u* ≠ 0"); fig.colorbar(a, ax=ax[0], shrink=0.8)
    q = np.percentile(np.abs(f.p), 98)
    b = ax[1].imshow(f.p.T, origin="lower", extent=(0, 1, 0, 1), cmap="PuOr_r", vmin=-q, vmax=q)
    box(ax[1], "2. the pressure that repairs it"); fig.colorbar(b, ax=ax[1], shrink=0.8)
    c = ax[2].imshow(cfd.divergence(f.u, f.v, f.h).T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-m, vmax=m)
    box(ax[2], f"3. corrected: |∇·u| < {10 ** np.ceil(np.log10(after)):.0e}"); fig.colorbar(c, ax=ax[2], shrink=0.8)
    fig.tight_layout()
    save(fig, "cfd_steps.png")


def steady_runs(quick):
    runs = {}
    for Re, n in ((100, 128), (400, 128), (1000, 32), (1000, 64), (1000, 128)) + (() if quick else ((1000, 256),)):
        t0 = time.time()
        f = cfd.Cavity(n, Re).run_to_steady(tol=1e-5)
        r = f.primary_vortex()
        print(f"  Re = {Re:4d}, N = {n:3d}: steady at t = {f.t:5.1f}, {f.t / f.dt:6.0f} steps, {time.time() - t0:5.1f} s; "
              f"psi {r['psi']:.5f}, omega {r['omega']:.4f}, centre ({r['x']:.4f}, {r['y']:.4f}), "
              f"u_min {f.u_centreline()[1].min():.4f}", flush=True)
        runs[Re, n] = f
    return runs


def streamlines(runs):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    for ax, Re in zip(axes, (100, 400, 1000)):
        f = runs[Re, 128]
        uc, vc = f.cell_velocity()
        im = ax.imshow(np.hypot(uc, vc).T, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", vmin=0, vmax=1, interpolation="bilinear")
        g = np.linspace(0, 1, f.n + 1)
        psi = f.streamfunction().T
        ax.contour(g, g, psi, levels=[-0.115, -0.11, -0.1, -0.09, -0.07, -0.05, -0.03, -0.01, -0.001],
                   colors=INK, linewidths=0.8, linestyles="solid")
        ax.contour(g, g, psi, levels=[1e-6, 1e-5, 5e-5, 2e-4, 5e-4, 1e-3, 1.5e-3], colors=RED, linewidths=0.8)
        r = f.primary_vortex()
        ax.plot(r["x"], r["y"], "o", color=INK, ms=4)
        box(ax, f"Re = {Re}")
    fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02, label="speed / lid speed")
    save(fig, "cfd_streamlines.png")


def profiles(runs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for Re, col in ((100, GREEN), (400, ORANGE), (1000, BLUE)):
        f = runs[Re, 128]
        y, u = f.u_centreline()
        x, v = f.v_centreline()
        a.plot(u, y, color=col, lw=1.8, label=f"Re = {Re}")
        a.plot(cfd.GHIA_U[Re], cfd.GHIA_Y, "o", color=col, ms=5, mfc="white", mew=1.3)
        b.plot(x, v, color=col, lw=1.8)
        b.plot(cfd.GHIA_X, cfd.GHIA_V[Re], "o", color=col, ms=5, mfc="white", mew=1.3)
    i = np.argmin(np.abs(cfd.GHIA_X - 0.9063))
    b.annotate("probably a misprint\nin the table", (cfd.GHIA_X[i], cfd.GHIA_V[400][i]), xytext=(0.6, 0.15), fontsize=9,
               color=INK, arrowprops=dict(arrowstyle="->", color=FAINT))
    a.plot([], [], "o", color=INK, mfc="white", label="Ghia et al. (1982)")
    a.legend(frameon=False, loc="lower right")
    a.set_xlabel("u / lid speed"); a.set_ylabel("y"); a.set_title("u on the vertical centreline x = 1/2", loc="left")
    b.set_xlabel("x"); b.set_ylabel("v / lid speed"); b.set_title("v on the horizontal centreline y = 1/2", loc="left")
    fig.tight_layout()
    save(fig, "cfd_profiles.png")


def convergence(runs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ns, err = np.array([8, 16, 32, 64, 128]), []
    for n in ns:
        f = cfd.Cavity(n, L=np.pi, lid=0.0, slip=True, nu=0.05, dt=5.12 / n**2)
        f.u, f.v = cfd.taylor_green(n, 0.05, 0.0)
        f.run(1.0)
        U, V = cfd.taylor_green(n, 0.05, f.t)
        err.append(max(np.abs(f.u - U).max(), np.abs(f.v - V).max()))
    print("  Taylor-Green errors", " ".join(f"{e:.2e}" for e in err), "orders", np.round(np.log2(np.array(err[:-1]) / err[1:]), 2))
    a.loglog(ns, err, "o-", color=BLUE, lw=1.6, label="largest velocity error")
    a.loglog(ns, 0.45 * err[0] * (ns[0] / ns) ** 2.0, ":", color=INK, label="slope −2")
    a.set_title("Exact solution (Taylor–Green vortex)", loc="left")
    ms = np.array(sorted(n for Re, n in runs if Re == 1000))
    ref = cfd.SPECTRAL_1000
    for key, col, lab in (("psi", RED, "streamfunction ψ"), ("omega", GREEN, "vorticity ω")):
        e = np.array([abs(runs[1000, n].primary_vortex()[key] / ref[key] - 1) for n in ms])
        print(f"  cavity {key}: relative errors", " ".join(f"{x:.2%}" for x in e), "orders", np.round(np.log2(e[:-1] / e[1:]), 2))
        b.loglog(ms, 100 * e, "o-", color=col, lw=1.6, label=lab)
    b.loglog(ms, 7 * (ms[0] / ms) ** 2.0, ":", color=INK, label="slope −2")
    b.set_title("Cavity, Re = 1000: main vortex vs spectral benchmark", loc="left")
    b.set_ylabel("error (%)"); a.set_ylabel("error")
    for ax, t in ((a, ns), (b, ms)):
        ax.set_xscale("log", base=2)
        ax.set_xticks(t, [str(k) for k in t]); ax.minorticks_off()
        ax.set_xlabel("cells per side N"); ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "cfd_convergence.png")


def animation(n=128, Re=1000, t_end=40.0, frames=110):
    f = cfd.Cavity(n, Re)
    rng = np.random.default_rng(1)
    pts = rng.uniform(0.004, 0.996, (5200, 2))
    layer = np.minimum((pts[:, 1] * 4).astype(int), 3)                      # colour = starting height
    cols = np.array([BLUE, "#86b3e0", "#f0b27a", RED])[layer]
    times = t_end * np.linspace(0, 1, frames) ** 1.35
    h = f.h

    def vel(q):
        up = map_coordinates(np.pad(f.u, ((0, 0), (1, 1)), mode="edge"), [q[:, 0] / h, q[:, 1] / h + 0.5], order=1, mode="nearest")
        vp = map_coordinates(np.pad(f.v, ((1, 1), (0, 0)), mode="edge"), [q[:, 0] / h + 0.5, q[:, 1] / h], order=1, mode="nearest")
        return np.column_stack([up, vp])

    fig, ax = plt.subplots(1, 3, figsize=(11.6, 4.15))
    sc = ax[0].scatter(pts[:, 0], pts[:, 1], c=cols, s=3.2, lw=0)
    box(ax[0], "fluid coloured by starting height", y=1.07)
    ax[0].annotate("", (0.75, 1.03), (0.25, 1.03), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6), annotation_clip=False)
    im = ax[1].imshow(f.vorticity().T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-6, vmax=6, interpolation="bilinear")
    box(ax[1], "vorticity", y=1.07)
    ax[2].plot(cfd.GHIA_U[Re], cfd.GHIA_Y, "o", color=INK, mfc="white", ms=5, label="steady flow, Ghia et al.")
    line, = ax[2].plot([], [], color=BLUE, lw=2, label="this solver")
    ax[2].set_xlim(-0.5, 1.05); ax[2].set_ylim(0, 1); ax[2].set_xlabel("u / lid speed"); ax[2].set_ylabel("y")
    ax[2].set_title("u on the vertical centreline", loc="left", y=1.07); ax[2].legend(frameon=False, loc="lower right", fontsize=9)
    txt = fig.text(0.012, 0.95, "", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(IMG, "cfd_cavity.webp")
    w = WebPWriter(fps=12, quality=62, hold_last_ms=2000)
    with w.saving(fig, path, dpi=110):
        for t in times:
            while f.t < t - 1e-9:
                k1 = vel(pts)
                f.step()
                pts += f.dt * vel(pts + 0.5 * f.dt * k1)                    # midpoint rule for the tracers
                np.clip(pts, 1e-4, 1 - 1e-4, out=pts)
            sc.set_offsets(pts); im.set_data(f.vorticity().T)
            y, u = f.u_centreline()
            line.set_data(u, y)
            txt.set_text(f"Lid-driven cavity, Re = {Re}, {n} × {n} cells     t = {f.t:4.1f}  (lid widths travelled)")
            w.grab_frame()
    plt.close(fig)
    print(f"  wrote cfd_cavity.webp ({os.path.getsize(path) / 1024:.0f} kB, {frames} frames), max |div| {f.max_divergence():.1e}")


def main():
    quick = "--quick" in sys.argv
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    if "--anim" not in sys.argv:
        print("one time step"); one_step()
        print("steady runs"); runs = steady_runs(quick)
        print("figures"); streamlines(runs); profiles(runs); convergence(runs)
    print("animation"); animation()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
