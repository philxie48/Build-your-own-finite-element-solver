"""Project 5 demonstrations: AT2 phase-field fracture with a staggered solver.

    python -m solvers.run_fracture              (from the repository root, ~2.5 min)
    python -m solvers.run_fracture --no-bracket (skip the optional strap-with-hole demo)

(a) single-edge-notched (SEN) tension test: damage snapshots, load-displacement curve,
    energies, staggered iterations per load step, GIF of the crack;
(b) mesh check: the same l on a mesh with h = l instead of h = l/2;
(c) optional: the 'bracket' strap with a bolt hole pulled apart (crack from the hole).

Units: mm, kN, kN/mm^2 = GPa. E = 210, nu = 0.3, Gc = 2.7e-3 kN/mm, l = 0.016 mm,
specimen 1 mm x 1 mm (the classic SEN benchmark geometry, with a larger l so that
h = l/2 along the crack path keeps the run to about a minute).
Outputs: docs/assets/img/projects/frac_damage.png, frac_load_curve.png, frac_staggered.png,
         frac_crack.webp, and (optional demo) frac_bracket.png
"""

import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation, PillowWriter

from . import fem, fracture as fr
from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "projects")
C_FDM, C_FVM, C_FEM, C_GREY, C_MESO = "#138a8a", "#c4532f", "#4652c9", "#8a92a3", "#2e9a4f"
CMAP = "inferno"
DPI = 130
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
})

ELL = 0.016
DELTAS = np.round(np.concatenate([np.arange(5e-4, 4.5e-3, 5e-4), np.arange(4.5e-3, 7.95e-3, 1e-4)]), 7)


def save(fig, name):
    fig.savefig(os.path.join(IMG, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def run_sen(h_fine, label, keep_iterations=False):
    model, fixed, prescribe, rdofs = fr.sen_tension_setup(ell=ELL, h_fine=h_fine)
    store = {}

    def cb(step, it, u, d):
        store.setdefault(step, []).append(d.copy())
        if it == 1:                                     # forget earlier, uneventful steps
            for k in [k for k in store if k != step and len(store[k]) < 30]:
                del store[k]

    t0 = time.time()
    out = fr.run_displacement_path(model, fixed, prescribe, DELTAS, rdofs,
                                   snapshots=DELTAS,
                                   iter_callback=cb if keep_iterations else None)
    out["time"] = time.time() - t0
    out["model"] = model
    k = int(np.argmax(out["iters"]))
    out["spike"] = k
    out["spike_d"] = store.get(k, [])
    a = 0.5                                             # crack length created (notch tip -> edge)
    print(f"[{label}] h = {h_fine:.5f} = l/{ELL / h_fine:.2f}: {len(model.tris)} triangles, {model.n} nodes, "
          f"{len(DELTAS)} steps in {out['time']:.1f} s")
    i = int(np.argmax(out["force"]))
    print(f"    peak force {out['force'][i]:.4f} kN/mm at delta = {DELTAS[i]:.4f} mm;"
          f" crack runs through in the step delta = {DELTAS[k]:.4f} with {out['iters'][k]} staggered iterations"
          f" (median {np.median(out['iters']):.0f}, total {out['iters'].sum()})")
    print(f"    all steps converged: {out['converged'].all()};  final surface energy {out['surface'][-1]:.3e}"
          f" = {out['surface'][-1] / (model.Gc * a):.3f} x Gc a;  max d {out['d_max'][-1]:.4f}, min d {out['d'].min():.2e}")
    return out


def crack_tip(model, d, level=0.9):
    """x of the right-most node near y = 0.5 with d >= level (the notch tip is at x = 0.5)."""
    near = (np.abs(model.nodes[:, 1] - 0.5) < 0.02) & (d >= level)
    return model.nodes[near, 0].max() if near.any() else 0.5


def tri_of(model):
    return mtri.Triangulation(model.nodes[:, 0], model.nodes[:, 1], model.tris)


def plot_damage(out):
    m = out["model"]
    T = tri_of(m)
    snaps = {round(key, 7): val for key, val in out["snaps"].items()}
    k = out["spike"]
    its = out["spike_d"]
    tips = np.array([crack_tip(m, d) for d in its])
    picks_it = [int(np.argmax(tips >= x)) + 1 for x in (0.62, 0.8)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2), gridspec_kw=dict(hspace=0.32, wspace=0.18))
    ax = axes[0, 0]
    ax.triplot(T, color="#33384a", lw=0.25)
    ax.set_xlim(0.40, 0.70); ax.set_ylim(0.38, 0.62)
    ax.set_xticks([0.4, 0.5, 0.6]); ax.set_yticks([0.4, 0.5, 0.6])
    ax.set_aspect("equal")
    ax.plot([0.40, 0.5], [0.5, 0.5], color=C_FVM, lw=2.5)
    ax.set_title(f"mesh at the notch tip: h = {0.5 / 64:.4f} ≈ ℓ/2\nslit = duplicated nodes (red)", fontsize=9.5)
    panels = [(axes[0, 1], snaps[0.005][1], f"δ = 0.0050 mm\ndamage zone ahead of the tip"),
              (axes[0, 2], snaps[0.0058][1], f"δ = 0.0058 mm\npeak load"),
              (axes[1, 0], its[picks_it[0] - 1], f"δ = {DELTAS[k]:.4f} mm, staggered it. {picks_it[0]}\n"
                                                    "(crack grows inside one step)"),
              (axes[1, 1], its[picks_it[1] - 1], f"same step, staggered it. {picks_it[1]}\n"
                                                    f"(of {len(its)})"),
              (axes[1, 2], snaps[round(DELTAS[-1], 7)][1], f"δ = {DELTAS[-1]:.4f} mm\nspecimen broken")]
    for ax, d, title in panels:
        tp = ax.tripcolor(T, d, cmap=CMAP, vmin=0, vmax=1, shading="gouraud")
        ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_title(title, fontsize=9.5)
    fig.colorbar(tp, ax=axes, shrink=0.6, label="damage d")
    save(fig, "frac_damage.png")


def plot_load_curve(out, coarse, one=None):
    m = out["model"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(DELTAS, out["force"], "o-", color=C_FEM, ms=3, label=f"h = ℓ/2 ({len(m.tris)} triangles)")
    if coarse is not None:
        ax.plot(DELTAS, coarse["force"], "s--", color=C_FVM, ms=3, lw=1,
                label=f"h = ℓ ({len(coarse['model'].tris)} triangles)")
    if one is not None:
        ax.plot(DELTAS, one["force"], "^:", color=C_MESO, ms=3, lw=1,
                label="h = ℓ/2, one u–d pass per step (not converged)")
    ax.set_xlabel("top displacement δ (mm)"); ax.set_ylabel("reaction force F (kN per mm thickness)")
    ax.set_title("(a) SEN tension: load–displacement")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    ax.plot(DELTAS, 1e3 * out["elastic"], "-", color=C_FEM, label="elastic energy")
    ax.plot(DELTAS, 1e3 * out["surface"], "-", color=C_FVM, label="fracture (surface) energy")
    ax.plot(DELTAS, 1e3 * (out["elastic"] + out["surface"]), ":", color="k", label="sum")
    ax.axhline(1e3 * m.Gc * 0.5, color=C_GREY, ls="--", lw=1)
    ax.text(DELTAS[0], 1e3 * m.Gc * 0.5 * 1.04, "G_c × crack length (0.5 mm)", color=C_GREY, fontsize=8.5)
    ax.set_xlabel("top displacement δ (mm)"); ax.set_ylabel("energy (10⁻³ kN·mm per mm)")
    ax.set_title("(b) energies: elastic energy is converted into crack surface")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "frac_load_curve.png")


def plot_staggered(out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    ax.bar(DELTAS, out["iters"], width=0.8e-4, color=[C_FVM if i == out["spike"] else C_FEM for i in range(len(DELTAS))])
    ax.set_yscale("log")
    ax.set_xlabel("top displacement δ (mm)"); ax.set_ylabel("staggered iterations in the step")
    ax.set_title("(a) iterations per load step: the spike is crack propagation")
    k = out["spike"]
    ax.annotate(f"{out['iters'][k]} iterations", (DELTAS[k], out["iters"][k]), textcoords="offset points",
                xytext=(-95, -4), fontsize=9, color=C_FVM)
    ax = axes[1]
    res, dd = out["history"][k]
    it = np.arange(1, len(res) + 1)
    ax.semilogy(it, res, "-", color=C_FEM, label="|R_u(u, d)| / |f_int(u, d=0)|")
    ax.semilogy(it, dd, "-", color=C_FVM, label="max |d_new − d_old|")
    ax.axhline(1e-5, color=C_GREY, ls=":", lw=1)
    ax.text(it[-1], 1.4e-5, "tolerance", ha="right", fontsize=8.5, color=C_GREY)
    ax.set_xlabel("staggered iteration"); ax.set_title(f"(b) inside the propagation step δ = {DELTAS[k]:.4f} mm")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "frac_staggered.png")


def make_gif(out):
    m = out["model"]
    T = tri_of(m)
    k = out["spike"]
    frames = []
    for i in range(0, k, 2):
        frames.append((f"load step δ = {DELTAS[i]:.4f} mm", None, i))
    its = out["spike_d"]
    tips = np.array([crack_tip(m, d) for d in its])
    # sample the iterations by crack-tip position (most iterations happen before the tip moves)
    picks = sorted(set([0, 20, 40, 60, 80, 100] + [int(np.argmax(tips >= x)) for x in np.linspace(0.52, 1.0, 30)
                                                    if (tips >= x).any()] + [len(its) - 1]))
    for j in [p for p in picks if p < len(its)]:
        frames.append((f"δ = {DELTAS[k]:.4f} mm, staggered iteration {j + 1}/{len(its)}", its[j], None))
    frames += [(f"δ = {DELTAS[-1]:.4f} mm: broken", out["d"], None)] * 6
    fig, ax = plt.subplots(figsize=(4.4, 4.6), dpi=ANIM_DPI)

    def draw(f):
        title, d, i = frames[f]
        if d is None:
            d = out["snaps"][DELTAS[i]][1]
        ax.clear()
        ax.tripcolor(T, d, cmap=CMAP, vmin=0, vmax=1, shading="gouraud")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=8.5)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    path = os.path.join(IMG, "frac_crack.webp")
    anim.save(path, writer=WebPWriter(fps=8), dpi=ANIM_DPI)
    plt.close(fig)


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    # fine run, keeping the damage of every step and of every iteration of the spike step
    out = run_sen(0.5 / 64, "SEN, h = l/2", keep_iterations=True)
    coarse = run_sen(0.5 / 32, "SEN, h = l  ")
    print(f"    mesh check: peak force h = l/2: {out['force'].max():.4f}, h = l: {coarse['force'].max():.4f};"
          f"  surface energy ratio (h = l)/(h = l/2) = {coarse['surface'][-1] / out['surface'][-1]:.3f}")
    # the 'one pass per step' shortcut: solve u, then d, and move on without checking convergence
    model, fixed, prescribe, rdofs = fr.sen_tension_setup(ell=ELL, h_fine=0.5 / 64)
    t1 = time.time()
    one = fr.run_displacement_path(model, fixed, prescribe, DELTAS, rdofs, maxit=1)
    i1 = int(np.argmax(one["force"]))
    print(f"[SEN, one pass per step] {time.time() - t1:.1f} s: peak force {one['force'][i1]:.4f} at delta = "
          f"{DELTAS[i1]:.4f} (converged: {out['force'].max():.4f} at {DELTAS[np.argmax(out['force'])]:.4f}); "
          f"largest remaining residual |R_u|/|f| = {one['res'].max():.1e}, max|dd| = {one['dd'].max():.2f}")
    plot_damage(out)
    plot_load_curve(out, coarse, one)
    plot_staggered(out)
    make_gif(out)
    if "--no-bracket" not in sys.argv:
        run_bracket()
    for f in ("frac_damage.png", "frac_load_curve.png", "frac_staggered.png", "frac_crack.webp", "frac_bracket.png"):
        if os.path.exists(os.path.join(IMG, f)):
            print(f"    {f}: {os.path.getsize(os.path.join(IMG, f)) / 1024:.0f} kB")
    print(f"total {time.time() - t0:.1f} s")


def run_bracket():
    """The modelling case study taken to a crack: a strap with a bolt hole, pulled apart.

    Square window [-1, 1]^2 of the strap (lengths in units of its half-width) with a hole of
    radius 0.25, mesh from fem.plate_hole_mesh (graded towards the hole). Top and bottom
    edges are gripped and moved apart by +-delta. Aluminium-like E = 70, nu = 0.33,
    Gc = 0.01, l = 0.05. Across the crack path h ~ l/4 at the hole but ~ l at the outer
    edge, so this is a qualitative demo (the mesh is not right-angled, so the discrete
    maximum principle is not guaranteed either; the run reports how close it gets).
    """
    nodes, tris, bnd = fem.plate_hole_mesh(L=1.0, a=0.25, n_theta=128, n_r=32, grading=1.5)
    m = fr.PhaseFieldModel(nodes, tris, 70.0, 0.33, 0.01, 0.05)
    fixed = np.zeros(m.ndof, bool)
    for s in ("top", "bottom"):
        fixed[2 * bnd[s]] = fixed[2 * bnd[s] + 1] = True

    def prescribe(delta):
        v = np.zeros(m.ndof)
        v[2 * bnd["top"] + 1] = delta
        v[2 * bnd["bottom"] + 1] = -delta
        return v

    deltas = np.round(np.arange(1e-3, 0.0205, 1e-3), 6)
    t0 = time.time()
    out = fr.run_displacement_path(m, fixed, prescribe, deltas, 2 * bnd["top"] + 1, snapshots=deltas, maxit=1500)
    k = int(np.argmax(out["iters"]))
    print(f"[bracket] {len(tris)} triangles, {len(deltas)} steps in {time.time() - t0:.1f} s; peak force "
          f"{out['force'].max():.3f} at delta = {deltas[np.argmax(out['force'])]:.3f}; cracks run in the step "
          f"delta = {deltas[k]:.3f} ({out['iters'][k]} staggered its); all converged: {out['converged'].all()}")
    print(f"    d in [{out['d'].min():.2e}, {out['d'].max():.4f}]; most negative change of d between steps "
          f"{out['d_min_change'].min():.1e} (non-right-angled mesh: no discrete maximum principle)")
    T = tri_of(m)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, i, title in ((axes[0], k - 1, "before the crack runs"), (axes[1], len(deltas) - 1, "after: two cracks")):
        dl, d, u = out["snaps"][deltas[i]]
        tp = ax.tripcolor(T, d, cmap=CMAP, vmin=0, vmax=1, shading="gouraud")
        ax.set_aspect("equal"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_title(f"δ = ±{dl:.3f}: {title}", fontsize=9.5)
        for y in (1.04, -1.04):
            ax.annotate("", xy=(0, y + 0.22 * np.sign(y)), xytext=(0, y), annotation_clip=False,
                        arrowprops=dict(arrowstyle="->", color=C_FVM, lw=1.5))
    fig.colorbar(tp, ax=axes[:2], shrink=0.8, label="damage d")
    ax = axes[2]
    ax.plot(deltas, out["force"], "o-", color=C_FEM, ms=3.5)
    ax.set_xlabel("grip displacement δ (each side)"); ax.set_ylabel("grip force")
    ax.set_title("force on the grips", fontsize=9.5)
    save(fig, "frac_bracket.png")


if __name__ == "__main__":
    main()
