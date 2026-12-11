"""Project 4 demonstrations: nonlinear FEM with Newton-Raphson.

    python -m solvers.run_nlfem          (from the repository root, ~10 s)

(a) cantilever strip under a dead end load: large rotations, deformed meshes, GIF,
    load-deflection curve vs the linear FEM prediction and the inextensible elastica;
(b) full vs modified Newton for one load increment (quadratic vs linear convergence);
(c) a hard step (full load in ONE increment): plain Newton vs backtracking line search;
(d) snap-through of a shallow arch: load control fails at the limit point,
    displacement control and the arc-length method follow the whole path.

Units are dimensionless: E = 1000, nu = 0.3, lengths in units of the strip thickness.
Outputs: docs/assets/img/projects/nlfem_*.png, nlfem_bending.webp
"""

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_bvp
import scipy.sparse.linalg as spla

from . import nlfem
from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "projects")
C_FDM, C_FVM, C_FEM, C_GREY = "#138a8a", "#c4532f", "#4652c9", "#8a92a3"
DPI = 130
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
})

E, NU = 1000.0, 0.3
MU, LAM = nlfem.lame(E, NU)


def save(fig, name):
    fig.savefig(os.path.join(IMG, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Problem set-up
# ---------------------------------------------------------------------------

def cantilever(L=10.0, H=1.0, nx=80, ny=8):
    """Strip clamped at x = 0, dead downward traction on the end x = L.

    Load factor alpha = P L^2 / EI (EI of the plane-strain strip), so alpha = 1 means
    a linear tip deflection of L/3 by beam theory.
    """
    nodes, tris = nlfem.rect_mesh(L, H, nx, ny)
    model = nlfem.NeoHookeanModel(nodes, tris, MU, LAM)
    fixed = np.zeros(model.ndof, bool)
    left = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    fixed[2 * left] = fixed[2 * left + 1] = True
    right = np.flatnonzero(np.isclose(nodes[:, 0], L))
    w = np.ones(len(right)); w[[0, -1]] = 0.5; w /= w.sum()
    EI = E / (1 - NU**2) * H**3 / 12
    f_hat = np.zeros(model.ndof)
    f_hat[2 * right + 1] = -w * EI / L**2
    tip = right[np.argmin(np.abs(nodes[right, 1] - H / 2))]      # mid-height node of the end
    return dict(model=model, fixed=fixed, f_hat=f_hat, tip=tip, L=L, H=H)


def arch(span=20.0, rise=1.0, thick=0.25, nx=80, ny=4):
    """Half of a clamped shallow arch with a point load at the crown (symmetry at x = 0)."""
    nodes, tris = nlfem.arch_mesh(span, rise, thick, nx, ny)
    model = nlfem.NeoHookeanModel(nodes, tris, MU, LAM)
    fixed = np.zeros(model.ndof, bool)
    sup = np.flatnonzero(np.isclose(nodes[:, 0], span / 2))
    fixed[2 * sup] = fixed[2 * sup + 1] = True               # clamped support
    sym = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    fixed[2 * sym] = True                                     # symmetry: u_x = 0 at the crown
    crown = sym[np.argmax(nodes[sym, 1])]
    f_hat = np.zeros(model.ndof)
    f_hat[2 * crown + 1] = -1.0                               # half of the crown load (half model)
    return dict(model=model, fixed=fixed, f_hat=f_hat, crown=crown, nxny=(nx, ny))


def elastica_tips(alphas):
    """Inextensible elastica, clamped-free, dead vertical end load: theta'' = -alpha cos(theta).

    s in [0, 1] (arc length / L), theta(0) = 0, theta'(1) = 0. Solved by continuation in
    alpha (each solution is the initial guess of the next). Returns rows (w/L, (L - x_tip)/L).
    """
    s = np.linspace(0, 1, 201)
    y = np.zeros((2, len(s)))
    out = []
    for alpha in alphas:
        def f(s, y, a=alpha):
            return np.vstack([y[1], -a * np.cos(y[0])])

        def bc(ya, yb):
            return np.array([ya[0], yb[1]])

        sol = solve_bvp(f, bc, s, y, tol=1e-9, max_nodes=10000)
        assert sol.success
        y = sol.sol(s)
        th = y[0]
        out.append((np.trapezoid(np.sin(th), s), 1 - np.trapezoid(np.cos(th), s)))
    return np.array(out)


# ---------------------------------------------------------------------------
# (a) Cantilever: load stepping
# ---------------------------------------------------------------------------

def run_cantilever(c):
    m, fixed, f_hat, tip, L = c["model"], c["fixed"], c["f_hat"], c["tip"], c["L"]
    alphas = np.round(np.arange(0.25, 8.0001, 0.25), 6)
    t0 = time.time()
    path = nlfem.load_stepping(m, f_hat, alphas, fixed)
    t = time.time() - t0
    assert all(p[2]["converged"] for p in path)
    iters = [p[2]["iters"] for p in path]
    print(f"(a) cantilever: {len(path)} load steps alpha = 0.25 .. 8 in {t:.2f} s, "
          f"Newton iterations per step {min(iters)}-{max(iters)} (total {sum(iters)})")
    # linear prediction (small-strain FEM on the same mesh)
    free = ~fixed
    K = nlfem.linear_elastic_stiffness(m.nodes, m.tris, E, NU)
    u_lin = np.zeros(m.ndof)
    u_lin[free] = spla.spsolve(K[free][:, free].tocsc(), f_hat[free])
    w_lin = -u_lin[2 * tip + 1] / L
    res = dict(alpha=np.concatenate([[0], alphas]),
               w=np.concatenate([[0], [-p[1][2 * tip + 1] / L for p in path]]),
               ux=np.concatenate([[0], [-p[1][2 * tip] / L for p in path]]),
               u={0.0: np.zeros(m.ndof), **{a: p[1] for a, p in zip(alphas, path)}},
               w_lin=w_lin, iters=iters)
    el = elastica_tips(res["alpha"][1:])
    res["w_el"] = np.concatenate([[0], el[:, 0]])
    res["ux_el"] = np.concatenate([[0], el[:, 1]])
    for a in (1.0, 2.0, 4.0, 8.0):
        i = np.argmin(np.abs(res["alpha"] - a))
        print(f"    alpha = {a:3.0f}: tip w/L = {res['w'][i]:.4f} (elastica {res['w_el'][i]:.4f}, "
              f"linear {a * w_lin:.4f}),  tip shortening u/L = {res['ux'][i]:.4f} (elastica {res['ux_el'][i]:.4f})")
    return res


def strain_energy_density(m, u):
    return nlfem.energy_density(m.deformation_gradient(u), m.mu, m.lam)


def axial_strain(m, u):
    """Green-Lagrange E_XX = (C_XX - 1) / 2 per element: stretch along the strip's material axis."""
    F = m.deformation_gradient(u)
    return 0.5 * (F[:, 0, 0] ** 2 + F[:, 1, 0] ** 2 - 1)


def outline(nx, ny):
    """Boundary node loop of a rect_mesh(nx, ny) (node k = i + j (nx + 1))."""
    b = [i for i in range(nx + 1)]
    b += [nx + j * (nx + 1) for j in range(1, ny + 1)]
    b += [i + ny * (nx + 1) for i in range(nx - 1, -1, -1)]
    b += [j * (nx + 1) for j in range(ny - 1, 0, -1)]
    return np.array(b)


def plot_deformed(c, res, a_res):
    m = c["model"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    X = m.nodes
    ax.triplot(mtri.Triangulation(X[:, 0], X[:, 1], m.tris), color="#c9ced8", lw=0.4)
    levels = [1.0, 2.0, 4.0]
    for a, col in zip(levels, ["#9aa3e6", "#6f79d6", C_FEM]):
        x = X + res["u"][a].reshape(-1, 2)
        ax.triplot(mtri.Triangulation(x[:, 0], x[:, 1], m.tris), color=col, lw=0.35, alpha=0.8)
        ax.annotate(f"α = {a:g}", x[c["tip"]], textcoords="offset points", xytext=(6, -2), fontsize=9, color=col)
    a = 8.0
    x = X + res["u"][a].reshape(-1, 2)
    E11 = axial_strain(m, res["u"][a])
    vmax = np.percentile(np.abs(E11), 98)
    tp = ax.tripcolor(mtri.Triangulation(x[:, 0], x[:, 1], m.tris), facecolors=E11, cmap="RdBu_r",
                      vmin=-vmax, vmax=vmax, shading="flat")
    ax.annotate("α = 8", x[c["tip"]], textcoords="offset points", xytext=(6, -4), fontsize=9)
    cb = fig.colorbar(tp, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("axial Green–Lagrange strain $E_{XX}$ (α = 8)")
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 11.5); ax.set_ylim(-8.6, 1.6)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("(a) cantilever, dead end load: undeformed (grey) and deformed meshes")
    # arch snapshots
    ax = axes[1]
    am = a_res["setup"]["model"]
    lams, us, w = a_res["lam"], a_res["u"], a_res["w"]
    imax = a_res["i_max"]
    picks = [(0, "#b8bfcc", "undeformed"), (imax, C_FVM, "limit point"),
             (a_res["i_min"], C_FDM, "load minimum"), (len(lams) - 1, C_FEM, "after snap-through")]
    ob = outline(*a_res["setup"]["nxny"])
    for i, col, lab in picks:
        x = am.nodes + us[i].reshape(-1, 2)
        for sgn in (1, -1):                                     # mirror the half model
            ax.fill(sgn * x[ob, 0], x[ob, 1], color=col, alpha=0.75, lw=0,
                    label=f"{lab}: w = {max(w[i], 0):.2f}, λ = {lams[i]:.4f}" if sgn == 1 else None)
    ax.plot([0, 0], [-1.2, 1.4], color="k", lw=0.6, ls=":")
    ax.annotate("crown load", (0, 1.15), xytext=(0, 1.9), ha="center", fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_aspect("equal"); ax.set_xlim(-10.5, 10.5); ax.set_ylim(-4.6, 2.2)
    ax.legend(loc="lower center", fontsize=8, frameon=False, ncol=2)
    ax.set_title("(b) shallow arch, crown load: shapes along the arc-length path")
    ax.set_xlabel("x")
    fig.tight_layout()
    save(fig, "nlfem_deformed.png")


def make_gif(c, res):
    m = c["model"]
    X = m.nodes
    alphas = [a for a in res["u"] if a > 0]
    frames = [0.0] + alphas + [alphas[-1]] * 6
    vmax = np.percentile(np.abs(axial_strain(m, res["u"][alphas[-1]])), 98)
    fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=ANIM_DPI)

    def draw(k):
        ax.clear()
        a = frames[k]
        x = X + res["u"][a].reshape(-1, 2)
        ax.triplot(mtri.Triangulation(X[:, 0], X[:, 1], m.tris), color="#d5d9e0", lw=0.3)
        ax.tripcolor(mtri.Triangulation(x[:, 0], x[:, 1], m.tris), facecolors=axial_strain(m, res["u"][a]),
                     cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="flat", edgecolors="k", linewidth=0.08)
        ax.text(0.2, -8.4, "colour: axial strain E_XX (red tension, blue compression)", fontsize=7.5, color="#555")
        i = np.argmin(np.abs(res["alpha"] - a))
        ax.set_title(f"P L²/EI = {a:4.2f}    tip deflection w/L = {res['w'][i]:.3f}  (linear: {a * res['w_lin']:.3f})",
                     fontsize=9)
        ax.set_aspect("equal"); ax.set_xlim(-0.5, 11); ax.set_ylim(-8.8, 1.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    path = os.path.join(IMG, "nlfem_bending.webp")
    anim.save(path, writer=WebPWriter(fps=6), dpi=ANIM_DPI)
    plt.close(fig)
    print(f"    wrote nlfem_bending.webp ({os.path.getsize(path) / 1024:.0f} kB)")


# ---------------------------------------------------------------------------
# (b) full vs modified Newton, (c) line search
# ---------------------------------------------------------------------------

def run_newton_demo(c, res):
    m, fixed, f_hat = c["model"], c["fixed"], c["f_hat"]
    u0 = res["u"][2.0]
    a1 = 2.05
    ref = np.linalg.norm(a1 * f_hat[~fixed])
    _, full = nlfem.newton(m, u0, fixed, u0, a1 * f_hat)
    _, modi = nlfem.newton(m, u0, fixed, u0, a1 * f_hat, modified=True, maxit=200)
    rf, rm = np.array(full["res"]) / ref, np.array(modi["res"]) / ref
    print(f"(b) increment alpha 2.00 -> {a1}: full Newton {full['iters']} its, modified Newton {modi['iters']} its")
    print("    k   full |R|/|F|   energy |du.R|   q = r_k+1/r_k^2    modified |R|/|F|   r_k+1/r_k")
    for k in range(max(len(rf), 8)):
        s = f"    {k:<3d}"
        if k < len(rf):
            e = full["energy"][k] if k < len(full["energy"]) else float("nan")
            q = rf[k] / rf[k - 1] ** 2 if k > 0 else float("nan")
            s += f" {rf[k]:12.3e}   {e:12.3e}   {q:12.3g}"
        else:
            s += " " * 46
        if k < len(rm):
            s += f"       {rm[k]:12.3e}   " + (f"{rm[k] / rm[k - 1]:.3f}" if k > 0 else "")
        print(s)
    # (c) the whole load alpha = 8 in ONE step, from the undeformed state
    ref8 = np.linalg.norm(8 * f_hat[~fixed])
    _, plain = nlfem.newton(m, np.zeros(m.ndof), fixed, np.zeros(m.ndof), 8 * f_hat, maxit=60)
    u_ls, ls = nlfem.newton(m, np.zeros(m.ndof), fixed, np.zeros(m.ndof), 8 * f_hat, maxit=60, use_line_search=True)
    print(f"(c) alpha = 8 in one step: plain Newton -> {plain.get('failure', 'converged')} after "
          f"{plain['iters']} iteration(s); with line search: converged = {ls['converged']} in {ls['iters']} its")
    print("    line-search step lengths eta:", " ".join(f"{e:g}" for e in ls["eta"]))
    i8 = np.argmin(np.abs(res["alpha"] - 8))
    print(f"    tip w/L one-step = {-u_ls[2 * c['tip'] + 1] / c['L']:.5f}, 32 load steps = {res['w'][i8]:.5f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    ax.semilogy(range(len(rf)), rf, "o-", color=C_FEM, label=f"full Newton ({full['iters']} its)")
    ax.semilogy(range(len(rm)), rm, "s-", color=C_FVM, ms=3.5, lw=1, label=f"modified Newton ({modi['iters']} its)")
    ax.axhline(m.force_floor / ref, color=C_GREY, ls=":", lw=1)
    ax.text(6, m.force_floor / ref * 1.8, "round-off floor", ha="left", fontsize=8, color=C_GREY)
    ax.set_xlabel("iteration k"); ax.set_ylabel("|R| / |F_ext|")
    ax.set_title("(b) one load increment, α = 2.00 → 2.05")
    ax.legend(frameon=False)
    ax = axes[1]
    r8 = np.array(ls["res"]) / ref8
    ax.semilogy(range(len(r8)), r8, "o-", color=C_FEM, label=f"Newton + backtracking line search ({ls['iters']} its)")
    for k, eta in enumerate(ls["eta"]):
        if eta < 1:
            ax.annotate(f"η={eta:g}", (k + 1, r8[k + 1]), textcoords="offset points", xytext=(3, 5), fontsize=7, color=C_FEM)
    rp = np.array(plain["res"]) / ref8
    ax.semilogy(range(len(rp)), rp, "x-", color=C_FVM, ms=8, mew=2,
                label="plain Newton: element inverted (det F ≤ 0)" if "inverted" in plain.get("failure", "")
                else "plain Newton")
    ax.set_xlabel("iteration k"); ax.set_ylabel("|R| / |F_ext|")
    ax.set_title("(c) hard step: full load α = 8 applied at once")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    save(fig, "nlfem_newton.png")
    return dict(full=full, modi=modi, rf=rf, rm=rm, plain=plain, ls=ls)


# ---------------------------------------------------------------------------
# (d) shallow arch: load control vs displacement control vs arc-length
# ---------------------------------------------------------------------------

def run_arch():
    a = arch()
    m, fixed, f_hat, crown = a["model"], a["fixed"], a["f_hat"], a["crown"]
    dof = 2 * crown + 1
    t0 = time.time()
    lam, us, its = nlfem.arc_length(m, f_hat, fixed, ds=0.05, nsteps=200, ds_max=0.2, lam_stop=0.036)
    w = -us[:, dof]
    i_max = int(np.argmax(np.diff(lam) < 0))                  # first step where the load drops
    i_min = i_max + int(np.argmin(lam[i_max:]))               # bottom of the descending branch
    assert lam[-1] > lam[i_max], "arc-length did not get past the snap-through"
    print(f"(d) arch, arc-length: {len(lam) - 1} steps in {time.time() - t0:.2f} s, "
          f"iterations per step {its[1:].min()}-{its[1:].max()}")
    print(f"    limit point lam_max = {lam[i_max]:.5f} at w = {w[i_max]:.3f}; "
          f"load minimum {lam[i_min]:.5f} at w = {w[i_min]:.3f}")
    # displacement control: prescribe the crown deflection, read the load as the reaction
    t0 = time.time()
    fixed_d = fixed.copy(); fixed_d[dof] = True
    u = np.zeros(m.ndof)
    wd, ld, itd = [0.0], [0.0], []
    for wi in np.arange(0.1, w.max() + 1e-9, 0.1):
        target = u.copy(); target[dof] = -wi
        u, info = nlfem.newton(m, u, fixed_d, target, np.zeros(m.ndof))
        assert info["converged"]
        wd.append(wi); ld.append(-m.internal_force(u)[dof]); itd.append(info["iters"])
    print(f"    displacement control: {len(itd)} steps in {time.time() - t0:.2f} s, "
          f"max load {max(ld):.5f}, iterations per step {min(itd)}-{max(itd)}")
    # load control: increase lam; past the limit point Newton has to jump (or fails)
    u = np.zeros(m.ndof)
    wl, ll, jump = [0.0], [0.0], None
    for li in np.arange(0.002, 0.0301, 0.002):
        u_new, info = nlfem.newton(m, u, fixed, u, li * f_hat, maxit=40)
        if not info["converged"]:
            jump = (li, "failed: " + info.get("failure", ""))
            break
        if -u_new[dof] - wl[-1] > 0.5:
            jump = (li, f"jumped from w = {wl[-1]:.2f} to w = {-u_new[dof]:.2f} in {info['iters']} its")
        u = u_new
        wl.append(-u[dof]); ll.append(li)
    print(f"    load control: lam = {jump[0]:.3f}: {jump[1]}" if jump else "    load control: no jump")
    return dict(setup=a, lam=lam, u=us, w=w, i_max=i_max, i_min=i_min, its=its,
                wd=np.array(wd), ld=np.array(ld), wl=np.array(wl), ll=np.array(ll), jump=jump)


def plot_load_curves(c, res, a_res):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    al = res["alpha"]
    ax.plot(al, al * res["w_lin"], "--", color=C_GREY, label="linear FEM (small strain)")
    ax.plot(al, res["w_el"], "-", color="#222222", lw=1, label="elastica (inextensible beam)")
    ax.plot(al, res["w"], "o-", color=C_FEM, ms=3.5, label="nonlinear FEM: deflection w/L")
    ax.plot(al, res["ux"], "s-", color=C_FVM, ms=3, label="nonlinear FEM: shortening u/L")
    ax.plot(al, res["ux_el"], "-", color="#222222", lw=1)
    ax.set_xlabel("load  P L² / EI"); ax.set_ylabel("tip displacement / L")
    ax.set_ylim(0, 1.2); ax.set_xlim(0, 8.2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("(a) cantilever: the response stiffens as the strip rotates")
    ax = axes[1]
    ax.plot(a_res["w"], a_res["lam"], "-", color=C_FEM, lw=1.8, label="arc-length (Crisfield)")
    ax.plot(a_res["wd"], a_res["ld"], "o", color=C_FDM, ms=4, mfc="none", label="displacement control")
    ax.plot(a_res["wl"], a_res["ll"], "s", color=C_FVM, ms=4, label="load control (converged steps)")
    if a_res["jump"]:
        lj = a_res["jump"][0]
        k = int(np.argmax(a_res["ll"] >= lj - 1e-12))          # first load-control point at lam_jump
        if "jumped" in a_res["jump"][1] and k > 0:
            ax.annotate("", xy=(a_res["wl"][k], lj), xytext=(a_res["wl"][k - 1], lj),
                        arrowprops=dict(arrowstyle="->", color=C_FVM, ls="--"))
        what = "jumps" if "jumped" in a_res["jump"][1] else "fails"
        ax.text(a_res["w"][a_res["i_max"]] + 0.08, lj * 1.06, f"load control {what} at λ = {lj:.3f} > λ_max",
                color=C_FVM, fontsize=8.5)
    i = a_res["i_max"]
    ax.plot(a_res["w"][i], a_res["lam"][i], "*", color="k", ms=10)
    ax.annotate("limit point λ_max", (a_res["w"][i], a_res["lam"][i]), textcoords="offset points",
                xytext=(8, -14), fontsize=8.5)
    ax.set_xlabel("crown deflection w"); ax.set_ylabel("load factor λ (half model)")
    ax.set_xlim(0, a_res["w"].max() * 1.02); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center")
    ax.set_title("(b) shallow arch: snap-through")
    fig.tight_layout()
    save(fig, "nlfem_load_curve.png")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    c = cantilever()
    print(f"cantilever mesh: {len(c['model'].nodes)} nodes, {len(c['model'].tris)} P1 triangles, "
          f"{int((~c['fixed']).sum())} free dofs")
    res = run_cantilever(c)
    run_newton_demo(c, res)
    a_res = run_arch()
    plot_deformed(c, res, a_res)
    plot_load_curves(c, res, a_res)
    make_gif(c, res)
    for f in ("nlfem_deformed.png", "nlfem_newton.png", "nlfem_load_curve.png", "nlfem_bending.webp"):
        print(f"    {f}: {os.path.getsize(os.path.join(IMG, f)) / 1024:.0f} kB")
    print(f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
