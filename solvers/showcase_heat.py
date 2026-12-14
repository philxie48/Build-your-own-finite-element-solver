"""Showcase: the Modelling case-study bracket through one machine heating cycle.

    python -m solvers.showcase_heat        (from the repository root, about 20 s)

Physics
  An aluminium strap, 100 x 30 mm in plane and d = 5 mm thick, with an 8 mm bolt hole
  (hole A) centred 10 mm from the hot end (x = 90 mm, y = 15 mm).  Bi = h d / k ~ 3e-4,
  so the temperature is uniform through the thickness and the in-plane field obeys

      rho c dT/dt = k (T_xx + T_yy) - (2 h / d) (T - T_inf)

  (the two faces lose heat to still air; the loss is a volumetric sink per unit
  thickness).  Boundary conditions, as in the case-study figure and the
  boundary-condition table of Modelling Step 5:
    * frame end, the end face x = 0:      T = 20 C (the frame is a large cool mass)
    * hole A, clamped area under the washer (8 < diameter < 16 mm, ~150 mm^2):
                                          T = T_machine(t), perfect contact
    * hole surface, long edges, hot end face: insulated (their area is small
      compared with the faces, whose loss is already in the sink term)
  T_machine: 20 C -> 120 C linearly in 10 min, hold 20 min, back to 20 C in 10 min,
  rest 10 min (one 50-minute cycle).  Start: everything at 20 C.

Scheme
  Cell-centred finite volumes (two-point flux, as in fvm.py) on a uniform grid of
  h = 0.2 mm square cells (500 x 150).  A cell whose centre lies inside the hole is
  removed (no flux through its faces: insulated, staircase boundary); a cell whose
  centre lies under the washer is a Dirichlet cell held at T_machine.  The end face
  x = 0 is a Dirichlet face (half-cell distance h/2).  Crank-Nicolson in time with a
  fixed step (the matrix is factorised once).  The machine curve is continuous but
  its slope jumps at the start and end of each ramp; there CN would ring slightly
  (an undershoot below 20 C), so the step after each kink is replaced by two
  backward-Euler half steps (Rannacher start-up), which reuse the same matrix.

Checks printed by this script (the full set is tests/test_showcase_heat.py)
  * 1D fin: hole and clamp removed, end face x = L held hot, end face x = 0
    insulated: the steady 2D solution must equal T(x) = cosh(m x)/cosh(m L),
    m^2 = 2h/(k d); far/near ratio 1/cosh(mL) = 0.877 (Modelling Step 1).
  * energy balance over the cycle: heat in at the clamp = heat out to the frame
    + heat lost to air + heat stored, to round-off.

Output:  docs/assets/img/physics/showcase_heat.webp
"""

import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle

from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")

# ---- bracket data (Modelling case study) -----------------------------------------
K_AL, RHO, CP = 150.0, 2700.0, 900.0     # W/(m K), kg/m^3, J/(kg K)
L, W, D = 0.100, 0.030, 0.005            # strap length, width, thickness (m)
H_AIR = 10.0                             # natural convection, W/(m^2 K), each face
T_INF = 20.0                             # air and frame temperature (C)
HOLE_X, HOLE_Y = 0.090, 0.015            # hole A centre (m)
R_HOLE, R_WASHER = 0.004, 0.008          # bolt hole and washer (clamped annulus) radii
T_HOT = 120.0
T_RAMP, T_HOLD, T_REST = 600.0, 1200.0, 600.0
T_CYCLE = 2 * T_RAMP + T_HOLD + T_REST   # 3000 s


def machine_T(t):
    """Machine (component) temperature over one cycle: ramp up, hold, ramp down, rest."""
    t = np.asarray(t, dtype=float)
    up = np.clip(t / T_RAMP, 0, 1)
    down = np.clip((t - T_RAMP - T_HOLD) / T_RAMP, 0, 1)
    return T_INF + (T_HOT - T_INF) * (up - down)


def fin_m():
    """Fin parameter m = sqrt(2h/(k d)) (1/m); mL = 0.516 for the bracket."""
    return np.sqrt(2 * H_AIR / (K_AL * D))


# ---- discretisation ---------------------------------------------------------------
def build(h, hole=True, clamp=True, frame_end="dirichlet", hot_face=False):
    """Assemble the finite-volume operator on square cells of size h.

    Unknowns are theta = T - T_inf in the FREE cells.  Per free cell P (all terms
    per unit time, in W):
        C dtheta_P/dt = sum_Q G (theta_Q - theta_P)          free neighbours
                      + sum_D G_D (theta_D - theta_P)        Dirichlet clamp cells / faces
                      - H theta_P                            two faces to air
    with C = rho c d h^2, G = k d (face h, distance h), G_D = k d for a clamp
    cell and 2 k d for an end face (distance h/2), H = 2 h_air h^2.

    Returns a dict with the matrix A (so that C dtheta/dt = -A theta + b), the
    vectors gc (coupling to the clamp temperature), gf (to the frame face),
    gh (to a hot end face), H, C, and the grid/index arrays.
    """
    nx, ny = int(round(L / h)), int(round(W / h))
    xc, yc = (np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(xc, yc, indexing="ij")              # [i, j] = (x_i, y_j)
    r = np.hypot(X - HOLE_X, Y - HOLE_Y)
    solid = ~(r < R_HOLE) if hole else np.ones_like(X, bool)
    clampm = solid & (r < R_WASHER) if clamp else np.zeros_like(X, bool)
    free = solid & ~clampm
    idx = -np.ones((nx, ny), int)
    idx[free] = np.arange(free.sum())
    n = int(free.sum())

    G = K_AL * D
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    gc = np.zeros(n)                                       # coefficient of theta_clamp
    # interior faces in x and y: pairs (P, Q) of neighbouring cells
    for (P, Q) in (((slice(0, -1), slice(None)), (slice(1, None), slice(None))),
                   ((slice(None), slice(0, -1)), (slice(None), slice(1, None)))):
        fp, fq = free[P], free[Q]
        cp, cq = clampm[P], clampm[Q]
        ip, iq = idx[P], idx[Q]
        both = fp & fq                                     # free-free: symmetric pair
        a, b = ip[both], iq[both]
        rows += [a, b]; cols += [b, a]; vals += [np.full(a.size, -G)] * 2
        np.add.at(diag, a, G); np.add.at(diag, b, G)
        for f_, c_, i_ in ((fp, cq, ip), (fq, cp, iq)):    # free cell next to a clamp cell
            m = f_ & c_
            np.add.at(diag, i_[m], G); np.add.at(gc, i_[m], G)

    gf, gh = np.zeros(n), np.zeros(n)
    left, right = idx[0, :], idx[-1, :]
    if frame_end == "dirichlet":                           # end face x = 0 at T_inf
        ok = left >= 0
        diag[left[ok]] += 2 * G; gf[left[ok]] += 2 * G
    if hot_face:                                           # end face x = L hot (1D check)
        ok = right >= 0
        diag[right[ok]] += 2 * G; gh[right[ok]] += 2 * G

    H = 2 * H_AIR * h * h
    diag += H
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n))
    return dict(A=A, gc=gc, gf=gf, gh=gh, H=H, C=RHO * CP * D * h * h, h=h,
                nx=nx, ny=ny, xc=xc, yc=yc, free=free, clamp=clampm, solid=solid, idx=idx, n=n)


def steady(op, theta_clamp=0.0, theta_hot=0.0):
    """Steady state: A theta = gc theta_clamp + gh theta_hot."""
    b = op["gc"] * theta_clamp + op["gh"] * theta_hot
    return spla.spsolve(op["A"].tocsc(), b)


def to_field(op, theta, theta_clamp):
    """Cell array of temperatures (C) with NaN in the hole."""
    T = np.full((op["nx"], op["ny"]), np.nan)
    T[op["free"]] = T_INF + theta
    T[op["clamp"]] = T_INF + theta_clamp
    return T


def run_cycle(h=0.2e-3, dt=2.0, t_end=T_CYCLE, save_every=None):
    """Crank-Nicolson over one machine cycle.

    Discrete balance per step (summed over free cells, internal fluxes cancel):
        C sum(theta^{n+1} - theta^n) = dt * mean over n, n+1 of
              [ sum gc (theta_c - theta)  -  sum gf theta  -  H sum theta ]
    so the bookkeeping below closes to round-off.

    Returns times, probe temperatures, energy ledger (J) and saved fields.
    """
    op = build(h)
    A, C, gc, gf, H = op["A"], op["C"], op["gc"], op["gf"], op["H"]
    n = op["n"]
    lhs = (sp.identity(n, format="csc") * C + 0.5 * dt * A).tocsc()
    rhs_m = (sp.identity(n, format="csr") * C - 0.5 * dt * A).tocsr()
    lu = spla.splu(lhs)

    def flows(theta, thc):
        """Heat flows (W): in from the clamp, out to the frame, out to air."""
        return np.dot(gc, thc - theta), np.dot(gf, theta), H * theta.sum()

    # probes (cell indices): frame-end fixing, mid-strap, strap edge beside the hole
    def cell(x, y):
        return op["idx"][int(x / h), int(y / h)]
    probes = {"frame fixing (x = 10 mm)": cell(0.010, 0.015),
              "mid-strap (x = 50 mm)": cell(0.050, 0.015),
              "edge beside hole (x = 90, y = 0.5 mm)": cell(0.090, 0.0005)}

    nsteps = int(round(t_end / dt))
    theta = np.zeros(n)
    t = 0.0
    ts, Tm, P = [0.0], [T_INF], {k: [T_INF] for k in probes}
    Qin = Qframe = Qair = 0.0
    led = [(0.0, 0.0, 0.0, 0.0)]
    E0 = C * theta.sum()
    f_old = flows(theta, 0.0)
    saved = [(0.0, to_field(op, theta, 0.0))] if save_every else []
    kinks = (0.0, T_RAMP, T_RAMP + T_HOLD, 2 * T_RAMP + T_HOLD)   # slope jumps of T_machine
    for k in range(1, nsteps + 1):
        t_old = t
        th_c_old = machine_T(t_old) - T_INF
        t = k * dt
        th_c = machine_T(t) - T_INF
        if any(abs(t_old - tk) < 1e-9 for tk in kinks):
            # Rannacher start-up: CN rings (slightly, but past the max principle) after a
            # jump in the boundary data's slope, so the step that starts at a kink is
            # replaced by two backward-Euler half steps.  Their matrix C + (dt/2) A is
            # the CN left-hand side, so the same factorisation serves.
            fl = []
            for tt in (t_old + 0.5 * dt, t):
                thc_h = machine_T(tt) - T_INF
                theta = lu.solve(C * theta + 0.5 * dt * gc * thc_h)
                fl.append(flows(theta, thc_h))
            f_new = fl[1]
            Qin += 0.5 * dt * (fl[0][0] + fl[1][0])
            Qframe += 0.5 * dt * (fl[0][1] + fl[1][1])
            Qair += 0.5 * dt * (fl[0][2] + fl[1][2])
        else:
            b = rhs_m @ theta + 0.5 * dt * gc * (th_c_old + th_c)
            theta = lu.solve(b)
            f_new = flows(theta, th_c)
            Qin += 0.5 * dt * (f_old[0] + f_new[0])
            Qframe += 0.5 * dt * (f_old[1] + f_new[1])
            Qair += 0.5 * dt * (f_old[2] + f_new[2])
        f_old = f_new
        ts.append(t); Tm.append(T_INF + th_c)
        for key, c in probes.items():
            P[key].append(T_INF + theta[c])
        led.append((Qin, Qframe, Qair, C * theta.sum() - E0))
        if save_every and k % save_every == 0:
            saved.append((t, to_field(op, theta, th_c)))
    return dict(op=op, t=np.array(ts), Tm=np.array(Tm), probes={k: np.array(v) for k, v in P.items()},
                ledger=np.array(led), saved=saved, theta=theta)


def balance_error(ledger):
    """max |in - frame - air - stored| / max(in) over the run."""
    Qin, Qf, Qa, Es = ledger.T
    return np.abs(Qin - Qf - Qa - Es).max() / np.abs(Qin).max()


def fin_check(h=0.2e-3):
    """1D fin: no hole, end x = L held at theta = 1, end x = 0 insulated.
    Exact: theta(x) = cosh(m x)/cosh(m L).  Returns max error and the far/near ratio."""
    op = build(h, hole=False, clamp=False, frame_end="insulated", hot_face=True)
    th = steady(op, theta_hot=1.0).reshape(op["nx"], op["ny"])   # free = all cells, i-major order
    m = fin_m()
    exact = np.cosh(m * op["xc"]) / np.cosh(m * L)
    err = np.abs(th - exact[:, None]).max()
    # far-end (x = 0) value: extrapolate the two first cell centres to the insulated face
    ratio = th[0, 0] + (th[0, 0] - th[1, 0]) / 8          # zero-slope quadratic fit
    return err, ratio, 1 / np.cosh(m * L), np.abs(th - th[:, :1]).max()


# ---- animation --------------------------------------------------------------------
def render(res, path, n_frames=60):
    op = res["op"]
    saved = res["saved"]
    step = max(1, len(saved) // n_frames)
    frames = saved[::step]
    if frames[-1][0] != saved[-1][0]:
        frames.append(saved[-1])
    t, Tm, P, led = res["t"], res["Tm"], res["probes"], res["ledger"]
    x_mm, y_mm = op["xc"] * 1e3, op["yc"] * 1e3
    ext = [0, L * 1e3, 0, W * 1e3]

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig = plt.figure(figsize=(8.6, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.45, 1.0],
                          left=0.075, right=0.97, top=0.9, bottom=0.09, hspace=0.42, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    axt = fig.add_subplot(gs[1, 0])
    axe = fig.add_subplot(gs[1, 1])
    axe.axis("off")

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("white")
    T0 = frames[0][1]
    im = ax.imshow(T0.T, origin="lower", extent=ext, cmap=cmap, vmin=20, vmax=120,
                   interpolation="bilinear", aspect="equal")
    ax.add_patch(Circle((HOLE_X * 1e3, HOLE_Y * 1e3), R_HOLE * 1e3, fc="white", ec="#1d2330", lw=1.0))
    ax.add_patch(Circle((HOLE_X * 1e3, HOLE_Y * 1e3), R_WASHER * 1e3, fc="none", ec="#7fd4ff", lw=1.0, ls="--"))
    ax.add_patch(Rectangle((-3.0, -1.5), 3.0, 33, fc="#cfd3db", ec="#8a92a3", hatch="////", lw=0.8, clip_on=False))
    ax.set_xlim(-3.0, 100); ax.set_ylim(0, 30)
    ax.set_xlabel("x (mm)  — frame end (20 °C) on the left, machine end with hole A on the right", fontsize=9)
    ax.set_ylabel("y (mm)")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.set_label("T (°C)")
    cont = [None]
    levels = np.arange(30, 120, 10)
    ttl = fig.suptitle("", fontsize=11.5, y=0.975)

    colors = ["#2f5bd3", "#2e9a4f", "#d9822b"]
    axt.plot(t / 60, Tm, color="#c4532f", lw=1.4, ls="--", label="machine / clamp (imposed)")
    lines = []
    for (key, v), c in zip(P.items(), colors):
        axt.plot(t / 60, v, color=c, lw=0.8, alpha=0.25)
        lines.append(axt.plot([], [], color=c, lw=1.8, label=key)[0])
    cur = axt.axvline(0, color="#1d2330", lw=0.8)
    axt.set_xlim(0, t[-1] / 60); axt.set_ylim(15, 125)
    axt.set_xlabel("time (min)"); axt.set_ylabel("T (°C)")
    axt.grid(color="#e8e5dd", lw=0.6)
    axt.set_title("Temperatures at the probes", fontsize=10)
    h_, l_ = axt.get_legend_handles_labels()
    axe.legend(h_, l_, fontsize=7.8, loc="upper left", bbox_to_anchor=(-0.03, 1.08), frameon=False)

    txt = axe.text(0.0, 0.62, "", va="top", ha="left", family="monospace", fontsize=7.8,
                   transform=axe.transAxes)

    ti = {round(tt, 6): k for k, tt in enumerate(t)}

    def update(fi):
        tt, T = frames[fi]
        k = ti[round(tt, 6)]
        im.set_data(T.T)
        if cont[0] is not None:
            cont[0].remove()
        Tf = np.where(np.isnan(T), np.nanmax(T), T)
        cont[0] = ax.contour(x_mm, y_mm, Tf.T, levels=levels, colors="white", linewidths=0.6, alpha=0.75)
        ttl.set_text(f"Bracket through one machine cycle   t = {tt / 60:4.1f} min,  machine {Tm[k]:5.1f} °C")
        for line, v in zip(lines, P.values()):
            line.set_data(t[:k + 1] / 60, v[:k + 1])
        cur.set_xdata([tt / 60, tt / 60])
        Qin, Qf, Qa, Es = led[k]
        err = Qin - Qf - Qa - Es
        txt.set_text("Energy ledger since t = 0 (kJ)\n"
                     f"  in at the clamp   {Qin / 1e3:8.3f}\n"
                     f"  out to the frame  {Qf / 1e3:8.3f}\n"
                     f"  lost to air       {Qa / 1e3:8.3f}\n"
                     f"  stored in strap   {(Es if abs(Es) > 0.5 else 0.0) / 1e3:8.3f}\n"
                     f"  in-out-lost-stored {err:9.1e} J\n"
                     "CN finite volumes, 500 × 150 cells, Δt = 2 s\n"
                     "h = 10 W/m²K per face; isotherms every 10 °C\n"
                     "dashed circle: washer, held at T_machine")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=WebPWriter(fps=8, quality=82, hold_last_ms=2500), dpi=ANIM_DPI * 0.95)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1024:.0f} kB, {len(frames)} frames)")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    m = fin_m()
    err, ratio, exact_ratio, ydev = fin_check()
    print(f"1D fin check (no hole, x = L hot, x = 0 insulated), mL = {m * L:.4f}:")
    print(f"  max |theta - cosh(mx)/cosh(mL)| = {err:.1e}, far/near ratio {ratio:.5f} vs 1/cosh(mL) = {exact_ratio:.5f}, "
          f"variation across the width {ydev:.1e}")
    t1 = time.time()
    res = run_cycle(save_every=25)
    led = res["ledger"]
    print(f"cycle: {res['op']['n']} free cells, {len(res['t']) - 1} CN steps in {time.time() - t1:.1f} s")
    Qin, Qf, Qa, Es = led[-1]
    print(f"  energy over the cycle: in {Qin / 1e3:.3f} kJ, frame {Qf / 1e3:.3f} kJ, air {Qa / 1e3:.3f} kJ, "
          f"stored {Es / 1e3:.4f} kJ; max balance error {balance_error(led):.1e} (relative)")
    for key, v in res["probes"].items():
        print(f"  {key}: max {v.max():.1f} C at t = {res['t'][v.argmax()] / 60:.1f} min")
    render(res, os.path.join(IMG, "showcase_heat.webp"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
