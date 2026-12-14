"""Showcase: an electro-thermal hot spot in a thin copper strip with a hole and a notch.

    python -m solvers.showcase_hotspot        (from the repository root, about 3 minutes)

Physics
  A copper foil strip, L x W = 100 x 20 mm and t = 0.1 mm thick, carries a DC current
  I = 120 A (nominal current density j0 = I/(W t) = 60 A/mm^2, the range of foil conductors,
  fuse elements and wide PCB tracks; a thick busbar runs at 1-4 A/mm^2).  It has a 8 mm hole
  on its centre line at x = 40 mm and a semicircular 4 mm-radius notch in its lower edge at
  x = 65 mm.  Both ends are clamped in massive terminals: they are the electrodes, and they
  stay at the ambient 20 C.  Both faces lose heat to forced air, h = 100 W/(m^2 K).
  The strip is thin (Bi = h t / k ~ 3e-5), so phi and T are uniform through the thickness:

      steady conduction        div( sigma(T) grad phi ) = 0                 (the current settles
                                                                             in ~1e-14 s: quasi-static)
      transient heat     rho c t dT/dt = div( k t grad T ) + t sigma |grad phi|^2 - 2 h (T - T_inf)

  with the resistivity of copper rising linearly with temperature (two-way coupling),

      sigma(T) = sigma0 / (1 + alpha_R (T - T0)),  sigma0 = 5.96e7 S/m, alpha_R = 0.0039 /K, T0 = 20 C

  The current I is held fixed (the strip is one element of a circuit), so a hotter strip
  dissipates more: P = I^2 R(T).  Electrical BCs: phi = V (unknown, set by I) on x = 0 and
  phi = 0 on x = L; long edges, hole and notch insulated.  Thermal BCs: T = T_inf on the
  clamped ends; edges, hole and notch insulated (their area is negligible next to the faces).
  The strip starts at 20 C when the current is switched on.

Scheme
  Cell-centred finite volumes on square cells of 0.1 mm (1000 x 200).  The hole and notch are
  not staircased: every cell face conducts in proportion to the part of it that lies in the
  metal (face apertures, the cut-cell scheme of the page's live demo), and every cell stores
  heat and loses it to the air in proportion to its metal area.  Face conductances use the
  harmonic mean of the two cells' sigma.  The Joule heat is computed per FACE, g (phi_P - phi_Q)^2,
  and split half to each neighbour: summed over the cells it equals I^2 R = I V exactly (the
  discrete energy identity of the conduction matrix).  Time: Crank-Nicolson on the heat
  equation (matrix factorised once), with the Joule source at the half step extrapolated
  from the two previous steps (second order); the first step is replaced by two backward-
  Euler half steps (Rannacher start-up: the source jumps on at t = 0).  At every step
  the potential is re-solved with sigma(T): conjugate gradients preconditioned by the LU
  factors of the cold (T = 20 C) conduction matrix, warm-started from the previous step,
  converge in a few iterations because sigma changes by only ~20 %.

Checks printed by this script (the full set is tests/test_showcase_hotspot.py)
  * current crowding at a centred hole in a long strip vs the exact infinite-strip series
    values used by the page's demo (K = 2.1672 at d/W = 0.3, 2.5895 at d/W = 0.5);
  * steady energy balance: I^2 R = sum of sigma |grad phi|^2 = heat to the air + heat into
    the terminals, to round-off;
  * 1D strip (no hole): uniform Joule heating gives the fin solution with a uniform source,
    and with sigma(T) the exact two-way plateau theta0 / (1 - alpha_R theta0).

Output:  docs/assets/img/physics/showcase_hotspot.webp
"""

import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import map_coordinates
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle, Wedge

from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")

# ---- data -------------------------------------------------------------------------
SIG0 = 5.96e7            # electrical conductivity of copper at 20 C (S/m)
ALPHA_R = 0.0039         # temperature coefficient of resistivity (1/K), copper near 20 C
K_CU, RHO, CP = 400.0, 8960.0, 385.0   # W/(m K), kg/m^3, J/(kg K)
L, W, TH = 0.100, 0.020, 0.1e-3        # strip length, width, thickness (m)
H_AIR = 100.0            # forced air, each face (W/(m^2 K))
T_INF = 20.0             # ambient and terminal temperature (C)
I_TOT = 120.0            # current (A): j0 = 60 A/mm^2
HOLE = (0.040, 0.010, 0.004)     # centre x, centre y, radius (m)
NOTCH = (0.065, 0.000, 0.004)    # semicircular notch: a circle centred on the lower edge
CIRCLES = (HOLE, NOTCH)


# ---- geometry: face apertures and metal area fractions -----------------------------
def geometry(h, Lx=L, Wy=W, circles=CIRCLES, nsub=8):
    """Square cells of size h on [0, Lx] x [0, Wy] with circular cut-outs.

    ax[i, j]: metal fraction of the x-face at x = i h, y in [j h, (j+1) h]   (i = 0..nx)
    ay[i, j]: metal fraction of the y-face at y = j h, x in [i h, (i+1) h]   (j = 0..ny)
    f[i, j] : metal area fraction of cell (i, j) (nsub x nsub sub-samples)
    The long edges y = 0, Wy are insulated: ay[:, 0] = ay[:, ny] = 0.
    """
    nx, ny = int(round(Lx / h)), int(round(Wy / h))
    ax, ay = np.ones((nx + 1, ny)), np.ones((nx, ny + 1))
    xf, yf = np.arange(nx + 1) * h, np.arange(ny + 1) * h
    x0, y0 = np.arange(nx) * h, np.arange(ny) * h          # lower-left corners of the cells
    for (cx, cy, R) in circles:
        hf = np.sqrt(np.clip(R * R - (xf - cx) ** 2, 0, None))[:, None]   # half chord on x = xf
        ax -= np.clip(np.minimum(y0 + h, cy + hf) - np.maximum(y0, cy - hf), 0, None) / h
        hf = np.sqrt(np.clip(R * R - (yf - cy) ** 2, 0, None))[None, :]   # half chord on y = yf
        ay -= np.clip(np.minimum(x0[:, None] + h, cx + hf) - np.maximum(x0[:, None], cx - hf), 0, None) / h
    ax[ax < 1e-9] = 0.0
    ay[ay < 1e-9] = 0.0
    ay[:, 0] = ay[:, -1] = 0.0
    # area fractions, sub-sampled only in the cells near a circle
    f = np.ones((nx, ny))
    s = (np.arange(nsub) + 0.5) / nsub
    for (cx, cy, R) in circles:
        i0, i1 = max(int((cx - R) / h) - 1, 0), min(int((cx + R) / h) + 2, nx)
        j0, j1 = max(int((cy - R) / h) - 1, 0), min(int((cy + R) / h) + 2, ny)
        X = (np.arange(i0, i1)[:, None, None, None] + s[None, None, :, None]) * h
        Y = (np.arange(j0, j1)[None, :, None, None] + s[None, None, None, :]) * h
        out = ((X - cx) ** 2 + (Y - cy) ** 2 >= R * R).mean(axis=(2, 3))
        f[i0:i1, j0:j1] = np.minimum(f[i0:i1, j0:j1], out)
    open_ = (ax[:-1] + ax[1:] + ay[:, :-1] + ay[:, 1:]) > 0          # cell has a conducting face
    active = open_
    f = np.where(active & (f == 0), 0.5 / nsub ** 2, f)             # a sliver the sampling missed
    f[~active] = 0.0
    idx = -np.ones((nx, ny), int)
    idx[active] = np.arange(active.sum())
    return dict(h=h, nx=nx, ny=ny, ax=ax, ay=ay, f=f, active=active, idx=idx, n=int(active.sum()),
                xc=(np.arange(nx) + 0.5) * h, yc=(np.arange(ny) + 0.5) * h, Lx=Lx, Wy=Wy, circles=circles)


def face_conductances(g, c, thick):
    """Face conductances (W/K or S) for a cell coefficient field c (k or sigma, inactive
    cells ignored): interior faces aperture x harmonic mean x thickness; the end faces
    x = 0, Lx are Dirichlet faces at half a cell (factor 2)."""
    c = np.where(g["active"], c, 1.0)
    gx = np.zeros_like(g["ax"])
    gx[1:-1] = g["ax"][1:-1] * 2 * c[:-1] * c[1:] / (c[:-1] + c[1:]) * thick
    gx[0] = 2 * g["ax"][0] * c[0] * thick
    gx[-1] = 2 * g["ax"][-1] * c[-1] * thick
    gy = np.zeros_like(g["ay"])
    gy[:, 1:-1] = g["ay"][:, 1:-1] * 2 * c[:, :-1] * c[:, 1:] / (c[:, :-1] + c[:, 1:]) * thick
    return gx, gy


def assemble(g, gx, gy, extra_diag=None):
    """Sparse matrix of the two-point flux operator on the active cells; the end faces
    contribute to the diagonal only (Dirichlet)."""
    idx, n = g["idx"], g["n"]
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for P, Q, gf in ((idx[:-1, :], idx[1:, :], gx[1:-1, :]), (idx[:, :-1], idx[:, 1:], gy[:, 1:-1])):
        m = gf > 0
        a, b, v = P[m], Q[m], gf[m]
        rows += [a, b]; cols += [b, a]; vals += [-v, -v]
        np.add.at(diag, a, v); np.add.at(diag, b, v)
    for col in (0, -1):
        m = gx[col] > 0
        np.add.at(diag, idx[col][m], gx[col][m])
    if extra_diag is not None:
        diag += extra_diag
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def to_grid(g, v, fill=0.0):
    out = np.full((g["nx"], g["ny"]), fill)
    out[g["active"]] = v
    return out


def joule_cells(g, gx, gy, phi):
    """Joule heat per cell (W) for the potential phi (full grid, V = 1 on x = 0, 0 on x = Lx):
    each face dissipates g (phi_P - phi_Q)^2, half to each neighbour, end faces to their cell.
    The total equals I V exactly when phi solves the conduction equations."""
    q = np.zeros((g["nx"], g["ny"]))
    e = gx[1:-1] * (phi[:-1] - phi[1:]) ** 2
    q[:-1] += 0.5 * e; q[1:] += 0.5 * e
    e = gy[:, 1:-1] * (phi[:, :-1] - phi[:, 1:]) ** 2
    q[:, :-1] += 0.5 * e; q[:, 1:] += 0.5 * e
    q[0] += gx[0] * (1.0 - phi[0]) ** 2
    q[-1] += gx[-1] * phi[-1] ** 2
    return q


class Electric:
    """Steady conduction with sigma(T), at V = 1 (results are scaled to the current I)."""

    def __init__(self, g, sig0=SIG0, thick=TH):
        self.g, self.thick, self.sig0 = g, thick, sig0
        gx, gy = face_conductances(g, np.full((g["nx"], g["ny"]), sig0), thick)
        self.lu0 = spla.splu(assemble(g, gx, gy).tocsc())            # preconditioner
        self.M = spla.LinearOperator((g["n"], g["n"]), matvec=self.lu0.solve)
        self.phi = None
        self.iters = 0

    def solve(self, sigma, direct=False):
        """sigma: cell conductivities (full grid).  Returns phi (full grid), current I1 at V = 1,
        and the face conductances.  direct=True: sparse LU instead of preconditioned CG."""
        g = self.g
        gx, gy = face_conductances(g, sigma, self.thick)
        A = assemble(g, gx, gy)
        b = np.zeros(g["n"])
        m = gx[0] > 0
        np.add.at(b, g["idx"][0][m], gx[0][m])                       # phi = 1 on x = 0
        if direct:
            x = spla.splu(A.tocsc()).solve(b)
        else:
            x = self.lu0.solve(b) if self.phi is None else self.phi
            count = [0]
            x, info = spla.cg(A, b, x0=x, rtol=1e-12, atol=0.0, M=self.M, maxiter=200,
                              callback=lambda _: count.__setitem__(0, count[0] + 1))
            assert info == 0, "CG did not converge"
            self.iters += count[0]
        self.phi = x
        phi = to_grid(g, x)
        I1 = np.sum(gx[0] * (1.0 - phi[0]))
        return phi, I1, gx, gy


def sigma_of(theta):
    """sigma(T) = sigma0 / (1 + alpha_R (T - T0)), theta = T - T0 (T0 = T_inf = 20 C)."""
    return SIG0 / (1.0 + ALPHA_R * theta)


class Thermal:
    """Heat balance of the active cells: C dtheta/dt = -A theta + Q, theta = T - T_inf."""

    def __init__(self, g, h_air=H_AIR, k=K_CU, thick=TH, ends="dirichlet"):
        self.g = g
        gx, gy = face_conductances(g, np.full((g["nx"], g["ny"]), k), thick)
        if ends == "insulated":
            gx[0] = 0.0; gx[-1] = 0.0
        self.gend = np.zeros(g["n"])                                  # conductance to the terminals
        for col in (0, -1):
            m = gx[col] > 0
            np.add.at(self.gend, g["idx"][col][m], gx[col][m])
        area = g["f"][g["active"]] * g["h"] ** 2
        self.H = 2 * h_air * area                                     # two faces to air (W/K)
        self.C = RHO * CP * thick * area                              # heat capacity (J/K)
        self.A = assemble(g, gx, gy, extra_diag=self.H)
        self.lu = spla.splu(self.A.tocsc())

    def flows(self, theta):
        """Heat flows (W): to the air, into the terminals."""
        return np.dot(self.H, theta), np.dot(self.gend, theta)


def joule(el, theta, two_way=True, current=I_TOT, direct=False):
    """Joule heat per active cell (W) at temperature theta, for the fixed current;
    also returns the strip resistance (ohm), the full-grid potential (V) and face fluxes."""
    g = el.g
    sigma = sigma_of(to_grid(g, theta)) if two_way else np.full((g["nx"], g["ny"]), SIG0)
    phi, I1, gx, gy = el.solve(sigma, direct)
    s = current / I1                                                  # the actual voltage V
    q = joule_cells(g, gx, gy, phi)[g["active"]] * s * s
    return q, 1.0 / I1, (phi * s, gx, gy, s)


def steady(g, el, th, two_way=True, tol=1e-13, maxit=200, current=I_TOT):
    """Steady state by Picard iteration: theta = A^-1 Q(theta).  Contraction ~ alpha_R theta."""
    theta = np.zeros(g["n"])
    for it in range(maxit):
        q, R, _ = joule(el, theta, two_way, current)
        new = th.lu.solve(q)
        dif = np.abs(new - theta).max()
        theta = new
        if not two_way or dif < tol * max(theta.max(), 1e-30):
            break
    q, R, extra = joule(el, theta, two_way, current, direct=True)    # final evaluation: exact solve
    theta = th.lu.solve(q)                                            # and the heat field it drives
    return theta, q, R, extra, it + 1


def run_transient(g, el, th, dt=0.04, t_end=12.0, two_way=True, save_every=None, current=I_TOT):
    """Crank-Nicolson heat equation with the Joule source re-evaluated (phi re-solved)
    every step and extrapolated to the half step.  Ledger (J): Joule in, to air, to the
    terminals, stored; closes to round-off by construction."""
    n = g["n"]
    C, A = th.C, th.A
    lhs_lu = spla.splu((sp.diags(C) + 0.5 * dt * A).tocsc())
    rhs_m = (sp.diags(C) - 0.5 * dt * A).tocsr()
    theta = np.zeros(n)
    q_old, R, extra = joule(el, theta, two_way, current)
    q_prev = q_old
    nsteps = int(round(t_end / dt))
    ts, Tmax, Rs, P = [0.0], [T_INF], [R], [current ** 2 * R]
    Ej = Ea = Et = 0.0
    led = [(0.0, 0.0, 0.0, 0.0)]
    fa, ft = th.flows(theta)
    saved = [(0.0, theta.copy(), extra)] if save_every else []
    for k in range(1, nsteps + 1):
        if k == 1:
            # Rannacher start-up: two backward-Euler half steps (matrix C + dt/2 A = CN lhs)
            fl, qs = [], []
            for _ in range(2):
                qh, _, _ = joule(el, theta, two_way, current)
                theta = lhs_lu.solve(C * theta + 0.5 * dt * qh)
                fl.append(th.flows(theta)); qs.append(qh)
            Ej += 0.5 * dt * (qs[0].sum() + qs[1].sum())
            Ea += 0.5 * dt * (fl[0][0] + fl[1][0])
            Et += 0.5 * dt * (fl[0][1] + fl[1][1])
            fa, ft = fl[1]
        else:
            qm = 1.5 * q_old - 0.5 * q_prev                           # source at t_{n+1/2}
            theta = lhs_lu.solve(rhs_m @ theta + dt * qm)
            fa2, ft2 = th.flows(theta)
            Ej += dt * qm.sum()
            Ea += 0.5 * dt * (fa + fa2)
            Et += 0.5 * dt * (ft + ft2)
            fa, ft = fa2, ft2
        q_new, R, extra = joule(el, theta, two_way, current)
        q_prev, q_old = q_old, q_new
        ts.append(k * dt); Tmax.append(T_INF + theta.max()); Rs.append(R); P.append(current ** 2 * R)
        led.append((Ej, Ea, Et, np.dot(C, theta)))
        if save_every and k % save_every == 0:
            saved.append((k * dt, theta.copy(), extra))
    return dict(t=np.array(ts), Tmax=np.array(Tmax), R=np.array(Rs), P=np.array(P),
                ledger=np.array(led), saved=saved, theta=theta)


# ---- the current-crowding check (the page demo's exact table) ----------------------
def crowding(dW, cells_per_W=100, Lw=6.0):
    """Hole of diameter d = dW*W centred in a strip of length Lw*W (sigma = t = W = 1).
    Returns the crowding factor K = j_max / j0 on the hole edge and the extra resistance
    as an equivalent strip length Delta L / W.  K is read from the tangential derivative
    of phi on the edge (phi extrapolated to r = a with zero normal slope), as in the demo."""
    h = 1.0 / cells_per_W
    a = 0.5 * dW
    g = geometry(h, Lx=Lw, Wy=1.0, circles=((Lw / 2, 0.5, a),))
    gx, gy = face_conductances(g, np.ones((g["nx"], g["ny"])), 1.0)
    A = assemble(g, gx, gy)
    b = np.zeros(g["n"]); m = gx[0] > 0
    np.add.at(b, g["idx"][0][m], gx[0][m])
    phi = to_grid(g, spla.spsolve(A.tocsc(), b))
    I1 = np.sum(gx[0] * (1 - phi[0]))
    dL = 1.0 / I1 - Lw
    th = np.linspace(0, 2 * np.pi, 721)
    dt = 0.5 * h / a

    def phib(t):
        r1, r2 = a + 1.5 * h, a + 2.5 * h
        v = []
        for r in (r1, r2):
            px, py = Lw / 2 + r * np.cos(t), 0.5 + r * np.sin(t)
            v.append(map_coordinates(phi, [px / h - 0.5, py / h - 0.5], order=1, mode="nearest"))
        ok = (0.5 + r2 * np.sin(t) > 0.5 * h) & (0.5 + r2 * np.sin(t) < 1 - 0.5 * h)
        return np.where(ok, (6.25 * v[0] - 2.25 * v[1]) / 4, np.nan)

    jt = np.abs(phib(th + dt) - phib(th - dt)) / (2 * dt * a)
    return np.nanmax(jt) / I1, dL


KTAB = {0.1: 2.0167, 0.3: 2.1672, 0.5: 2.5895}       # exact infinite strip (page demo's table)
DLTAB = {0.1: 0.0158, 0.3: 0.1527, 0.5: 0.4945}


# ---- the 1D checks ------------------------------------------------------------------
def uniform_strip_check(h=0.25e-3, two_way=False, ends="dirichlet", current=I_TOT):
    """No hole: uniform current density j0, uniform Joule source q0 = j0^2/sigma0.
    ends = 'dirichlet': theta(x) = theta0 [1 - cosh(m(x - L/2))/cosh(mL/2)], one-way.
    ends = 'insulated', two-way: uniform plateau theta = theta0/(1 - alpha_R theta0),
    theta0 = q0 t/(2h) = j0^2 t / (2 h sigma0)."""
    g = geometry(h, circles=())
    el, th = Electric(g), Thermal(g, ends=ends)
    theta, q, R, _, its = steady(g, el, th, two_way=two_way, current=current)
    j0 = current / (W * TH)
    theta0 = j0 ** 2 * TH / (2 * H_AIR * SIG0)
    T = to_grid(g, theta)
    if ends == "dirichlet":
        m = np.sqrt(2 * H_AIR / (K_CU * TH))
        ex = theta0 * (1 - np.cosh(m * (g["xc"] - L / 2)) / np.cosh(m * L / 2))
        return np.abs(T - ex[:, None]).max() / theta0, theta0, T.max(), ex.max()
    ex = theta0 / (1 - ALPHA_R * theta0)
    return np.abs(T - ex).max() / ex, theta0, T.mean(), ex


def balance(g, th, theta, q, R, current=I_TOT):
    """Steady energy balance (W): I^2 R, sum of cell Joule heat, to air, to terminals."""
    fa, ft = th.flows(theta)
    return current ** 2 * R, q.sum(), fa, ft


# ---- animation ----------------------------------------------------------------------
def stream_function(g, gx, s, phi):
    """Stream function on the cell corners from the x-face currents (A): psi(i, j+1) =
    psi(i, j) + current through x-face (i, j).  Contours at equal current increments are
    current lines."""
    phi1 = phi / s                                                     # back to V = 1
    Fx = np.zeros_like(gx)
    Fx[1:-1] = gx[1:-1] * (phi1[:-1] - phi1[1:])
    Fx[0] = gx[0] * (1 - phi1[0])
    Fx[-1] = gx[-1] * phi1[-1]
    psi = np.zeros((g["nx"] + 1, g["ny"] + 1))
    psi[:, 1:] = np.cumsum(Fx, axis=1) * s
    return psi


def render(g, res, one, st2, st1, path, n_frames=60):
    saved = res["saved"]
    frames = saved[:: max(1, len(saved) // n_frames)]
    if frames[-1][0] != saved[-1][0]:
        frames.append(saved[-1])
    t, Tmax, R, led = res["t"], res["Tmax"], res["R"], res["ledger"]
    ext = [0, L * 1e3, 0, W * 1e3]
    xc, yc = g["xc"] * 1e3, g["yc"] * 1e3
    xs, ys = np.arange(g["nx"] + 1) * g["h"] * 1e3, np.arange(g["ny"] + 1) * g["h"] * 1e3
    mask = g["f"] < 0.5
    vmax = 10 * np.ceil((T_INF + st2[0].max()) / 10)

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig = plt.figure(figsize=(8.6, 5.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.3, 1.0],
                          left=0.075, right=0.975, top=0.9, bottom=0.085, hspace=0.42, wspace=0.1)
    ax = fig.add_subplot(gs[0, :])
    axt = fig.add_subplot(gs[1, 0])
    axe = fig.add_subplot(gs[1, 1]); axe.axis("off")

    cmap = plt.get_cmap("inferno").copy(); cmap.set_bad("#e9edf3")
    T0 = np.ma.array(np.full((g["nx"], g["ny"]), T_INF), mask=mask)
    im = ax.imshow(T0.T, origin="lower", extent=ext, cmap=cmap, vmin=T_INF, vmax=vmax,
                   interpolation="bilinear", aspect="equal")
    hx, hy, hr = (v * 1e3 for v in HOLE)
    nxp, nyp, nr = (v * 1e3 for v in NOTCH)
    ax.add_patch(Circle((hx, hy), hr, fc="#e9edf3", ec="#1d2330", lw=0.9, zorder=3))
    ax.add_patch(Wedge((nxp, nyp), nr, 0, 180, fc="#e9edf3", ec="#1d2330", lw=0.9, zorder=3))
    for x0 in (-4.0, L * 1e3):
        ax.add_patch(Rectangle((x0, -2.0), 4.0, W * 1e3 + 4.0, fc="#c9a227", ec="#7a6418", hatch="////",
                               lw=0.8, clip_on=False, zorder=4))
    ax.set_xlim(-4.0, L * 1e3 + 4.0); ax.set_ylim(-2.0, W * 1e3 + 2.0)
    ax.set_xlabel("x (mm)  — copper strip 100 × 20 × 0.1 mm; terminals (hatched) held at 20 °C", fontsize=9)
    ax.set_ylabel("y (mm)")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.set_label("T (°C)")
    lines = [None]
    mark, = ax.plot([], [], marker="x", ms=7, mew=1.8, color="#2fd3c4", ls="none", zorder=5)
    ttl = fig.suptitle("", fontsize=11.5, y=0.975)

    axt.plot(one["t"], one["Tmax"], color="#2f5bd3", lw=1.3, ls="--", label="hottest point, σ fixed (one-way)")
    axt.plot(t, Tmax, color="#c4532f", lw=0.8, alpha=0.25)
    hot, = axt.plot([], [], color="#c4532f", lw=1.9, label="hottest point, σ(T) (two-way)")
    axt.axhline(T_INF + st2[0].max(), color="#c4532f", lw=0.7, ls=":")
    axt.axhline(T_INF + st1[0].max(), color="#2f5bd3", lw=0.7, ls=":")
    cur = axt.axvline(0, color="#1d2330", lw=0.8)
    axt.set_xlim(0, t[-1]); axt.set_ylim(15, vmax + 5)
    axt.set_xlabel("time after switch-on (s)"); axt.set_ylabel("T (°C)")
    axt.grid(color="#e8e5dd", lw=0.6)
    axt.legend(fontsize=7.8, loc="lower right", frameon=False)
    axt.set_title("Hot-spot temperature (dotted: steady states)", fontsize=10)
    txt = axe.text(0.0, 1.02, "", va="top", ha="left", family="monospace", fontsize=7.9, transform=axe.transAxes)

    ti = {round(tt, 6): k for k, tt in enumerate(t)}
    R0 = R[0]
    I = I_TOT

    def update(fi):
        tt, theta, (phi, gx, gy, s) = frames[fi]
        k = ti[round(tt, 6)]
        T = np.ma.array(to_grid(g, T_INF + theta, np.nan), mask=mask)
        im.set_data(T.T)
        if tt > 0:
            ih, jh = np.unravel_index(np.nanargmax(np.where(mask, np.nan, T.filled(np.nan))), T.shape)
            mark.set_data([xc[ih]], [yc[jh]])
        if lines[0] is not None:
            lines[0].remove()
        psi = stream_function(g, gx, s, phi)
        lines[0] = ax.contour(xs, ys, psi.T, levels=I * np.arange(1, 12) / 12, colors="white",
                              linewidths=0.55, alpha=0.8)
        ttl.set_text(f"Copper strip carrying {I:.0f} A (60 A/mm²) with a hole and a notch   t = {tt:5.2f} s")
        hot.set_data(t[:k + 1], Tmax[:k + 1])
        cur.set_xdata([tt, tt])
        Ej, Ea, Et, Es = led[k]
        txt.set_text("Two-way: σ(T) = σ0/(1 + α_R ΔT), I fixed\n"
                     f"  hottest point     {Tmax[k]:7.1f} °C\n"
                     f"  R / R(20 °C)      {R[k] / R0:7.4f}\n"
                     f"  I²R               {I * I * R[k]:7.2f} W\n"
                     "Energy since switch-on (J)\n"
                     f"  Joule in          {Ej:8.3f}\n"
                     f"  lost to air       {Ea:8.3f}\n"
                     f"  into terminals    {Et:8.3f}\n"
                     f"  stored in strip   {Es:8.3f}\n"
                     f"  in-out-stored     {Ej - Ea - Et - Es:9.1e}\n"
                     "Steady state, one-way → two-way:\n"
                     f"  hottest {T_INF + st1[0].max():5.1f} → {T_INF + st2[0].max():5.1f} °C\n"
                     f"  I²R     {I * I * st1[2]:5.2f} → {I * I * st2[2]:5.2f} W\n"
                     "1000 × 200 cut cells, CN Δt = 0.04 s\n"
                     "white: current lines (1/12 of I each)\n"
                     "×: hottest point")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=WebPWriter(fps=8, quality=78, hold_last_ms=2500), dpi=ANIM_DPI * 0.95)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1024:.0f} kB, {len(frames)} frames)")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    print("Current crowding at a centred hole (strip 6W long, 100 cells per W) vs the exact infinite strip:")
    for dW in (0.3, 0.5):
        K, dL = crowding(dW)
        print(f"  d/W = {dW}: K = {K:.4f} (exact {KTAB[dW]:.4f}, {100 * (K / KTAB[dW] - 1):+.2f} %), "
              f"Delta L/W = {dL:.4f} (exact {DLTAB[dW]:.4f})")
    err, theta0, tm, em = uniform_strip_check()
    print(f"1D strip, uniform Joule source, ends at 20 C: max |theta - fin solution| / theta0 = {err:.1e} "
          f"(theta0 = {theta0:.2f} K, peak {tm:.3f} vs {em:.3f} K)")
    err, theta0, tm, ex = uniform_strip_check(two_way=True, ends="insulated")
    print(f"1D strip, two-way, insulated ends: plateau {tm:.5f} K vs theta0/(1 - alpha theta0) = {ex:.5f} K "
          f"(rel. error {err:.1e}; one-way theta0 = {theta0:.3f} K)")

    t1 = time.time()
    g = geometry(0.1e-3)
    el, th = Electric(g), Thermal(g)
    print(f"strip: {g['n']} active cells ({g['nx']} x {g['ny']}); factorised in {time.time() - t1:.1f} s")
    st2 = steady(g, el, th, two_way=True)
    st1 = steady(g, el, th, two_way=False)
    for name, st in (("one-way", st1), ("two-way", st2)):
        theta, q, R, _, its = st
        I2R, qsum, fa, ft = balance(g, th, theta, q, R)
        print(f"  steady {name} ({its} Picard its): hottest {T_INF + theta.max():.2f} C, R = {R * 1e3:.5f} mOhm, "
              f"I^2R = {I2R:.5f} W = sum Joule {qsum:.5f} W (rel {abs(I2R - qsum) / I2R:.1e}) "
              f"= air {fa:.5f} + terminals {ft:.5f} W (rel {abs(qsum - fa - ft) / qsum:.1e})")
        T = to_grid(g, T_INF + theta, np.nan)
        i, j = np.unravel_index(np.nanargmax(T), T.shape)
        probes = {"x = 20 mm (centre line)": (200, 100), "x = 52 mm (between hole and notch)": (520, 100),
                  "notch tip (x = 65, y = 4.1 mm)": (650, 41)}
        print(f"    hottest at x = {g['xc'][i] * 1e3:.1f}, y = {g['yc'][j] * 1e3:.1f} mm; "
              + "; ".join(f"{k}: {T[v]:.1f} C" for k, v in probes.items()))
    t1 = time.time()
    el.iters = 0
    res = run_transient(g, el, th, two_way=True, save_every=5)
    print(f"  transient two-way: {len(res['t']) - 1} CN steps in {time.time() - t1:.1f} s "
          f"({el.iters / (len(res['t']) - 1):.1f} CG iterations per potential solve)")
    one = run_transient(g, el, th, two_way=False)
    Ej, Ea, Et, Es = res["ledger"][-1]
    print(f"  ledger at t = {res['t'][-1]:.0f} s: Joule {Ej:.3f} J = air {Ea:.3f} + terminals {Et:.3f} + stored {Es:.4f} "
          f"(residual {Ej - Ea - Et - Es:.1e} J); hottest {res['Tmax'][-1]:.2f} C vs steady {T_INF + st2[0].max():.2f} C")
    render(g, res, one, st2, st1, os.path.join(IMG, "showcase_hotspot.webp"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
