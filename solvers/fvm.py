"""Finite Volume Method (FVM): cell-centred, two-point flux approximation.

Main process (Poisson / steady heat,  -div(grad u) = f)
  1. Mesh:     N x N square cells (control volumes) of size h, unknown u_P
               stored at each cell CENTRE (x_P, y_P).
  2. Balance:  integrate the PDE over cell P and use the divergence theorem:
                 sum over faces  F_face  =  integral of f over the cell
               where F_face = -grad(u).n |face| is the heat leaving through a face.
  3. Flux:     two-point approximation between centres P and neighbour Q,
                 F_PQ = |face| (u_P - u_Q) / d_PQ     with d_PQ = h, |face| = h
               -> coefficient |face| / d = 1 for every interior face.
               At a wall the distance is only the HALF cell, d = h/2, and the
               wall value is known (u_wall = 0):
                 F_wall = |face| (u_P - u_wall) / (h/2)   -> coefficient 2.
  4. Source:   MIDPOINT rule:  integral of f over cell ~ f(x_P, y_P) h^2.
  5. Matrix:   one balance equation per cell -> sparse A u = b, size N^2.
               (The rows are "flux balances", so A has no 1/h^2 scaling.)

Because the flux leaving P through a face is exactly the flux entering Q,
the scheme conserves the integral of u exactly (cell by cell and globally).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import benchmark


def cell_index(i, j, N):
    """Row number of cell (i, j), 0 <= i, j <= N-1 (x-index runs fastest)."""
    return i + j * N


def assemble(N, f=benchmark.source, u_wall=0.0):
    """Assemble the cell-balance system A u = b on N x N cells."""
    h = 1.0 / N
    xc = (np.arange(N) + 0.5) * h          # cell-centre coordinates
    n = N * N
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    face = h                                # length of every face

    for j in range(N):
        for i in range(N):
            P = cell_index(i, j, N)
            diag = 0.0
            for (ii, jj) in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= ii < N and 0 <= jj < N:
                    # interior face: flux = (face/h)(u_P - u_Q)
                    T = face / h
                    diag += T
                    rows.append(P); cols.append(cell_index(ii, jj, N)); vals.append(-T)
                else:
                    # boundary face: centre-to-wall distance is h/2
                    T = face / (0.5 * h)
                    diag += T
                    b[P] += T * u_wall          # known wall value -> right side
            rows.append(P); cols.append(P); vals.append(diag)
            # source: midpoint rule  f(x_P, y_P) * cell area
            b[P] += f(xc[i], xc[j]) * h * h

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, b, xc


def solve_poisson(N, f=benchmark.source):
    """Solve the benchmark on N x N cells.

    Returns XC, YC (cell centres, shape N x N, XC[i, j] = x_i), U (cell values),
    the cell-edge coordinates xe (length N+1) and the matrix A.
    """
    A, b, xc = assemble(N, f)
    u = spla.spsolve(A.tocsc(), b)
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    U = u.reshape((N, N), order="F")      # x runs fastest -> U[i, j]
    xe = np.linspace(0.0, 1.0, N + 1)
    return XC, YC, U, xe, A


def cell_weights(N):
    """Cell areas (h^2) for the discrete L2 norm."""
    return np.full((N, N), (1.0 / N) ** 2)


# ---------------------------------------------------------------------------
# 1D linear advection  du/dt + a du/dx = 0  on a periodic domain [0, 1)
# ---------------------------------------------------------------------------

def initial_pulse(x, shape="square"):
    """Square pulse on [0.1, 0.3] (default) or a smooth Gaussian centred at 0.2."""
    if shape == "square":
        return ((x > 0.1) & (x < 0.3)).astype(float)
    return np.exp(-((x - 0.2) / 0.05) ** 2)


def face_flux(u, scheme, a, cfl):
    """Numerical flux F_{i+1/2} at the right face of every cell (a > 0).

    upwind        F = a u_i                                  (1st order, diffusive)
    central       F = a (u_i + u_{i+1}) / 2                  (FTCS: unstable)
    lax-wendroff  F = a (u_i + u_{i+1}) / 2 - a c (u_{i+1} - u_i) / 2
                                                             (2nd order, dispersive)
    c = a dt / dx is the CFL (Courant) number.
    """
    u_right = np.roll(u, -1)              # u_{i+1}, periodic wrap-around
    if scheme == "upwind":
        return a * u
    if scheme == "central":
        return 0.5 * a * (u + u_right)
    if scheme == "lax-wendroff":
        return 0.5 * a * (u + u_right) - 0.5 * a * cfl * (u_right - u)
    raise ValueError(f"unknown scheme {scheme!r}")


def advection_1d(scheme, nx, cfl, nsteps, shape="square", a=1.0, save_every=1):
    """March  du/dt + a du/dx = 0  in finite-volume (flux) form:

        u_i^{n+1} = u_i^n - (dt/dx) (F_{i+1/2} - F_{i-1/2})

    Every face flux is subtracted from one cell and added to its neighbour, so
    the total mass  sum(u) dx  is conserved exactly (up to round-off) whatever
    the scheme -- even the unstable one.

    Returns x (cell centres), times, U (snapshots, shape k x nx) and the total
    mass at EVERY step (length nsteps+1).
    """
    dx = 1.0 / nx
    dt = cfl * dx / a
    x = (np.arange(nx) + 0.5) * dx
    u = initial_pulse(x, shape)

    snaps, times = [u.copy()], [0.0]
    mass = [u.sum() * dx]
    for n in range(1, nsteps + 1):
        F = face_flux(u, scheme, a, cfl)          # F[i] = F_{i+1/2}
        F_left = np.roll(F, 1)                    # F[i-1] = F_{i-1/2}
        u = u - dt / dx * (F - F_left)
        mass.append(u.sum() * dx)
        if n % save_every == 0:
            snaps.append(u.copy())
            times.append(n * dt)
    return x, np.array(times), np.array(snaps), np.array(mass)


def exact_advection(x, t, shape="square", a=1.0):
    """Exact periodic solution: the initial pulse shifted by a t."""
    return initial_pulse(np.mod(x - a * t, 1.0), shape)


# ---------------------------------------------------------------------------
# 2D shallow-water equations: a Godunov-type finite-volume scheme
# ---------------------------------------------------------------------------
#
#   d/dt [h, hu, hv] + d/dx [hu, hu^2 + g h^2/2, huv] + d/dy [hv, huv, hv^2 + g h^2/2] = 0
#
# h = water depth, (u, v) = depth-averaged velocity, g = gravity.  This is a
# NON-LINEAR system of conservation laws: smooth initial data develop shocks
# (bores), where a finite-difference discretisation of the derivatives breaks
# down but the integral cell balance still holds.  Main process per step:
#   1. Reconstruct:  in every cell a linear profile in each direction, slope
#                    limited with minmod (MUSCL) -> left/right states at faces.
#   2. Riemann:      at every face the two states form a local Riemann problem;
#                    the HLL approximate solver gives the face flux.
#   3. Update:       Q_P^{n+1} = Q_P^n - dt/|P| * sum over faces F_face |face|
#                    (SSP-RK2 in time, dt from the CFL condition).
# Because each face flux leaves one cell and enters its neighbour, total water
# volume is conserved to round-off; reflective walls carry no mass flux.

G = 9.81


def _minmod(a, b):
    return np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _phys_flux_x(h, hu, hv):
    u = hu / h
    return np.stack([hu, hu * u + 0.5 * G * h * h, hv * u])


def _hll_x(QL, QR):
    """HLL flux in x for arrays of left/right states, shape (3, ...)."""
    hL, huL, hvL = QL
    hR, huR, hvR = QR
    uL, uR = huL / hL, huR / hR
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    sL = np.minimum(uL - cL, uR - cR)
    sR = np.maximum(uL + cL, uR + cR)
    FL, FR = _phys_flux_x(*QL), _phys_flux_x(*QR)
    F = (sR * FL - sL * FR + sL * sR * (QR - QL)) / (sR - sL)
    F = np.where(sL >= 0.0, FL, F)
    F = np.where(sR <= 0.0, FR, F)
    return F


def _swap(Q):
    """Exchange the roles of x and y (h, hu, hv) -> (h, hv, hu), transposed."""
    return np.stack([Q[0].T, Q[2].T, Q[1].T])


def _div_flux_x(Q, dx):
    """-(F_{i+1/2} - F_{i-1/2})/dx along axis 0 with reflective walls."""
    # ghost cells: mirror depth, flip normal momentum
    ghostL = Q[:, :1].copy(); ghostL[1] *= -1
    ghostR = Q[:, -1:].copy(); ghostR[1] *= -1
    ghostL2 = Q[:, 1:2].copy(); ghostL2[1] *= -1
    ghostR2 = Q[:, -2:-1].copy(); ghostR2[1] *= -1
    E = np.concatenate([ghostL2, ghostL, Q, ghostR, ghostR2], axis=1)
    s = _minmod(E[:, 1:-1] - E[:, :-2], E[:, 2:] - E[:, 1:-1])   # limited slopes, cells 1..n+2
    C = E[:, 1:-1]
    QL = (C + 0.5 * s)[:, :-1]          # left state at faces 1/2 ... n+1/2
    QR = (C - 0.5 * s)[:, 1:]
    QL[0] = np.maximum(QL[0], 1e-8); QR[0] = np.maximum(QR[0], 1e-8)
    F = _hll_x(QL, QR)                  # n+1 faces
    return -(F[:, 1:] - F[:, :-1]) / dx


def _rhs(Q, dx, dy):
    R = _div_flux_x(Q, dx)
    R += _swap(_div_flux_x(_swap(Q), dy))
    return R


def max_wave_speed(Q):
    h = Q[0]
    c = np.sqrt(G * h)
    return max(np.max(np.abs(Q[1] / h) + c), np.max(np.abs(Q[2] / h) + c))


def shallow_water_2d(h0, Lx, Ly, t_end, cfl=0.45, save_times=(), callback=None):
    """Integrate the shallow-water equations on [0, Lx] x [0, Ly] with
    reflective walls, starting from depth h0 (shape nx x ny, fluid at rest).

    Returns times, snapshots of h at the requested save_times (plus t=0),
    and the total water volume after every step."""
    nx, ny = h0.shape
    dx, dy = Lx / nx, Ly / ny
    Q = np.stack([h0.astype(float), np.zeros_like(h0, float), np.zeros_like(h0, float)])
    t = 0.0
    snaps, times = [Q[0].copy()], [0.0]
    volume = [Q[0].sum() * dx * dy]
    pending = sorted(save_times)
    while t < t_end - 1e-12:
        dt = cfl * min(dx, dy) / max_wave_speed(Q)
        target = min([t_end] + [s for s in pending if s > t + 1e-12])
        dt = min(dt, target - t)
        Q1 = Q + dt * _rhs(Q, dx, dy)                       # SSP-RK2 (Heun)
        Q = 0.5 * (Q + Q1 + dt * _rhs(Q1, dx, dy))
        t += dt
        volume.append(Q[0].sum() * dx * dy)
        if pending and abs(t - pending[0]) < 1e-9:
            snaps.append(Q[0].copy()); times.append(t); pending.pop(0)
        if callback is not None:
            callback(t, Q)
    return np.array(times), np.array(snaps), np.array(volume)


def dam_break_1d(nx, hl=2.0, hr=1.0, L=10.0, t_end=0.6):
    """1D dam break (a strip one cell wide in y), dam at x = L/2.
    Returns cell centres x and the depth at t_end."""
    x = (np.arange(nx) + 0.5) * L / nx
    h0 = np.where(x < L / 2, hl, hr)[:, None] * np.ones((1, 3))
    _, snaps, _ = shallow_water_2d(h0, L, 3 * L / nx, t_end, save_times=[t_end])
    return x, snaps[-1][:, 1]


def stoker_exact(x, t, hl=2.0, hr=1.0, x0=5.0):
    """Exact solution of the wet-bed dam break (Stoker 1957): a rarefaction
    moving left, a constant middle state h_m, and a bore (shock) moving right.
    h_m solves the Rankine-Hugoniot/Riemann-invariant condition below."""
    from scipy.optimize import brentq
    cl, cr = np.sqrt(G * hl), np.sqrt(G * hr)

    def f(hm):
        cm = np.sqrt(G * hm)
        um = 2.0 * (cl - cm)                                     # left rarefaction
        # bore into still water: u_m = (h_m - h_r) * sqrt(g (h_m + h_r) / (2 h_m h_r))
        return um - (hm - hr) * np.sqrt(0.5 * G * (hm + hr) / (hm * hr))

    hm = brentq(f, hr, hl)
    cm = np.sqrt(G * hm)
    um = 2.0 * (cl - cm)
    s_shock = hm * um / (hm - hr)                                # mass jump condition
    xi = (x - x0) / t
    h = np.where(xi <= -cl, hl,
        np.where(xi <= um - cm, (2.0 * cl - xi) ** 2 / (9.0 * G),
        np.where(xi <= s_shock, hm, hr)))
    return h, hm, s_shock
