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
