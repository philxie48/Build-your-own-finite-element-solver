"""Finite Difference Method (FDM) for the 2D Poisson benchmark.

Main process
  1. Grid:     (N+1) x (N+1) nodes  x_i = i h,  y_j = j h,  h = 1/N.
  2. Stencil:  replace each second derivative by a central difference,
                 -d2u/dx2 ~ (-u[i-1,j] + 2u[i,j] - u[i+1,j]) / h^2
               and add the x and y parts -> the 5-point stencil
                 (4u[i,j] - u[i-1,j] - u[i+1,j] - u[i,j-1] - u[i,j+1]) / h^2 = f[i,j]
  3. Matrix:   one equation per INTERIOR node -> sparse A U = b, size (N-1)^2.
  4. Dirichlet: boundary values are known, so their stencil terms move to b.
  5. Solve:    U = A^{-1} b with a sparse direct solver.

The unknowns live on the grid NODES; truncation error is O(h^2).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import benchmark


def interior_index(i, j, N):
    """Row number of interior node (i, j), 1 <= i, j <= N-1 (x-index runs fastest)."""
    return (i - 1) + (j - 1) * (N - 1)


def assemble(N, f=benchmark.source, g=None):
    """Build the sparse 5-point matrix A and right-hand side b.

    f(x, y): source term.   g(x, y): Dirichlet boundary values (default 0).
    Returns A (CSR, size (N-1)^2), b, and the 1D node coordinates x.
    """
    h = 1.0 / N
    x = np.linspace(0.0, 1.0, N + 1)
    n = (N - 1) ** 2
    rows, cols, vals = [], [], []
    b = np.zeros(n)

    for j in range(1, N):
        for i in range(1, N):
            p = interior_index(i, j, N)
            # Centre weight +4/h^2
            rows.append(p); cols.append(p); vals.append(4.0 / h**2)
            b[p] = f(x[i], x[j])
            # The four neighbours, each with weight -1/h^2
            for (ii, jj) in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 1 <= ii <= N - 1 and 1 <= jj <= N - 1:
                    # neighbour is an unknown -> goes into the matrix
                    rows.append(p); cols.append(interior_index(ii, jj, N))
                    vals.append(-1.0 / h**2)
                else:
                    # neighbour is a boundary node with KNOWN value g:
                    # -g/h^2 on the left side becomes +g/h^2 on the right side.
                    gb = 0.0 if g is None else g(x[ii], x[jj])
                    b[p] += gb / h**2

    # COO (row, col, value) triplets -> compressed sparse row format
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, b, x


def solve_poisson(N, f=benchmark.source, g=None):
    """Solve -laplace(u) = f on the unit square with the 5-point stencil.

    Returns X, Y, U, A where X[i, j] = x_i, Y[i, j] = y_j and U is the full
    (N+1) x (N+1) nodal field including the boundary values.
    """
    A, b, x = assemble(N, f, g)
    U_int = spla.spsolve(A.tocsc(), b)

    X, Y = np.meshgrid(x, x, indexing="ij")
    U = np.zeros((N + 1, N + 1)) if g is None else g(X, Y).astype(float)
    # interior_index runs x fastest, so reshape with Fortran order -> U[i, j]
    U[1:N, 1:N] = U_int.reshape((N - 1, N - 1), order="F")
    return X, Y, U, A


def node_weights(N):
    """Area per node for the discrete L2 norm (h^2; boundary error is zero anyway)."""
    return np.full((N + 1, N + 1), (1.0 / N) ** 2)


def heat_transient_explicit(N, r, nsteps, save_every=1, u0=None):
    """2D transient heat equation  du/dt = laplace(u),  u = 0 on the boundary.

    Forward Euler in time + 5-point stencil in space:
        U^{n+1}[i,j] = U^n[i,j] + r (U[i-1,j] + U[i+1,j] + U[i,j-1] + U[i,j+1] - 4U[i,j])
    with r = dt / h^2 (the grid Fourier number).

    Stability (von Neumann): the checkerboard mode is multiplied by (1 - 8r)
    every step, so |1 - 8r| <= 1 requires  r <= 1/4.  Above that it grows.

    u0: initial field on the (N+1)^2 nodes; default is a hot square in the middle.
    Returns X, Y, frames (k, N+1, N+1) and the matching times.
    """
    h = 1.0 / N
    dt = r * h**2
    x = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")

    if u0 is None:
        # A hot square patch (T = 1) in a cold plate (T = 0).
        U = ((np.abs(X - 0.5) < 0.2) & (np.abs(Y - 0.5) < 0.2)).astype(float)
    else:
        U = np.array(u0, dtype=float)
    U[0, :] = U[-1, :] = U[:, 0] = U[:, -1] = 0.0

    frames, times = [U.copy()], [0.0]
    for n in range(1, nsteps + 1):
        # Discrete Laplacian (times h^2) at every interior node, using array slices.
        lap = (U[:-2, 1:-1] + U[2:, 1:-1] + U[1:-1, :-2] + U[1:-1, 2:]
               - 4.0 * U[1:-1, 1:-1])
        U[1:-1, 1:-1] = U[1:-1, 1:-1] + r * lap   # boundary stays at 0
        if n % save_every == 0:
            frames.append(U.copy())
            times.append(n * dt)
    return X, Y, np.array(frames), np.array(times)
