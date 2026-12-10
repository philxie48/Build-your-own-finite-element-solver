"""The shared benchmark: 2D Poisson / steady heat conduction on the unit square.

    -(d2u/dx2 + d2u/dy2) = f(x, y)   for 0 < x, y < 1
                       u = 0         on the boundary

We use a *manufactured solution*: pick u, then compute the f that makes it exact.

    u(x, y) = sin(pi x) sin(pi y)
    f(x, y) = 2 pi^2 sin(pi x) sin(pi y)      (because -laplace(u) = 2 pi^2 u)

u vanishes on all four edges, so the boundary condition u = 0 holds exactly.
Everything is dimensionless (think: unit square plate, unit conductivity).
"""

import numpy as np


def exact(x, y):
    """Exact solution u(x, y) = sin(pi x) sin(pi y)."""
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def source(x, y):
    """Source term f = -laplace(u) = 2 pi^2 sin(pi x) sin(pi y)."""
    return 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def exact_gradient(x, y):
    """Gradient of the exact solution, returned as (du/dx, du/dy)."""
    dudx = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    dudy = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    return dudx, dudy


def l2_error(u_h, u_ex, weights):
    """Discrete L2 error  sqrt( sum_i w_i (u_h,i - u_ex,i)^2 ).

    w_i is the area 'owned' by unknown i, so the sum approximates the integral
    of (u_h - u)^2 over the domain:
      FDM: w = h^2 per grid node,  FVM: w = h^2 per cell,
      FEM: w = lumped nodal area (one third of every touching triangle).
    """
    e = np.asarray(u_h, dtype=float) - np.asarray(u_ex, dtype=float)
    return float(np.sqrt(np.sum(np.asarray(weights) * e**2)))


def max_error(u_h, u_ex):
    """Maximum pointwise error  max_i |u_h,i - u_ex,i|."""
    return float(np.max(np.abs(np.asarray(u_h) - np.asarray(u_ex))))


def evaluate(u_h, x, y, weights):
    """Compare a discrete solution with the exact one at the points (x, y).

    Returns a dict with the L2 and max errors.
    """
    u_ex = exact(x, y)
    return {"l2": l2_error(u_h, u_ex, weights), "max": max_error(u_h, u_ex)}


def convergence_rate(h, err):
    """Observed order p from the two finest meshes:  p = log(e1/e2) / log(h1/h2)."""
    return float(np.log(err[-2] / err[-1]) / np.log(h[-2] / h[-1]))
