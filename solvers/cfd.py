"""A small incompressible Navier-Stokes solver: projection method on a staggered grid.

    du/dt + div(u u) = -grad p + nu lap u,      div u = 0        (density = 1, p means p/rho)

Each time step has three parts:
  1. predict   u* = u + dt (1.5 R^n - 0.5 R^(n-1)),  R = -div(u u) + nu lap u      (no pressure yet)
  2. pressure  lap p = div(u*) / dt,  dp/dn = 0 on walls
  3. correct   u = u* - dt grad p                     -> div u = 0 to round-off

Staggered (marker-and-cell) grid of N x N cells with spacing h = L / N; arrays are indexed [i, j] = [x, y]:
  p[i, j]   at the cell centre      ((i + 1/2) h, (j + 1/2) h)     shape (N, N)
  u[i, j]   on the vertical faces   ( i        h, (j + 1/2) h)     shape (N + 1, N)
  v[i, j]   on the horizontal faces ((i + 1/2) h,  j        h)     shape (N, N + 1)

Example:
    from solvers import cfd
    flow = cfd.Cavity(64, Re=100)
    flow.run_to_steady()
    print(flow.primary_vortex())
"""

import numpy as np
from scipy.fft import dctn, idctn


# ---------------------------------------------------------------- the pieces
def divergence(u, v, h):
    """Net outflow of every cell divided by its area: what comes out minus what goes in."""
    return (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h


def poisson_eigenvalues(n, h):
    """Eigenvalues (<= 0) of the 5-point Laplacian with dp/dn = 0; the eigenvectors are cosines."""
    lam = (2 * np.cos(np.pi * np.arange(n) / n) - 2) / h**2
    return lam[:, None] + lam[None, :]


def solve_pressure(rhs, eig):
    """Solve lap p = rhs exactly with a cosine transform. p is fixed only up to a constant: take mean(p) = 0."""
    p_hat = dctn(rhs, type=2, norm="ortho")
    p_hat[0, 0] = 0.0                                   # the constant mode: no effect on grad p
    safe = eig.copy()
    safe[0, 0] = 1.0
    return idctn(p_hat / safe, type=2, norm="ortho")


def with_ghosts(u, v, lid, slip):
    """Add one ghost row outside each wall, so that the wall value of the tangential velocity is right.
    No-slip wall moving at U: (ghost + first interior) / 2 = U.   Slip wall: ghost = first interior."""
    s = 1.0 if slip else -1.0
    ug = np.empty((u.shape[0], u.shape[1] + 2))
    ug[:, 1:-1] = u
    ug[:, 0] = s * u[:, 0]                              # bottom wall, at rest
    ug[:, -1] = s * u[:, -1] + (0.0 if slip else 2.0 * lid)     # top wall = the lid
    vg = np.empty((v.shape[0] + 2, v.shape[1]))
    vg[1:-1, :] = v
    vg[0, :] = s * v[0, :]                              # left and right walls, at rest
    vg[-1, :] = s * v[-1, :]
    return ug, vg


def momentum_rhs(u, v, h, nu, lid=1.0, slip=False):
    """R = -div(u u) + nu lap u at the interior faces: second-order central differences, conservative form."""
    ug, vg = with_ghosts(u, v, lid, slip)

    u_cell = 0.5 * (u[1:, :] + u[:-1, :])               # u at cell centres
    v_cell = 0.5 * (v[:, 1:] + v[:, :-1])               # v at cell centres
    u_corner = 0.5 * (ug[:, 1:] + ug[:, :-1])           # u and v at cell corners
    v_corner = 0.5 * (vg[1:, :] + vg[:-1, :])
    uv = u_corner * v_corner

    ru = (-(u_cell[1:, :]**2 - u_cell[:-1, :]**2) / h
          - (uv[1:-1, 1:] - uv[1:-1, :-1]) / h
          + nu * (u[2:, :] - 2 * u[1:-1, :] + u[:-2, :]) / h**2
          + nu * (ug[1:-1, 2:] - 2 * ug[1:-1, 1:-1] + ug[1:-1, :-2]) / h**2)
    rv = (-(uv[1:, 1:-1] - uv[:-1, 1:-1]) / h
          - (v_cell[:, 1:]**2 - v_cell[:, :-1]**2) / h
          + nu * (vg[2:, 1:-1] - 2 * vg[1:-1, 1:-1] + vg[:-2, 1:-1]) / h**2
          + nu * (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) / h**2)
    return ru, rv


def stable_dt(h, nu, umax=1.0, safety=0.8):
    """Explicit limits for Adams-Bashforth 2: viscosity h^2/(8 nu) (half the Euler limit) and a Courant number of 0.5."""
    return safety * min(h**2 / (8 * nu), 0.5 * h / umax)


# ---------------------------------------------------------------- the solver
class Cavity:
    """Square box [0, L]^2. Default: no-slip walls and a lid that slides to the right at speed `lid`."""

    def __init__(self, n, Re=100.0, L=1.0, lid=1.0, slip=False, nu=None, dt=None):
        self.n, self.h, self.L, self.lid, self.slip = n, L / n, L, lid, slip
        self.nu = lid * L / Re if nu is None else nu
        self.dt = stable_dt(self.h, self.nu, max(abs(lid), 1e-12)) if dt is None else dt
        self.u = np.zeros((n + 1, n))
        self.v = np.zeros((n, n + 1))
        self.p = np.zeros((n, n))
        self.eig = poisson_eigenvalues(n, self.h)
        self.old = None                                 # R of the previous step (Adams-Bashforth)
        self.t = 0.0

    def step(self):
        h, dt = self.h, self.dt
        ru, rv = momentum_rhs(self.u, self.v, h, self.nu, self.lid, self.slip)
        ou, ov = self.old if self.old is not None else (ru, rv)      # the very first step is Euler
        self.old = (ru, rv)
        # 1. predict: velocities on the walls are never touched, so no fluid crosses them
        self.u[1:-1, :] += dt * (1.5 * ru - 0.5 * ou)
        self.v[:, 1:-1] += dt * (1.5 * rv - 0.5 * ov)
        # 2. pressure: exactly the one that removes the divergence of the prediction
        self.p = solve_pressure(divergence(self.u, self.v, h) / dt, self.eig)
        # 3. correct
        self.u[1:-1, :] -= dt * (self.p[1:, :] - self.p[:-1, :]) / h
        self.v[:, 1:-1] -= dt * (self.p[:, 1:] - self.p[:, :-1]) / h
        self.t += dt

    def run(self, t_end):
        for _ in range(int(round((t_end - self.t) / self.dt))):
            self.step()
        return self

    def run_to_steady(self, tol=1e-6, t_max=200.0, every=50):
        """Step until max |du/dt| < tol."""
        while self.t < t_max:
            u0, v0 = self.u.copy(), self.v.copy()
            self.step()
            self.rate = max(np.abs(self.u - u0).max(), np.abs(self.v - v0).max()) / self.dt
            if not np.isfinite(self.rate):
                raise FloatingPointError(f"blew up at t = {self.t:.3g}; reduce dt")
            if self.rate < tol:
                break
            for _ in range(every - 1):
                self.step()
        return self

    # ------------------------------------------------------------ results
    def max_divergence(self):
        return np.abs(divergence(self.u, self.v, self.h)).max()

    def streamfunction(self):
        """psi at the cell corners, shape (N + 1, N + 1), psi = 0 on the walls: u = dpsi/dy, v = -dpsi/dx."""
        psi = np.zeros((self.n + 1, self.n + 1))
        psi[:, 1:] = np.cumsum(self.u, axis=1) * self.h
        return psi

    def vorticity(self):
        """omega = dv/dx - du/dy at the cell corners, shape (N + 1, N + 1)."""
        ug, vg = with_ghosts(self.u, self.v, self.lid, self.slip)
        return (vg[1:, :] - vg[:-1, :]) / self.h - (ug[:, 1:] - ug[:, :-1]) / self.h

    def cell_velocity(self):
        return 0.5 * (self.u[1:, :] + self.u[:-1, :]), 0.5 * (self.v[:, 1:] + self.v[:, :-1])

    def u_centreline(self):
        """(y, u) on the vertical line x = L/2, walls included. N must be even, so that a face lies on the line."""
        assert self.n % 2 == 0, "use an even N"
        y = np.concatenate([[0], (np.arange(self.n) + 0.5) * self.h, [self.L]])
        return y, np.concatenate([[0], self.u[self.n // 2, :], [self.lid]])

    def v_centreline(self):
        """(x, v) on the horizontal line y = L/2."""
        assert self.n % 2 == 0, "use an even N"
        x = np.concatenate([[0], (np.arange(self.n) + 0.5) * self.h, [self.L]])
        return x, np.concatenate([[0], self.v[:, self.n // 2], [0]])

    def primary_vortex(self):
        """Centre, |psi| and |omega| of the main vortex: parabola through the 3 x 3 corners around min(psi)."""
        psi, w = self.streamfunction(), self.vorticity()
        i, j = np.unravel_index(np.argmin(psi), psi.shape)
        a, b = np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij")
        A = np.column_stack([np.ones(9), a.ravel(), b.ravel(), a.ravel()**2, (a * b).ravel(), b.ravel()**2])
        fit = lambda f: np.linalg.lstsq(A, f[i - 1:i + 2, j - 1:j + 2].ravel(), rcond=None)[0]
        c, d = fit(psi), fit(w)
        s = np.linalg.solve([[2 * c[3], c[4]], [c[4], 2 * c[5]]], [-c[1], -c[2]])
        at = np.array([1, s[0], s[1], s[0]**2, s[0] * s[1], s[1]**2])
        return dict(x=(i + s[0]) * self.h, y=(j + s[1]) * self.h, psi=abs(c @ at), omega=abs(d @ at))


# ---------------------------------------------------------------- an exact solution, for the tests
def taylor_green(n, nu, t, L=np.pi):
    """u = sin x cos y e^(-2 nu t), v = -cos x sin y e^(-2 nu t): an exact Navier-Stokes flow in a box with slip walls."""
    h = L / n
    f, c = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    a = np.exp(-2 * nu * t)
    return (a * np.sin(f)[:, None] * np.cos(c)[None, :],
            -a * np.cos(c)[:, None] * np.sin(f)[None, :])


# ---------------------------------------------------------------- published results for the lid-driven cavity
# Ghia, Ghia & Shin, J. Comput. Phys. 48 (1982) 387-411, Tables I and II (129 x 129 grid for these Re).
GHIA_Y = np.array([0, .0547, .0625, .0703, .1016, .1719, .2813, .4531, .5, .6172, .7344, .8516, .9531, .9609, .9688, .9766, 1])
GHIA_U = {
    100: np.array([0, -.03717, -.04192, -.04775, -.06434, -.10150, -.15662, -.21090, -.20581, -.13641, .00332, .23151,
                   .68717, .73722, .78871, .84123, 1]),
    400: np.array([0, -.08186, -.09266, -.10338, -.14612, -.24299, -.32726, -.17119, -.11477, .02135, .16256, .29093,
                   .55892, .61756, .68439, .75837, 1]),
    1000: np.array([0, -.18109, -.20196, -.22220, -.29730, -.38289, -.27805, -.10648, -.06080, .05702, .18719, .33304,
                    .46604, .51117, .57492, .65928, 1]),
}
GHIA_X = np.array([0, .0625, .0703, .0781, .0938, .1563, .2266, .2344, .5, .8047, .8594, .9063, .9453, .9531, .9609, .9688, 1])
GHIA_V = {
    100: np.array([0, .09233, .10091, .10890, .12317, .16077, .17507, .17527, .05454, -.24533, -.22445, -.16914,
                   -.10313, -.08864, -.07391, -.05906, 0]),
    400: np.array([0, .18360, .19713, .20920, .22965, .28124, .30203, .30174, .05186, -.38598, -.44993, -.23827,
                   -.22847, -.19254, -.15663, -.12146, 0]),
    1000: np.array([0, .27485, .29012, .30353, .32627, .37095, .33075, .32235, .02526, -.31966, -.42665, -.51550,
                    -.39188, -.33714, -.27669, -.21388, 0]),
}
# Primary vortex at Re = 1000, spectral method with N = 160: Botella & Peyret, Comput. Fluids 27 (1998) 421-433,
# as tabulated by Erturk, Corke & Gokcol, Int. J. Numer. Meth. Fluids 48 (2005) 747-774, Table 1.
SPECTRAL_1000 = dict(x=0.5308, y=0.5652, psi=0.1189366, omega=2.067753)
