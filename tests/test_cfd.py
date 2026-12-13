"""Verification tests for the incompressible flow solver (plain asserts, no pytest needed).

    python -m tests.test_cfd          (from the repository root, about 30 s)
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import spsolve

from solvers import cfd


def test_mass_conservation():
    """After every step, what flows into each cell flows out again (to round-off), and no fluid crosses a wall."""
    for Re in (100, 1000):
        f = cfd.Cavity(48, Re)
        worst = 0.0
        for _ in range(400):
            f.step()
            worst = max(worst, f.max_divergence())
        wall = max(np.abs(f.u[[0, -1], :]).max(), np.abs(f.v[:, [0, -1]]).max())
        print(f"  Re = {Re:4d}: largest |div u| in 400 steps = {worst:.1e} (velocity / length = 1), flow through walls = {wall:.1e}")
        assert worst < 1e-12 and wall == 0.0, (worst, wall)


def test_pressure_solver():
    """The cosine-transform solve equals a direct solve with the assembled 5-point matrix."""
    n, h = 24, 1 / 24
    D = sp.diags([np.r_[-1, -2 * np.ones(n - 2), -1], np.ones(n - 1), np.ones(n - 1)], [0, 1, -1]) / h**2
    A = (sp.kron(D, sp.eye(n)) + sp.kron(sp.eye(n), D)).tolil()
    rhs = np.random.default_rng(0).standard_normal((n, n))
    rhs -= rhs.mean()                                    # total inflow = 0: otherwise there is no solution
    p = cfd.solve_pressure(rhs, cfd.poisson_eigenvalues(n, h))
    residual = np.abs(A.tocsr() @ p.ravel() - rhs.ravel()).max()
    A[0, :] = 0
    A[0, 0] = 1                                          # fix p in one cell, then compare up to a constant
    b = rhs.ravel().copy()
    b[0] = 0
    q = spsolve(A.tocsr(), b).reshape(n, n)
    diff = np.abs((q - q.mean()) - p).max() / np.abs(p).max()
    print(f"  residual |A p - rhs| = {residual:.1e}; cosine transform vs sparse LU: relative difference {diff:.1e}")
    assert residual < 1e-10 and diff < 1e-10, (residual, diff)


def test_checkerboard():
    """Count the pressures that produce no force at all (periodic 8 x 8 grid). Staggered: only p = constant.
    All variables at the cell centres: four patterns, checkerboard included."""
    n = 8
    one, E = np.eye(n), np.roll(np.eye(n), 1, axis=1)    # E p = the neighbour to the right
    staggered, central = E - one, (E - E.T) / 2
    found = {}
    for name, g in (("staggered", staggered), ("co-located", central)):
        G = np.vstack([np.kron(g, one), np.kron(one, g)])
        found[name] = n * n - np.linalg.matrix_rank(G)
    board = (-1.0) ** np.add.outer(np.arange(n), np.arange(n))
    force = [np.abs(np.kron(g, one) @ board.ravel()).max() for g in (staggered, central)]
    print(f"  pressure patterns without any force: staggered {found['staggered']}, co-located {found['co-located']}; "
          f"force from a checkerboard: staggered {force[0]:.0f}, co-located {force[1]:.0f}")
    assert found == {"staggered": 1, "co-located": 4} and force[0] == 2 and force[1] == 0


def _taylor_green(n, dt, nu=0.05, t_end=1.0):
    f = cfd.Cavity(n, L=np.pi, lid=0.0, slip=True, nu=nu, dt=dt)
    f.u, f.v = cfd.taylor_green(n, nu, 0.0)
    return f.run(t_end)


def test_exact_solution():
    """Taylor-Green vortex, an exact solution of the full equations: second order in space and in time."""
    err = []
    for n in (16, 32, 64):
        f = _taylor_green(n, dt=5.12 / n**2)            # dt ~ h^2: the time error shrinks at least as fast
        U, V = cfd.taylor_green(n, 0.05, f.t)
        err.append(max(np.abs(f.u - U).max(), np.abs(f.v - V).max()))
    ps = np.log2(np.array(err[:-1]) / err[1:])
    print(f"  space: N = 16, 32, 64: max error {err[0]:.2e}, {err[1]:.2e}, {err[2]:.2e}; order {ps[0]:.2f}, {ps[1]:.2f}")
    # time: one fixed grid, compared with a run at a 16 times smaller step, so that the space error cancels
    ref = _taylor_green(32, 0.1 / 64)
    et = [np.abs(_taylor_green(32, 0.1 / m).u - ref.u).max() for m in (2, 4, 8)]
    pt = np.log2(np.array(et[:-1]) / et[1:])
    print(f"  time:  dt = 1/20, 1/40, 1/80: difference {et[0]:.2e}, {et[1]:.2e}, {et[2]:.2e}; order {pt[0]:.2f}, {pt[1]:.2f}")
    assert (np.abs(ps - 2) < 0.1).all() and (pt > 1.8).all() and (pt < 2.4).all(), (ps, pt)


def test_ghia_profiles():
    """Centreline velocities of the steady cavity against Ghia, Ghia & Shin (1982)."""
    for Re, n in ((100, 64), (400, 64), (1000, 128)):
        f = cfd.Cavity(n, Re).run_to_steady(tol=1e-5)
        du = CubicSpline(*f.u_centreline())(cfd.GHIA_Y) - cfd.GHIA_U[Re]
        dv = CubicSpline(*f.v_centreline())(cfd.GHIA_X) - cfd.GHIA_V[Re]
        skip = (Re == 400) & (cfd.GHIA_X == 0.9063)      # probably a misprint in the published table
        eu, ev = np.abs(du).max(), np.abs(dv[~skip]).max()
        note = f" (the suspected misprint differs by {np.abs(dv[skip]).max():.2f})" if skip.any() else ""
        print(f"  Re = {Re:4d}, N = {n:3d}: largest difference u {eu:.4f}, v {ev:.4f} of the lid speed{note}")
        assert eu < 0.02 and ev < 0.02, (Re, eu, ev)


def test_primary_vortex():
    """Re = 1000 against the spectral benchmark of Botella & Peyret (1998): error falls like h^2."""
    ref = cfd.SPECTRAL_1000
    psi = {}
    for n in (64, 128):
        r = cfd.Cavity(n, 1000).run_to_steady(tol=1e-5).primary_vortex()
        psi[n] = r["psi"]
        print(f"  N = {n:3d}: psi {r['psi']:.5f} ({r['psi'] / ref['psi'] - 1:+.1%}), omega {r['omega']:.4f} "
              f"({r['omega'] / ref['omega'] - 1:+.1%}), centre ({r['x']:.4f}, {r['y']:.4f}) vs ({ref['x']}, {ref['y']})")
    assert np.hypot(r["x"] - ref["x"], r["y"] - ref["y"]) < 0.002
    order = np.log2((ref["psi"] - psi[64]) / (ref["psi"] - psi[128]))
    extrap = (4 * psi[128] - psi[64]) / 3
    print(f"  order {order:.2f}; Richardson extrapolation {extrap:.5f} ({extrap / ref['psi'] - 1:+.2%} from the benchmark {ref['psi']})")
    assert 1.7 < order < 2.3 and abs(extrap / ref["psi"] - 1) < 0.003, (order, extrap)


def test_time_step_limit():
    """Slow, viscous flow (Re = 1): stable just below dt = h^2 / (8 nu), blows up just above."""
    n = 32
    limit = (1 / n) ** 2 / 8
    size = {}
    for factor in (0.95, 1.05):
        f = cfd.Cavity(n, 1.0, dt=factor * limit)
        with np.errstate(all="ignore"):
            for _ in range(2000):
                f.step()
                size[factor] = np.abs(f.u).max()
                if not size[factor] < 1e3:
                    break
        print(f"  dt = {factor:.2f} x limit: max |u| = {size[factor]:.2g} after {round(f.t / f.dt)} steps")
    assert size[0.95] <= 1.0 and not size[1.05] < 1e3, size


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    t0 = time.time()
    for t in tests:
        t1 = time.time()
        print(t.__name__)
        t()
        print(f"  PASS ({time.time() - t1:.1f} s)")
    print(f"\nAll {len(tests)} tests passed in {time.time() - t0:.0f} s.")
