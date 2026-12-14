"""Verification tests for the reference solvers (plain asserts, no pytest needed).

    python -m tests.test_solvers
"""

import numpy as np

from solvers import benchmark as bm
from solvers import fdm, fvm, fem

NS = [16, 32, 64]


def l2_errors(method):
    """L2 errors of one method on the benchmark for the meshes in NS."""
    errs = []
    for N in NS:
        if method == "fdm":
            X, Y, U, _ = fdm.solve_poisson(N)
            errs.append(bm.l2_error(U, bm.exact(X, Y), fdm.node_weights(N)))
        elif method == "fvm":
            XC, YC, U, _, _ = fvm.solve_poisson(N)
            errs.append(bm.l2_error(U, bm.exact(XC, YC), fvm.cell_weights(N)))
        else:
            nodes, tris, u, _ = fem.solve_poisson(N)
            errs.append(bm.l2_error(u, bm.exact(nodes[:, 0], nodes[:, 1]),
                                    fem.lumped_weights(nodes, tris)))
    return errs


def test_convergence_rates():
    h = [1.0 / N for N in NS]
    for method in ("fdm", "fvm", "fem"):
        errs = l2_errors(method)
        rate = bm.convergence_rate(h, errs)
        print(f"  {method.upper()}: L2 errors {['%.3e' % e for e in errs]}, rate {rate:.3f}")
        assert 1.8 <= rate <= 2.2, f"{method} converges at rate {rate}, expected ~2"


def test_fem_patch():
    """A linear field must be reproduced exactly, even on a distorted mesh."""
    a, b, c = 0.7, 1.3, -2.1
    g = lambda x, y: a + b * x + c * y
    zero = lambda x, y: 0.0 * x
    worst = 0.0
    for seed in range(3):
        nodes, tris, u, _ = fem.solve_poisson(8, perturb=0.5, f=zero, g=g, seed=seed)
        worst = max(worst, np.abs(u - g(nodes[:, 0], nodes[:, 1])).max())
    print(f"  FEM patch test (perturbed mesh): max nodal error {worst:.2e}")
    assert worst < 1e-12, worst

    # The element gradient must also equal (b, c) in every triangle.
    _, grad = fem.element_gradients(nodes, tris, u)
    assert np.allclose(grad, [b, c], atol=1e-11)


def test_fvm_advection_conservation():
    x, t, U, mass = fvm.advection_1d("upwind", nx=200, cfl=0.8, nsteps=500)
    drift = np.abs(mass - mass[0]).max()
    print(f"  FVM upwind advection: mass {mass[0]:.6f}, max drift {drift:.2e}")
    assert drift < 1e-13, drift


def test_fdm_explicit_stability():
    N, nsteps = 20, 1500
    _, _, F_stable, _ = fdm.heat_transient_explicit(N, 0.24, nsteps, save_every=nsteps)
    _, _, F_unstable, _ = fdm.heat_transient_explicit(N, 0.26, nsteps, save_every=nsteps)
    m_s, m_u = np.abs(F_stable[-1]).max(), np.abs(F_unstable[-1]).max()
    print(f"  FDM explicit heat: max|u| after {nsteps} steps: r=0.24 -> {m_s:.2e}, r=0.26 -> {m_u:.2e}")
    assert m_s <= 1.0 + 1e-12          # discrete maximum principle for r <= 1/4
    assert m_u > 1e3                   # checkerboard mode grows by |1 - 8r| > 1 per step


def main():
    tests = [test_convergence_rates, test_fem_patch,
             test_fvm_advection_conservation, test_fdm_explicit_stability]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
