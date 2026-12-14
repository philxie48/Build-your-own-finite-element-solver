"""Verification tests for the nonlinear (finite-strain) FEM solver (plain asserts, no pytest).

    python -m tests.test_nlfem
"""

import numpy as np
import scipy.sparse.linalg as spla

from solvers import fem, nlfem

E, NU = 1000.0, 0.3
MU, LAM = nlfem.lame(E, NU)


def cantilever(L=10.0, H=1.0, nx=40, ny=4):
    """Strip clamped at x = 0; unit load factor = tip load giving P L^2 / EI = 1."""
    nodes, tris = nlfem.rect_mesh(L, H, nx, ny)
    model = nlfem.NeoHookeanModel(nodes, tris, MU, LAM)
    fixed = np.zeros(model.ndof, bool)
    left = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    fixed[2 * left] = fixed[2 * left + 1] = True
    right = np.flatnonzero(np.isclose(nodes[:, 0], L))
    w = np.ones(len(right)); w[[0, -1]] = 0.5; w /= w.sum()      # uniform traction on the end
    EI = E / (1 - NU**2) * H**3 / 12                               # plane-strain bending stiffness
    f_hat = np.zeros(model.ndof)
    f_hat[2 * right + 1] = -w * EI / L**2
    return model, fixed, f_hat


def test_tangent_fd():
    """K must be the exact derivative of f_int: compare with central differences."""
    nodes, tris, _ = fem.structured_mesh(4, perturb=0.5, seed=3)
    model = nlfem.NeoHookeanModel(nodes, tris, MU, LAM)
    rng = np.random.default_rng(0)
    u = 0.08 * rng.standard_normal(model.ndof)       # strains of order 10-50 %
    K = model.tangent(u).toarray()
    h = 1e-6
    K_fd = np.zeros_like(K)
    for j in range(model.ndof):
        e = np.zeros(model.ndof); e[j] = h
        K_fd[:, j] = (model.internal_force(u + e) - model.internal_force(u - e)) / (2 * h)
    err = np.abs(K - K_fd).max() / np.abs(K).max()
    sym = np.abs(K - K.T).max() / np.abs(K).max()
    print(f"  max|K - K_fd| / max|K| = {err:.2e}   (asymmetry {sym:.1e})")
    assert err < 1e-6, err
    assert sym < 1e-12, sym


def test_patch_homogeneous():
    """Prescribe u = (F0 - I) X on the boundary of a distorted mesh: every element must get F = F0."""
    nodes, tris, on_bnd = fem.structured_mesh(6, perturb=0.5, seed=1)
    model = nlfem.NeoHookeanModel(nodes, tris, MU, LAM)
    F0 = np.array([[1.30, 0.25], [-0.10, 0.85]])          # stretch + shear + rotation, J = 1.13
    u_exact = (nodes @ (F0 - np.eye(2)).T).ravel()
    fixed = np.repeat(on_bnd, 2)
    u, info = nlfem.newton(model, np.zeros(model.ndof), fixed, u_exact, np.zeros(model.ndof))
    err = np.abs(u - u_exact).max()
    Ferr = np.abs(model.deformation_gradient(u) - F0).max()
    print(f"  converged in {info['iters']} iteration(s); max nodal error {err:.2e}, max |F - F0| {Ferr:.2e}")
    assert info["converged"] and err < 1e-10 and Ferr < 1e-10


def test_small_strain_limit():
    """Tiny load: Newton on the neo-Hookean model = linear elasticity (independent B^T D B code)."""
    model, fixed, f_hat = cantilever()
    free = ~fixed
    K_lin = nlfem.linear_elastic_stiffness(model.nodes, model.tris, E, NU)
    diffs = []
    for load in (1e-3, 1e-4):
        u_nl, info = nlfem.newton(model, np.zeros(model.ndof), fixed, np.zeros(model.ndof), load * f_hat)
        u_lin = np.zeros(model.ndof)
        u_lin[free] = spla.spsolve(K_lin[free][:, free].tocsc(), load * f_hat[free])
        diffs.append(np.linalg.norm(u_nl - u_lin) / np.linalg.norm(u_lin))
        print(f"  load factor {load:.0e}: |u_nl - u_lin| / |u_lin| = {diffs[-1]:.2e}  ({info['iters']} Newton its)")
    assert diffs[1] < 1e-3
    # the difference is a geometric nonlinearity, so it must shrink in proportion to the load
    assert 5 < diffs[0] / diffs[1] < 20, diffs


def newton_histories(a0=2.0, a1=2.05):
    """Full and modified Newton for the same load increment (cantilever, alpha a0 -> a1)."""
    model, fixed, f_hat = cantilever()
    u0 = nlfem.load_stepping(model, f_hat, [1.0, a0], fixed)[-1][1]
    ref = np.linalg.norm(a1 * f_hat[~fixed])
    _, full = nlfem.newton(model, u0, fixed, u0, a1 * f_hat)
    _, modi = nlfem.newton(model, u0, fixed, u0, a1 * f_hat, modified=True, maxit=200)
    floor = 3 * model.force_floor / ref               # relative round-off level of |R|
    return np.array(full["res"]) / ref, np.array(modi["res"]) / ref, full, modi, floor


def test_quadratic_convergence():
    rf, rm, full, modi, floor = newton_histories()
    print("  full Newton     |R|/|F|: " + " ".join(f"{r:.1e}" for r in rf))
    print(f"  modified Newton: {modi['iters']} iterations, |R|/|F| ratios near the end: "
          + " ".join(f"{b / a:.2f}" for a, b in zip(rm[-8:-3], rm[-7:-2])))
    assert full["converged"] and modi["converged"]
    # asymptotic phase: |R| already small, next residual still above round-off
    q_full = [b / a**2 for a, b in zip(rf[:-1], rf[1:]) if a < 1e-3 and b > floor]
    q_mod = [b / a**2 for a, b in zip(rm[:-1], rm[1:]) if a < 1e-3 and b > floor]
    print("  |R_k+1| / |R_k|^2, full Newton:    ", " ".join(f"{q:.3g}" for q in q_full))
    print(f"  |R_k+1| / |R_k|^2, modified Newton: grows from {q_mod[0]:.3g} to {q_mod[-1]:.3g}")
    assert len(q_full) >= 1 and max(q_full) < 1e3, q_full          # bounded: quadratic
    assert q_mod[-1] > 1e5                                           # unbounded: only linear
    lin = [b / a for a, b in zip(rm[:-1], rm[1:]) if a < 1e-3 and b > floor]
    assert 0.05 < np.median(lin) < 0.95, lin                         # constant contraction factor
    assert modi["iters"] > 3 * full["iters"]


def test_frame_indifference():
    """Rigidly rotating a deformed state, x -> Q x, leaves W unchanged and rotates the forces."""
    model, fixed, f_hat = cantilever()
    u = nlfem.load_stepping(model, f_hat, [1.0, 2.0, 3.0], fixed)[-1][1]
    X = model.nodes
    x = X + u.reshape(-1, 2)
    W0, f0 = model.strain_energy(u), model.internal_force(u).reshape(-1, 2)
    worst_W, worst_f = 0.0, 0.0
    for th in (0.3, 1.7, np.pi):
        Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        uQ = (x @ Q.T - X).ravel()
        worst_W = max(worst_W, abs(model.strain_energy(uQ) - W0) / W0)
        worst_f = max(worst_f, np.abs(model.internal_force(uQ).reshape(-1, 2) - f0 @ Q.T).max() / np.abs(f0).max())
    print(f"  W = {W0:.6f}; max relative change in W under rotation {worst_W:.1e}, in f_int (rotated) {worst_f:.1e}")
    assert worst_W < 1e-12 and worst_f < 1e-10


def main():
    tests = [test_tangent_fd, test_patch_homogeneous, test_small_strain_limit,
             test_quadratic_convergence, test_frame_indifference]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
