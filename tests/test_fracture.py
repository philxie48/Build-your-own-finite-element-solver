"""Verification tests for the phase-field fracture solver (plain asserts, no pytest).

    python -m tests.test_fracture
"""

import numpy as np

from solvers import fracture as fr

TOL_U, TOL_D = 1e-5, 1e-5
_cache = {}


def test_bar_peak_stress():
    """Homogeneous bar in uniaxial tension: the peak stress is the AT2 strength.

    Exact formula (k = 0):  sigma_c = (9/16) sqrt(E Gc / (3 l)),  eps_c = sqrt(Gc / (3 E l)).
    nu = 0 so the plane-strain bar is truly uniaxial; with g = (1-d)^2 + k the exact peak is
    found by maximising (g(d(eps)) E eps), which differs from the k = 0 formula by ~k.
    """
    E, Gc, ell, Lx, Ly = 1.0, 1.5e-4, 0.05, 1.0, 0.1
    nodes, tris = fr.tensor_mesh(np.linspace(0, Lx, 21), np.linspace(0, Ly, 3))
    model = fr.PhaseFieldModel(nodes, tris, E, 0.0, Gc, ell)
    left = np.flatnonzero(np.isclose(nodes[:, 0], 0)); right = np.flatnonzero(np.isclose(nodes[:, 0], Lx))
    fixed = np.zeros(model.ndof, bool)
    fixed[2 * left] = fixed[2 * right] = True
    fixed[1] = True                                   # node 0 at (0, 0): no rigid vertical motion

    def prescribe(delta):
        v = np.zeros(model.ndof); v[2 * right] = delta; return v

    eps_c = np.sqrt(Gc / (3 * E * ell))
    deltas = np.linspace(0, 1.5 * eps_c * Lx, 138)[1:]      # step 0.011 eps_c, not hitting eps_c exactly
    out = fr.run_displacement_path(model, fixed, prescribe, deltas, 2 * right, snapshots=deltas,
                                   tol_u=TOL_U, tol_d=TOL_D)
    sigma = out["force"] / Ly
    i = np.argmax(sigma)
    d_peak = out["snaps"][deltas[i]][1]
    s_exact0 = fr.at2_peak_stress(E, Gc, ell)
    s_exact = fr.at2_peak_stress(E, Gc, ell, k=model.k)
    err = abs(sigma[i] - s_exact) / s_exact
    print(f"  FE peak stress {sigma[i]:.6f} at strain {deltas[i] / Lx:.5f};  exact (9/16)sqrt(E Gc/3l) = {s_exact0:.6f}"
          f" at {eps_c:.5f}  (with k = {model.k:g}: {s_exact:.6f});  rel. error {err:.1e}")
    print(f"  at the peak: d = {d_peak.mean():.4f} (theory 1/4 at eps_c), spread max d - min d = {np.ptp(d_peak):.1e}")
    assert err < 0.01, err
    assert np.ptp(d_peak) < 1e-10
    assert abs(sigma[i] - s_exact0) / s_exact0 < 0.01
    assert out["converged"].all()


def sen_load_unload():
    """Coarse SEN specimen: load past cracking, unload to zero, reload (cached)."""
    if "sen" not in _cache:
        model, fixed, prescribe, rdofs = fr.sen_tension_setup(
            ell=0.0625, h_fine=1 / 32, h_coarse=0.1, band=0.125, x_pre=0.0625)
        up = np.linspace(0.002, 0.014, 13)
        path = np.concatenate([up, np.linspace(0.012, 0.0, 7), [0.004, 0.008]])
        res = {}
        for hist in (True, False):
            res[hist] = fr.run_displacement_path(model, fixed, prescribe, path, rdofs,
                                                 tol_u=TOL_U, tol_d=TOL_D, history=hist)
        _cache["sen"] = (model, path, res)
    return _cache["sen"]


def test_irreversibility():
    model, path, res = sen_load_unload()
    out, bad = res[True], res[False]
    worst = out["d_min_change"].min()
    print(f"  coarse SEN ({len(model.tris)} triangles, l = {model.ell}), {len(path)} steps load -> unload -> reload")
    print(f"  max d = {out['d_max'].max():.3f};  most negative nodal change of d between steps = {worst:.1e}")
    i0 = int(np.flatnonzero(path == 0.0)[0])
    print(f"  without the history field (H = current psi+): d drops by up to {-bad['d_min_change'].min():.3f}"
          f" on unloading; max d back at delta = 0: {bad['d_max'][i0]:.3f} (the crack heals)")
    assert out["d_max"].max() > 0.95                  # a crack really formed
    assert worst >= -1e-12, worst                     # ... and never healed, anywhere
    assert bad["d_min_change"].min() < -0.5           # the check would catch a missing history field
    assert 0.0 <= out["d"].min() and out["d"].max() <= 1.0 + 1e-12


def test_energy_split():
    model = fr.PhaseFieldModel(*fr.tensor_mesh(np.linspace(0, 1, 3), np.linspace(0, 1, 3)),
                               E=210.0, nu=0.3, Gc=1.0, ell=1.0)
    lam, mu = model.lam, model.mu
    rng = np.random.default_rng(1)
    eps = 0.01 * rng.standard_normal((5000, 3))
    pp, pm, sp_, sm, Dp, Dm = fr.spectral_split(eps, lam, mu)
    e = eps.copy(); e[:, 2] *= 0.5                                  # tensor shear component
    psi = 0.5 * lam * (e[:, 0] + e[:, 1]) ** 2 + mu * (e[:, 0] ** 2 + e[:, 1] ** 2 + 2 * e[:, 2] ** 2)
    sig = np.column_stack([(lam + 2 * mu) * e[:, 0] + lam * e[:, 1], lam * e[:, 0] + (lam + 2 * mu) * e[:, 1], 2 * mu * e[:, 2]])
    err_psi = np.abs(pp + pm - psi).max() / psi.max()
    err_sig = np.abs(sp_ + sm - sig).max() / np.abs(sig).max()
    # tangent: central differences of sigma+
    h, err_D = 1e-7, 0.0
    for j in range(3):
        dj = np.zeros(3); dj[j] = h
        fd = (fr.spectral_split(eps[:200] + dj, lam, mu, False)[2] - fr.spectral_split(eps[:200] - dj, lam, mu, False)[2]) / (2 * h)
        err_D = max(err_D, np.abs(fd - Dp[:200, :, j]).max() / np.abs(Dp).max())
    # pure compression: both principal strains <= 0 (any orientation)
    th = rng.uniform(0, np.pi, 1000); a, b = -rng.uniform(0, 0.01, (2, 1000))
    c, s = np.cos(th), np.sin(th)
    comp = np.column_stack([a * c * c + b * s * s, a * s * s + b * c * c, 2 * (a - b) * c * s])
    ppc, pmc, spc, _ = fr.spectral_split(comp, lam, mu, tangent=False)
    ppt, pmt, _, smt = fr.spectral_split(-comp, lam, mu, tangent=False)   # pure tension
    print(f"  random strains: max|psi+ + psi- - psi| / max psi = {err_psi:.1e},  sigma: {err_sig:.1e},"
          f"  tangent vs FD: {err_D:.1e}")
    print(f"  pure compression: max psi+ = {ppc.max():.1e}, max|sigma+| = {np.abs(spc).max():.1e};"
          f"  pure tension: max psi- = {pmt.max():.1e}")
    assert err_psi < 1e-13 and err_sig < 1e-13 and err_D < 1e-6
    assert ppc.max() == 0.0 and np.abs(spc).max() == 0.0 and pmc.min() > 0
    assert pmt.max() == 0.0 and np.abs(smt).max() == 0.0


def test_staggered_convergence():
    model, path, res = sen_load_unload()
    out = res[True]
    print(f"  staggered iterations per step: {' '.join(str(i) for i in out['iters'])}")
    print(f"  final |R_u| / |f_int(d=0)| <= {out['res'].max():.1e} (tol {TOL_U:g}),"
          f"  final max|dd| <= {out['dd'].max():.1e} (tol {TOL_D:g})")
    assert out["converged"].all()
    assert out["res"].max() < TOL_U and out["dd"].max() < TOL_D
    assert out["iters"].max() > 5 * np.median(out["iters"])    # the propagation step needs many more


def main():
    tests = [test_bar_peak_stress, test_irreversibility, test_energy_split, test_staggered_convergence]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
