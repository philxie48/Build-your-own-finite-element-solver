"""Verification tests for the 3D Cahn-Hilliard showcase solver (plain asserts, no pytest needed).

    python -m tests.test_showcase_spinodal3d          (about 25 s)
"""

import numpy as np

from solvers import showcase_spinodal3d as sp
from solvers import phasefield as pf


def test_parseval_free_energy():
    """The gradient term computed on the half spectrum (weights 1 / 2) must equal
    sum |grad c|^2 = -sum c laplace(c) (summation by parts), with the Laplacian from the
    full complex FFT in real space."""
    n = 24
    c = sp.initial_noise(n, 0.1, amplitude=0.5, seed=5)
    sol = sp.CahnHilliard3D(n)
    F = sol.free_energy(c, np.fft.rfftn(c))
    k = 2 * np.pi * np.fft.fftfreq(n)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    lap = np.fft.ifftn(-k2 * np.fft.fftn(c)).real
    F_ref = (pf.f(c) - 0.5 * c * lap).sum()
    print(f"  F (half spectrum) = {F:.10f}, F (real space, -c lap c) = {F_ref:.10f}, "
          f"rel. diff {abs(F / F_ref - 1):.1e}")
    assert abs(F / F_ref - 1) < 1e-12


def test_mass_conservation():
    """The k = 0 mode is multiplied by exactly 1: the mean composition is conserved to round-off."""
    n = 48
    for cbar in (0.0, -0.4):
        sol = sp.CahnHilliard3D(n)
        _, h, steps = sp.run(sol, sp.initial_noise(n, cbar, seed=1), 400.0, every=5)
        mean = h["mass"] / n ** 3
        drift = np.abs(mean - mean[0]).max()
        print(f"  cbar = {cbar:+.1f}: {steps} steps to t = 400, mean {mean[0]:+.15f}, max change {drift:.1e}")
        assert drift < 1e-14, drift


def test_energy_decreases():
    """Stabilised scheme (S = 2): F(c^{n+1}) <= F(c^n) at every step, also for huge dt."""
    n = 32
    for dt in (1.0, 10.0, 100.0):
        sol = sp.CahnHilliard3D(n)
        _, h, _ = sp.run(sol, sp.initial_noise(n, 0.0, seed=2), 100 * dt, dt_fixed=dt, every=1)
        worst = np.diff(h["F"]).max() / abs(h["F"][0])
        print(f"  dt = {dt:5.0f}: F {h['F'][0]:.1f} -> {h['F'][-1]:.1f} in 100 steps, "
              f"largest increase dF/|F0| = {worst:+.1e}")
        assert worst <= 1e-12, worst


def test_linear_growth_rates():
    """Small noise: each Fourier mode grows like exp(omega t) with the analytic
    omega(k) = -M k^2 (f''(cbar) + kappa k^2)  (Cahn 1961), here M = kappa = 1."""
    n, t_end, dt = 32, 10.0, 0.002
    for cbar in (0.0, -0.4):
        sol = sp.CahnHilliard3D(n)
        c0 = sp.initial_noise(n, cbar, amplitude=1e-6, seed=3)
        c, _, _ = sp.run(sol, c0, t_end, dt_fixed=dt, record=False)
        k = np.sqrt(sol.k2)
        A0, A1 = np.abs(np.fft.rfftn(c0)), np.abs(np.fft.rfftn(c))
        kc = np.sqrt(-pf.d2f(cbar))                                   # edge of the unstable band
        sel = (k > 0) & (k < 1.15 * kc)
        w_meas = np.log(A1[sel] / A0[sel]) / t_end
        w_th = pf.growth_rate(k[sel], cbar)
        wmax = pf.growth_rate(kc / np.sqrt(2), cbar)                  # fastest mode, k = kc / sqrt 2
        err = np.abs(w_meas - w_th).max() / wmax
        big = np.abs(w_th) > 0.2 * wmax
        rel = (np.abs(w_meas - w_th)[big] / np.abs(w_th[big])).max()
        # the scheme's own amplification factor per step, linearised about cbar: the remaining
        # difference to omega is the first-order time error ~ dt k^4 (S + ...), largest at high k;
        # for cbar != 0 the quadratic term 3 cbar dc^2 adds ~1e-5 (amplitude 1e-6)
        S, ks = sol.S, k[sel] ** 2
        G = (1 + dt * S * ks - dt * ks * pf.d2f(cbar)) / (1 + dt * (S * ks + ks ** 2))
        disc = np.abs(w_meas - np.log(G) / dt).max() / wmax
        print(f"  cbar = {cbar:+.1f}: {sel.sum()} modes with 0 < k < {1.15 * kc:.3f}, omega_max = {wmax:.4f}; "
              f"max |omega_meas - omega_th| / omega_max = {err:.1e}; "
              f"max relative error (|omega| > 0.2 omega_max) = {rel:.1e}; "
              f"vs the scheme's discrete factor {disc:.0e}")
        assert err < 0.02 and rel < 0.01 and disc < 1e-4, (err, rel, disc)


def test_coarsening_exponent():
    """L(t) = 2 pi / <k> grows like t^n. Lifshitz-Slyozov-Wagner gives n = 1/3 only
    asymptotically; at these early times (L / delta = 12 ... 22, 64^3 box) the effective
    exponent is still well below (about 0.25). Accepted window 0.20 <= n <= 0.36."""
    n = 64
    sol = sp.CahnHilliard3D(n)
    _, h, steps = sp.run(sol, sp.initial_noise(n, 0.0, seed=1), 1000.0, every=10)
    t, L = h["t"], h["L"]
    m = t >= 100
    ex = sp.fit_exponent(t, L, 100.0, 1000.0)
    print(f"  {steps} steps: L = {L[m][0]:.2f} (t = 100) -> {L[-1]:.2f} (t = 1000), "
          f"fitted exponent n = {ex:.3f} (LSW asymptote 1/3)")
    assert np.all(np.diff(L[m]) > 0)
    assert 0.20 <= ex <= 0.36, ex


def test_periodic_domain_count():
    """A blob that crosses the periodic boundary is one domain, not two."""
    m = np.zeros((20, 20, 20), bool)
    m[0:3, 5:9, 5:9] = True
    m[18:20, 5:9, 5:9] = True        # same blob, wrapped around in x
    m[10:13, 10:13, 10:13] = True    # a second, separate blob
    k = sp.count_domains(m)
    print(f"  domains found: {k} (expected 2)")
    assert k == 2


def main():
    tests = [test_parseval_free_energy, test_mass_conservation, test_energy_decreases,
             test_linear_growth_rates, test_coarsening_exponent, test_periodic_domain_count]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    main()
    print(f"runtime {time.perf_counter() - t0:.1f} s")
