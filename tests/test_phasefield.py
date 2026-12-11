"""Verification tests for the Cahn-Hilliard phase-field solver (plain asserts, no pytest needed).

    python -m tests.test_phasefield
"""

import numpy as np
from scipy.optimize import curve_fit

from solvers import phasefield as pf


def test_mass_conservation():
    """The k = 0 Fourier mode is never touched by the update: mass is exact to round-off."""
    for cbar in (0.0, 0.4):
        sol = pf.CahnHilliard(128, 128)
        c = pf.initial_noise(128, 128, cbar, seed=1)
        _, h, _ = pf.run(sol, c, 1000, dt_max=1.0, every=10)
        drift = np.abs(h["mass"] - h["mass"][0]).max() / (128 * 128)
        print(f"  cbar = {cbar}: mean composition {h['mass'][0] / 128**2:+.12f}, "
              f"max change of the mean up to t = 1000 = {drift:.1e}")
        assert drift < 1e-13, drift


def test_energy_decreases():
    """Linearly stabilised scheme (S = 2): F(c^{n+1}) <= F(c^n) at every step, even for huge dt."""
    for dt in (1.0, 10.0, 100.0):
        sol = pf.CahnHilliard(128, 128)
        c = pf.initial_noise(128, 128, 0.0, seed=2)
        _, h, _ = pf.run(sol, c, 300 * dt, dt=dt)
        dF = np.diff(h["F"])
        worst = dF.max() / abs(h["F"][0])
        print(f"  dt = {dt:5.0f} ({dt / pf.explicit_dt_limit():5.0f} x explicit limit): F {h['F'][0]:.1f} -> "
              f"{h['F'][-1]:.1f} in 300 steps, largest increase dF/|F0| = {worst:+.1e}")
        assert worst <= 1e-12, worst


def test_linear_growth_rates():
    """Small random noise: every Fourier mode grows like exp(omega t) with
    omega(k) = -M k^2 (f''(cbar) + kappa k^2). The scheme is first order in time and the
    stabilisation adds an error ~ dt M S k^2 |omega|, so dt is small here (0.002)."""
    n, t_end, dt = 64, 10.0, 0.002
    for cbar in (0.0, 0.3):
        sol = pf.CahnHilliard(n, n)
        c0 = pf.initial_noise(n, n, cbar, amplitude=1e-6, seed=3)
        c, _, _ = pf.run(sol, c0, t_end, dt=dt, record=False)
        _, _, k2 = pf.wavenumbers(n, n, 1.0)
        k = np.sqrt(k2)
        A0, A1 = np.abs(np.fft.rfft2(c0)), np.abs(np.fft.rfft2(c))
        kc = np.sqrt(-pf.d2f(cbar))                       # edge of the unstable band (kappa = 1)
        sel = (k > 0) & (k < 1.15 * kc)
        w_meas = np.log(A1[sel] / A0[sel]) / t_end
        w_th = pf.growth_rate(k[sel], cbar)
        wmax = pf.growth_rate(np.sqrt(-pf.d2f(cbar) / 2), cbar)          # fastest mode
        err = np.abs(w_meas - w_th).max() / wmax
        big = np.abs(w_th) > 0.2 * wmax
        rel = (np.abs(w_meas - w_th)[big] / np.abs(w_th[big])).max()
        print(f"  cbar = {cbar}: {sel.sum()} modes with 0 < k < 1.15 k_c = {1.15 * kc:.3f}, omega_max = {wmax:.4f}; "
              f"max |omega_meas - omega_th| / omega_max = {err:.2e}; max relative error (|omega| > 0.2 omega_max) = {rel:.2e}")
        assert err < 0.02 and rel < 0.03, (err, rel)


def test_equilibrium_interface():
    """1D: c relaxes to tanh(x / sqrt(2 kappa)) with interface energy (2 sqrt 2 / 3) sqrt(kappa)."""
    for kappa in (1.0, 2.0):
        nx, ny, h = 256, 2, 0.5
        x = (np.arange(nx) + 0.5) * h
        Lx = nx * h
        c = np.where(np.abs(x - Lx / 2) < Lx / 4, 1.0, -1.0)[:, None] * np.ones((1, ny))  # two sharp steps
        sol = pf.CahnHilliard(nx, ny, h=h, kappa=kappa)
        c, _, _ = pf.run(sol, c, 400.0, dt=0.2, record=False)
        prof = c[:, 0]
        right = x > Lx / 2                                  # the interface near x = 3 Lx/4 (c falls)
        model = lambda x, x0, w: -np.tanh((x - x0) / w)
        (x0, w), _ = curve_fit(model, x[right], prof[right], p0=(0.75 * Lx, 1.0))
        w_exact = np.sqrt(2 * kappa)
        gamma = sol.free_energy(c) / (2 * ny * h)          # two interfaces of length Ly, f(+-1) = 0
        g_exact = pf.interface_energy_exact(kappa)
        print(f"  kappa = {kappa}: width {w:.4f} (exact sqrt(2 kappa) = {w_exact:.4f}, err {abs(w / w_exact - 1):.1e}); "
              f"gamma {gamma:.4f} (exact 2sqrt2/3 sqrt(kappa) = {g_exact:.4f}, err {abs(gamma / g_exact - 1):.1e}); "
              f"bulk c = {prof.max():.6f}")
        assert abs(w / w_exact - 1) < 0.02 and abs(gamma / g_exact - 1) < 0.02


def test_coarsening_exponent():
    """Late-time coarsening L(t) ~ t^n with n -> 1/3 (Lifshitz-Slyozov). The effective
    exponent approaches 1/3 slowly from below on finite grids and times, so the accepted
    window is 0.25 <= n <= 0.42 (128 x 128 grid, two seeds, fit for 500 <= t <= 4000)."""
    ns = []
    for seed in (0, 1):
        sol = pf.CahnHilliard(128, 128)
        c0 = pf.initial_noise(128, 128, 0.0, seed=seed)
        _, h, _ = pf.run(sol, c0, 4000, dt_max=1.0, every=10)
        m = h["t"] >= 500
        n = np.polyfit(np.log(h["t"][m]), np.log(h["L"][m]), 1)[0]
        ns.append(n)
        print(f"  seed {seed}: L grows {h['L'][m][0]:.1f} -> {h['L'][-1]:.1f} for t = 500 -> 4000, fitted exponent n = {n:.3f}")
    print(f"  mean exponent {np.mean(ns):.3f}  (LSW theory 1/3)")
    assert 0.25 <= np.mean(ns) <= 0.42


def test_explicit_fd_stability_limit():
    """Explicit FD is stable below dt = h^4 / (4 M (8 kappa + 2 h^2)) and blows up above.

    The unstable checkerboard mode lives in the flat bulk regions (f'' = 2); just above
    the limit it grows slowly, so the test uses 0.95x and 1.10x the predicted limit."""
    lim = pf.explicit_dt_limit()
    res = {}
    for fac in (0.95, 1.10):
        c = pf.initial_noise(64, 64, 0.0, seed=4)
        dt = fac * lim
        with np.errstate(over="ignore", invalid="ignore"):
            for n in range(int(200 / dt)):
                c = pf.explicit_fd_step(c, dt)
                if not np.isfinite(c).all() or np.abs(c).max() > 1e3:
                    break
        res[fac] = np.abs(c).max()
        print(f"  dt = {fac:.2f} x {lim:.4f}: stopped at t = {(n + 1) * dt:6.1f} ({n + 1} steps), max|c| = {res[fac]:.3g}")
    assert res[0.95] < 1.5 and not (res[1.10] < 1e3)


def main():
    tests = [test_mass_conservation, test_energy_decreases, test_linear_growth_rates,
             test_equilibrium_interface, test_coarsening_exponent, test_explicit_fd_stability_limit]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
