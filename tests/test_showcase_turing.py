"""Verification tests for the Gray-Scott reaction-diffusion showcase (plain asserts).

    python -m tests.test_showcase_turing
"""

import numpy as np

from solvers import showcase_turing as gs

DU, DV = gs.DU, gs.DV
F_T, K_T = 0.055, 0.062          # Turing case C of the showcase


def test_diffusion_exact():
    """With F = k = 0 and u = 0 the reactions vanish and v obeys the pure diffusion equation.
    (a) a Fourier mode must decay like exp(-Dv q^2 t); (b) a Gaussian spot must spread as
    sigma^2(t) = sigma0^2 + 2 Dv t with constant mass.  The diffusion step is exact in
    Fourier space, so both errors must be at round-off level, for any time step."""
    N, L, t_end = 128, 2.5, 3000.0
    x = (np.arange(N) + 0.5) * L / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    sol = gs.GrayScott(N, L, DU, DV, F=0.0, k=0.0, dt=50.0)
    q = 2 * np.pi * np.array([3.0, 5.0]) / L
    v0 = np.cos(q[0] * X) * np.sin(q[1] * Y)
    _, v = sol.advance(np.zeros_like(v0), v0, int(t_end / sol.dt))
    exact = v0 * np.exp(-DV * (q ** 2).sum() * t_end)
    err_mode = np.abs(v - exact).max() / np.abs(exact).max()

    def gauss(s2):
        """Periodic Gaussian (free-space kernel summed over the nearest images)."""
        g = np.zeros_like(X)
        for i in range(-2, 3):
            for j in range(-2, 3):
                r2 = (X - L / 2 - i * L) ** 2 + (Y - L / 2 - j * L) ** 2
                g += np.exp(-r2 / (2 * s2)) / (2 * np.pi * s2)
        return g

    s0 = 0.05
    g0 = gauss(s0 ** 2)
    _, g = sol.advance(np.zeros_like(g0), g0, int(t_end / sol.dt))
    st2 = s0 ** 2 + 2 * DV * t_end
    gex = gauss(st2)
    err_g = np.abs(g - gex).max() / gex.max()
    mass = (g.sum() - g0.sum()) / g0.sum()
    print(f"  Fourier mode after t = {t_end:.0f}: decay factor {np.exp(-DV * (q ** 2).sum() * t_end):.4f}, "
          f"max rel. error {err_mode:.1e}")
    print(f"  Gaussian sigma {s0} -> {np.sqrt(st2):.4f}: max rel. error {err_g:.1e}, mass change {mass:.1e}")
    assert err_mode < 1e-12
    assert err_g < 1e-10
    assert abs(mass) < 1e-13


def test_uniform_states():
    """The nontrivial uniform states must be zeros of the reaction terms, and for case C the
    blue state must be stable to uniform perturbations but unstable at finite wavenumber
    (the Turing conditions)."""
    sts = gs.uniform_states(F_T, K_T)
    sol = gs.GrayScott(8, 1.0, DU, DV, F_T, K_T)
    res = max(np.abs(np.array(sol.rates(np.full(1, u), np.full(1, v)))).max() for u, v in sts)
    g0 = gs.growth_rate(0.0, F_T, K_T, DU, DV, sts[1])
    qs, ss = gs.fastest_mode(F_T, K_T, DU, DV, sts[1])
    g_equal = gs.growth_rate(np.linspace(0, 300, 3001), F_T, K_T, DV, DV, sts[1]).max()
    print(f"  {len(sts)} uniform states, max reaction residual {res:.1e}; blue state "
          f"({sts[1][0]:.4f}, {sts[1][1]:.4f}): rate at q = 0 {g0:.2e}, fastest q* = {qs:.3f} "
          f"(wavelength {2 * np.pi / qs:.4f}), rate {ss:.5f}; with Du = Dv max rate {g_equal:.2e}")
    assert res < 1e-15
    assert g0 < 0 and ss > 0
    assert g_equal <= 1e-12          # equal diffusivities: no Turing instability


def test_turing_wavelength():
    """Start from the Turing-unstable uniform state plus 1e-9 noise.  In the linear stage
    (a) the shell-averaged spectrum must peak within one shell of the fastest-growing
    wavenumber q* of the linear analysis, and (b) the measured growth rate of each shell must
    follow the dispersion relation.  Then (c) after saturation the pattern wavelength is
    reported and must stay within two shells of q*."""
    N, L = 128, 5.0
    st = gs.uniform_states(F_T, K_T)[1]
    qs, ss = gs.fastest_mode(F_T, K_T, DU, DV, st)
    dq = 2 * np.pi / L
    sol = gs.GrayScott(N, L, DU, DV, F_T, K_T, dt=1.0)
    u, v = gs.turing_initial(N, F_T, K_T, amp=1e-9, seed=5)
    t1, t2 = 400, 900
    u, v = sol.advance(u, v, t1)
    q, s1 = gs.radial_spectrum(v, L)
    u, v = sol.advance(u, v, t2 - t1)
    _, s2 = gs.radial_spectrum(v, L)
    amp = np.abs(v - st[1]).max()
    m = 1 + int(np.argmax(s2[1:]))
    sig_th = gs.growth_rate(q, F_T, K_T, DU, DV, st)
    band = (sig_th > 0.3 * ss)                     # shells that clearly grow
    sig_meas = np.log(s2[band] / s1[band]) / (2 * (t2 - t1))
    err = np.abs(sig_meas - sig_th[band]).max()
    print(f"  linear stage (t = {t1}..{t2}, max |v - v*| = {amp:.1e}): spectrum peaks at q = {q[m]:.2f}, "
          f"q* = {qs:.2f} (shell width {dq:.2f}); wavelength {2 * np.pi / q[m]:.4f} vs {2 * np.pi / qs:.4f}")
    print(f"  shell growth rates vs dispersion relation over {band.sum()} unstable shells: "
          f"max |error| {err:.1e} (peak rate {ss:.5f})")
    assert amp < 1e-4                     # still linear
    assert abs(q[m] - qs) <= dq
    assert err < 0.03 * ss

    u, v = sol.advance(u, v, 6000 - t2)
    lam, qd = gs.dominant_wavelength(v, L)
    print(f"  saturated pattern at t = 6000 (max |v - v*| = {np.abs(v - st[1]).max():.2f}): wavelength {lam:.4f} "
          f"({100 * (qs / qd - 1):+.1f} % from linear theory; one shell = {100 * dq / qs:.1f} %)")
    assert abs(qd - qs) <= 2 * dq


def test_time_order():
    """Strang splitting with exact diffusion and RK4 reaction is second order in time:
    halving dt must cut the error (vs a dt = 1/16 reference) by about 4."""
    N, L, T = 64, 1.25, 400.0
    F, k = gs.CASES[0][1], gs.CASES[0][2]
    u0, v0 = gs.pearson_initial(N, L, seed=3)

    def run(dt):
        sol = gs.GrayScott(N, L, DU, DV, F, k, dt=dt)
        return sol.advance(u0, v0, int(round(T / dt)))[1]

    ref = run(1.0 / 16)
    dts = [2.0, 1.0, 0.5]
    errs = [np.abs(run(dt) - ref).max() for dt in dts]
    rates = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
    print(f"  max |v - v_ref| at t = {T:.0f} (max v = {ref.max():.3f}) for dt = {dts}: "
          f"{['%.1e' % e for e in errs]}, orders {['%.2f' % r for r in rates]}")
    assert ref.max() > 0.1                # the spots are alive, not decayed to v = 0
    assert all(1.7 < r < 2.4 for r in rates)


def main():
    tests = [test_diffusion_exact, test_uniform_states, test_turing_wavelength, test_time_order]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
