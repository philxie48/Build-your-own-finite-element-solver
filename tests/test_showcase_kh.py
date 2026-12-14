"""Verification tests for the Kelvin-Helmholtz (pseudo-spectral Navier-Stokes) showcase.

    python -m tests.test_showcase_kh
"""

import numpy as np

from solvers import showcase_kh as kh


def _grid(sol):
    x = np.arange(sol.Nx) * sol.Lx / sol.Nx
    y = np.arange(sol.Ny) * sol.Ly / sol.Ny
    return np.meshgrid(x, y, indexing="ij")


def test_taylor_green():
    """Taylor-Green vortex u = sin x cos y, v = -cos x sin y (psi = sin x sin y, k^2 = 2), and a
    less symmetric flow built from modes with the same |k| = 5.  Both are exact Navier-Stokes
    solutions: the nonlinear term cancels (omega = k^2 psi), so the energy decays exactly as
    E0 exp(-2 nu k^2 t).  The discrete products must cancel to round-off and the integrating
    factor must reproduce the decay, so the error is far below the ~1e-8 a plain RK4
    treatment of viscosity would give at this step."""
    nu, T, dt = 0.05, 5.0, 0.05
    sol = kh.SpectralNS2D(64, 64, 2 * np.pi, 2 * np.pi, nu)
    X, Y = _grid(sol)
    flows = {"Taylor-Green (k^2 = 2)": (np.sin(X) * np.sin(Y), 2.0),
             "mixed |k| = 5 modes": (np.sin(3 * X + 4 * Y) + 0.7 * np.cos(5 * X + 1.0)
                                     + 0.4 * np.sin(4 * X - 3 * Y + 2.0), 25.0)}
    for name, (psi, k2) in flows.items():
        wh = sol.fft(k2 * psi)                          # omega = -lap psi = k^2 psi
        E0 = sol.energy(wh)
        w0 = sol.ifft(wh)
        for _ in range(int(round(T / dt))):
            wh, _c = sol.step(wh, [], dt)
        E_ex = E0 * np.exp(-2 * nu * k2 * T)
        errE = abs(sol.energy(wh) / E_ex - 1)
        errw = np.abs(sol.ifft(wh) - w0 * np.exp(-nu * k2 * T)).max() / np.abs(w0).max()
        print(f"  {name}: E/E0 = {sol.energy(wh) / E0:.6f} (exact {E_ex / E0:.6f}), "
              f"rel. energy error {errE:.1e}, max vorticity error {errw:.1e}")
        assert errE < 1e-8 and errw < 1e-8


def test_inviscid_conservation():
    """nu = 0: the de-aliased (Galerkin-truncated) semi-discrete system conserves kinetic
    energy and enstrophy exactly, so any drift comes from RK4 alone and must shrink like dt^4.
    Run the shear layer through roll-up (strongly nonlinear) with two step sizes."""
    drifts = {}
    for dt in (0.2, 0.1):
        sol = kh.SpectralNS2D(128, 128, kh.L_BOX, kh.L_BOX, 0.0)
        wh, _ = kh.shear_layer(sol, {4: 2e-2, 2: 1e-2}, seed=1)
        E0, Z0 = sol.energy(wh), sol.enstrophy(wh)
        e4_0 = sol.mode_energy(wh, 4)
        for _ in range(int(round(40.0 / dt))):
            wh, _c = sol.step(wh, [], dt)
        drifts[dt] = (abs(sol.energy(wh) / E0 - 1), abs(sol.enstrophy(wh) / Z0 - 1))
        grow = sol.mode_energy(wh, 4) / e4_0
    rE = drifts[0.2][0] / drifts[0.1][0]
    rZ = drifts[0.2][1] / drifts[0.1][1]
    print(f"  t = 0..40 (4-wave mode energy grew x{grow:.0f}, vortices rolled up): "
          f"|dE/E0| = {drifts[0.2][0]:.1e} (dt 0.2), {drifts[0.1][0]:.1e} (dt 0.1), ratio {rE:.1f}; "
          f"|dZ/Z0| = {drifts[0.2][1]:.1e}, {drifts[0.1][1]:.1e}, ratio {rZ:.1f} (dt^4 -> 16)")
    assert drifts[0.1][0] < 1e-6 and drifts[0.1][1] < 1e-5
    assert rE > 10 and rZ > 10


def test_rayleigh_michalke():
    """Our Rayleigh-equation eigen-solver for the (double) tanh layer must reproduce
    Michalke's (1964) maximum growth rate 0.1897 dU/delta_w at alpha delta_w = 0.889, and
    be converged in the number of collocation points."""
    from scipy.optimize import minimize_scalar
    s256 = kh.linear_growth(kh.ALPHA_MAX, 256, kh.L_BOX)[0]
    s384 = kh.linear_growth(kh.ALPHA_MAX, 384, kh.L_BOX)[0]
    res = minimize_scalar(lambda a: -kh.linear_growth(a, 256, kh.L_BOX)[0], bounds=(0.8, 1.0),
                          method="bounded", options={"xatol": 1e-4})
    print(f"  sigma(alpha = 0.8892) = {s256:.7f} (256 pts), {s384:.7f} (384 pts); "
          f"maximum {-res.fun:.5f} at alpha = {res.x:.4f}; Michalke: 0.1897 at 0.8892")
    assert abs(s256 - s384) < 1e-5
    assert abs(-res.fun - 0.1897) < 2e-4
    assert abs(res.x - 0.8892) < 5e-3


def _growth_run(nu, amp, t_end, dt=0.1, Nx=64, Ny=256):
    sol = kh.SpectralNS2D(Nx, Ny, kh.L_BOX, kh.L_BOX, nu)
    wh, _ = kh.shear_layer(sol, {4: amp}, seed=2)
    t, e = [0.0], [sol.mode_energy(wh, 4)]
    for n in range(int(round(t_end / dt))):
        wh, _c = sol.step(wh, [], dt)
        t.append((n + 1) * dt)
        e.append(sol.mode_energy(wh, 4))
    return np.array(t), np.array(e)


def test_linear_growth_dns():
    """The full nonlinear solver, started from a small (non-eigenmode) perturbation of the
    tanh layer, must grow at the rate predicted by linear theory once the most unstable
    eigenmode dominates.  (a) Inviscid: against the Rayleigh eigenvalue (Michalke's 0.1897).
    (b) Re = 2000 as in the showcase: against the viscous eigenvalue of the slowly thickening
    profile, averaged over the same window as the showcase fit."""
    t, e = _growth_run(0.0, 1e-6, 40.0)
    s_dns = kh.fit_growth(t, e, 20.0, 40.0)
    s_lin = kh.linear_growth(kh.ALPHA_MAX, 256, kh.L_BOX)[0]
    print(f"  inviscid: measured {s_dns:.5f}, Rayleigh {s_lin:.5f} ({100 * (s_dns / s_lin - 1):+.3f} %), "
          f"mode energy grew x{e[-1] / e[0]:.1e}")
    assert abs(s_dns / s_lin - 1) < 2e-3

    window = (5.0, 25.0)
    t, e = _growth_run(1.0 / kh.RE, kh.AMPS[4], 25.0)
    s_dns = kh.fit_growth(t, e, *window)
    s_qs = kh.quasi_steady_theory(window)
    s_frozen = kh.linear_growth(kh.ALPHA_MAX, 256, kh.L_BOX, 1.0 / kh.RE)[0]
    print(f"  Re = {kh.RE:.0f}, t in {window}: measured {s_dns:.5f}, thickening-profile theory {s_qs:.5f} "
          f"({100 * (s_dns / s_qs - 1):+.2f} %); frozen-profile theory would say {s_frozen:.5f}")
    assert abs(s_dns / s_qs - 1) < 0.01


def main():
    tests = [test_taylor_green, test_inviscid_conservation, test_rayleigh_michalke, test_linear_growth_dns]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
