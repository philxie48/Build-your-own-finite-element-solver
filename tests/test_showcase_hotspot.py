"""Verification tests for the electro-thermal hot-spot showcase (plain asserts).

    python -m tests.test_showcase_hotspot
"""

import numpy as np

from solvers import showcase_hotspot as sh


def test_crowding_vs_exact_strip():
    """The cut-cell potential solver: a hole centred in a long strip (6W, 100 cells across W)
    against the exact infinite-strip series values of the page's demo (crowding factor K and
    extra resistance Delta L/W), and the small-hole limit K -> 2 (potential flow past a
    cylinder)."""
    for dW, tolK in ((0.1, 0.01), (0.3, 0.002), (0.5, 0.002)):
        K, dL = sh.crowding(dW)
        print(f"  d/W = {dW}: K = {K:.4f} vs exact {sh.KTAB[dW]:.4f} ({100 * (K / sh.KTAB[dW] - 1):+.2f} %); "
              f"Delta L/W = {dL:.4f} vs {sh.DLTAB[dW]:.4f}")
        assert abs(K / sh.KTAB[dW] - 1) < tolK
        assert abs(dL - sh.DLTAB[dW]) < 2e-3 * max(1.0, 10 * sh.DLTAB[dW])


def test_uniform_strip_fin():
    """No hole, sigma fixed, ends held at 20 C: uniform Joule source q0 = j0^2/sigma0, so
    theta(x) = theta0 [1 - cosh(m(x - L/2))/cosh(mL/2)], theta0 = q0 t/(2h), m^2 = 2h/(k t).
    Second order: the error falls by 4 when the cells are halved."""
    errs = []
    for h in (0.5e-3, 0.25e-3):
        err, theta0, tm, em = sh.uniform_strip_check(h)
        errs.append(err)
        print(f"  h = {h * 1e3:.2f} mm: max error / theta0 = {err:.2e} (theta0 = {theta0:.3f} K, peak {tm:.4f} vs {em:.4f} K)")
    rate = np.log2(errs[0] / errs[1])
    print(f"  convergence rate {rate:.2f}")
    assert errs[-1] < 1e-4
    assert 1.8 < rate < 2.2


def test_two_way_plateau():
    """No hole, insulated ends, sigma(T) = sigma0/(1 + alpha_R theta) at fixed current: the
    exact steady rise is theta0/(1 - alpha_R theta0) (thermal runaway as alpha_R theta0 -> 1).
    Checked at the showcase current and at a current with alpha_R theta0 = 0.5 (rise doubled)."""
    for I in (sh.I_TOT, None):
        if I is None:
            # alpha theta0 = 0.5: theta0 = j0^2 t/(2 h sigma0) = 0.5/alpha
            j0 = np.sqrt(0.5 / sh.ALPHA_R * 2 * sh.H_AIR * sh.SIG0 / sh.TH)
            I = j0 * sh.W * sh.TH
        err, theta0, tm, ex = sh.uniform_strip_check(0.5e-3, two_way=True, ends="insulated", current=I)
        print(f"  I = {I:.1f} A, alpha theta0 = {sh.ALPHA_R * theta0:.3f}: plateau {tm:.6f} K vs exact {ex:.6f} K "
              f"(rel {err:.1e}); one-way would be {theta0:.3f} K")
        assert err < 1e-9


def test_transient_1d():
    """Uniform strip, insulated ends: with sigma fixed theta(t) = theta0 (1 - exp(-t/tau)),
    tau = rho c t/(2h); with sigma(T) the linearised balance gives
    theta(t) = theta_s (1 - exp(-(1 - alpha theta0) t/tau)), theta_s = theta0/(1 - alpha theta0).
    Crank-Nicolson with the extrapolated Joule source, dt = 0.04 s (tau = 1.72 s)."""
    g = sh.geometry(1e-3, circles=())
    el, th = sh.Electric(g), sh.Thermal(g, ends="insulated")
    tau = sh.RHO * sh.CP * sh.TH / (2 * sh.H_AIR)
    j0 = sh.I_TOT / (sh.W * sh.TH)
    theta0 = j0 ** 2 * sh.TH / (2 * sh.H_AIR * sh.SIG0)
    for two_way in (False, True):
        res = sh.run_transient(g, el, th, dt=0.04, t_end=8.0, two_way=two_way)
        t = res["t"]
        if two_way:
            ts = theta0 / (1 - sh.ALPHA_R * theta0)
            ex = ts * (1 - np.exp(-(1 - sh.ALPHA_R * theta0) * t / tau))
        else:
            ex = theta0 * (1 - np.exp(-t / tau))
        num = res["Tmax"] - sh.T_INF
        err = np.abs(num - ex).max() / ex.max()
        Ej, Ea, Et, Es = res["ledger"][-1]
        print(f"  {'two-way' if two_way else 'one-way'}: tau = {tau:.3f} s, max |theta - exact| / theta_s = {err:.1e}; "
              f"ledger residual {abs(Ej - Ea - Et - Es) / Ej:.1e}")
        assert err < 1e-3
        assert abs(Ej - Ea - Et - Es) < 1e-10 * Ej


def test_strip_energy_balance():
    """The showcase strip (hole + notch) on a 0.25 mm grid, two-way, steady: I^2 R (from the
    terminal current and voltage) = sum of sigma |grad phi|^2 over the cells = heat to the
    air + heat into the terminals, to round-off.  The transient reaches the same state, and
    its energy ledger closes at every step."""
    g = sh.geometry(0.25e-3)
    el, th = sh.Electric(g), sh.Thermal(g)
    theta, q, R, _, its = sh.steady(g, el, th, two_way=True)
    I2R, qsum, fa, ft = sh.balance(g, th, theta, q, R)
    e1 = abs(I2R - qsum) / I2R
    e2 = abs(qsum - fa - ft) / qsum
    print(f"  steady ({its} Picard its): I^2R = {I2R:.6f} W, sum Joule = {qsum:.6f} W (rel {e1:.1e}), "
          f"air {fa:.4f} + terminals {ft:.4f} W (rel {e2:.1e}); hottest {sh.T_INF + theta.max():.2f} C")
    assert e1 < 1e-10 and e2 < 1e-10
    res = sh.run_transient(g, el, th, dt=0.08, t_end=14.0, two_way=True)
    led = res["ledger"]
    resid = np.abs(led[:, 0] - led[:, 1] - led[:, 2] - led[:, 3]).max() / led[-1, 0]
    dev = abs(res["Tmax"][-1] - (sh.T_INF + theta.max()))
    print(f"  transient: ledger residual {resid:.1e} (relative), hottest at 14 s {res['Tmax'][-1]:.3f} C "
          f"vs steady {sh.T_INF + theta.max():.3f} C")
    assert resid < 1e-10
    assert dev < 0.02
    # the hot spot sits in a ligament beside the hole, not at a terminal or in the plateau
    T = sh.to_grid(g, theta, np.nan)
    i, j = np.unravel_index(np.nanargmax(T), T.shape)
    x = g["xc"][i]
    print(f"  hottest point at x = {x * 1e3:.1f} mm, y = {g['yc'][j] * 1e3:.1f} mm")
    assert 0.030 < x < 0.075


def main():
    tests = [test_crowding_vs_exact_strip, test_uniform_strip_fin, test_two_way_plateau,
             test_transient_1d, test_strip_energy_balance]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
