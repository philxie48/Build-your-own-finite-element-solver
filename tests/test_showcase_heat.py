"""Verification tests for the bracket heat-cycle showcase (plain asserts).

    python -m tests.test_showcase_heat
"""

import numpy as np

from solvers import showcase_heat as sh


def test_fin_insulated_tip():
    """Hole and clamp removed, end x = L held hot, end x = 0 insulated: the steady 2D
    field must be the 1D fin solution theta = cosh(m x)/cosh(m L), m^2 = 2h/(k d),
    uniform across the width, with far/near ratio 1/cosh(mL) = 0.880 (mL = 0.516; the
    'about 12 % drop' of Modelling Step 1).  Second order: error / 4 when h / 2."""
    errs = []
    for h in (1e-3, 0.5e-3):
        err, ratio, exact, ydev = sh.fin_check(h)
        errs.append(err)
        print(f"  h = {h * 1e3:.2f} mm: max error {err:.2e}, far/near {ratio:.5f} vs 1/cosh(mL) {exact:.5f}, "
              f"variation across the width {ydev:.1e}")
    rate = np.log2(errs[0] / errs[1])
    print(f"  convergence rate {rate:.2f}")
    assert errs[-1] < 1e-5
    assert abs(ratio - exact) < 1e-5
    assert 1.8 < rate < 2.2
    assert ydev < 1e-12


def test_fin_cold_frame_end():
    """Same strap with the frame end x = 0 held at T_inf (as in the showcase) and x = L hot:
    theta = sinh(m x)/sinh(m L)."""
    op = sh.build(0.5e-3, hole=False, clamp=False, frame_end="dirichlet", hot_face=True)
    th = sh.steady(op, theta_hot=1.0).reshape(op["nx"], op["ny"])
    m = sh.fin_m()
    exact = np.sinh(m * op["xc"]) / np.sinh(m * sh.L)
    err = np.abs(th - exact[:, None]).max()
    mid = th[op["nx"] // 2, 0]
    print(f"  max error {err:.2e}; mid-strap theta {mid:.4f} vs linear (no convection) 0.5")
    assert err < 1e-5


def test_cycle_energy_balance():
    """The full bracket (hole, clamped washer, frame end, face convection) through one
    cycle on a coarser grid: heat in at the clamp = out to the frame + lost to air +
    stored, at every step to round-off; the strap returns to 20 C at the end; symmetric
    about the centre line y = 15 mm; and the probe temperatures stay between 20 and
    120 C (maximum principle; Crank-Nicolson is not strictly monotone, so 1e-6 K of
    undershoot is allowed - without the Rannacher steps at the kinks of the machine
    curve it reaches 0.02 K on this grid)."""
    res = sh.run_cycle(h=0.5e-3, dt=5.0, save_every=600)
    err = sh.balance_error(res["ledger"])
    Qin, Qf, Qa, Es = res["ledger"][-1]
    T = res["saved"][-1][1]
    th = res["theta"]
    print(f"  in {Qin / 1e3:.3f} kJ = frame {Qf / 1e3:.3f} + air {Qa / 1e3:.3f} + stored {Es / 1e3:.4f}; "
          f"relative balance error {err:.1e}")
    sym = np.nanmax(np.abs(T - T[:, ::-1]))
    hist = np.concatenate([v for v in res["probes"].values()])
    print(f"  end of cycle: max T - 20 = {th.max():.2e} K; asymmetry about y = 15 mm {sym:.1e} K; "
          f"probe range [{hist.min():.2f}, {hist.max():.2f}] C")
    assert err < 1e-10
    assert th.max() < 0.05
    assert sym < 1e-9
    assert hist.min() > 20 - 1e-6 and hist.max() < 120


def test_quasi_steady_hold():
    """During the 20-minute hold the field must approach the steady solution with the
    clamp at 120 C (the transient decays on the strap's time scale of ~ a minute)."""
    h = 0.5e-3
    res = sh.run_cycle(h=h, dt=5.0, t_end=sh.T_RAMP + sh.T_HOLD)
    op = res["op"]
    st = sh.steady(op, theta_clamp=sh.T_HOT - sh.T_INF)
    dev = np.abs(res["theta"] - st).max()
    print(f"  end of hold: max |T - T_steady| = {dev:.2e} K (steady field {sh.T_INF + st.min():.1f} to {sh.T_INF + st.max():.1f} C)")
    assert dev < 1e-3


def main():
    tests = [test_fin_insulated_tip, test_fin_cold_frame_end, test_cycle_energy_balance, test_quasi_steady_hold]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
