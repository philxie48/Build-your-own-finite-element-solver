"""Verification tests for the 2D shallow-water finite-volume solver (plain asserts).

    python -m tests.test_shallow_water
"""

import numpy as np

from solvers import fvm


def test_stoker_dam_break():
    """1D wet-bed dam break against Stoker's exact solution: the error must
    shrink like 1/N (first order is the best any scheme can do with a shock,
    whatever its order in smooth regions)."""
    Ns, errs = [100, 200, 400], []
    for nx in Ns:
        x, h = fvm.dam_break_1d(nx)
        errs.append(np.mean(np.abs(h - fvm.stoker_exact(x, 0.6)[0])))
    rate = np.log(errs[0] / errs[-1]) / np.log(Ns[-1] / Ns[0])
    _, hm, s = fvm.stoker_exact(np.array([5.0]), 0.6)
    print(f"  mean |h - h_exact|: {['%.2e' % e for e in errs]}, rate {rate:.2f}  "
          f"(exact middle depth {hm:.4f} m, bore speed {s:.3f} m/s)")
    assert 0.85 <= rate <= 1.2, rate
    assert errs[-1] < 3e-3


def test_middle_state():
    """The plateau between rarefaction and bore must have Stoker's depth h_m."""
    x, h = fvm.dam_break_1d(800)
    _, hm, s = fvm.stoker_exact(x, 0.6)
    plateau = h[(x > 5.0 + 0.2) & (x < 5.0 + 0.8 * s * 0.6)]
    print(f"  plateau depth {plateau.mean():.4f} m vs exact {hm:.4f} m")
    assert abs(plateau.mean() - hm) < 2e-3


def test_volume_and_symmetry():
    """Closed basin: total volume conserved to round-off (every face flux leaves
    one cell and enters its neighbour; walls carry none).  A centred column must
    stay symmetric under x <-> y and under mirror reflection."""
    n, L = 60, 10.0
    xc = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    h0 = np.where((X - 5) ** 2 + (Y - 5) ** 2 < 2.0 ** 2, 2.5, 1.0)
    _, snaps, vol = fvm.shallow_water_2d(h0, L, L, 3.0, save_times=[3.0])
    H = snaps[-1]
    drift = np.abs(vol - vol[0]).max() / vol[0]
    sym = max(np.abs(H - H.T).max(), np.abs(H - H[::-1]).max())
    print(f"  {len(vol) - 1} steps: relative volume drift {drift:.1e}, asymmetry {sym:.1e}, "
          f"depth range [{H.min():.3f}, {H.max():.3f}]")
    assert drift < 1e-13
    assert sym < 1e-12
    assert H.min() > 0


def test_lake_at_rest():
    """Still water must stay still (no spurious currents from the scheme)."""
    n = 30
    _, snaps, _ = fvm.shallow_water_2d(np.full((n, n), 1.3), 10.0, 10.0, 1.0, save_times=[1.0])
    err = np.abs(snaps[-1] - 1.3).max()
    print(f"  lake at rest: max |h - 1.3| after 1 s = {err:.1e}")
    assert err < 1e-13


def main():
    tests = [test_stoker_dam_break, test_middle_state, test_volume_and_symmetry, test_lake_at_rest]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
