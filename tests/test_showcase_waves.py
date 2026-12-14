"""Verification tests for the elastic-wave showcase (Virieux staggered grid, plain asserts).

    python -m tests.test_showcase_waves
"""

import numpy as np

from solvers import showcase_waves as sw

F0 = 300e3                      # Ricker peak frequency for the small test grids


def test_wave_speeds():
    """A vertical point force in a homogeneous plate radiates P waves along its line of
    action (where S has a node) and S waves perpendicular to it (where P has a node).
    The arrival delay between two receivers (cross-correlation of div v at 15 and 32 mm
    on the y axis, of curl v at 10 and 25 mm on the x axis) must give c_P and c_S within
    1 % (the P receivers sit farther out: the P wavelength is twice the S one, and the
    2D near field shifts the pulse within a few wavelengths of the source)."""
    h = 0.25e-3
    m = sw.make_model(-40e-3, 40e-3, -40e-3, 40e-3, h, npml=25)
    rec = [(0, 15e-3), (0, 32e-3), (10e-3, 0), (25e-3, 0)]
    res = sw.simulate(m, 16e-6, (0.0, 0.0), F0, "force_y", rec)
    dt = m["dt"]
    cp = 17e-3 / sw.delay(res["div"][0], res["div"][1], dt)
    cs = 15e-3 / sw.delay(res["curl"][2], res["curl"][3], dt)
    ep, es = cp / m["cp"] - 1, cs / m["cs"] - 1
    print(f"  c_P {cp:.1f} m/s vs {m['cp']:.1f} ({100 * ep:+.2f} %),  c_S {cs:.1f} m/s vs {m['cs']:.1f} "
          f"({100 * es:+.2f} %)  [{res['nsteps']} steps, {m['nx']}x{m['ny']} nodes]")
    # the line of action (x = 0) is an exact mirror line of the grid: no S wave on it
    leakS = np.abs(res["curl"][1]).max() / np.abs(res["curl"][3]).max()
    print(f"  S-wave node: |curl| on the y axis / on the x axis = {leakS:.1e}")
    assert abs(ep) < 0.01 and abs(es) < 0.01
    assert leakS < 1e-12


def test_explosive_source_vs_exact():
    """Explosive line source in a homogeneous plate against the exact 2D solution
    (the 2D wave Green's function convolved with the source, sw.exact_explosive_div):
    the full div v traces at 12 and 30 mm must match in shape AND absolute amplitude
    (relative L2 misfit < 1.5 %), and the R1 -> R2 delay within 0.2 %.  The exact delay
    differs from dr/c_P because the 2D pulse changes shape as it travels (its tail)."""
    m = sw.make_model(-40e-3, 40e-3, -40e-3, 40e-3, 0.25e-3, npml=25)
    rec = [(0, 12e-3), (0, 30e-3)]
    res = sw.simulate(m, 16e-6, (0.0, 0.0), F0, "explosive", rec)
    t = res["t"]
    ex = [sw.exact_explosive_div(r, t, F0) for r in (12e-3, 30e-3)]
    mis = [np.linalg.norm(res["div"][k] - ex[k]) / np.linalg.norm(ex[k]) for k in (0, 1)]
    d_num = sw.delay(res["div"][0], res["div"][1], m["dt"])
    d_ex = sw.delay(ex[0], ex[1], m["dt"])
    print(f"  L2 misfit vs exact: {100 * mis[0]:.2f} % (12 mm), {100 * mis[1]:.2f} % (30 mm); delay {d_num * 1e6:.4f} us "
          f"vs exact {d_ex * 1e6:.4f} us ({100 * (d_num / d_ex - 1):+.3f} %), dr/c_P = {18e-3 / m['cp'] * 1e6:.4f} us")
    assert max(mis) < 0.015
    assert abs(d_num / d_ex - 1) < 0.002


def _hole_model(npml, courant=0.5):
    return sw.make_model(-24e-3, 24e-3, -20e-3, 20e-3, 0.25e-3, hole=(4e-3, 0.0, 6e-3),
                         npml=npml, courant=courant)


def test_energy_conservation_with_hole():
    """No absorbing layer (rigid outer edge), explosive source, traction-free hole:
    once the source has stopped, the discrete energy
    E = 1/2 sum rho v^{n-1/2} v^{n+1/2} + 1/2 sum sigma^n : C^-1 : sigma^n
    must stay constant to round-off, although the waves hit the hole many times."""
    m = _hole_model(npml=0)
    t_src = 2 * 1.5 / F0
    res = sw.simulate(m, 25e-6, (-14e-3, 0.0), F0, "explosive", energy_every=1)
    E, t = res["energy"], res["energy_t"]
    after = E[t > t_src + m["dt"]]
    drift = np.abs(after - after[0]).max() / after[0]
    print(f"  {res['nsteps']} steps; energy after the source: {after[0]:.6e} J/m, max relative drift {drift:.1e}")
    assert drift < 1e-11
    assert np.all(E >= -1e-30)


def test_pml_absorbs_and_cfl():
    """With the PML the same energy can only decrease after the source has stopped (to
    within round-off) and must fall to a small fraction once the waves have left.
    Above the CFL limit c_P dt/h = 1/sqrt(2) the scheme must blow up."""
    m = _hole_model(npml=25)
    t_src = 2 * 1.5 / F0
    res = sw.simulate(m, 40e-6, (-14e-3, 0.0), F0, "explosive", energy_every=1)
    E, t = res["energy"], res["energy_t"]
    after = E[t > t_src + m["dt"]]
    rise = np.max(np.diff(after)) / after[0]
    print(f"  with PML: largest step-to-step energy rise {rise:.1e} of E(source off); "
          f"E(40 us)/E(source off) = {after[-1] / after[0]:.1e}")
    assert rise < 1e-12
    assert after[-1] / after[0] < 0.01

    mu = _hole_model(npml=0, courant=0.75)
    resu = sw.simulate(mu, 15e-6, (-14e-3, 0.0), F0, "explosive", energy_every=1)
    Eu = resu["energy"]
    with np.errstate(invalid="ignore"):
        peak_u = np.nanmax(np.abs(Eu))
    big = (not np.isfinite(Eu).all()) or peak_u > 1e6 * np.abs(E).max()
    print(f"  Courant 0.75 > 0.707: max |E| = {peak_u:.1e} J/m (stable run peak {E.max():.1e}) -> unstable: {big}")
    assert big


def test_mirror_symmetry():
    """Explosive source on the symmetry axis of the hole: sigma_xx, sigma_yy, v_x must be
    mirror-symmetric about y = 0 and v_y, sigma_xy antisymmetric (staggered indices
    mapped accordingly), to round-off."""
    m = _hole_model(npml=25)
    res = sw.simulate(m, 12e-6, (-14e-3, 0.0), F0, "explosive")
    vx, vy, sxx, syy, sxy = res["fields"]
    def rel(a, b):
        return np.abs(a - b).max() / np.abs(a).max()
    errs = [rel(sxx, sxx[:, ::-1]), rel(syy, syy[:, ::-1]), rel(vx, vx[:, ::-1]),
            rel(vy, -vy[:, ::-1]), rel(sxy, -sxy[:, ::-1])]
    print(f"  max relative asymmetry {max(errs):.1e} over sxx, syy, vx, vy, sxy")
    assert max(errs) < 1e-12


def main():
    tests = [test_wave_speeds, test_explosive_source_vs_exact, test_energy_conservation_with_hole, test_pml_absorbs_and_cfl, test_mirror_symmetry]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
