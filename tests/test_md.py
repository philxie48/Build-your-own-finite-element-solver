"""Verification tests for the molecular dynamics code (plain asserts, no pytest needed).

    python -m tests.test_md
"""

import numpy as np

from solvers import md


def equilibrated_liquid(nx=10, ny=10, rho=0.7, T=1.0, seed=1, shift="energy"):
    """A small 2D LJ liquid, thermalised with Langevin, total momentum set to zero."""
    s = md.make_system(nx, ny, rho, T, seed=seed, pot=md.LennardJones(shift=shift))
    md.run(s, 2000, 0.005, md.Langevin(T, gamma=1.0, seed=seed + 1), sample_every=1000)
    s.v -= s.v.mean(axis=0)
    return s


def nve_energy_error(s0, dt, t_total=20.0):
    """Run NVE from a copy of s0 for t_total; return (max |E-E0|/|E0|, rms(E)/|<E>|, momentum drift)."""
    s = md.System(s0.x, s0.v, s0.box, pot=s0.pot)
    n = int(round(t_total / dt))
    r = md.run(s, n, dt, sample_every=max(1, n // 2000))
    E = r["E"]
    return (np.abs(E - E[0]).max() / abs(E[0]), E.std() / abs(E.mean()),
            np.abs(r["momentum"] - r["momentum"][0]).max())


def test_nve_energy_conservation():
    """Velocity-Verlet: bounded energy error (no drift) that scales as dt^2."""
    s0 = equilibrated_liquid()
    dts = [0.01, 0.005, 0.0025]
    print(f"  N = {s0.N}, rho = 0.7, T = 1, NVE for t = 20 at each dt:")
    dev, rms = [], []
    for dt in dts:
        d, r, _ = nve_energy_error(s0, dt)
        dev.append(d); rms.append(r)
        print(f"    dt = {dt:<6}: {int(round(20 / dt)):5d} steps, max |E-E0|/|E0| = {d:.2e}, "
              f"rms(E)/|E| = {r:.2e}")
    order = np.polyfit(np.log(dts), np.log(rms), 1)[0]
    print(f"    fitted order of the rms energy error: {order:.2f}  (velocity-Verlet: 2)")
    assert dev[1] < 2e-3, dev[1]                     # dt = 0.005, 4000 steps
    assert 1.7 < order < 2.3, order


def test_forces_are_minus_gradient():
    """Central finite differences of U(x) must reproduce F = -dU/dx."""
    rng = np.random.default_rng(3)
    x, box = md.triangular_lattice(6, 6, 0.8)
    x = x + 0.08 * rng.normal(size=x.shape)
    worst = {}
    for shift in ("energy", "force"):
        pot = md.LennardJones(shift=shift)
        F, _, _ = md.forces_allpairs(x, box, pot)
        h, err = 1e-6, 0.0
        for a in range(len(x)):
            for k in range(2):
                xp, xm = x.copy(), x.copy()
                xp[a, k] += h; xm[a, k] -= h
                Fnum = -(md.potential_energy(xp, box, pot) - md.potential_energy(xm, box, pot)) / (2 * h)
                err = max(err, abs(Fnum - F[a, k]))
        worst[shift] = err / np.abs(F).max()
        print(f"  shift = {shift:6s}: max |F + dU/dx| / max|F| = {worst[shift]:.2e}  ({2 * len(x)} components, h = 1e-6)")
    assert max(worst.values()) < 1e-6, worst


def test_cell_list_matches_allpairs():
    """Same forces, energy and virial from the cell list as from the O(N^2) loop.
    Configurations: thermal liquid and dense fluid (jittered lattices) and a dilute
    gas of uniformly random atoms (a rectangular box with 3 x 3 and more cells)."""
    rng = np.random.default_rng(4)
    cases = []
    for (nx, ny, rho) in ((12, 12, 0.7), (20, 16, 0.85)):
        x, box = md.triangular_lattice(nx, ny, rho)
        cases.append((np.mod(x + 0.1 * rng.normal(size=x.shape), box), box, rho))
    box = np.array([30.0, 20.0])
    cases.append((rng.uniform(size=(60, 2)) * box, box, 60 / box.prod()))
    for x, box, rho in cases:
        pot = md.LennardJones()
        F0, U0, W0 = md.forces_allpairs(x, box, pot)
        i, j = md.cell_list_pairs(x, box, pot.rc + 0.3)
        F1, U1, W1 = md.pair_forces(x, box, pot, i, j)
        dF = np.abs(F1 - F0).max() / np.abs(F0).max()
        dU, dW = abs(U1 - U0) / abs(U0), abs(W1 - W0) / abs(W0)
        print(f"  N = {len(x):3d}, rho = {rho:.2f}: max|dF|/max|F| = {dF:.1e}, |dU/U| = {dU:.1e}, "
              f"|dW/W| = {dW:.1e}; candidate pairs {len(i)} of {len(x) * (len(x) - 1) // 2}")
        assert dF < 1e-12 and dU < 1e-12 and dW < 1e-12, (dF, dU, dW)


def test_momentum_conservation():
    """Pair forces obey Newton's third law, so NVE conserves any total momentum.
    Berendsen multiplies every velocity by the same lambda: it keeps P = 0 at zero
    but would rescale a non-zero P, so it is started from P = 0."""
    s0 = equilibrated_liquid()
    drift = np.array([0.3, -0.2])                    # give the box a net velocity
    for name, th, v in (("NVE", md.NVE(), s0.v + drift), ("Berendsen", md.Berendsen(1.0, 0.1), s0.v)):
        s = md.System(s0.x, v, s0.box)
        p0 = s.v.sum(axis=0)
        md.run(s, 4000, 0.005, th, sample_every=4000)
        dp = np.abs(s.v.sum(axis=0) - p0).max()
        print(f"  {name:9s}: |P(t) - P(0)| after 4000 steps = {dp:.1e}  (|P(0)| = {np.abs(p0).max():.1e})")
        assert dp < 1e-10, dp


def block_error(a, nblocks=10):
    """Standard error of the mean of a correlated series by block averaging."""
    b = np.array_split(a, nblocks)
    return np.std([x.mean() for x in b], ddof=1) / np.sqrt(nblocks)


def test_thermostat_temperature():
    """Langevin (BAOAB) must give <KE> = (dof/2) T0 and canonical fluctuations
    Var(KE) = (dof/2) T0^2; Berendsen gets the mean but suppresses the fluctuations."""
    T0, nx, ny = 0.8, 8, 8
    N = nx * ny
    results = {}
    for name, th in (("Langevin", md.Langevin(T0, gamma=1.0, seed=7)), ("Berendsen", md.Berendsen(T0, 0.1))):
        s = md.make_system(nx, ny, 0.7, 2.0, seed=5)          # start too hot
        md.run(s, 2000, 0.005, th, sample_every=2000)         # equilibrate
        r = md.run(s, 40000, 0.005, th, sample_every=10)
        dof = md.degrees_of_freedom(N, th)
        ke, ke_exact = r["KE"][1:], 0.5 * dof * T0
        rel_err = ke.mean() / ke_exact - 1
        sem = block_error(ke) / ke_exact
        fluct = ke.std() / (np.sqrt(0.5 * dof) * T0)          # 1 for the canonical ensemble
        results[name] = (rel_err, sem, fluct)
        print(f"  {name:9s}: <KE>/((dof/2) T0) - 1 = {rel_err:+.4f} +- {sem:.4f} (1 s.e.), "
              f"<T> = {r['T'][1:].mean():.4f}, std(KE)/canonical = {fluct:.2f}")
    rel_err, sem, fluct = results["Langevin"]
    assert abs(rel_err) < max(4 * sem, 0.01), (rel_err, sem)
    assert 0.85 < fluct < 1.15, fluct
    assert abs(results["Berendsen"][0]) < 0.02
    assert results["Berendsen"][2] < 0.6                     # Berendsen: fluctuations far too small


def main():
    tests = [test_nve_energy_conservation, test_forces_are_minus_gradient,
             test_cell_list_matches_allpairs, test_momentum_conservation,
             test_thermostat_temperature]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
