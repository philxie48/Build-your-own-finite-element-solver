"""Verification tests for the FDTD double-slit showcase (plain asserts).

    python -m tests.test_showcase_fdtd
"""

import numpy as np

from solvers import showcase_fdtd as sf


def _dft(series, omega, dt, n0):
    """Complex amplitude at omega of the samples series[k] taken at t = (n0 + k) dt."""
    t = (n0 + np.arange(len(series))) * dt
    return 2 * np.tensordot(np.exp(-1j * omega * t), np.asarray(series), axes=(0, 0)) / len(series)


def test_plane_wave_phase_speed():
    """A plane wave from a full-height current sheet in an open (CPML) box: measured phase
    speed along x vs the Yee dispersion relation sin(w dt/2)/(c dt) = sin(k dx/2)/dx
    (Taflove & Hagness Ch. 4).  At 20 cells per wavelength and S = 0.5 the scheme is
    0.31 % slow; the measurement must agree with that prediction, not with c.  The wave must
    also be uniform across the box: the y-PMLs leave a wave without y-variation untouched
    (with PMC y-ends; PEC ends would force Ez = 0 there and disturb it by ~5 %)."""
    n_lam = sf.N_LAM
    dx = sf.LAM / n_lam
    nx, ny = 320, 81
    sim = sf.FDTD2D(nx, ny, dx, pmc_y=True)
    spp = int(round(n_lam / sf.COURANT))
    omega, T = 2 * np.pi * sf.F0, 1 / sf.F0
    J0 = 2.0 / (sf.ETA0 * dx)
    prof = np.ones(ny)
    rec = []
    nsteps = 24 * spp
    for n in range(nsteps):
        t = (n + 0.5) * sim.dt
        ramp = 1.0 if t > 3 * T else 0.5 * (1 - np.cos(np.pi * t / (3 * T)))
        sim.step(40, J0 * ramp * np.sin(omega * t), prof)
        if n >= nsteps - 4 * spp:
            rec.append(sim.Ez[:, :].copy())
    amp = _dft(rec, omega, sim.dt, nsteps - 4 * spp + 1)
    i = np.arange(80, 280)
    jc = ny // 2
    ph = np.unwrap(np.angle(amp[i, jc]))
    k = -np.polyfit(i * dx, ph, 1)[0]
    v = omega / k / sf.C0
    v_yee = sf.yee_phase_speed()
    a = np.abs(amp[i][:, sf.NPML + 1:ny - sf.NPML - 1])
    spread = (a.max() - a.min()) / a.mean()
    print(f"  phase speed {v:.6f} c; Yee dispersion relation {v_yee:.6f} c (difference {v - v_yee:+.1e}); "
          f"vs c: {100 * (v - 1):+.3f} %")
    print(f"  amplitude {a.mean():.4f} (sheet design value 1), variation across the box {spread:.1e}")
    assert abs(v - v_yee) < 2e-4
    assert abs(v - 1) < 5e-3
    assert spread < 5e-3


def test_pec_cavity():
    """Closed PEC cavity (no PML), initialised with the TM11 mode: the discrete energy
    eps0 E^n.E^(n+1) + mu0 |H^(n+1/2)|^2 is conserved to round-off over 200 periods, and the
    measured frequency equals the Yee prediction
        sin(w dt/2) = c dt sqrt( (sin(pi dx/2a)/dx)^2 + (sin(pi dx/2b)/dx)^2 ),
    within 2e-6, and the continuous f = (c/2) sqrt(1/a^2 + 1/b^2) within the resolution error."""
    dx = 1e-3
    na, nb = 40, 30                                   # cavity a x b = 40 x 30 mm
    sim = sf.FDTD2D(na + 1, nb + 1, dx, npml=0)
    X, Y = np.meshgrid(np.arange(na + 1) * dx, np.arange(nb + 1) * dx, indexing="ij")
    a, b = na * dx, nb * dx
    sim.Ez[:] = np.sin(np.pi * X / a) * np.sin(np.pi * Y / b)
    f_cont = sf.C0 / 2 * np.sqrt(1 / a ** 2 + 1 / b ** 2)
    s = sf.C0 * sim.dt * np.sqrt((np.sin(np.pi * dx / (2 * a)) / dx) ** 2 + (np.sin(np.pi * dx / (2 * b)) / dx) ** 2)
    f_yee = 2 * np.arcsin(s) / (2 * np.pi * sim.dt)
    nsteps = int(200 / (f_yee * sim.dt))
    sig, W = [], []
    for n in range(nsteps):
        ez = sim.Ez.copy()
        sim.step()
        sig.append(sim.Ez[na // 2, nb // 2])
        W.append(sim.energy(ez))
    sig, W = np.array(sig), np.array(W)
    # frequency from the zero crossings (linear interpolation), first to last
    z = np.nonzero(np.sign(sig[:-1]) != np.sign(sig[1:]))[0]
    tz = (z + sig[z] / (sig[z] - sig[z + 1]) + 1) * sim.dt
    f = (len(tz) - 1) / (2 * (tz[-1] - tz[0]))
    drift = np.abs(W / W[0] - 1).max()
    print(f"  frequency {f / 1e9:.6f} GHz; Yee prediction {f_yee / 1e9:.6f} GHz (rel {f / f_yee - 1:+.1e}); "
          f"continuous {f_cont / 1e9:.6f} GHz (rel {f / f_cont - 1:+.1e})")
    print(f"  discrete energy over {nsteps} steps ({len(tz) // 2} periods): max relative change {drift:.1e}")
    assert abs(f / f_yee - 1) < 2e-6
    assert abs(f / f_cont - 1) < 2e-3
    assert drift < 1e-11


def test_cpml_reflection():
    """A broadband pulse (differentiated Gaussian centred near 10 GHz) from a line source
    in a small CPML box vs the same run in a box large enough that nothing comes back during
    the time window: the difference at a probe 4 cells from the layer is the reflected wave."""
    n_lam = sf.N_LAM
    dx = sf.LAM / n_lam
    tau = 0.5 / sf.F0
    t0 = 4 * tau

    def run(n, nsteps, probe_off):
        sim = sf.FDTD2D(n, n, dx)
        c = n // 2
        prof = np.zeros(n); prof[c] = 1.0
        out = []
        for k in range(nsteps):
            t = (k + 0.5) * sim.dt
            jz = -(t - t0) / tau * np.exp(-0.5 * ((t - t0) / tau) ** 2) / (sf.ETA0 * dx)
            sim.step(c, jz, prof)
            out.append(sim.Ez[c + probe_off, c])
        return np.array(out)

    small = 2 * (sf.NPML + 45) + 1                    # 45 cells between source and layer
    nsteps = 420
    a = run(small, nsteps, 41)
    b = run(small + 2 * 300, nsteps, 41)              # reference: boundary far away
    R = np.abs(a - b).max() / np.abs(b).max()
    print(f"  CPML ({sf.NPML} cells, cubic grading): max reflected / max incident = {R:.1e} ({20 * np.log10(R):.0f} dB)")
    assert R < 3e-3


def test_double_slit_fringes():
    """A smaller double slit (15 cells per wavelength, line at L = 20 lambda, 40 periods):
    the distance between the dark fringes either side of the central bright fringe must equal
    lambda L/d within 3 % (Young's small-angle result) and the exact two-source value (path
    difference lambda/2 from the slit centres) within 1 %, and the second dark fringes (path
    difference 3 lambda/2, at 17 degrees) within 1 %; the pattern is mirror-symmetric."""
    res = sf.double_slit(n_lam=15, L_lam=20.0, half_h_lam=14.0, n_periods=40)
    an = sf.analyse(res)
    r_young = an["spacing"] / an["young"]
    r_exact = an["spacing"] / an["exact_spacing"]
    print(f"  dark fringes at +-{an['ymin'][0] * 100:.2f}, +-{an['ymin'][1] * 100:.2f} cm "
          f"(two-source {an['exact_min'][0] * 100:.2f}, {an['exact_min'][1] * 100:.2f} cm)")
    print(f"  spacing {an['spacing'] * 100:.2f} cm; lambda L/d = {an['young'] * 100:.2f} cm (ratio {r_young:.4f}); "
          f"two-source {an['exact_spacing'] * 100:.2f} cm (ratio {r_exact:.4f}); asymmetry {an['asym']:.1e}")
    assert abs(r_young - 1) < 0.03
    assert abs(r_exact - 1) < 0.01
    assert abs(an["ymin"][1] / an["exact_min"][1] - 1) < 0.01
    assert an["asym"] < 1e-6


def main():
    tests = [test_plane_wave_phase_speed, test_pec_cavity, test_cpml_reflection, test_double_slit_fringes]
    for t in tests:
        print(t.__name__)
        t()
        print("  ok")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
