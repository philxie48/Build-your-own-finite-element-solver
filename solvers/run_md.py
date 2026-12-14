"""Run the molecular dynamics demonstrations and write the website figures.

    python -m solvers.run_md        (from the repository root, about 1 minute)

Outputs (docs/assets/img/projects/)
  md_energy.png     kinetic, potential and total energy in an NVE run
  md_drift_dt.png   energy error versus time step (slope 2 = velocity-Verlet)
  md_rdf.png        snapshots and g(r) of a gas, a liquid and a crystal
  md_msd.png        mean-squared displacement and diffusion coefficient of the liquid
  md_melting.webp   a 2D crystal heated by a Langevin thermostat until it melts
"""

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from . import md
from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "projects")
DPI = 130

# site colours (docs/assets/css/site.css)
C_ATOM, C_MESO, C_CONT, C_FVM, C_ELEC, INK, FAINT = (
    "#2f6db5", "#2e9a4f", "#d9822b", "#c4532f", "#7b4bc4", "#1d2330", "#8a92a3")

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e5dd", "grid.linewidth": 0.6,
})

DT = 0.005


def out(name):
    return os.path.join(IMG, name)


def save(fig, name):
    fig.savefig(out(name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name} ({os.path.getsize(out(name)) / 1024:.0f} kB)")


def equilibrate(nx, ny, rho, T, nsteps=4000, seed=1, pot=None):
    """Lattice start + Langevin thermostat; returns the system with zero total momentum."""
    s = md.make_system(nx, ny, rho, T, seed=seed, pot=pot)
    md.run(s, nsteps, DT, md.Langevin(T, gamma=1.0, seed=seed + 100), sample_every=nsteps)
    s.v -= s.v.mean(axis=0)
    return s


def draw_atoms(ax, x, box, color=C_ATOM, **kw):
    """Atoms as discs of diameter ~1 sigma, in data units, inside the periodic box."""
    ax.set_xlim(0, box[0]); ax.set_ylim(0, box[1]); ax.set_aspect("equal")
    ax.figure.canvas.draw()
    pts_per_sigma = ax.get_window_extent().width / box[0] * 72 / ax.figure.dpi
    sc = ax.scatter(x[:, 0], x[:, 1], s=(0.9 * pts_per_sigma) ** 2, c=color, linewidths=0, **kw)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(FAINT)
    return sc


# ---------------------------------------------------------------------------
# 1. NVE energy conservation
# ---------------------------------------------------------------------------

def nve_energy():
    s = equilibrate(16, 16, 0.7, 1.0)
    r = md.run(s, 4000, DT, sample_every=5)
    N, E = s.N, r["E"]
    dev = np.abs(E - E[0]).max() / abs(E[0])
    print(f"  NVE liquid N={N}: <T> = {r['T'].mean():.3f}, <P> = {r['P'].mean():.3f}, "
          f"max |E-E0|/|E0| = {dev:.2e}, neighbour-list builds {s.nlist.builds}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.plot(r["t"], r["KE"] / N, color=C_FVM, lw=1.2)
    a1.plot(r["t"], r["U"] / N, color=C_ATOM, lw=1.2)
    a1.plot(r["t"], E / N, color=INK, lw=2)
    for y, lab, c in ((r["KE"].mean() / N, "kinetic  K/N", C_FVM), (r["U"].mean() / N, "potential  U/N", C_ATOM),
                      (E.mean() / N, "total  E/N", INK)):
        a1.text(20.4, y, lab, color=INK, va="center", fontsize=9)
    a1.axhline(0, color=FAINT, lw=0.6)
    a1.set_xlim(0, 26.5); a1.set_xlabel("time  t  (τ)"); a1.set_ylabel("energy per atom  (ε)")
    a1.set_title(f"NVE, {N} atoms, ρ = 0.7, T ≈ 1, Δt = {DT}", loc="left")
    a2.plot(r["t"], (E - E[0]) / abs(E[0]) * 1e4, color=INK, lw=1)
    a2.axhline(0, color=FAINT, lw=0.8)
    a2.set_xlabel("time  t  (τ)"); a2.set_ylabel("(E − E₀) / |E₀|   (×10⁻⁴)")
    a2.set_title("total energy, zoomed: bounded wiggle, no drift", loc="left")
    fig.tight_layout()
    save(fig, "md_energy.png")
    return dev


# ---------------------------------------------------------------------------
# 2. Energy error versus time step
# ---------------------------------------------------------------------------

def drift_vs_dt():
    dts = np.array([0.0005, 0.001, 0.002, 0.004, 0.008, 0.012])
    t_total = 10.0
    res = {}
    for shift in ("energy", "force"):
        pot = md.LennardJones(shift=shift)
        s0 = equilibrate(16, 16, 0.7, 1.0, pot=pot)
        rms, dev = [], []
        for dt in dts:
            s = md.System(s0.x, s0.v, s0.box, pot=pot)
            n = int(round(t_total / dt))
            E = md.run(s, n, dt, sample_every=max(1, n // 1000))["E"]
            rms.append(E.std() / abs(E.mean())); dev.append(np.abs(E - E[0]).max() / abs(E[0]))
        res[shift] = (np.array(rms), np.array(dev))
        order = np.polyfit(np.log(dts[1:]), np.log(rms[1:]), 1)[0]
        print(f"  shift={shift}: rms(E)/|E| = {', '.join('%.1e' % v for v in rms)}  (fitted order {order:.2f})")

    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.loglog(dts, res["energy"][0], "o-", color=C_ATOM, lw=2, ms=7,
              label="energy-shifted LJ  (F jumps at r$_c$)")
    ax.loglog(dts, res["force"][0], "s--", color=C_FVM, lw=1.5, ms=7,
              label="force-shifted LJ  (U, F continuous)")
    ref = res["energy"][0][3] * (dts / dts[3]) ** 2
    ax.loglog(dts, ref, ":", color=FAINT, lw=1.5)
    ax.text(dts[2] * 1.1, ref[2] * 0.6, "slope 2", color=INK, fontsize=9, ha="left", va="top")
    ax.set_xlabel("time step  Δt  (τ)")
    ax.set_ylabel("rms fluctuation of E  /  |E|")
    ax.set_title("Velocity-Verlet energy error, 256-atom liquid, t = 10", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, which="both", lw=0.4)
    fig.tight_layout()
    save(fig, "md_drift_dt.png")
    return dts, res


# ---------------------------------------------------------------------------
# 3. Gas, liquid, solid: snapshots and g(r)
# ---------------------------------------------------------------------------

STATES = (("gas", 0.05, 1.0, C_CONT), ("liquid", 0.70, 1.0, C_ATOM), ("crystal", 0.95, 0.4, C_ELEC))


def structure():
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), gridspec_kw={"height_ratios": [1, 0.9]})
    summary = {}
    for k, (name, rho, T, c) in enumerate(STATES):
        s = equilibrate(16, 16, rho, T, nsteps=6000)
        r = md.run(s, 10000, DT, md.Langevin(T, 1.0, seed=k + 5), sample_every=100, keep_positions=True)
        rr, g = md.rdf(r["x"], s.box, rmax=5.0, nbins=200)
        summary[name] = dict(rho=rho, T=r["T"].mean(), P=r["P"].mean(), gmax=g.max(), rpeak=rr[g.argmax()])
        print(f"  {name:7s}: rho = {rho}, <T> = {r['T'].mean():.3f}, <P> = {r['P'].mean():.3f}, "
              f"first peak g = {g.max():.2f} at r = {rr[g.argmax()]:.3f}")
        ax = axes[0, k]
        draw_atoms(ax, r["x"][-1], s.box, color=c)
        ax.set_title(f"{name}:  ρ = {rho},  T = {T}", loc="left")
        ax = axes[1, k]
        ax.plot(rr, g, color=c, lw=1.6)
        ax.axhline(1, color=FAINT, lw=0.8, ls="--")
        ax.set_xlabel("r  (σ)"); ax.set_xlim(0, 5)
        if k == 0:
            ax.set_ylabel("g(r)")
        if name == "gas":                            # dilute limit: g(r) -> exp(-U(r)/T)
            u = 4 * (rr ** -12.0 - rr ** -6.0) - md.LennardJones().u_rc
            ax.plot(rr, np.where(rr < 2.5, np.exp(-u / T), 1.0), "--", color=INK, lw=1)
            ax.text(1.5, 2.1, "dilute limit  exp(−U(r)/T)", color=INK, fontsize=9)
        if name == "crystal":                        # triangular-lattice neighbour shells
            a = np.sqrt(2 / (np.sqrt(3) * rho))
            for m, lab in ((1, "a"), (np.sqrt(3), "√3a"), (2, "2a"), (np.sqrt(7), "√7a"), (3, "3a")):
                peak = g[np.abs(rr - m * a) < 0.12].max()
                ax.text(m * a, peak + 0.15, lab, ha="center", va="bottom", fontsize=8, color=INK)
            ax.set_ylim(top=g.max() + 0.9)
    fig.tight_layout()
    save(fig, "md_rdf.png")
    return summary


# ---------------------------------------------------------------------------
# 4. Mean-squared displacement and diffusion coefficient
# ---------------------------------------------------------------------------

def diffusion():
    s = equilibrate(16, 16, 0.7, 1.0, nsteps=6000)
    every = 10
    r = md.run(s, 12000, DT, sample_every=every, keep_positions=True)
    dt_frame = every * DT
    max_lag = int(20.0 / dt_frame)
    m = md.msd(r["xu"], max_lag)
    t = np.arange(max_lag + 1) * dt_frame
    D, b = md.diffusion_coefficient(t, m, t_min=5.0)
    print(f"  liquid NVE: <T> = {r['T'].mean():.3f}, D = {D:.4f} sigma^2/tau (fit 5 <= t <= 20), intercept {b:.3f}")
    for lo, hi in ((2, 6), (6, 12), (12, 20)):       # 2D long-time tail: D creeps up slowly
        w = (t >= lo) & (t <= hi)
        print(f"    local slope/4 on {lo:2d} <= t <= {hi:2d}: D = {np.polyfit(t[w], m[w], 1)[0] / 4:.4f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(t, m, color=C_ATOM, lw=2, label="MSD from the simulation")
    a1.plot(t, 4 * D * t + b, "--", color=INK, lw=1.2, label=f"fit 4Dt + b,  D = {D:.3f} σ²/τ")
    a1.axvspan(5, 20, color="#eef2fc", zorder=0)
    a1.text(12.5, 0.1 * m.max(), "fit window", ha="center", color=INK, fontsize=9)
    a1.set_xlabel("lag time  t  (τ)"); a1.set_ylabel("⟨|r(t₀+t) − r(t₀)|²⟩  (σ²)")
    a1.set_title(f"Liquid (ρ = 0.7, T = {r['T'].mean():.2f}), NVE, 256 atoms", loc="left")
    a1.legend(frameon=False, loc="upper left")
    tt, mm = t[1:], m[1:]
    a2.loglog(tt, mm, color=C_ATOM, lw=2)
    v2 = 2 * r["T"].mean()                           # <v^2> = 2 T in 2D (m = 1)
    a2.loglog(tt[tt < 0.6], v2 * tt[tt < 0.6] ** 2, ":", color=C_FVM, lw=1.8)
    a2.loglog(tt[tt > 1], 4 * D * tt[tt > 1], ":", color=INK, lw=1.8)
    a2.text(0.06, 0.25, "ballistic  ⟨v²⟩t²", color=INK, fontsize=9, ha="left")
    a2.text(4, 4 * D * 4 * 0.45, "diffusive  4Dt", color=INK, fontsize=9)
    a2.set_xlabel("lag time  t  (τ)"); a2.set_ylabel("MSD  (σ²)")
    a2.set_title("log–log: ballistic → diffusive", loc="left")
    a2.grid(True, which="both", lw=0.4)
    fig.tight_layout()
    save(fig, "md_msd.png")
    return D


# ---------------------------------------------------------------------------
# 5. Melting GIF
# ---------------------------------------------------------------------------

def melting_gif(nframes=36):
    """Heat a 400-atom crystal (rho = 0.85) from T = 0.3 to 1.4 with a Langevin thermostat.

    Atoms are coloured by the local lattice orientation angle(psi_6)/6: one colour =
    one crystal; a patchwork of colours = no long-range orientational order (liquid).
    """
    rho, T0, T1, nsteps = 0.85, 0.3, 1.4, 40000
    s = md.make_system(20, 20, rho, T0, seed=1)
    every = nsteps // nframes
    r = md.run(s, nsteps, DT, md.Langevin(T0, 1.0, seed=2), sample_every=every, keep_positions=True,
               T_schedule=lambda k: T0 + (T1 - T0) * k / nsteps)
    psi = np.array([md.bond_order_psi6(x, s.box) for x in r["x"]])
    glob = np.abs(psi.mean(axis=1))
    Ttar = T0 + (T1 - T0) * np.arange(len(r["t"])) * every / nsteps
    print(f"  melting: global |psi6| {glob[0]:.2f} -> {glob[-1]:.2f}; "
          f"drops below 0.3 at T_target = {Ttar[np.argmax(glob < 0.3)]:.2f}")

    def colour(p):                                   # orientation in [-30, 30) deg -> [0, 1)
        return (np.angle(p) / (2 * np.pi) + 0.25) % 1.0

    fig = plt.figure(figsize=(7.6, 3.6), dpi=110)
    ax = fig.add_axes([0.01, 0.04, 0.5, 0.86])
    ax2 = fig.add_axes([0.62, 0.17, 0.35, 0.68])
    sc = draw_atoms(ax, r["x"][0], s.box, color=colour(psi[0]), cmap="twilight", vmin=0, vmax=1)
    title = ax.set_title("", loc="left", fontsize=10)
    ax2.set_xlim(T0 - 0.05, T1 + 0.05); ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("thermostat temperature T"); ax2.set_ylabel("global order |⟨ψ₆⟩|")
    ax2.set_title("crystal → liquid", loc="left", fontsize=10)
    line, = ax2.plot([], [], color=C_ATOM, lw=2)
    dot, = ax2.plot([], [], "o", color=C_ATOM, ms=6)

    def frame(k):
        sc.set_offsets(r["x"][k]); sc.set_array(colour(psi[k]))
        title.set_text(f"400 atoms, ρ = {rho},  T = {r['T'][k]:.2f}   (colour = lattice orientation)")
        line.set_data(Ttar[:k + 1], glob[:k + 1]); dot.set_data([Ttar[k]], [glob[k]])
        return sc, line, dot, title

    frames = list(range(len(r["t"]))) + [len(r["t"]) - 1] * 6     # pause on the last frame
    anim = FuncAnimation(fig, frame, frames=frames, blit=False)
    anim.save(out("md_melting.webp"), writer=WebPWriter(fps=8), dpi=110)
    plt.close(fig)
    print(f"  wrote md_melting.webp ({os.path.getsize(out('md_melting.webp')) / 1024:.0f} kB)")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    for name, fn in (("NVE energy", nve_energy), ("energy error vs dt", drift_vs_dt),
                     ("gas / liquid / crystal", structure), ("diffusion", diffusion),
                     ("melting animation", melting_gif)):
        t1 = time.time()
        print(name)
        fn()
        print(f"  ({time.time() - t1:.1f} s)")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
