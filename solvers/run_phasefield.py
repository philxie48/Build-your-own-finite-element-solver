"""Run the Cahn-Hilliard demonstrations and write the website figures.

    python -m solvers.run_phasefield        (from the repository root, about 1.5 minutes)

Outputs (docs/assets/img/projects/)
  pf_snapshots.png    microstructure at four times: bicontinuous (cbar = 0) and droplets (cbar = 0.4)
  pf_energy.png       free-energy decay and mass conservation
  pf_coarsening.png   characteristic length L(t) on log-log axes with a t^(1/3) guide
  pf_dispersion.png   measured early-time growth rates vs the analytical omega(k)
  pf_spinodal.gif     spinodal decomposition and coarsening (cbar = 0)
"""

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from . import phasefield as pf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "projects")
DPI = 130

C_ATOM, C_MESO, C_CONT, C_FVM, INK, FAINT = "#2f6db5", "#2e9a4f", "#d9822b", "#c4532f", "#1d2330", "#8a92a3"
CMAP = "RdBu_r"            # two phases: c = -1 blue, c = +1 red, interface (c = 0) white

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e5dd", "grid.linewidth": 0.6,
})

N = 256
SNAP_TIMES = (100, 500, 2000, 10000)
T_END = 10000
DT_MAX = 1.0


def out(name):
    return os.path.join(IMG, name)


def save(fig, name, dpi=DPI):
    fig.savefig(out(name), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name} ({os.path.getsize(out(name)) / 1024:.0f} kB)")


def gif_times():
    return sorted(set(np.round(np.geomspace(6, T_END, 40)).tolist()))


def long_runs():
    """cbar = 0 (bicontinuous) and cbar = 0.4 (droplets), 256 x 256, t = 0 ... 10^4."""
    runs = {}
    for cbar in (0.0, 0.4):
        sol = pf.CahnHilliard(N, N)
        c0 = pf.initial_noise(N, N, cbar, amplitude=0.05, seed=1)
        times = set(SNAP_TIMES) | (set(gif_times()) if cbar == 0.0 else set())
        t0 = time.time()
        _, hist, snaps = pf.run(sol, c0, T_END, save_times=times, every=5, dt_max=DT_MAX)
        print(f"  cbar = {cbar}: {hist['steps']} steps to t = {T_END} in {time.time() - t0:.1f} s, "
              f"F {hist['F'][0]:.0f} -> {hist['F'][-1]:.0f}, "
              f"max mass change {np.abs(hist['mass'] - hist['mass'][0]).max():.1e}, "
              f"monotone F: {bool((np.diff(hist['F']) <= 0).all())}")
        runs[cbar] = (hist, snaps)
    return runs


def snapshots(runs):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.9))
    for row, cbar in enumerate((0.0, 0.4)):
        _, snaps = runs[cbar]
        for col, t in enumerate(SNAP_TIMES):
            ax = axes[row, col]
            im = ax.imshow(snaps[t].T, origin="lower", cmap=CMAP, vmin=-1.1, vmax=1.1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"t = {t:g}", loc="left")
        axes[row, 0].set_ylabel("bicontinuous, c̄ = 0" if cbar == 0 else "droplets, c̄ = 0.4", fontsize=11)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("composition c")
    fig.suptitle("Cahn–Hilliard, 256 × 256 periodic grid (h = 1, κ = 1, M = 1), semi-implicit spectral",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "pf_snapshots.png", dpi=110)


def energy(runs):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    A = N * N
    for cbar, col, lab in ((0.0, C_ATOM, "c̄ = 0  (bicontinuous)"), (0.4, C_FVM, "c̄ = 0.4  (droplets)")):
        h, _ = runs[cbar]
        m = h["t"] > 0
        a1.loglog(h["t"][m], h["F"][m] / A, color=col, lw=2, label=lab)
        a2.plot(h["t"], (h["mass"] - h["mass"][0]) / A * 1e15, color=col, lw=1.2, label=lab)
    h0 = runs[0.0][0]
    t = np.array([300, T_END])
    ref = 0.7 * h0["F"][np.searchsorted(h0["t"], 300)] / A * (t / 300) ** (-1 / 3)
    a1.loglog(t, ref, ":", color=INK, lw=1.5)
    a1.text(250, ref[0] * 0.93, r"$\propto t^{-1/3}$", color=INK, fontsize=10, ha="right", va="top")
    a1.set_xlabel("time t"); a1.set_ylabel("free energy per area  F / A")
    a1.set_title("Free energy decreases monotonically", loc="left")
    a1.legend(frameon=False, loc="lower left")
    a1.grid(True, which="both", lw=0.4)
    a2.axhline(0, color=FAINT, lw=0.8)
    a2.set_xlabel("time t"); a2.set_ylabel(r"change of mean composition  ($\times 10^{-15}$)")
    a2.set_title("Mass is conserved to round-off", loc="left")
    a2.set_ylim(-1.5, 1.5)
    fig.tight_layout()
    save(fig, "pf_energy.png")


def coarsening(runs):
    h, _ = runs[0.0]
    t, L = h["t"], h["L"]
    m = t >= 1000
    n_fit, a = np.polyfit(np.log(t[m]), np.log(L[m]), 1)
    K, L03 = np.polyfit(t[m], L[m] ** 3, 1)          # LSW form with an offset: L^3 = L0^3 + K t
    resid = L[m] ** 3 - (L03 + K * t[m])
    r2 = 1 - (resid ** 2).sum() / ((L[m] ** 3 - (L[m] ** 3).mean()) ** 2).sum()
    print(f"  coarsening (cbar = 0, 256^2): L {L[np.searchsorted(t, 1000)]:.1f} -> {L[-1]:.1f} for t = 1e3 -> 1e4; "
          f"log-log exponent n = {n_fit:.3f}; L^3 = {L03:.0f} + {K:.3f} t (R^2 = {r2:.4f}); "
          f"local exponent K t / (3 L^3) at t = 1e4: {K * t[-1] / (3 * L[-1] ** 3):.3f}")
    hd, _ = runs[0.4]
    md = hd["t"] >= 1000
    n_drop = np.polyfit(np.log(hd["t"][md]), np.log(hd["L"][md]), 1)[0]
    print(f"  coarsening (cbar = 0.4): log-log exponent n = {n_drop:.3f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    k = t > 0
    a1.loglog(t[k], L[k], color=C_ATOM, lw=2, label="c̄ = 0  (bicontinuous)")
    a1.loglog(hd["t"][hd["t"] > 0], hd["L"][hd["t"] > 0], color=C_FVM, lw=1.6, label="c̄ = 0.4  (droplets)")
    tg = np.array([300, T_END])
    Lg = 1.12 * L[-1] * (tg / T_END) ** (1 / 3)
    a1.loglog(tg, Lg, ":", color=INK, lw=1.6)
    a1.text(1000, 1.12 * L[-1] * (1000 / T_END) ** (1 / 3) * 1.08, r"slope $1/3$", color=INK, fontsize=9,
            ha="right", va="bottom")
    a1.loglog(t[m], np.exp(a) * t[m] ** n_fit, "--", color=INK, lw=1)
    a1.text(0.97, 0.06, f"dashed: fit for t ≥ 1000,  n = {n_fit:.2f}", transform=a1.transAxes, color=INK,
            fontsize=9, ha="right", va="bottom")
    a1.set_xlabel("time t"); a1.set_ylabel(r"characteristic length  $L = 2\pi/\langle k\rangle$")
    a1.set_title("Coarsening, log–log", loc="left")
    a1.legend(frameon=False, loc="upper left")
    a1.grid(True, which="both", lw=0.4)
    w = t >= 200
    a2.plot(t[w], L[w] ** 3 / 1e3, color=C_ATOM, lw=2)
    a2.plot(t[w], (L03 + K * t[w]) / 1e3, "--", color=INK, lw=1)
    a2.text(0.04, 0.92, f"fit t ≥ 1000:  L³ = {L03:.0f} + {K:.2f} t   (R² = {r2:.3f})",
            transform=a2.transAxes, color=INK, fontsize=9, va="top")
    a2.set_xlabel("time t"); a2.set_ylabel(r"$L^3$  ($\times 10^3$)")
    a2.set_title("Lifshitz–Slyozov–Wagner: L³ grows linearly in t", loc="left")
    fig.tight_layout()
    save(fig, "pf_coarsening.png")
    return n_fit

def dispersion():
    """Early-time growth of every Fourier mode, spectral and explicit FD, vs omega(k)."""
    n, t_end, cbar = 128, 5.0, 0.0
    c0 = pf.initial_noise(n, n, cbar, amplitude=1e-6, seed=3)
    k0, S0 = pf.radial_spectrum(c0)
    sol = pf.CahnHilliard(n, n)
    c_sp, _, _ = pf.run(sol, c0, t_end, dt=0.002, record=False)
    k1, S1 = pf.radial_spectrum(c_sp)
    w_sp = np.log(S1 / S0) / (2 * t_end)            # S ~ |c_k|^2 grows like exp(2 omega t)
    dt_fd = 0.01
    c_fd = c0.copy()
    for _ in range(int(round(t_end / dt_fd))):
        c_fd = pf.explicit_fd_step(c_fd, dt_fd)
    # FD: modes along the x axis (ky = 0) only, since the FD growth rate depends on direction
    kx = 2 * np.pi * np.fft.fftfreq(n)
    F0 = np.fft.fft2(c0)[:, 0]; F1 = np.fft.fft2(c_fd)[:, 0]
    sel = (kx > 0)
    w_fd = np.log(np.abs(F1[sel]) / np.abs(F0[sel])) / t_end
    kmax = 1.3
    kk = np.linspace(0, kmax, 300)
    kh2 = 4 * np.sin(kk / 2) ** 2                    # modified wavenumber of the 5-point stencil (h = 1)
    sel_sp = k1 <= kmax
    band = k1 <= 1.0
    err = np.abs(w_sp[band] - pf.growth_rate(k1[band])).max() / 0.25
    err_fd = np.abs(w_fd[kx[sel] <= 1.0] - pf.growth_rate(kx[sel][kx[sel] <= 1.0])).max() / 0.25
    print(f"  dispersion (unstable band k <= 1): max |omega - omega_exact| / omega_max = {err:.3f} spectral, "
          f"{err_fd:.3f} explicit FD")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.axhline(0, color=FAINT, lw=0.8)
    ax.plot(kk, pf.growth_rate(kk), color=INK, lw=1.8, label="analytical  ω = −Mk²(f″(c̄) + κk²)")
    ax.plot(kk, -kh2 * (pf.d2f(cbar) + kh2), "--", color=C_CONT, lw=1.4, label="5-point FD prediction (k² → 4 sin²(k/2))")
    ax.plot(k1[sel_sp], w_sp[sel_sp], "o", color=C_ATOM, ms=5, label="measured: semi-implicit spectral (ring average)")
    s2 = kx[sel] <= kmax
    ax.plot(kx[sel][s2], w_fd[s2], "^", color=C_FVM, ms=6, mfc="white", mew=1.4, label="measured: explicit FD (modes along x)")
    ax.annotate("fastest mode k = 1/√2,\nwavelength 2π√2 ≈ 8.9", (1 / np.sqrt(2), 0.25), xytext=(0.05, -0.45),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="->", color=FAINT))
    ax.set_xlim(0, kmax); ax.set_ylim(-0.8, 0.4)
    ax.set_xlabel("wavenumber k"); ax.set_ylabel("growth rate ω")
    ax.set_title("Linear stability of the mixed state c̄ = 0 (t ≤ 5)", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "pf_dispersion.png")
    return err


def explicit_vs_spectral(t_end=500.0, n=128):
    """Wall-clock and step count to reach t_end: explicit FD at 0.96 x its limit vs semi-implicit spectral."""
    lim = pf.explicit_dt_limit()
    c0 = pf.initial_noise(n, n, 0.0, seed=2)
    dt = 0.96 * lim
    t0 = time.time()
    c = c0.copy()
    nfd = int(round(t_end / dt))
    for _ in range(nfd):
        c = pf.explicit_fd_step(c, dt)
    t_fd = time.time() - t0
    L_fd = pf.characteristic_length(c)
    sol = pf.CahnHilliard(n, n)
    t0 = time.time()
    c2, h, _ = pf.run(sol, c0, t_end, dt_max=DT_MAX, record=False)
    nsp = h["steps"]
    t_sp = time.time() - t0
    print(f"  explicit FD limit dt = {lim:.4f} (h = 1); to reach t = {t_end:g} on {n}^2:")
    print(f"    explicit FD   dt = {dt:.4f}: {nfd} steps, {t_fd:.1f} s, L = {L_fd:.2f}")
    print(f"    semi-implicit dt <= {DT_MAX}: {nsp} steps, {t_sp:.1f} s, L = {pf.characteristic_length(c2):.2f}")
    # the semi-implicit scheme stays energy-stable for any dt; accuracy decides dt
    for dt_big in (1.0, 5.0, 20.0):
        c3, h3, _ = pf.run(pf.CahnHilliard(n, n), c0, 2000.0, dt=dt_big)
        print(f"    fixed dt = {dt_big:5.1f} to t = 2000: monotone F = {bool((np.diff(h3['F']) <= 0).all())}, "
              f"F = {h3['F'][-1]:.1f}, L = {h3['L'][-1]:.2f}")


def spinodal_gif(runs, scale=1.0):
    _, snaps = runs[0.0]
    cmap = matplotlib.colormaps[CMAP]
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:                                 # Pillow < 10.1
        font = ImageFont.load_default()
    frames = []
    for t in gif_times():
        c = snaps[t]
        rgb = (cmap(np.clip((c.T[::-1] + 1.1) / 2.2, 0, 1))[:, :, :3] * 255).astype(np.uint8)
        img = Image.fromarray(rgb).resize((int(N * scale), int(N * scale)), Image.NEAREST)
        canvas = Image.new("RGB", (img.width, img.height + 26), "white")
        canvas.paste(img, (0, 26))
        ImageDraw.Draw(canvas).text((6, 4), f"spinodal decomposition   t = {t:g}", fill=(29, 35, 48), font=font)
        frames.append(canvas.quantize(colors=32, method=Image.Quantize.MEDIANCUT))
    durations = [120] * (len(frames) - 1) + [1500]
    frames[0].save(out("pf_spinodal.gif"), save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=True)
    print(f"  wrote pf_spinodal.gif ({os.path.getsize(out('pf_spinodal.gif')) / 1024:.0f} kB, {len(frames)} frames)")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    print("long runs (256 x 256, t = 0 ... 1e4)")
    runs = long_runs()
    for name, fn in (("snapshots", lambda: snapshots(runs)), ("energy", lambda: energy(runs)),
                     ("coarsening", lambda: coarsening(runs)), ("dispersion", dispersion),
                     ("explicit FD vs semi-implicit spectral", explicit_vs_spectral),
                     ("animation", lambda: spinodal_gif(runs))):
        t1 = time.time()
        print(name)
        fn()
        print(f"  ({time.time() - t1:.1f} s)")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
