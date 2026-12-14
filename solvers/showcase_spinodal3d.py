"""Showcase: 3D Cahn-Hilliard spinodal decomposition and coarsening (the phase-field page).

    python -m solvers.showcase_spinodal3d          (from the repository root, ~4 minutes; the two
                                                    mixtures run in two processes)

    dc/dt = M laplace(mu),   mu = f'(c) - kappa laplace(c),   f(c) = (c^2 - 1)^2 / 4

The same model and the same linearly stabilised semi-implicit Fourier-spectral scheme as the 2D
solver in solvers/phasefield.py, written for a periodic n x n x n box (phasefield.py is 2D only,
so the 3D pieces live here). M = kappa = 1, h = 1, S = 2, 96^3 grid.
Units: lengths in delta = sqrt(kappa / W) (= h here, W = 1 the well height), times in
tau = delta^2 / (M W); the equilibrium interface is tanh(x / (sqrt(2) delta)).

Main process
  1. Fourier grid: angular wavenumbers of scipy.fft.rfftn (half spectrum along z) and the weights
     (1 or 2) that turn sums over the half spectrum into sums over the full spectrum.
  2. One step in Fourier space (c_hat is carried from step to step, so a step costs one inverse
     and one forward FFT):
        c_hat^{n+1} = [ (1 + dt M S k^2) c_hat^n - dt M k^2 f'(c^n)_hat ] / [ 1 + dt M (S k^2 + kappa k^4) ]
     The k = 0 mode (the mean composition) is multiplied by exactly 1: mass is conserved.
  3. Growing time step: dt = max(0.1, 0.002 t), at most 1, changed in jumps of 25 % so the two
     update factors are only recomputed now and then. The step may grow because coarsening slows
     down, but not without limit: the stabilising term adds S (c^{n+1} - c^n) to mu, a numerical
     drag on moving interfaces that grows like dt L^2 / t. Without the cap the fitted exponent
     drops by ~0.02; with dt <= 1, L(t) stays within 1.5 % of a run with dt <= 0.25 (64^3 check).
  4. Diagnostics: free energy F (bulk term in real space, gradient term by Parseval), the
     characteristic length L = 2 pi / <k> (first moment of the structure factor), the mean, and
     from the isosurface a second length, volume per interface area V/A = 1/S_v. In the
     self-similar late stage both grow as t^(1/3) (Lifshitz-Slyozov-Wagner); in a 96^3 box we
     only reach the transient, where L grows more slowly (~t^0.25) than V/A (~t^0.32).
  5. Rendering: the c = 0 isosurface from skimage.measure.marching_cubes, drawn as a matplotlib
     Poly3DCollection. Each triangle is shaded by hand (Lambert + a little specular, light fixed to the
     camera) and coloured by which side faces the viewer: red where we look at the c > 0 phase from
     outside, blue where we look at the c < 0 phase.
     The box is cut by its own faces, so you look into the tubes of both phases. The camera turns
     slowly. Next to it: L(t) and V/A(t) on log-log axes with a t^(1/3) slope, and readouts of the
     mean composition and the free energy.

Outputs (docs/assets/img/physics/)
  spinodal3d.webp            50/50 mixture (cbar = 0): bicontinuous sponge, then coarsening
  spinodal3d_3070.webp       30/70 mixture (cbar = -0.4): isolated blobs of the minority phase c = +1
                             that join into a coarsening network (in 3D, 30 % still percolates)
"""

import os
import time

import numpy as np
import scipy.fft as sfft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")


# ---------------------------------------------------------------------------
# 1. Fourier grid
# ---------------------------------------------------------------------------

def wavenumbers3d(n, h=1.0):
    """k^2 on the rfftn grid of an n^3 array (shape n, n, n//2+1) and the half-spectrum weights.

    rfftn keeps only kz >= 0. Every plane 0 < kz < Nyquist stands for itself and its complex
    conjugate (weight 2); the planes kz = 0 and kz = Nyquist (n even) appear once (weight 1).
    """
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=h)
    kz = 2.0 * np.pi * np.fft.rfftfreq(n, d=h)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    w = np.full(kz.shape, 2.0)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    return k2, np.broadcast_to(w[None, None, :], k2.shape)


# ---------------------------------------------------------------------------
# 2. The stabilised semi-implicit step
# ---------------------------------------------------------------------------

class CahnHilliard3D:
    """Linearly stabilised semi-implicit Fourier-spectral Cahn-Hilliard on a periodic n^3 grid."""

    def __init__(self, n, h=1.0, M=1.0, kappa=1.0, S=2.0):
        self.n, self.h, self.M, self.kappa, self.S = n, h, M, kappa, S
        self.shape = (n, n, n)
        self.k2, self.w = wavenumbers3d(n, h)
        self.k4 = self.k2 ** 2
        k = np.sqrt(self.k2)
        self.wk2 = np.ascontiguousarray(self.w * self.k2)        # weights for the diagnostics
        self.w0 = np.ascontiguousarray(self.w); self.w0.flat[0] = 0.0   # (k = 0 mode left out)
        self.wk = self.w0 * k
        self.dt = None

    def set_dt(self, dt):
        """Precompute the two update factors for this step size."""
        if dt == self.dt:
            return
        M, S, k2 = self.M, self.S, self.k2
        den = 1.0 + dt * M * (S * k2 + self.kappa * self.k4)
        self.A = (1.0 + dt * M * S * k2) / den          # multiplies c_hat^n   (A = 1 at k = 0)
        self.B = dt * M * k2 / den                      # multiplies f'(c^n)_hat (B = 0 at k = 0)
        self.dt = dt

    def step(self, c_hat):
        """One step: returns (c_hat^{n+1}, c^n). c^n is needed for the non-linear term anyway."""
        c = sfft.irfftn(c_hat, s=self.shape)
        nl = c * c
        nl -= 1.0
        nl *= c                                           # f'(c) = c^3 - c, explicit
        f_hat = sfft.rfftn(nl)
        f_hat *= self.B
        new = self.A * c_hat
        new -= f_hat
        return new, c

    # -- 4. diagnostics ------------------------------------------------------
    def free_energy(self, c, c_hat):
        """F = sum [ f(c) + kappa/2 |grad c|^2 ] h^3; gradient term by Parseval:
        sum |grad c|^2 = (1/N) sum_k k^2 |c_hat|^2 over the full spectrum."""
        q = c * c
        q -= 1.0
        bulk = 0.25 * np.vdot(q, q)                       # sum f(c), f = (c^2 - 1)^2 / 4
        power = c_hat.real ** 2 + c_hat.imag ** 2
        grad2 = np.vdot(self.wk2, power) / c.size
        return self.h ** 3 * (bulk + 0.5 * self.kappa * grad2)

    def characteristic_length(self, c_hat):
        """L = 2 pi / <k>, <k> = sum |k| S(k) / sum S(k), S = |c_hat|^2 without the k = 0 mode."""
        power = c_hat.real ** 2 + c_hat.imag ** 2
        return 2.0 * np.pi * np.vdot(self.w0, power) / np.vdot(self.wk, power)


def initial_noise(n, cbar=0.0, amplitude=0.05, seed=0):
    """Homogeneous mixture c = cbar plus small uniform noise (exact mean cbar)."""
    c = amplitude * np.random.default_rng(seed).uniform(-1, 1, size=(n, n, n))
    return c - c.mean() + cbar


# ---------------------------------------------------------------------------
# 3. Time loop with a growing step
# ---------------------------------------------------------------------------

def next_dt(t, dt, dt0=0.1, alpha=0.002, dt_max=1.0):
    """dt = max(dt0, alpha t), but only changed in jumps of 25 % (keeps A, B cached)."""
    target = min(max(dt0, alpha * t), dt_max)
    return target if (dt is None or target >= 1.25 * dt) else dt


def run(sol, c0, t_end, save_times=(), every=10, dt0=0.1, alpha=0.002, dt_max=1.0, dt_fixed=None,
        record=True, on_save=None):
    """Integrate from c0 to t_end.

    Returns the final c, a history dict (t, F, mass, L, dt; recorded every `every` steps and
    at every save time) and the step count. on_save(t, c) is called at (just after) each save time.
    """
    c_hat = sfft.rfftn(c0)
    t, n, dt = 0.0, 0, None
    save = sorted(save_times)
    hist = {k: [] for k in ("t", "F", "mass", "L", "dt")}

    def rec(c):
        hist["t"].append(t); hist["F"].append(sol.free_energy(c, c_hat))
        hist["mass"].append(sol.h ** 3 * c.sum()); hist["L"].append(sol.characteristic_length(c_hat))
        hist["dt"].append(dt if dt else 0.0)

    c = c0
    if record:
        rec(c)
    while save and save[0] <= t + 1e-9:
        on_save(t, c); save.pop(0)
    while t < t_end - 1e-9:
        dt = dt_fixed if dt_fixed else next_dt(t, dt, dt0, alpha, dt_max)
        sol.set_dt(min(dt, t_end - t))
        c_hat, _ = sol.step(c_hat)
        t += sol.dt; n += 1
        saving = bool(save) and save[0] <= t + 1e-9
        if (record and n % every == 0) or saving:
            c = sfft.irfftn(c_hat, s=sol.shape)
            if record:
                rec(c)
            while save and save[0] <= t + 1e-9:
                on_save(t, c); save.pop(0)
    c = sfft.irfftn(c_hat, s=sol.shape)
    hist = {k: np.array(v) for k, v in hist.items()}
    return c, hist, n


def fit_exponent(t, L, t_from, t_to):
    """Least-squares slope of log L vs log t on t_from <= t <= t_to."""
    m = (t >= t_from) & (t <= t_to)
    return np.polyfit(np.log(t[m]), np.log(L[m]), 1)[0]


# ---------------------------------------------------------------------------
# 5. Rendering
# ---------------------------------------------------------------------------

RED, BLUE, INK, FAINT = np.array([0.80, 0.30, 0.20]), np.array([0.22, 0.45, 0.75]), "#1d2330", "#8a92a3"


def view_vector(azim, elev):
    """Unit vector from the scene towards the (orthographic) matplotlib camera."""
    a, e = np.radians(azim), np.radians(elev)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def isosurface(c):
    """c = 0 isosurface: triangles (F, 3, 3) and unit face normals pointing into the c > 0 phase."""
    from skimage.measure import marching_cubes
    verts, faces, _, _ = marching_cubes(np.asarray(c, dtype=np.float32), 0.0)
    tri = verts[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    # orient: sample c half a cell along the normal from the centroids (nearest grid point)
    cen = tri.mean(axis=1)
    p = np.clip(np.rint(cen + 0.75 * nrm).astype(int), 0, c.shape[0] - 1)
    q = np.clip(np.rint(cen - 0.75 * nrm).astype(int), 0, c.shape[0] - 1)
    s = np.sign(np.sum(c[p[:, 0], p[:, 1], p[:, 2]].astype(float) - c[q[:, 0], q[:, 1], q[:, 2]]))
    return tri, nrm * s                     # marching cubes orients all faces consistently


def shade(nrm, azim, elev):
    """Face colours: red where we see the surface of the c > 0 phase (normal points away from us),
    blue where we see the surface of the c < 0 phase; Lambert + specular, light near the camera."""
    e = view_vector(azim, elev)
    light = view_vector(azim + 35.0, elev + 25.0)
    facing = nrm @ e
    n_eye = nrm * np.sign(facing)[:, None]             # normal on the side we look at
    lam = np.clip(n_eye @ light, 0.0, 1.0)
    hv = (light + e) / np.linalg.norm(light + e)
    spec = np.clip(n_eye @ hv, 0.0, 1.0) ** 30
    base = np.where((facing < 0)[:, None], RED, BLUE)
    rgb = base * (0.30 + 0.70 * lam)[:, None] + 0.25 * spec[:, None]
    return np.clip(rgb, 0.0, 1.0)


def draw_box(ax, n):
    """The 12 edges of the periodic box."""
    m = n - 1
    for a in (0, m):
        for b in (0, m):
            ax.plot([0, m], [a, a], [b, b], color=FAINT, lw=0.6)
            ax.plot([a, a], [0, m], [b, b], color=FAINT, lw=0.6)
            ax.plot([a, a], [b, b], [0, m], color=FAINT, lw=0.6)


def interface_area(c):
    """Area of the c = 0 isosurface (grid units)."""
    tri, _ = isosurface(c)
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()


def animate(path, snaps, hist, va, fit, title, n, va_from=0.0, azim0=-60.0, turn=80.0, elev=24.0,
            figsize=(8.0, 4.5), quality=72, fps=10, hold_ms=2500):
    """One frame per snapshot (t, c): isosurface on the left, the two length scales and readouts on
    the right. va = (times, V/A) at the snapshots; fit = (n_L, n_VA, t_from, t_to)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image
    from .anim import ANIM_DPI, save_webp_frames

    t_h, L_h, F_h, m_h = hist["t"], hist["L"], hist["F"], hist["mass"]
    N3 = float(n) ** 3
    n_L, n_VA, t_a, t_b = fit
    t_va, VA = va
    keep = t_va >= va_from
    t_va, VA = t_va[keep], VA[keep]
    C_L, C_VA = INK, "#2e9a4f"

    fig = plt.figure(figsize=figsize, dpi=ANIM_DPI)
    ax = fig.add_axes([0.02, -0.02, 0.60, 0.86], projection="3d")
    ax.set_proj_type("ortho")
    ax.set_box_aspect((1, 1, 1), zoom=0.95)
    ax.set_axis_off()
    ax.set_xlim(0, n - 1); ax.set_ylim(0, n - 1); ax.set_zlim(0, n - 1)
    draw_box(ax, n)
    fig.text(0.015, 0.955, title, fontsize=10.5, fontweight="bold", color=INK, va="top")
    t_txt = fig.text(0.015, 0.875, "", fontsize=10, color=INK, va="top")
    fig.text(0.015, 0.815, f"periodic {n}³ grid, h = δ, κ = M = 1", fontsize=8, color=FAINT, va="top")
    for i, (col, lab) in enumerate(((RED, "surface of the c = +1 phase"), (BLUE, "surface of the c = −1 phase"))):
        y = 0.085 - 0.05 * i
        fig.patches.append(Rectangle((0.66, y), 0.018, 0.03, transform=fig.transFigure, color=col, lw=0))
        fig.text(0.685, y + 0.015, lab, fontsize=8, color=INK, va="center")

    aL = fig.add_axes([0.685, 0.50, 0.29, 0.40])
    aL.loglog(t_h[1:], L_h[1:], color="#c9ccd3", lw=1.2)
    aL.loglog(t_va, VA, color="#c9e3d0", lw=1.2)
    cur, = aL.loglog([], [], color=C_L, lw=1.8, label=r"$L=2\pi/\langle k\rangle$")
    cur2, = aL.loglog([], [], color=C_VA, lw=1.8, label=r"$V/A$ (interface area)")
    dot, = aL.loglog([], [], "o", color="#c4532f", ms=4.5)
    dot2, = aL.loglog([], [], "o", color="#c4532f", ms=4.5)
    tg = np.geomspace(t_a / 3, t_h[-1], 20)
    ref = np.exp(np.interp(np.log(t_a), np.log(t_va), np.log(VA)))
    guide = 0.8 * ref * (tg / t_a) ** (1 / 3)
    aL.loglog(tg, guide, "--", color="#2f6db5", lw=1.1)
    aL.text(tg[0] * 1.15, guide[0] * 0.86, r"$\propto t^{1/3}$", color="#2f6db5", fontsize=8.5, ha="left", va="top")
    aL.axvspan(t_a, t_b, color="#2f6db5", alpha=0.07, lw=0)
    aL.set_xlabel(r"time $t\,/\,\tau$", fontsize=8.5, labelpad=1)
    aL.set_ylabel(r"length $/\,\delta$", fontsize=8.5)
    aL.legend(loc="upper left", fontsize=7.5, frameon=False, handlelength=1.5, borderaxespad=0.2)
    aL.tick_params(labelsize=7.5, which="both")
    aL.grid(True, which="both", lw=0.3, color="#e8e5dd")
    aL.set_xlim(t_h[1] * 0.8, t_h[-1] * 1.3)
    aL.set_ylim(min(L_h[1:].min(), VA.min(), guide[0]) * 0.65, max(L_h.max(), VA.max()) * 1.9)
    for s in ("top", "right"):
        aL.spines[s].set_visible(False)
    r_txt = fig.text(0.66, 0.35, "", fontsize=8, color=INK, va="top", linespacing=1.55)

    frames, coll = [], None
    times = sorted(snaps)
    for i, t in enumerate(times):
        c = snaps[t]
        azim = azim0 + turn * i / max(len(times) - 1, 1)
        ax.view_init(elev=elev, azim=azim)
        tri, nrm = isosurface(c)
        rgb = shade(nrm, azim, elev)
        if coll is not None:
            coll.remove()
        coll = Poly3DCollection(tri, facecolors=rgb, edgecolors=rgb, linewidths=0.15)
        ax.add_collection3d(coll)
        j = np.searchsorted(t_h, t - 1e-9)
        j = min(j, len(t_h) - 1)
        cur.set_data(t_h[1:j + 1], L_h[1:j + 1])
        dot.set_data([t_h[j]], [L_h[j]])
        jv = t_va <= t + 1e-9
        cur2.set_data(t_va[jv], VA[jv])
        dot2.set_data(t_va[jv][-1:], VA[jv][-1:])
        t_txt.set_text(f"t = {t:,.0f} τ".replace(",", " ") if t >= 10 else f"t = {t:.1f} τ")
        mean0 = m_h[0] / N3
        r_txt.set_text(
            f"L = {L_h[j]:.1f} δ" + (f",  V/A = {VA[jv][-1]:.1f} δ" if jv.any() else "") + "\n"
            f"mean composition ⟨c⟩ = {round(m_h[j] / N3, 12) + 0.0:+.12f}\n"
            f"   change since t = 0: {abs(m_h[j] / N3 - mean0):.0e}\n"
            f"free energy F / F(0) = {F_h[j] / F_h[0]:.4f}  (never rises)\n"
            f"fit {t_a:g} ≤ t ≤ {t_b:g}:  L ∝ t^{n_L:.2f},  V/A ∝ t^{n_VA:.2f}")
        fig.canvas.draw()
        frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                                       fig.canvas.buffer_rgba()).convert("RGB").copy())
    plt.close(fig)
    durations = [int(1000 / fps)] * len(frames)
    durations[-1] += hold_ms
    save_webp_frames(path, frames, durations, quality=quality)
    return frames


def count_domains(mask):
    """Number of connected regions of a boolean field on the periodic grid (6-connectivity):
    ndimage.label on the box, then regions touching across opposite faces are merged."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0
    pairs = []
    for ax in range(3):
        a, b = np.take(lab, 0, axis=ax).ravel(), np.take(lab, -1, axis=ax).ravel()
        keep = (a > 0) & (b > 0)
        pairs.append(np.stack([a[keep], b[keep]]))
    p = np.concatenate(pairs, axis=1)
    g = coo_matrix((np.ones(p.shape[1]), (p[0], p[1])), shape=(n + 1, n + 1))
    _, comp = connected_components(g, directed=False)
    return len(np.unique(comp[1:]))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

N = 96                                   # grid points per side (h = 1): box 96 delta
RUNS = {                                 # cbar, first frame, t_end, number of frames, fit window
    "spinodal3d": dict(cbar=0.0, t_first=10.0, t_end=5000.0, frames=40, fit=(500.0, 5000.0), va_from=10.0,
                       title="3D spinodal decomposition, 50/50 mixture (c̄ = 0)"),
    "spinodal3d_3070": dict(cbar=-0.4, t_first=60.0, t_end=3000.0, frames=32, fit=(300.0, 3000.0), va_from=150.0,
                                title="3D spinodal decomposition, 30/70 mixture (c̄ = −0.4)"),
}


def showcase(name, cfg):
    """Run one mixture, render its animation; returns the report lines."""
    out = []
    sol = CahnHilliard3D(N)
    c0 = initial_noise(N, cfg["cbar"], amplitude=0.05, seed=1)
    # frames evenly spaced in t^(1/3), i.e. roughly evenly in L: the early, fast stage gets few frames
    times = np.linspace(cfg["t_first"] ** (1 / 3), cfg["t_end"] ** (1 / 3), cfg["frames"]) ** 3
    snaps = {}
    t0 = time.perf_counter()
    c, hist, steps = run(sol, c0, cfg["t_end"], save_times=times, every=20,
                         on_save=lambda t, c: snaps.__setitem__(t, c.astype(np.float32)))
    t_sim = time.perf_counter() - t0
    t, L, F, m = hist["t"], hist["L"], hist["F"], hist["mass"]
    n_fit = fit_exponent(t, L, *cfg["fit"])
    n_early = fit_exponent(t, L, 100.0, 1000.0)
    dF = np.diff(F)
    win = f"{cfg['fit'][0]:g} <= t <= {cfg['fit'][1]:g}"
    out.append(f"{name}: cbar = {cfg['cbar']}, {N}^3 grid, {steps} steps to t = {cfg['t_end']:g} in {t_sim:.0f} s "
               f"(dt = max(0.1, 0.002 t), at most 1)")
    out.append(f"  mass: mean composition {m[0] / N**3:+.15f} -> {m[-1] / N**3:+.15f}, "
               f"max change {np.abs(m - m[0]).max() / N**3:.1e}")
    out.append(f"  free energy: {F[0]:.1f} -> {F[-1]:.1f}, monotone: {bool((dF <= 0).all())} "
               f"(largest change between records {dF.max():+.2e})")
    out.append(f"  L = 2 pi/<k>: {L[np.searchsorted(t, 100)]:.2f} (t = 100) -> {L[-1]:.2f} (t = {t[-1]:g}); "
               f"fitted exponent {n_early:.3f} for 100 <= t <= 1000, {n_fit:.3f} for {win}  (LSW asymptote 1/3)")
    st = sorted(snaps)
    for tt in (st[0], st[len(st) // 4], st[len(st) // 2], st[-1]):
        out.append(f"  t = {tt:6.0f}: c > 0 volume fraction {np.mean(snaps[tt] > 0):.3f}, "
                   f"connected c > 0 domains {count_domains(snaps[tt] > 0)}")
    # second length scale: volume per interface area, V/A = 1/S_v (from the c = 0 isosurface)
    ft = np.array(st)
    VA = N ** 3 / np.array([interface_area(snaps[tt]) for tt in st])
    n_area = fit_exponent(ft, VA, *cfg["fit"])
    n_area_early = fit_exponent(ft, VA, 100.0, 1000.0)
    out.append(f"  interface: V/A = 1/S_v = {VA[np.searchsorted(ft, 100)]:.2f} (t = 100) -> {VA[-1]:.2f}; "
               f"fitted exponent {n_area_early:.3f} for 100 <= t <= 1000, {n_area:.3f} for {win}")
    t1 = time.perf_counter()
    os.makedirs(IMG, exist_ok=True)
    path = os.path.join(IMG, name + ".webp")
    animate(path, snaps, hist, (ft, VA), (n_fit, n_area, *cfg["fit"]), cfg["title"], N, va_from=cfg["va_from"])
    out.append(f"  wrote {os.path.relpath(path, ROOT)} ({len(snaps)} frames, "
               f"{os.path.getsize(path) / 1024:.0f} kB) in {time.perf_counter() - t1:.0f} s")
    return out


def main():
    """The two mixtures are independent: run them in two processes."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(RUNS)) as pool:
        jobs = [pool.submit(showcase, name, cfg) for name, cfg in RUNS.items()]
        for job in jobs:
            print("\n".join(job.result()))
    print(f"total runtime {time.perf_counter() - t0:.0f} s (two processes)")


if __name__ == "__main__":
    main()