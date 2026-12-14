"""Showcase: Young's double slit for microwaves, by 2D FDTD (Yee grid, TMz) with CPML.

    python -m solvers.showcase_fdtd        (from the repository root, about 1-2 minutes)

Physics
  A monochromatic plane wave, f = 10 GHz (lambda = 3.0 cm, the classic microwave-optics
  bench), falls at normal incidence on a thin perfectly conducting screen with two slits:
  slit width a = 2 lambda = 6 cm, centre-to-centre separation d = 5 lambda = 15 cm.  The
  electric field is along the slits (Ez, TMz polarisation: Ez, Hx, Hy), so in 2D

      mu0 dHx/dt = -dEz/dy,    mu0 dHy/dt = dEz/dx,    eps0 dEz/dt = dHy/dx - dHx/dy - Jz.

  Behind the screen the waves from the two slits interfere.  On a line at L = 30 lambda
  = 90 cm the time-averaged intensity <Ez^2> is compared with the Fraunhofer/Young result
      I(theta) ~ cos^2(pi d sin(theta)/lambda) sinc^2(pi a sin(theta)/lambda)
  (bright fringes at d sin(theta) = m lambda, spacing ~ lambda L / d = 18 cm near the axis;
  the single-slit envelope vanishes at sin(theta) = lambda/a = 1/2), mapped to the line by
  sin(theta) = y / sqrt(L^2 + y^2) and multiplied by the 2D spreading factor L/r and the
  obliquity factor cos^2(theta) of a slit field with Ez on the aperture (Rayleigh-Sommerfeld).

Scheme
  Yee (1966) staggered grid: Ez on the nodes, Hx and Hy half a cell away, leapfrog in time;
  dx = lambda/20 (20 cells per wavelength), Courant number S = c dt/dx = 0.5 (2D limit
  1/sqrt(2)), so one period is exactly 40 steps.  Open boundaries: convolutional PML
  (CPML, Roden & Gedney 2000; the recursive-convolution form of Berenger's 1994 PML),
  12 cells thick on all four sides, sigma graded as (depth)^3 with sigma_max =
  0.8 (m + 1)/(eta0 dx) (Taflove & Hagness 2005, Sec. 7.11), kappa = 1, alpha = 0;
  backed by PEC on the x-ends and by PMC on the y-ends.  Measured reflection: see
  tests/test_showcase_fdtd.py.
  The plane wave is launched by a soft current sheet across the full height of the grid,
  PML included: a wave travelling along x has no y-variation, so the y-PMLs, which act
  only on d/dy, leave it untouched, and with PMC (mirror) y-ends nothing forces it to zero
  at the edge: the sheet produces an exact plane wave.  The
  screen is one cell thick: Ez = 0 on its column except in the two slits.  The source
  is ramped on over 3 periods; after 50 periods the field near the line is periodic and
  <Ez^2> is averaged over the last 4 periods.

Checks printed by this script (the full set is tests/test_showcase_fdtd.py)
  * the fringe spacing on the line vs lambda L / d (and vs the exact two-source positions);
  * mirror symmetry of the intensity about the axis.

Output:  docs/assets/img/physics/showcase_fdtd.webp
"""

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")

C0 = 299792458.0
MU0 = 1.25663706212e-6
EPS0 = 1.0 / (MU0 * C0 ** 2)
ETA0 = MU0 * C0

F0 = 10e9                    # frequency (Hz)
LAM = C0 / F0                # wavelength, 2.998 cm
N_LAM = 20                   # cells per wavelength
COURANT = 0.5                # c dt / dx
NPML = 12


# ---- CPML coefficients -------------------------------------------------------------
def cpml_1d(n_nodes, npml, dx, dt, m=3, kappa_max=1.0, alpha_max=0.0):
    """CPML coefficients along one axis for the E nodes (positions i dx, i = 0..n-1)
    and the H nodes (positions (i + 1/2) dx, i = 0..n-2).  Returns dicts with b, a,
    kappa and the indices of the nodes inside the layers.  Recursive convolution
    (Roden & Gedney 2000):  psi <- b psi + a dF,  b = exp(-(sigma/kappa + alpha) dt/eps0),
    a = sigma (b - 1) / (kappa (sigma + kappa alpha))."""
    out = {}
    sig_max = 0.8 * (m + 1) / (ETA0 * dx)
    for key, pos in (("e", np.arange(n_nodes, dtype=float)), ("h", np.arange(n_nodes - 1) + 0.5)):
        depth = np.zeros_like(pos)
        if npml > 0:
            depth = np.maximum(npml - pos, pos - (n_nodes - 1 - npml)) / npml
        r = np.clip(depth, 0.0, 1.0)
        sig = sig_max * r ** m
        kap = 1.0 + (kappa_max - 1.0) * r ** m
        alp = np.where(r > 0, alpha_max * (1 - r), 0.0)
        b = np.exp(-(sig / kap + alp) * dt / EPS0)
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.where(sig > 0, sig * (b - 1) / (kap * (sig + kap * alp)), 0.0)
        out[key] = dict(b=b, a=a, k=kap, idx=np.nonzero(sig > 0)[0])
    return out


class FDTD2D:
    """2D TMz Yee grid: Ez (nx, ny) on nodes (i dx, j dx), Hx (nx, ny-1) at (i, j+1/2),
    Hy (nx-1, ny) at (i+1/2, j).  Outer boundary PEC (Ez = 0 on the edge nodes) or, with
    pmc_y, PMC on the two y-edges (tangential H = 0: Ez mirror-symmetric there); lined with
    CPML of npml cells (npml = 0: a closed cavity).  `pec` is a boolean mask of extra nodes
    where Ez is held at zero (the screen)."""

    def __init__(self, nx, ny, dx, courant=COURANT, npml=NPML, pec=None, pmc_y=False):
        self.nx, self.ny, self.dx = nx, ny, dx
        self.pmc_y = pmc_y
        self.dt = courant * dx / C0
        self.Ez = np.zeros((nx, ny)); self.Hx = np.zeros((nx, ny - 1)); self.Hy = np.zeros((nx - 1, ny))
        self.px = cpml_1d(nx, npml, dx, self.dt)
        self.py = cpml_1d(ny, npml, dx, self.dt)
        # psi arrays only on the nodes inside the layers
        self.ix_e = self.px["e"]["idx"]; self.ix_e = self.ix_e[(self.ix_e > 0) & (self.ix_e < nx - 1)]
        self.iy_e = self.py["e"]["idx"]
        self.ix_h = self.px["h"]["idx"]; self.iy_h = self.py["h"]["idx"]
        self.psi_ezx = np.zeros((self.ix_e.size, ny)); self.psi_ezy = np.zeros((nx - 2, self.iy_e.size))
        self.psi_hyx = np.zeros((self.ix_h.size, ny)); self.psi_hxy = np.zeros((nx, self.iy_h.size))
        self.pec = pec
        self.n = 0                                  # Ez is at t = n dt, H at (n - 1/2) dt
        self.ch = self.dt / (MU0 * dx)
        self.ce = self.dt / (EPS0 * dx)

    def step(self, src_col=None, src_val=0.0, src_prof=None):
        """One leapfrog step.  Optional soft source: current density Jz = src_val * src_prof
        (A/m^2) on node column src_col, at time (n + 1/2) dt."""
        Ez, Hx, Hy = self.Ez, self.Hx, self.Hy
        px, py = self.px, self.py
        # H update: H^{n+1/2} from H^{n-1/2} and Ez^n
        dEy = Ez[:, 1:] - Ez[:, :-1]                                     # (nx, ny-1), at Hx nodes
        dEx = Ez[1:, :] - Ez[:-1, :]                                     # (nx-1, ny), at Hy nodes
        if self.iy_h.size:
            j = self.iy_h
            self.psi_hxy = py["h"]["b"][j] * self.psi_hxy + py["h"]["a"][j] * dEy[:, j]
        if self.ix_h.size:
            i = self.ix_h
            self.psi_hyx = px["h"]["b"][i][:, None] * self.psi_hyx + px["h"]["a"][i][:, None] * dEx[i, :]
        dEy /= py["h"]["k"][None, :]
        dEx /= px["h"]["k"][:, None]
        if self.iy_h.size:
            dEy[:, self.iy_h] += self.psi_hxy
        if self.ix_h.size:
            dEx[self.ix_h, :] += self.psi_hyx
        Hx -= self.ch * dEy
        Hy += self.ch * dEx
        # E update: Ez^{n+1} from Ez^n and H^{n+1/2}, on all rows j = 0..ny-1 (rows 0 and
        # ny-1 are PEC, reset below, or PMC: Hx mirrored with a sign change, Hx(-1/2) = -Hx(1/2))
        if self.pmc_y:
            Hxp = np.concatenate([-Hx[1:-1, :1], Hx[1:-1], -Hx[1:-1, -1:]], axis=1)
        else:
            Hxp = np.concatenate([np.zeros((self.nx - 2, 1)), Hx[1:-1], np.zeros((self.nx - 2, 1))], axis=1)
        dHx = Hy[1:, :] - Hy[:-1, :]                                     # d/dx at Ez nodes (1..nx-2, 0..ny-1)
        dHy = Hxp[:, 1:] - Hxp[:, :-1]                                   # d/dy
        if self.ix_e.size:
            i = self.ix_e
            self.psi_ezx = px["e"]["b"][i][:, None] * self.psi_ezx + px["e"]["a"][i][:, None] * dHx[i - 1, :]
        if self.iy_e.size:
            j = self.iy_e
            self.psi_ezy = py["e"]["b"][j] * self.psi_ezy + py["e"]["a"][j] * dHy[:, j]
        dHx /= px["e"]["k"][1:-1, None]
        dHy /= py["e"]["k"][None, :]
        if self.ix_e.size:
            dHx[self.ix_e - 1, :] += self.psi_ezx
        if self.iy_e.size:
            dHy[:, self.iy_e] += self.psi_ezy
        Ez[1:-1, :] += self.ce * (dHx - dHy)
        if src_col is not None:
            Ez[src_col, :] -= self.dt / EPS0 * src_val * src_prof
        if not self.pmc_y:
            Ez[:, 0] = Ez[:, -1] = 0.0
        if self.pec is not None:
            Ez[self.pec] = 0.0
        self.n += 1

    def energy(self, Ez_old):
        """Discrete electromagnetic energy per unit length (J/m) at step n + 1/2,
        W = 1/2 sum [eps0 Ez^n . Ez^(n+1) + mu0 |H^(n+1/2)|^2] dx^2, which the Yee leapfrog
        conserves exactly in a lossless closed cavity (H^+ - H^- = -dt C^T E^n and
        E^+ - E^- = dt C H make the two increments cancel).  Call after step() with the Ez
        saved before it (Ez^n)."""
        return 0.5 * self.dx ** 2 * (EPS0 * np.sum(Ez_old * self.Ez)
                                     + MU0 * np.sum(self.Hx ** 2) + MU0 * np.sum(self.Hy ** 2))


def yee_phase_speed(n_lam=N_LAM, courant=COURANT):
    """Phase speed / c of a plane wave along a grid axis from the Yee dispersion relation
    sin(w dt/2)/(c dt) = sin(k dx/2)/dx (Taflove & Hagness, Ch. 4)."""
    k_dx = 2 * np.arcsin(np.sin(np.pi * courant / n_lam) / courant)
    return (2 * np.pi / n_lam) / k_dx


# ---- the double slit -----------------------------------------------------------------
def double_slit(n_lam=N_LAM, d_lam=5.0, a_lam=2.0, L_lam=30.0, half_h_lam=20.0, n_periods=50,
                n_avg=4, frame_every=None, slits=2):
    """Run the double slit; returns the intensity on the observation line and frames.

    Layout along x (cells): PML | 1 lambda | source sheet | 3 lambda | screen | L | 2 lambda | PML.
    The slits are centred at y = +-d/2; Ez = 0 on the screen nodes with |y - y_slit| >= a/2.
    """
    dx = LAM / n_lam
    i_src = NPML + n_lam
    i_scr = i_src + 3 * n_lam
    i_obs = i_scr + int(round(L_lam * n_lam))
    nx = i_obs + 2 * n_lam + NPML + 1
    jh = int(round(half_h_lam * n_lam))
    ny = 2 * (jh + NPML) + 1
    jc = NPML + jh
    y = (np.arange(ny) - jc) * dx
    pec = np.zeros((nx, ny), bool)
    pec[i_scr, :] = True
    half_a = int(round(a_lam * n_lam / 2))
    centres = [jc - int(round(d_lam * n_lam / 2)), jc + int(round(d_lam * n_lam / 2))] if slits == 2 else [jc]
    for c in centres:
        pec[i_scr, c - half_a + 1:c + half_a] = False                 # open nodes; PEC at c +- a/2
    sim = FDTD2D(nx, ny, dx, pec=pec, pmc_y=True)
    steps_per_period = int(round(n_lam / COURANT))
    omega = 2 * np.pi * F0
    T = 1.0 / F0
    J0 = 2.0 / (ETA0 * dx)                                             # sheet radiating |Ez| ~ 1 V/m each way
    prof = np.ones(ny)
    nsteps = n_periods * steps_per_period
    avg_from = nsteps - n_avg * steps_per_period
    I_acc = np.zeros(ny)
    per_acc = np.zeros(ny)
    last_period = np.zeros(ny)
    frames = []
    for n in range(nsteps):
        t = (n + 0.5) * sim.dt
        ramp = 1.0 if t > 3 * T else 0.5 * (1 - np.cos(np.pi * t / (3 * T)))
        sim.step(i_src, J0 * ramp * np.sin(omega * t), prof)
        e_line = sim.Ez[i_obs]
        per_acc += e_line ** 2
        if (n + 1) % steps_per_period == 0:
            last_period = per_acc / steps_per_period
            per_acc = np.zeros(ny)
        if n >= avg_from:
            I_acc += e_line ** 2
        if frame_every and ((n + 1) % frame_every == 0 or n == nsteps - 1):
            frames.append(((n + 1) * sim.dt, sim.Ez[NPML:nx - NPML, NPML:ny - NPML].astype(np.float32),
                           last_period.copy()))
    I = I_acc / (nsteps - avg_from)
    return dict(y=y, I=I, dx=dx, i_scr=i_scr, i_obs=i_obs, i_src=i_src, jc=jc, nx=nx, ny=ny,
                L=(i_obs - i_scr) * dx, d=d_lam * LAM, a=a_lam * LAM, frames=frames, dt=sim.dt,
                steps_per_period=steps_per_period, half_a=half_a,
                centres=centres)


def fraunhofer(y, L, d, a, slits=2):
    """Young x single-slit envelope on a flat line at distance L, with the 2D spreading
    factor L/r and the obliquity cos^2(theta); normalised to 1 on the axis."""
    r = np.sqrt(L ** 2 + y ** 2)
    s = y / r
    env = np.sinc(a * s / LAM) ** 2                                    # np.sinc(x) = sin(pi x)/(pi x)
    young = np.cos(np.pi * d * s / LAM) ** 2 if slits == 2 else 1.0
    return young * env * (L / r) * (L / r) ** 2


def fringe_minima(y, I, ymax):
    """Positions of the local minima of I for |y| < ymax, refined by a parabola through
    the three samples around each."""
    k = np.nonzero((I[1:-1] < I[:-2]) & (I[1:-1] <= I[2:]) & (np.abs(y[1:-1]) < ymax))[0] + 1
    out = []
    for i in k:
        a, b, c = I[i - 1], I[i], I[i + 1]
        den = a - 2 * b + c
        out.append(y[i] + (0.5 * (a - c) / den if den != 0 else 0.0) * (y[1] - y[0]))
    return np.array(out)


def two_source_positions(L, d, path_differences):
    """Exact positions y > 0 on the line where the path difference from the two slit
    centres, sqrt(L^2 + (y + d/2)^2) - sqrt(L^2 + (y - d/2)^2), equals each given value
    (bisection)."""
    out = []
    for p in path_differences:
        lo, hi = 0.0, 10 * L
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            dd = np.hypot(L, mid + d / 2) - np.hypot(L, mid - d / 2)
            lo, hi = (mid, hi) if dd < p else (lo, mid)
        out.append(0.5 * (lo + hi))
    return np.array(out)


def analyse(res):
    """Fringe spacing from the dark fringes (minima) nearest the axis: the minima of
    cos^2(pi d sin(theta)/lambda) are not moved by the single-slit envelope, the maxima are
    (the falling envelope pulls each bright fringe towards the axis).  The fringe spacing
    is the distance between the two dark fringes on either side of the central bright one
    (y_{+1/2} - y_{-1/2}), compared with Young's small-angle lambda L/d and with the exact
    two-source value (path difference lambda/2 from the slit centres).  The second dark
    fringes (path difference 3 lambda/2) are returned too."""
    y, I, L, d = res["y"], res["I"], res["L"], res["d"]
    In = I / I[res["jc"]]
    ym = fringe_minima(y, In, 0.75 * y.max())
    pos = np.sort(ym[ym > 0])[:2]
    neg = np.sort(-ym[ym < 0])[:2]
    m = 0.5 * (pos + neg)                                               # first and second dark fringe
    ex = two_source_positions(L, d, [0.5 * LAM, 1.5 * LAM])
    return dict(In=In, ymin=m, spacing=2 * m[0], young=LAM * L / d, exact_min=ex,
                exact_spacing=2 * ex[0], asym=np.abs(In - In[::-1]).max())


# ---- animation ---------------------------------------------------------------------
def render(res, an, path):
    frames = res["frames"]
    dx = res["dx"]
    nx_i, ny_i = frames[0][1].shape
    x0 = (NPML - res["i_scr"]) * dx                                    # x measured from the screen
    xe = np.array([x0, x0 + (nx_i - 1) * dx]) * 100
    ye = np.array([-(ny_i - 1) / 2 * dx, (ny_i - 1) / 2 * dx]) * 100
    ext = [xe[0] - dx * 50, xe[1] + dx * 50, ye[0] - dx * 50, ye[1] + dx * 50]
    y_cm = res["y"] * 100
    L_cm = res["L"] * 100
    T = 1.0 / F0
    In = an["In"]
    yfine = np.linspace(res["y"].min(), res["y"].max(), 2000)
    If = fraunhofer(yfine, res["L"], res["d"], res["a"])
    env = np.sinc(res["a"] * (yfine / np.hypot(res["L"], yfine)) / LAM) ** 2 * (res["L"] / np.hypot(res["L"], yfine)) ** 3

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig = plt.figure(figsize=(9.6, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.36, 0.5], left=0.065, right=0.99, top=0.86, bottom=0.12,
                          wspace=0.06)
    ax = fig.add_subplot(gs[0, 0])
    axi = fig.add_subplot(gs[0, 1], sharey=ax)
    axt = fig.add_subplot(gs[0, 2]); axt.axis("off")
    vlim = 0.8
    im = ax.imshow(frames[0][1].T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                   interpolation="bilinear", aspect="equal")
    # the screen with its slits
    half_a = res["half_a"] * dx * 100
    yc_s = [(c - res["jc"]) * dx * 100 for c in res["centres"]]
    edges = [ye[0]] + sum([[yc - half_a, yc + half_a] for yc in sorted(yc_s)], []) + [ye[1]]
    for k in range(0, len(edges), 2):
        ax.plot([0, 0], [edges[k], edges[k + 1]], color="#111111", lw=2.4, solid_capstyle="butt")
    ax.axvline(L_cm, color="#2e9a4f", lw=1.0, ls="--")
    ax.axvline((res["i_src"] - res["i_scr"]) * dx * 100, color="#888888", lw=0.8, ls=":")
    ax.set_xlim(xe[0], xe[1]); ax.set_ylim(ye[0], ye[1])
    ax.set_xlabel("x, distance from the screen (cm)")
    ax.set_ylabel("y (cm)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.015, location="top", aspect=40)
    cb.set_label("Ez / incident amplitude", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    axi.plot(If, yfine * 100, color="#1d2330", lw=0.9, ls="--", label="Fraunhofer / Young")
    axi.plot(env, yfine * 100, color="#8a92a3", lw=0.8, ls=":", label="single-slit envelope")
    line, = axi.plot([], [], color="#2e9a4f", lw=1.7, label="FDTD, ⟨Ez²⟩")
    axi.set_xlim(0, 1.15)
    axi.set_xlabel("⟨Ez²⟩ on the line\n(÷ axis value)", fontsize=8.5)
    axi.tick_params(labelleft=False)
    axi.grid(color="#e8e5dd", lw=0.6)
    axi.set_title(f"x = {L_cm:.0f} cm", fontsize=9.5, color="#2e9a4f")
    hl, ll = axi.get_legend_handles_labels()
    axt.legend(hl, ll, fontsize=7.6, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False,
               title="intensity panel", title_fontsize=7.6, alignment="left")
    ttl = fig.suptitle("", fontsize=11.5, y=0.975)
    txt = axt.text(0.04, 0.98, "", va="top", ha="left", family="monospace", fontsize=7.6, transform=axt.transAxes)

    def update(fi):
        t, E, last = frames[fi]
        im.set_data(E.T)
        per = t / T
        final = fi == len(frames) - 1
        prof = (res["I"] if final else last) / res["I"][res["jc"]]
        if per > 3 + (res["i_obs"] - res["i_src"]) * dx / LAM + 1:
            line.set_data(prof, y_cm)
        else:
            line.set_data([], [])
        ttl.set_text(f"Double slit, 10 GHz (λ = 3.0 cm): Yee FDTD, TMz   t = {t * 1e9:5.2f} ns = {per:5.2f} periods")
        lines = ["Geometry",
                 f"  λ = {LAM * 100:.2f} cm, slits a = 2λ,",
                 f"  d = 5λ apart; line at L = 30λ",
                 "Grid",
                 f"  Δx = λ/{N_LAM} = {dx * 1e3:.2f} mm",
                 f"  c Δt/Δx = {COURANT} (2D limit 0.707)",
                 f"  {res['nx'] - 2 * NPML} × {res['ny'] - 2 * NPML} cells + CPML 12",
                 f"  phase speed (Yee) = {yee_phase_speed():.4f} c",
                 ""]
        if final:
            lines += ["Fringe spacing (last 4 periods;",
                      "dark fringes either side of",
                      "the central bright fringe)",
                      f"  FDTD         {an['spacing'] * 100:6.2f} cm",
                      f"  Young λL/d   {an['young'] * 100:6.2f} cm",
                      f"  two-source   {an['exact_spacing'] * 100:6.2f} cm",
                      f"  FDTD/(λL/d) = {an['spacing'] / an['young']:.4f}"]
        else:
            lines += ["⟨Ez²⟩ on the green line:", "  average over the last", "  completed period"]
        lines += ["", "dotted grey: source sheet", "dashed green: the line"]
        txt.set_text("\n".join(lines))
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=WebPWriter(fps=8, quality=76, hold_last_ms=3000), dpi=ANIM_DPI * 0.9)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1024:.0f} kB, {len(frames)} frames)")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    spp = int(round(N_LAM / COURANT))
    res = double_slit(frame_every=spp + spp // 8)
    print(f"double slit: {res['nx']} x {res['ny']} nodes, {50 * spp} steps in {time.time() - t0:.1f} s")
    an = analyse(res)
    print(f"  dark fringes at +-{an['ymin'][0] * 100:.3f} and +-{an['ymin'][1] * 100:.3f} cm "
          f"(two-source exact {an['exact_min'][0] * 100:.3f}, {an['exact_min'][1] * 100:.3f} cm)")
    print(f"  fringe spacing {an['spacing'] * 100:.3f} cm vs lambda L/d = {an['young'] * 100:.3f} cm "
          f"(ratio {an['spacing'] / an['young']:.4f}), two-source {an['exact_spacing'] * 100:.3f} cm "
          f"(ratio {an['spacing'] / an['exact_spacing']:.4f})")
    print(f"  mirror asymmetry of <Ez^2> {an['asym']:.1e}; Yee phase speed {yee_phase_speed():.5f} c")
    render(res, an, os.path.join(IMG, "showcase_fdtd.webp"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
