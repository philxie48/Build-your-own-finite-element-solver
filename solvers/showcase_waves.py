"""Showcase: elastic waves in an aluminium plate scattering off a traction-free hole.

    python -m solvers.showcase_waves        (from the repository root, about 4 minutes)

Physics (2D plane strain, small strain, isotropic, no body force except the source)
    rho dv/dt   = div(sigma) + f
    dsigma/dt   = lambda tr(grad v) I + mu (grad v + grad v^T)
  Aluminium-like: E = 70 GPa, nu = 0.33, rho = 2700 kg/m^3
    -> lambda = 51.1 GPa, mu = 26.3 GPa, c_P = 6198 m/s, c_S = 3122 m/s.
  A 20 mm diameter hole (traction-free) sits in a 110 x 80 mm window of an
  unbounded plate (absorbing layers on all four sides).  An explosive line
  source (equal increments of sigma_xx and sigma_yy; a Ricker wavelet with peak
  frequency 250 kHz) fires 30 mm to the left of the hole centre.  An explosive
  source radiates P waves only, so every S wave in the movie is created by mode
  conversion at the hole surface.

Scheme: velocity-stress staggered grid (Virieux 1986), second order in space and time
  sigma_xx, sigma_yy, lambda, mu at the nodes (i, j);  v_x at (i+1/2, j);
  v_y at (i, j+1/2);  sigma_xy at (i+1/2, j+1/2).  Leapfrog: velocities at half steps,
  stresses at whole steps.  Stable for c_P dt / h <= 1/sqrt(2); we use 0.5.
  Hole (free surface): "vacuum formalism" with effective media parameters
  (Zahradnik et al. 1993; Graves 1996): lambda = mu = rho = 0 at nodes inside the
  hole; at a velocity point rho is the arithmetic mean of its two nodes (buoyancy 0
  if both are void); at a sigma_xy point mu is the harmonic mean of its four nodes
  (0 if any is void).  The circle becomes a staircase: the boundary is only
  first-order accurate and needs many points per wavelength for surface waves
  (Bohlen & Saenger 2006); we have ~35 points per S wavelength at 2.5 f0.
  Absorbing layer: split-field perfectly matched layer (Collino & Tsogka 2001),
  30 cells, quadratic damping profile.

  Without the PML (and after the source has stopped) the scheme conserves the
  discrete energy  E = 1/2 sum rho v^{n-1/2} v^{n+1/2} + 1/2 sum sigma^n : C^-1 : sigma^n
  exactly; this is checked in tests/test_showcase_waves.py.

Checks printed by this script: the direct P pulse at receivers R1 and R2 against the
exact 2D solution for the explosive line source (exact_explosive_div: delay and
waveform), and the mirror symmetry about the source-hole axis.  The full set
(wave speeds, exact waveforms, energy conservation, PML, CFL, symmetry) is in
tests/test_showcase_waves.py.

Output:  docs/assets/img/physics/showcase_waves.webp
"""

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Patch

from .anim import WebPWriter, ANIM_DPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")

E_AL, NU_AL, RHO_AL = 70e9, 0.33, 2700.0


def lame(E=E_AL, nu=NU_AL, rho=RHO_AL):
    """Lame constants and the P and S wave speeds (plane strain)."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return lam, mu, np.sqrt((lam + 2 * mu) / rho), np.sqrt(mu / rho)


def ricker(t, f0, t0):
    """Ricker wavelet (second derivative of a Gaussian), peak frequency f0, centred at t0;
    switched off exactly outside 0 < t < 2 t0 so the source has finite duration."""
    a = (np.pi * f0 * (t - t0)) ** 2
    return np.where((t > 0) & (t < 2 * t0), (1 - 2 * a) * np.exp(-a), 0.0)


# ---- model ------------------------------------------------------------------------
def make_model(x0, x1, y0, y1, h, hole=None, npml=30, courant=0.5, R=1e-4, dtype=np.float64):
    """Grid, media parameters on the staggered positions, PML coefficients, time step.

    hole = (xc, yc, radius) or None.  Nodes x_i = x0 + i h (i = 0..nx-1), same in y.
    """
    nx, ny = int(round((x1 - x0) / h)) + 1, int(round((y1 - y0) / h)) + 1
    x, y = x0 + h * np.arange(nx), y0 + h * np.arange(ny)
    lam0, mu0, cp, cs = lame()
    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    solid = np.ones((nx, ny), bool)
    if hole is not None:                       # in integer grid units, so the mask is exactly symmetric
        ic, jc = int(round((hole[0] - x0) / h)), int(round((hole[1] - y0) / h))
        solid = (I - ic) ** 2 + (J - jc) ** 2 >= (hole[2] / h) ** 2
    lam, mu, rho = (np.where(solid, v, 0.0) for v in (lam0, mu0, RHO_AL))

    # effective parameters at the staggered points (vacuum formalism)
    rho_x = 0.5 * (rho[1:, :] + rho[:-1, :])                       # at (i+1/2, j)
    rho_y = 0.5 * (rho[:, 1:] + rho[:, :-1])                       # at (i, j+1/2)
    m4 = np.stack([mu[:-1, :-1], mu[1:, :-1], mu[:-1, 1:], mu[1:, 1:]])
    with np.errstate(divide="ignore"):
        mu_xy = np.where((m4 > 0).all(0), 4.0 / (1.0 / m4).sum(0), 0.0)   # harmonic mean
    bx = np.divide(1.0, rho_x, out=np.zeros_like(rho_x), where=rho_x > 0)
    by = np.divide(1.0, rho_y, out=np.zeros_like(rho_y), where=rho_y > 0)

    dt = courant * h / cp
    # split-field PML: damping d(s) = d0 (s/Lp)^2 inside the layer, at nodes and half nodes
    Lp = npml * h
    d0 = 3.0 * cp * np.log(1.0 / R) / (2.0 * Lp) if npml > 0 else 0.0

    def coef(n, half):
        """Update coefficients a = (1 - dt d/2)/(1 + dt d/2), b = dt/(1 + dt d/2) at the n
        nodes (half=False) or the n-1 half nodes; depth into the layer in grid units."""
        k = np.arange(n - 1) + 0.5 if half else np.arange(n, dtype=float)
        s = np.maximum(np.maximum(npml - k, k - (n - 1 - npml)), 0.0) / max(npml, 1)
        d = d0 * s ** 2
        return ((1 - 0.5 * dt * d) / (1 + 0.5 * dt * d)).astype(dtype), (dt / (1 + 0.5 * dt * d)).astype(dtype)

    pml = dict(xn=coef(nx, False), xh=coef(nx, True), yn=coef(ny, False), yh=coef(ny, True))
    c = lambda a: np.asarray(a, dtype=dtype)
    return dict(nx=nx, ny=ny, x=x, y=y, h=h, dt=dt, cp=cp, cs=cs, npml=npml, hole=hole, solid=solid,
                lam=c(lam), mu=c(mu), l2m=c(lam + 2 * mu), mu_xy=c(mu_xy), bx=c(bx), by=c(by),
                rho_x=rho_x, rho_y=rho_y, pml=pml, dtype=dtype)


def node(m, x, y):
    """Nearest node indices to the point (x, y)."""
    return int(round((x - m["x"][0]) / m["h"])), int(round((y - m["y"][0]) / m["h"]))


# ---- time stepping ----------------------------------------------------------------
def simulate(m, t_end, src, f0, source="explosive", receivers=(), energy_every=0,
             frame_every=0, on_frame=None):
    """Run the leapfrog scheme until t_end.

    src: source position (m); source: "explosive" (sigma_xx, sigma_yy increments)
    or "force_y" (a vertical point force on the v_y point just above the node).
    receivers: list of (x, y); records div v and curl v at each node every step.
    energy_every: every k steps record the conserved discrete energy (J per m depth).
    on_frame(t, vx, vy): called every frame_every steps.
    """
    nx, ny, h, dt, dtype = m["nx"], m["ny"], m["h"], m["dt"], m["dtype"]
    l2m, lam, muxy, bx, by = m["l2m"], m["lam"], m["mu_xy"], m["bx"], m["by"]
    (axn, bxn), (axh, bxh) = m["pml"]["xn"], m["pml"]["xh"]
    (ayn, byn), (ayh, byh) = m["pml"]["yn"], m["pml"]["yh"]
    axn, bxn, axh, bxh = (a[:, None] for a in (axn, bxn, axh, bxh))
    ayn, byn, ayh, byh = (a[None, :] for a in (ayn, byn, ayh, byh))
    z = lambda *s: np.zeros(s, dtype)
    vx_x, vx_y, vy_x, vy_y = z(nx - 1, ny), z(nx - 1, ny), z(nx, ny - 1), z(nx, ny - 1)
    sxx_x, sxx_y, syy_x, syy_y = z(nx, ny), z(nx, ny), z(nx, ny), z(nx, ny)
    sxy_x, sxy_y = z(nx - 1, ny - 1), z(nx - 1, ny - 1)
    vx, vy = vx_x + vx_y, vy_x + vy_y
    sxx, syy, sxy = sxx_x + sxx_y, syy_x + syy_y, sxy_x + sxy_y
    ih = 1.0 / h
    t0 = 1.5 / f0
    isrc, jsrc = node(m, *src)
    rec = [node(m, *r) for r in receivers]
    nsteps = int(round(t_end / dt))
    trace_div = np.zeros((len(rec), nsteps + 1))
    trace_curl = np.zeros((len(rec), nsteps + 1))
    energy_t, energy = [], []

    # energy weights (compliance), zero where the medium is void
    det = 4 * m["mu"] * (m["lam"] + m["mu"])
    inv_det = np.divide(1.0, det, out=np.zeros_like(det, dtype=float), where=det > 0)
    inv_mu = np.divide(1.0, muxy, out=np.zeros_like(muxy, dtype=float), where=muxy > 0)

    for n in range(nsteps):
        t = n * dt                                         # stresses are at t, velocities at t +- dt/2
        want_E = energy_every and n % energy_every == 0
        if want_E:
            vx_old, vy_old = vx.copy(), vy.copy()
        # --- velocities: rho dv/dt = div sigma (+ force) -----------------------------
        dsxx = (sxx[1:, :] - sxx[:-1, :]) * ih
        dsxy_y = np.diff(np.pad(sxy, ((0, 0), (1, 1))), axis=1) * ih
        vx_x = axh * vx_x + bxh * bx * dsxx
        vx_y = ayn * vx_y + byn * bx * dsxy_y
        dsxy_x = np.diff(np.pad(sxy, ((1, 1), (0, 0))), axis=0) * ih
        dsyy = (syy[:, 1:] - syy[:, :-1]) * ih
        vy_x = axn * vy_x + bxn * by * dsxy_x
        vy_y = ayh * vy_y + byh * by * dsyy
        if source == "force_y":                            # point force (N per m depth), centred at t
            vy_y[isrc, jsrc] += dt * by[isrc, jsrc] * ricker(t, f0, t0) / h ** 2
        vx, vy = vx_x + vx_y, vy_x + vy_y
        if want_E:
            ke = 0.5 * (np.sum(m["rho_x"] * vx_old * vx) + np.sum(m["rho_y"] * vy_old * vy))
            se = 0.5 * np.sum(((m["l2m"] * (sxx ** 2 + syy ** 2) - 2 * m["lam"] * sxx * syy) * inv_det)) \
                + 0.5 * np.sum(sxy ** 2 * inv_mu)
            energy_t.append(t); energy.append((ke + se) * h * h)
        # --- stresses: dsigma/dt = C : grad v ---------------------------------------
        dvx_x = np.diff(np.pad(vx, ((1, 1), (0, 0))), axis=0) * ih     # at nodes
        dvy_y = np.diff(np.pad(vy, ((0, 0), (1, 1))), axis=1) * ih
        sxx_x = axn * sxx_x + bxn * l2m * dvx_x
        sxx_y = ayn * sxx_y + byn * lam * dvy_y
        syy_x = axn * syy_x + bxn * lam * dvx_x
        syy_y = ayn * syy_y + byn * l2m * dvy_y
        dvy_x = (vy[1:, :] - vy[:-1, :]) * ih                           # at (i+1/2, j+1/2)
        dvx_y = (vx[:, 1:] - vx[:, :-1]) * ih
        sxy_x = axh * sxy_x + bxh * muxy * dvy_x
        sxy_y = ayh * sxy_y + byh * muxy * dvx_y
        if source == "explosive":                          # moment-rate line source at t + dt/2
            s = dt * ricker(t + 0.5 * dt, f0, t0) / h ** 2
            sxx_x[isrc, jsrc] += s
            syy_y[isrc, jsrc] += s
        sxx, syy, sxy = sxx_x + sxx_y, syy_x + syy_y, sxy_x + sxy_y

        for k, (i, j) in enumerate(rec):                   # receivers at t + dt/2 (velocity time)
            trace_div[k, n + 1] = (vx[i, j] - vx[i - 1, j] + vy[i, j] - vy[i, j - 1]) * ih
            trace_curl[k, n + 1] = 0.25 * ih * sum(
                vy[a + 1, b] - vy[a, b] - vx[a, b + 1] + vx[a, b] for a in (i - 1, i) for b in (j - 1, j))
        if on_frame is not None and frame_every and (n + 1) % frame_every == 0:
            on_frame((n + 0.5) * dt, vx, vy)

    t_rec = (np.arange(nsteps + 1) - 0.5) * dt
    t_rec[0] = 0.0
    return dict(t=t_rec, div=trace_div, curl=trace_curl, energy_t=np.array(energy_t),
                energy=np.array(energy), fields=(vx, vy, sxx, syy, sxy), nsteps=nsteps)


def div_curl(m, vx, vy):
    """div v at the nodes and curl v averaged to the nodes (interior nodes 1..n-2)."""
    ih = 1.0 / m["h"]
    div = (vx[1:, 1:-1] - vx[:-1, 1:-1] + vy[1:-1, 1:] - vy[1:-1, :-1]) * ih
    c = (vy[1:, :] - vy[:-1, :] - vx[:, 1:] + vx[:, :-1]) * ih
    curl = 0.25 * (c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:])
    return div, curl


def delay(a, b, dt):
    """Time by which trace b lags trace a (cross-correlation peak, parabolic refinement)."""
    n = len(a)
    cc = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n))
    cc = np.concatenate([cc[-n + 1:], cc[:n]])               # lags -(n-1) .. n-1
    k = int(np.argmax(cc))
    y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
    frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return (k - (n - 1) + frac) * dt


def ricker_dd(t, f0, t0):
    """Second time derivative of ricker(t, f0, t0) (same finite support)."""
    x = np.pi * f0 * (t - t0)
    return (np.pi * f0) ** 2 * (-8 * x ** 4 + 24 * x ** 2 - 6) * np.exp(-x ** 2) * ((t > 0) & (t < 2 * t0))


def exact_explosive_div(r, t, f0):
    """Exact div v at distance r from the explosive line source used in simulate()
    (moment rate ricker(t) per unit length, homogeneous unbounded plate, plane strain).

    With M(t) the moment, the dilatation is theta = psi_tt / c_P^2, where
    rho psi_tt = (lambda + 2 mu) lap psi + M delta, so div v = theta_t is the 2D
    wave Green's function G = H(t - r/c) / (2 pi c^2 sqrt(t^2 - r^2/c^2)) convolved
    with M''' = ricker'' (e.g. Aki & Richards 2002):
        div v = 1/(2 pi rho c^4) int_{r/c}^inf ricker''(t - tau) / sqrt(tau^2 - r^2/c^2) dtau.
    The square-root singularity is removed with tau = r/c + u^2."""
    lam, mu, cp, _ = lame()
    t0 = 1.5 / f0
    u = np.linspace(0.0, np.sqrt(2 * t0 + t.max()), 6000)
    w = 2.0 / np.sqrt(2 * r / cp + u ** 2) * (u[1] - u[0])
    w[0] *= 0.5; w[-1] *= 0.5                                     # trapezoid rule
    out = np.array([np.dot(ricker_dd(tt - r / cp - u ** 2, f0, t0), w) for tt in t])
    return out / (2 * np.pi * RHO_AL * cp ** 4)


def window(trace, t, tc, half):
    """Hann window of half-width `half` centred at tc (isolates one arrival)."""
    s = np.clip((t - tc) / half, -1, 1)
    return trace * 0.5 * (1 + np.cos(np.pi * s))


# ---- the showcase run -------------------------------------------------------------
CFG = dict(x0=-55e-3, x1=55e-3, y0=-40e-3, y1=40e-3, h=0.125e-3, hole=(0.0, 0.0, 10e-3),
           src=(-30e-3, 0.0), f0=250e3, t_end=30e-6)
RECEIVERS = [(-30e-3, 12e-3), (-30e-3, 30e-3), (25e-3, 0.0)]
REC_NAMES = ["R1 (12 mm above S)", "R2 (30 mm above S)", "R3 (behind the hole)"]


def run_showcase(frame_every=50, t_first=4e-6):
    m = make_model(CFG["x0"], CFG["x1"], CFG["y0"], CFG["y1"], CFG["h"], hole=CFG["hole"],
                   dtype=np.float32)
    frames = []
    ip = m["npml"]

    def grab(t, vx, vy):
        if t < t_first:                                   # nothing to see before the pulse
            return
        d, c = div_curl(m, vx, vy)
        # crop the PML (div/curl arrays start at node 1)
        frames.append((t, (m["cp"] * d[ip - 1:-(ip - 1), ip - 1:-(ip - 1)]).astype(np.float16),
                       (m["cs"] * c[ip - 1:-(ip - 1), ip - 1:-(ip - 1)]).astype(np.float16)))

    res = simulate(m, CFG["t_end"], CFG["src"], CFG["f0"], "explosive", RECEIVERS,
                   energy_every=10, frame_every=frame_every, on_frame=grab)
    return m, res, frames


def direct_p_check(m, res, half=3e-6):
    """Direct P arrival at R1 and R2 against the exact 2D solution (same Hann window
    around the exact peak for both): the delay R1 -> R2 and the relative L2 waveform misfit."""
    t = res["t"]
    out = dict(exact=[], misfit=[], win=[])
    num_w, ex_w = [], []
    for k in (0, 1):
        r = np.hypot(*(np.subtract(RECEIVERS[k], CFG["src"])))
        ex = exact_explosive_div(r, t, CFG["f0"])
        tc = t[np.argmax(np.abs(ex))]
        a, b = window(res["div"][k], t, tc, half), window(ex, t, tc, half)
        num_w.append(a); ex_w.append(b)
        out["exact"].append(ex); out["win"].append(tc)
        out["misfit"].append(np.linalg.norm(a - b) / np.linalg.norm(b))
    out["delay"] = delay(num_w[0], num_w[1], m["dt"])
    out["delay_exact"] = delay(ex_w[0], ex_w[1], m["dt"])
    r1, r2 = (np.hypot(*(np.subtract(RECEIVERS[k], CFG["src"]))) for k in (0, 1))
    out["delay_ray"] = (r2 - r1) / m["cp"]
    return out


def render(m, res, frames, chk, sym, path):
    ip = m["npml"]
    x, y = m["x"][ip:-ip] * 1e3, m["y"][ip:-ip] * 1e3
    ext = [x[0], x[-1], y[0], y[-1]]
    # fixed colour scale: the peak P amplitude seen at R1 (12 mm from the source)
    scale = 0.8 * np.abs(m["cp"] * res["div"][0]).max()
    colP = np.array([0.10, 0.33, 0.85])
    colS = np.array([0.90, 0.38, 0.05])
    hole = m["hole"]

    def rgb(P, S):
        aP = np.clip(np.abs(P.astype(np.float32)) / scale, 0, 1) ** 0.6
        aS = np.clip(np.abs(S.astype(np.float32)) / scale, 0, 1) ** 0.6
        img = 1 - aP[..., None] * (1 - colP) - aS[..., None] * (1 - colS)
        return np.clip(img, 0, 1).transpose(1, 0, 2)

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig = plt.figure(figsize=(9.0, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.35, 1.0],
                          left=0.06, right=0.985, top=0.9, bottom=0.1, wspace=0.2, hspace=0.45)
    ax = fig.add_subplot(gs[:, 0])
    axr = fig.add_subplot(gs[0, 1])
    axe = fig.add_subplot(gs[1, 1])
    im = ax.imshow(rgb(frames[0][1], frames[0][2]), origin="lower", extent=ext, interpolation="antialiased")
    ax.add_patch(Circle(hole[:2], hole[2] * 1e3, fc="#d5d8de", ec="#1d2330", lw=1.0))
    ax.plot(CFG["src"][0] * 1e3, CFG["src"][1] * 1e3, marker="*", ms=11, color="#1d2330", ls="none")
    ax.text(CFG["src"][0] * 1e3 + 1.5, CFG["src"][1] * 1e3 - 4.5, "S", fontsize=9, color="#1d2330")
    for (rx, ry), lab in zip(RECEIVERS, ["R1", "R2", "R3"]):
        ax.plot(rx * 1e3, ry * 1e3, marker="v", ms=6.5, color="#2e9a4f", ls="none")
        ax.text(rx * 1e3 + 1.6, ry * 1e3 + 0.8, lab, fontsize=8.5, color="#2e9a4f")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.legend(handles=[Patch(color=colP, label="P wave:  $c_P\\,|\\nabla\\cdot\\mathbf{v}|$"),
                       Patch(color=colS, label="S wave:  $c_S\\,|\\nabla\\times\\mathbf{v}|$")],
              loc="upper right", fontsize=8.2, framealpha=0.9)
    ttl = fig.suptitle("", fontsize=11.5, y=0.975)

    # receiver traces, offset; P (div) blue, S (curl) orange, exact direct P dashed
    t_us = res["t"] * 1e6
    offs = [2.0, 1.0, 0.0]
    amp = np.abs(m["cp"] * res["div"]).max(axis=1)
    lines = []
    for k in range(3):
        g = 0.45 / amp[k]
        if k < 2:
            axr.plot(t_us, offs[k] + g * m["cp"] * chk["exact"][k], color="#1d2330", lw=0.8, ls=(0, (2, 2)))
        lp, = axr.plot([], [], color=colP, lw=1.1)
        ls, = axr.plot([], [], color=colS, lw=1.1)
        lines.append((lp, ls, g))
        axr.text(0.3, offs[k] + 0.28, REC_NAMES[k], fontsize=7.6, color="#4b5468")
    cur = axr.axvline(0, color="#1d2330", lw=0.7)
    axr.set_xlim(0, t_us[-1]); axr.set_yticks([])
    axr.set_xlabel("time (µs)")
    axr.set_title("Receivers (normalised; dashed: exact direct P)", fontsize=9.5)
    axr.grid(color="#e8e5dd", lw=0.6)

    Et, Ev = res["energy_t"] * 1e6, res["energy"] / res["energy"].max()
    axe.semilogy(Et, Ev, color="#c4532f", lw=0.8, alpha=0.25)
    le, = axe.semilogy([], [], color="#c4532f", lw=1.6)
    cur2 = axe.axvline(0, color="#1d2330", lw=0.7)
    axe.set_xlim(0, t_us[-1]); axe.set_ylim(1e-5, 3)
    axe.set_xlabel("time (µs)"); axe.set_ylabel("$E/E_{max}$")
    axe.set_title("Elastic energy in the grid (leaves via the PML)", fontsize=9.5)
    axe.grid(color="#e8e5dd", lw=0.6)
    axr.set_ylim(-1.05, 2.6)
    axr.text(0.015, 0.025, f"P delay R1→R2  {chk['delay'] * 1e6:.3f} µs\n"
             f"exact 2D       {chk['delay_exact'] * 1e6:.3f} µs\n"
             f"mirror asymmetry {sym:.0e}",
             transform=axr.transAxes, ha="left", va="bottom", fontsize=7.4, family="monospace",
             bbox=dict(fc="white", ec="#d8d4ca", lw=0.6, alpha=0.92))

    def update(fi):
        t, P, S = frames[fi]
        im.set_data(rgb(P, S))
        ttl.set_text(f"Elastic waves in an aluminium plate hitting a free hole   t = {t * 1e6:5.2f} µs")
        k = np.searchsorted(t_us, t * 1e6)
        for kk, (lp, ls, g) in enumerate(lines):
            lp.set_data(t_us[:k], offs[kk] + g * m["cp"] * res["div"][kk, :k])
            ls.set_data(t_us[:k], offs[kk] + g * m["cs"] * res["curl"][kk, :k])
        cur.set_xdata([t * 1e6] * 2); cur2.set_xdata([t * 1e6] * 2)
        ke = np.searchsorted(Et, t * 1e6)
        le.set_data(Et[:ke], Ev[:ke])
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=WebPWriter(fps=8, quality=80, hold_last_ms=2500), dpi=ANIM_DPI * 0.95)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1024:.0f} kB, {len(frames)} frames)")


def main():
    os.makedirs(IMG, exist_ok=True)
    t0 = time.time()
    lam, mu, cp, cs = lame()
    print(f"aluminium: lambda = {lam / 1e9:.2f} GPa, mu = {mu / 1e9:.2f} GPa, c_P = {cp:.0f} m/s, c_S = {cs:.0f} m/s")
    m, res, frames = run_showcase()
    print(f"grid {m['nx']} x {m['ny']} nodes (h = {m['h'] * 1e3:.3f} mm), dt = {m['dt'] * 1e9:.2f} ns, "
          f"{res['nsteps']} steps in {time.time() - t0:.0f} s")
    chk = direct_p_check(m, res)
    print(f"  direct P R1 -> R2: delay {chk['delay'] * 1e6:.4f} us, exact 2D solution {chk['delay_exact'] * 1e6:.4f} us "
          f"({100 * (chk['delay'] / chk['delay_exact'] - 1):+.2f} %), ray dr/c_P {chk['delay_ray'] * 1e6:.4f} us; "
          f"waveform misfit R1 {100 * chk['misfit'][0]:.2f} %, R2 {100 * chk['misfit'][1]:.2f} %")
    vx, vy, sxx, syy, sxy = res["fields"]
    a = sxx.astype(float)
    sym = np.abs(a - a[:, ::-1]).max() / np.abs(a).max()
    print(f"  mirror symmetry about y = 0 (sigma_xx): max relative asymmetry {sym:.1e}")
    E, Et = res["energy"], res["energy_t"]
    print(f"  energy: peak at {Et[E.argmax()] * 1e6:.1f} us; E(20 us)/E_max = {E[np.searchsorted(Et, 20e-6)] / E.max():.1e}, "
          f"E(end)/E_max = {E[-1] / E.max():.1e}")
    render(m, res, frames, chk, sym, os.path.join(IMG, "showcase_waves.webp"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()