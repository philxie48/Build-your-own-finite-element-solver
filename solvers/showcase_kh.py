"""Showcase: Kelvin-Helmholtz instability of a shear layer (2D incompressible Navier-Stokes).

    python -m solvers.showcase_kh        (from the repository root, about 6 minutes:
                                          ~4.5 min simulation, ~2 min rendering the WebP)

Equations (vorticity-streamfunction form, doubly periodic box Lx x Ly):

    d(omega)/dt + u . grad(omega) = nu lap(omega),     omega = dv/dx - du/dy
    lap(psi) = -omega,   u = d(psi)/dy,  v = -d(psi)/dx   (divergence-free by construction)
    dc/dt + u . grad(c) = kappa lap(c)                  passive dye, kappa = nu (Schmidt 1)

Units: velocity difference across a layer dU = 1 and vorticity thickness
delta_w = dU / max|dU/dy| = 1, so Re = dU delta_w / nu.  The base flow is a double tanh layer
(periodic in y), with the middle band moving right and the outer fluid left:

    U(y) = 1/2 [ tanh(2 (y - Ly/4)) - tanh(2 (y - 3Ly/4)) - 1 ].

Linear (Rayleigh) theory for one tanh layer (Michalke 1964): the fastest-growing wave has
alpha delta_w = 0.889 and grows at 0.1897 dU/delta_w.  The box holds 4 such wavelengths, so
4 vortices roll up per layer; seeded subharmonics (2 and 1 per box) then make them pair.

Scheme (pseudo-spectral, Canuto et al. 2006):
  space   Fourier in x and y; products u.grad(omega) evaluated on the grid and de-aliased with
          the 2/3 rule (wavenumbers above 2/3 of the Nyquist value set to zero)
  time    classical RK4 with an integrating factor exp(-nu k^2 t): viscous decay is exact,
          the step is limited only by advection (CFL)
  Poisson psi_hat = omega_hat / k^2 is exact (diagonal in Fourier space).

Physical example used for the axes: water (nu = 1e-6 m^2/s) with delta_w = 1 cm and Re = 2000,
i.e. dU = 0.2 m/s; the time unit delta_w / dU is 0.05 s.

Output: docs/assets/img/physics/showcase_kh.webp
"""

import os
import time

import numpy as np
import scipy.fft as sfft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")

ALPHA_MAX = 0.8892                  # Michalke (1964): 0.4446 for U = tanh(y), i.e. 0.889 / delta_w
SIGMA_MICHALKE = 0.1897             # max growth rate 0.1897 dU / delta_w (0.0949 for U = (1 + tanh y)/2)
N_WAVES = 4
L_BOX = N_WAVES * 2.0 * np.pi / ALPHA_MAX      # 28.26 delta_w
RE = 2000.0

# physical example (water): 1 delta_w = 1 cm, time unit delta_w / dU = 0.05 s
CM_PER_UNIT, S_PER_UNIT, NU_WATER = 1.0, 0.05, 1e-6


# ---------------------------------------------------------------------------
# Spectral solver
# ---------------------------------------------------------------------------

class SpectralNS2D:
    """2D incompressible Navier-Stokes in vorticity form on a periodic Lx x Ly box,
    Nx x Ny points, with optional passive scalars advected by the same flow.

    The state is kept in Fourier space (rfft2 layout, shape (Nx, Ny//2 + 1); axis 0 = x)."""

    def __init__(self, Nx, Ny, Lx, Ly, nu, kappa=None, dealias=True):
        self.Nx, self.Ny, self.Lx, self.Ly, self.nu = Nx, Ny, Lx, Ly, nu
        self.kappa = nu if kappa is None else kappa
        kx = 2.0 * np.pi * sfft.fftfreq(Nx, Lx / Nx)
        ky = 2.0 * np.pi * sfft.rfftfreq(Ny, Ly / Ny)
        self.kx, self.ky = kx[:, None], ky[None, :]
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.inv_k2 = np.zeros_like(self.k2)
        self.inv_k2[self.k2 > 0] = 1.0 / self.k2[self.k2 > 0]        # mean of psi = 0
        if dealias:   # 2/3 rule: keep |m| < N/3 in each direction (m = integer wave number)
            mx = np.abs(sfft.fftfreq(Nx, 1.0 / Nx))[:, None]
            my = sfft.rfftfreq(Ny, 1.0 / Ny)[None, :]
            self.mask = ((mx < Nx / 3.0) & (my < Ny / 3.0)).astype(float)
        else:
            self.mask = np.ones_like(self.k2)
        self.shape = (Nx, Ny)
        # derivative operators with the de-aliasing mask folded in (saves array passes)
        self.ikx_m = 1j * self.kx * self.mask
        self.iky_m = 1j * self.ky * self.mask
        self.u_op = 1j * self.ky * self.inv_k2 * self.mask         # omega_hat -> u_hat
        self.v_op = -1j * self.kx * self.inv_k2 * self.mask        # omega_hat -> v_hat
        self.kmax = np.sqrt((np.abs(self.kx) * self.mask).max() ** 2 + (self.ky * self.mask).max() ** 2)

    # -- transforms -----------------------------------------------------------
    def fft(self, f):
        return sfft.rfft2(f, workers=-1)

    def ifft(self, fh):
        return sfft.irfft2(fh, s=self.shape, workers=-1)

    def velocity(self, wh):
        """Grid velocity (u, v) from the vorticity transform: psi_hat = omega_hat / k^2."""
        ph = wh * self.inv_k2
        return self.ifft(1j * self.ky * ph), self.ifft(-1j * self.kx * ph)

    def rhs(self, wh, chs):
        """Advection terms -u.grad(omega) and -u.grad(c) in Fourier space, de-aliased:
        inputs truncated to |m| < N/3, product formed on the grid, result truncated again."""
        u, v = self.ifft(self.u_op * wh), self.ifft(self.v_op * wh)
        out = []
        for fh in [wh] + list(chs):
            adv = u * self.ifft(self.ikx_m * fh)
            adv += v * self.ifft(self.iky_m * fh)
            out.append(-self.mask * self.fft(adv))
        return out[0], out[1:]

    def step(self, wh, chs, dt):
        """One integrating-factor RK4 step (Trefethen 2000, programme 27 form):
        with E = exp(-nu k^2 dt/2) the linear (viscous) part is integrated exactly."""
        Ew, Ew2 = self._factors(dt, self.nu)
        Ec, Ec2 = self._factors(dt, self.kappa)
        a, ac = self.rhs(wh, chs)
        b, bc = self.rhs(Ew * (wh + 0.5 * dt * a), [Ec * (c + 0.5 * dt * x) for c, x in zip(chs, ac)])
        c_, cc = self.rhs(Ew * wh + 0.5 * dt * b, [Ec * c + 0.5 * dt * x for c, x in zip(chs, bc)])
        d, dc = self.rhs(Ew2 * wh + dt * Ew * c_, [Ec2 * c + dt * Ec * x for c, x in zip(chs, cc)])
        wh_new = Ew2 * wh + dt / 6.0 * (Ew2 * a + 2.0 * Ew * (b + c_) + d)
        chs_new = [Ec2 * c + dt / 6.0 * (Ec2 * x1 + 2.0 * Ec * (x2 + x3) + x4)
                   for c, x1, x2, x3, x4 in zip(chs, ac, bc, cc, dc)]
        return wh_new, chs_new

    def _factors(self, dt, diff):
        """exp(-diff k^2 dt/2) and its square, cached per (dt, diffusivity)."""
        key = (dt, diff)
        if not hasattr(self, "_fcache"):
            self._fcache = {}
        if key not in self._fcache:
            E = np.exp(-diff * self.k2 * 0.5 * dt)
            self._fcache[key] = (E, E * E)
        return self._fcache[key]

    # -- diagnostics ------------------------------------------------------------
    def _mean_sq(self, fh):
        """Domain mean of f^2 from its rfft2 transform (Parseval; the ky = 0 and Nyquist
        columns appear once, all others stand for a conjugate pair)."""
        w = np.full(fh.shape[1], 2.0)
        w[0] = 1.0
        if self.Ny % 2 == 0:
            w[-1] = 1.0
        return float(np.sum(w[None, :] * np.abs(fh) ** 2)) / (self.Nx * self.Ny) ** 2

    def energy(self, wh):
        """Kinetic energy per unit area, E = 1/2 <u^2 + v^2> = 1/2 <|k|^2 |psi_hat|^2>."""
        return 0.5 * self._mean_sq(wh * np.sqrt(self.inv_k2))

    def enstrophy(self, wh):
        """Z = 1/2 <omega^2>."""
        return 0.5 * self._mean_sq(wh)

    def mode_energy(self, wh, m):
        """Kinetic energy carried by streamwise wave number m (all ky): measures the
        amplitude of the perturbation with m wavelengths per box."""
        w = np.full(wh.shape[1], 2.0)
        w[0] = 1.0
        if self.Ny % 2 == 0:
            w[-1] = 1.0
        rows = [m, -m] if m else [0]
        e = sum(np.sum(w * self.inv_k2[r] * np.abs(wh[r]) ** 2) for r in rows)
        return 0.5 * float(e) / (self.Nx * self.Ny) ** 2

    def max_speed(self, wh):
        u, v = self.velocity(wh)
        return float(np.sqrt(u * u + v * v).max())


# ---------------------------------------------------------------------------
# Shear layer set-up and linear stability
# ---------------------------------------------------------------------------

def base_profile(y, Ly):
    """Double tanh layer U(y), its derivative and second derivative (dU = delta_w = 1)."""
    t1, t2 = np.tanh(2.0 * (y - 0.25 * Ly)), np.tanh(2.0 * (y - 0.75 * Ly))
    U = 0.5 * (t1 - t2 - 1.0)
    dU = (1.0 - t1 ** 2) - (1.0 - t2 ** 2)
    d2U = -4.0 * t1 * (1.0 - t1 ** 2) + 4.0 * t2 * (1.0 - t2 ** 2)
    return U, dU, d2U


def shear_layer(sol, amps, seed=0, width=1.0):
    """Initial vorticity (Fourier) and dye for the double layer plus a perturbation.

    amps: {m: amplitude} for the streamwise wave numbers to seed; each layer gets a
    streamfunction bump  psi' = a cos(2 pi m x / Lx + phase) exp(-(y - y_layer)^2 / width^2)
    with a random phase per layer and mode (so the two layers evolve differently)."""
    rng = np.random.default_rng(seed)
    x = np.arange(sol.Nx) * sol.Lx / sol.Nx
    y = np.arange(sol.Ny) * sol.Ly / sol.Ny
    X, Y = np.meshgrid(x, y, indexing="ij")
    U, dU, _ = base_profile(Y, sol.Ly)
    psi = np.zeros_like(X)
    for yl in (0.25 * sol.Ly, 0.75 * sol.Ly):
        env = np.exp(-((Y - yl) / width) ** 2)
        for m, a in amps.items():
            psi += a * np.cos(2.0 * np.pi * m * X / sol.Lx + rng.uniform(0, 2 * np.pi)) * env
    wh = sol.fft(-dU) + sol.k2 * sol.fft(psi)          # omega = -U'(y) + (-lap psi')
    dye = U + 0.5                                       # 1 in the middle band, 0 outside
    return wh, sol.fft(dye)


def linear_growth(alpha, Ny, Ly, nu=0.0, t_base=0.0):
    """Temporal linear stability of the double tanh layer in the periodic box, with the
    Fourier collocation method in y.  A perturbation omega'(x, y, t) = w(y) exp(i alpha x + s t)
    of the frozen base flow obeys

        s w = -i alpha U w + i alpha Omega'(y) psi + nu (D^2 - alpha^2) w,
        (alpha^2 - D^2) psi = w,          Omega = -U'  (base vorticity),

    which is the Rayleigh equation for nu = 0 and its viscous (Orr-Sommerfeld-type) version
    otherwise.  With t_base > 0 the base profile is the one viscosity has produced by time
    t_base (U(y) diffused exactly: each Fourier mode times exp(-nu ky^2 t_base)), so the slow
    thickening of the layer can be followed quasi-steadily.
    Returns the eigenvalue with the largest real part (growth rate, frequency)."""
    y = np.arange(Ny) * Ly / Ny
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, Ly / Ny)
    Uh = np.fft.fft(base_profile(y, Ly)[0]) * np.exp(-nu * ky ** 2 * t_base)
    U = np.fft.ifft(Uh).real
    d2U = np.fft.ifft(-ky ** 2 * Uh).real
    Fm = np.fft.fft(np.eye(Ny), axis=0)                 # DFT matrix
    Fi = np.fft.ifft(np.eye(Ny), axis=0)
    Kinv = Fi @ np.diag(1.0 / (ky ** 2 + alpha ** 2)) @ Fm
    Lap = Fi @ np.diag(-(ky ** 2 + alpha ** 2)) @ Fm
    A = -1j * alpha * np.diag(U) + 1j * alpha * np.diag(-d2U) @ Kinv + nu * Lap
    ev = np.linalg.eigvals(A)
    i = int(np.argmax(ev.real))
    return ev[i].real, ev[i].imag


def fit_growth(t, e, lo, hi):
    """Growth rate sigma from a least-squares fit of log(E_m) = 2 sigma t + c for t in [lo, hi]."""
    sel = (t >= lo) & (t <= hi)
    return 0.5 * np.polyfit(t[sel], np.log(e[sel]), 1)[0]


# ---------------------------------------------------------------------------
# Showcase run and animation
# ---------------------------------------------------------------------------

AMPS = {4: 2e-4, 2: 1e-4, 1: 5e-5}                     # fundamental and two subharmonics


def run_showcase(N=384, t_end=228.0, n_frames=58, re=RE, cfl=2.0, dt_diag=0.5, dye=True):
    """March the shear layer to t_end, storing diagnostics every dt_diag and n_frames frames.

    The time step adapts to the flow: within each diagnostic interval it is the largest
    dt = dt_diag / n with dt * max|u| * k_max <= cfl (RK4 is stable on the imaginary axis
    up to 2.83; k_max = |k| at the corner of the de-aliased square)."""
    sol = SpectralNS2D(N, N, L_BOX, L_BOX, 1.0 / re)
    wh, dyeh = shear_layer(sol, AMPS, seed=3)
    ch = [dyeh] if dye else []
    n_diag = int(round(t_end / dt_diag))
    frame_every = n_diag // (n_frames - 1)
    hist = {k: [] for k in ("t", "E", "Z", "E1", "E2", "E4", "umax", "dt")}
    frames, steps = [], 0
    for n in range(n_diag + 1):
        umax = sol.max_speed(wh)
        hist["t"].append(n * dt_diag)
        hist["E"].append(sol.energy(wh))
        hist["Z"].append(sol.enstrophy(wh))
        for m in (1, 2, 4):
            hist[f"E{m}"].append(sol.mode_energy(wh, m))
        hist["umax"].append(umax)
        if n % frame_every == 0:
            frames.append((n * dt_diag, sol.ifft(wh).astype(np.float32),
                           sol.ifft(ch[0]).astype(np.float32) if dye else None))
        if n == n_diag:
            break
        nsub = int(np.ceil(dt_diag * 1.1 * umax * sol.kmax / cfl))     # 10 % margin for growth
        dt = dt_diag / nsub
        hist["dt"].append(dt)
        for _ in range(nsub):
            wh, ch = sol.step(wh, ch, dt)
        steps += nsub
    hist = {k: np.array(v) for k, v in hist.items()}
    hist["steps"] = steps
    return sol, frames, hist


def render(frames, hist, sigma_lin, sigma_meas, fit_window, path, N):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from .anim import WebPWriter, ANIM_DPI

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    Lcm = L_BOX * CM_PER_UNIT
    wscale = 1.0 / S_PER_UNIT                         # vorticity unit dU/delta_w = 20 1/s
    t_s = hist["t"] * S_PER_UNIT
    E0, Z0 = hist["E"][0], hist["Z"][0]

    fig = plt.figure(figsize=(7.8, 6.6))
    ax_w = fig.add_axes([0.075, 0.39, 0.35, 0.43])
    cax_w = fig.add_axes([0.435, 0.39, 0.012, 0.43])
    ax_c = fig.add_axes([0.545, 0.39, 0.35, 0.43])
    cax_c = fig.add_axes([0.905, 0.39, 0.012, 0.43])
    ax_m = fig.add_axes([0.105, 0.07, 0.37, 0.215])
    ax_e = fig.add_axes([0.59, 0.07, 0.37, 0.215])

    wlim = 1.0 * wscale
    t0, w0, c0 = frames[0]
    im_w = ax_w.imshow(w0.T * wscale, origin="lower", extent=[0, Lcm, 0, Lcm], cmap="RdBu_r",
                       vmin=-wlim, vmax=wlim, interpolation="antialiased")
    im_c = ax_c.imshow(c0.T, origin="lower", extent=[0, Lcm, 0, Lcm], cmap="viridis",
                       vmin=0.0, vmax=1.0, interpolation="antialiased")
    for ax, title in ((ax_w, "vorticity ω (red = counter-clockwise)"), (ax_c, "passive dye c (1 = middle band)")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("x (cm)")
    ax_w.set_ylabel("y (cm)")
    ax_c.set_yticklabels([])                           # same y axis as the vorticity panel
    fig.colorbar(im_w, cax=cax_w).set_label("ω (1/s)")
    fig.colorbar(im_c, cax=cax_c).set_label("c")

    # mode energies with the linear-theory slope
    lines_m = {}
    for m, col, lab in ((4, "#c4532f", "4 waves (roll-up)"), (2, "#2f6db5", "2 waves (1st pairing)"),
                        (1, "#2e9a4f", "1 wave (2nd pairing)")):
        lines_m[m], = ax_m.semilogy([], [], color=col, lw=1.4, label=lab)
    lo, hi = fit_window
    sel = (hist["t"] >= lo) & (hist["t"] <= hi)
    tt = hist["t"][sel]
    e_ref = hist["E4"][sel][len(tt) // 2] * np.exp(2 * sigma_lin * (tt - tt[len(tt) // 2]))
    ax_m.semilogy(tt * S_PER_UNIT, e_ref * 3.0, "k--", lw=1.0,
                  label=f"linear theory e^(2σt), σ = {sigma_lin:.3f} ΔU/δω")
    ax_m.set_xlim(0, t_s[-1])
    ymin = max(min(hist["E1"].min(), hist["E4"].min()) * 0.5, 1e-14)
    ax_m.set_ylim(ymin, max(hist[f"E{m}"].max() for m in (1, 2, 4)) * 4.0)
    ax_m.set_xlabel("t (s)")
    ax_m.set_ylabel("mode energy / ΔU²")
    ax_m.set_title("energy by number of waves in the box", loc="left")
    ax_m.legend(fontsize=6.5, loc="lower right", frameon=False)
    ax_m.grid(alpha=0.3)

    line_E, = ax_e.plot([], [], color="#1d2330", lw=1.5, label="kinetic energy E/E₀")
    line_Z, = ax_e.plot([], [], color="#d9822b", lw=1.5, label="enstrophy Z/Z₀")
    ax_e.set_xlim(0, t_s[-1])
    zr = hist["Z"] / Z0
    ax_e.set_ylim(min(0.9, zr.min() - 0.02), max(1.02, zr.max() * 1.05))
    ax_e.set_xlabel("t (s)")
    ax_e.set_title("kinetic energy and enstrophy", loc="left")
    ax_e.legend(fontsize=7, loc="lower left", frameon=False)
    ax_e.grid(alpha=0.3)

    head = fig.text(0.02, 0.985, "", fontsize=11, weight="bold", va="top")
    fig.text(0.02, 0.945, f"2D Navier–Stokes, pseudo-spectral {N}×{N}, 2/3 de-aliasing, RK4 with integrating factor. "
             f"Water: δω = 1 cm,\nΔU = 20 cm/s, Re = ΔU δω/ν = {RE:.0f}. Box: 4 most-unstable wavelengths, periodic.",
             fontsize=8, va="top", linespacing=1.35)
    sub = fig.text(0.02, 0.885, "", fontsize=8, va="top", family="monospace")

    def draw(j):
        t, w, c = frames[j]
        im_w.set_data(w.T * wscale)
        im_c.set_data(c.T)
        k = np.searchsorted(hist["t"], t, side="right")
        for m, ln in lines_m.items():
            ln.set_data(t_s[:k], hist[f"E{m}"][:k])
        line_E.set_data(t_s[:k], hist["E"][:k] / E0)
        line_Z.set_data(t_s[:k], hist["Z"][:k] / Z0)
        head.set_text(f"Kelvin–Helmholtz roll-up and vortex pairing    t = {t * S_PER_UNIT:5.2f} s")
        sub.set_text(f"E/E₀ = {hist['E'][k - 1] / E0:.4f}  Z/Z₀ = {hist['Z'][k - 1] / Z0:.4f}  "
                     f"growth rate: measured {sigma_meas:.4f}, linear theory {sigma_lin:.4f} ΔU/δω")
        return [im_w, im_c, head, sub, line_E, line_Z] + list(lines_m.values())

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(path, writer=WebPWriter(fps=7, quality=74, hold_last_ms=2500), dpi=ANIM_DPI)
    plt.close(fig)


def quasi_steady_theory(window, re=RE, n=9):
    """Linear growth rate of the 4-wave mode averaged over the fit window, following the
    base profile as viscosity thickens it (sigma falls from 0.1865 to ~0.18 by t = 25)."""
    alpha = 2.0 * np.pi * N_WAVES / L_BOX
    ts = np.linspace(window[0], window[1], n)
    return float(np.mean([linear_growth(alpha, 256, L_BOX, 1.0 / re, t)[0] for t in ts]))


def main(N=384):
    t0 = time.time()
    print(f"Kelvin-Helmholtz showcase: {N} x {N}, box {L_BOX:.2f} delta_w, Re = {RE:.0f}")
    alpha = 2.0 * np.pi * N_WAVES / L_BOX
    s_inv, _ = linear_growth(alpha, 256, L_BOX, 0.0)
    s_vis, _ = linear_growth(alpha, 256, L_BOX, 1.0 / RE)
    window = (5.0, 25.0)
    s_qs = quasi_steady_theory(window)
    print(f"  linear theory at alpha = {alpha:.4f}: inviscid {s_inv:.5f} (Michalke 0.1897), "
          f"Re = {RE:.0f} frozen profile {s_vis:.5f}, thickening profile averaged over t in {window}: "
          f"{s_qs:.5f}  [{time.time() - t0:.1f} s]")
    sol, frames, hist = run_showcase(N)
    s_meas = fit_growth(hist["t"], hist["E4"], *window)
    print(f"  {hist['steps']} RK4 steps to t = {hist['t'][-1]:.0f} delta_w/dU in {time.time() - t0:.1f} s; "
          f"dt {hist['dt'].min():.4f}..{hist['dt'].max():.4f}, max |u| = {hist['umax'].max():.3f}")
    print(f"  measured growth of the 4-wave mode, t in {window}: {s_meas:.5f} vs linear {s_qs:.5f} "
          f"({100 * (s_meas / s_qs - 1):+.2f} %)")
    print(f"  E/E0 = {hist['E'][-1] / hist['E'][0]:.4f}, Z/Z0 = {hist['Z'][-1] / hist['Z'][0]:.4f}, "
          f"Z monotone: {bool(np.all(np.diff(hist['Z']) <= 1e-12 * hist['Z'][0]))}")
    w = frames[-1][1].astype(float)
    P = np.abs(np.fft.rfft2(w)) ** 2
    shell = np.rint(np.maximum(np.abs(np.fft.fftfreq(N, 1.0 / N))[:, None],
                               np.fft.rfftfreq(N, 1.0 / N)[None, :])).astype(int)
    spec = np.bincount(shell.ravel(), P.ravel())
    print(f"  resolution: enstrophy spectrum at the de-aliasing cut-off / peak = "
          f"{spec[N // 3 - 1] / spec[1:].max():.1e}")
    os.makedirs(IMG, exist_ok=True)
    path = os.path.join(IMG, "showcase_kh.webp")
    render(frames, hist, s_qs, s_meas, window, path, N)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1024:.0f} kB)")
    print(f"total runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
