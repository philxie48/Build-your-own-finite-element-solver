"""Showcase: reaction-diffusion pattern formation (Gray-Scott model, Pearson 1993).

    python -m solvers.showcase_turing        (from the repository root, about 4-5 minutes)

Two species diffuse (Fick's law, each with its own diffusivity) and react:

    du/dt = Du lap(u) - u v^2 + F (1 - u)          u: substrate, fed at rate F
    dv/dt = Dv lap(v) + u v^2 - (F + k) v          v: autocatalyst, removed at rate F + k

on a periodic square, with Pearson's (1993) dimensionless values Du = 2e-5, Dv = 1e-5 and a
2.5 x 2.5 domain.  Three runs with the SAME diffusivities and different feed/kill rates (F, k):

  A  self-replicating spots  F = 0.0367, k = 0.0649   from a local square perturbation (Pearson)
  B  labyrinthine stripes    F = 0.029,  k = 0.057    from the same local perturbation
  C  Turing instability      F = 0.055,  k = 0.062    from the uniform (u*, v*) state + 0.1 % noise

A and B start from the stable "red" state u = 1, v = 0: a finite kick is needed, and the
patterns are not small-amplitude Turing modes.  In C the uniform state u*, v* is stable to
uniform perturbations but unstable to a band of wavenumbers because Du > Dv (Turing 1952);
the pattern wavelength is then set by the fastest-growing mode of the linear analysis.

Scheme (pseudo-spectral, Strang splitting, second order in time):
  diffusion  exactly in Fourier space:  u_hat <- exp(-D q^2 dt) u_hat     (no stability limit)
  reaction   pointwise, classical RK4
  step       D(dt/2) R(dt) D(dt/2), consecutive half diffusions merged into one.

Physical units: the model is dimensionless.  Taking Dv = 1e-9 m^2/s (a small molecule in water)
and a time unit of 1 s makes the length unit sqrt(1e-9 / 1e-5) m = 1 cm: the domain is 25 mm
wide and t = 10^4 is 2.8 h.

Output: docs/assets/img/physics/showcase_turing.webp
"""

import os
import time

import numpy as np
import scipy.fft as sfft
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "assets", "img", "physics")

DU, DV = 2e-5, 1e-5                 # Pearson (1993), ratio 2
L_BOX = 2.5                         # domain side (dimensionless; 25 mm with the scaling above)
MM_PER_UNIT = 10.0                  # 1 length unit = 1 cm = 10 mm
CASES = (                           # (label, F, k, initial state)
    ("A  self-replicating spots", 0.0367, 0.0649, "pearson"),
    ("B  labyrinthine stripes", 0.029, 0.057, "pearson"),
    ("C  Turing instability", 0.055, 0.062, "turing"),
)


# ---------------------------------------------------------------------------
# Uniform states and linear stability (the Turing analysis)
# ---------------------------------------------------------------------------

def uniform_states(F, k):
    """Spatially uniform steady states: the trivial 'red' state (1, 0) and, when
    F >= 4 (F + k)^2, the two nontrivial ones from  u v = F + k,  v = F (1 - u) / (F + k):
        u = [1 -/+ sqrt(1 - 4 (F + k)^2 / F)] / 2.
    Returned as a list [(u, v), ...]; the first nontrivial entry (small u, large v) is the
    one that can be Turing unstable."""
    states = [(1.0, 0.0)]
    disc = 1.0 - 4.0 * (F + k) ** 2 / F
    if disc >= 0:
        for sgn in (-1.0, 1.0):
            u = 0.5 * (1.0 + sgn * np.sqrt(disc))
            states.append((u, F * (1.0 - u) / (F + k)))
    return states


def jacobian(F, k, u, v):
    """Reaction Jacobian [[f_u, f_v], [g_u, g_v]] at (u, v)."""
    return np.array([[-v * v - F, -2.0 * u * v],
                     [v * v, 2.0 * u * v - (F + k)]])


def growth_rate(q, F, k, Du, Dv, state):
    """Largest real part of the eigenvalues of J - diag(Du, Dv) q^2 (vectorised in q).
    A Fourier mode exp(i q.x) of a small perturbation grows like exp(growth_rate t)."""
    J = jacobian(F, k, *state)
    q2 = np.asarray(q, dtype=float) ** 2
    a, d = J[0, 0] - Du * q2, J[1, 1] - Dv * q2
    tr, det = a + d, a * d - J[0, 1] * J[1, 0]
    return (0.5 * (tr + np.sqrt(tr * tr - 4.0 * det + 0j))).real


def fastest_mode(F, k, Du, Dv, state, qmax=400.0):
    """Wavenumber q* and growth rate of the fastest-growing mode (scan, then refine)."""
    q = np.linspace(0.0, qmax, 8001)
    i = int(np.argmax(growth_rate(q, F, k, Du, Dv, state)))
    res = minimize_scalar(lambda x: -growth_rate(x, F, k, Du, Dv, state),
                          bounds=(max(q[i] - 0.1, 0.0), q[i] + 0.1), method="bounded",
                          options={"xatol": 1e-10})
    return res.x, -res.fun


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class GrayScott:
    """Pseudo-spectral Gray-Scott solver on a periodic N x N grid of side L.

    F and k may be arrays of shape (B, 1, 1) to advance B independent runs at once
    (fields then have shape (B, N, N))."""

    def __init__(self, N, L, Du=DU, Dv=DV, F=0.0367, k=0.0649, dt=1.0, reaction="rk4",
                 dtype=np.float64):
        self.N, self.L, self.h = N, L, L / N
        self.Du, self.Dv, self.dt = Du, Dv, dt
        self.F, self.k = np.asarray(F, dtype), np.asarray(k, dtype)
        self.reaction, self.dtype = reaction, dtype
        q = 2.0 * np.pi * sfft.fftfreq(N, self.h)            # angular wavenumbers
        qr = 2.0 * np.pi * sfft.rfftfreq(N, self.h)
        self.q2 = q[:, None] ** 2 + qr[None, :] ** 2
        # exact diffusion propagators for a full and a half step
        self.Eu = {f: np.exp(-Du * self.q2 * dt * f).astype(dtype) for f in (0.5, 1.0)}
        self.Ev = {f: np.exp(-Dv * self.q2 * dt * f).astype(dtype) for f in (0.5, 1.0)}

    def diffuse(self, u, v, frac=1.0):
        """Exact solution of u_t = Du lap(u), v_t = Dv lap(v) over frac * dt."""
        s = u.shape[-2:]
        u = sfft.irfft2(sfft.rfft2(u, workers=-1) * self.Eu[frac], s=s, workers=-1)
        v = sfft.irfft2(sfft.rfft2(v, workers=-1) * self.Ev[frac], s=s, workers=-1)
        return u, v

    def rates(self, u, v):
        """Reaction rates (f, g); written with in-place operations to limit temporaries."""
        r = u * v
        r *= v                                   # u v^2
        f = 1.0 - u
        f *= self.F
        f -= r                                   # F (1 - u) - u v^2
        g = v * (self.F + self.k)
        np.subtract(r, g, out=g)                 # u v^2 - (F + k) v
        return f, g

    def react(self, u, v):
        """Pointwise reaction ODE over one dt (RK4, or Heun's RK2 for a cheaper check)."""
        dt = self.dt
        a1, b1 = self.rates(u, v)
        if self.reaction == "rk2":
            a2, b2 = self.rates(u + dt * a1, v + dt * b1)
            return u + 0.5 * dt * (a1 + a2), v + 0.5 * dt * (b1 + b2)
        a2, b2 = self.rates(u + 0.5 * dt * a1, v + 0.5 * dt * b1)
        a3, b3 = self.rates(u + 0.5 * dt * a2, v + 0.5 * dt * b2)
        a4, b4 = self.rates(u + dt * a3, v + dt * b3)
        return (u + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4),
                v + dt / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4))

    def advance(self, u, v, nsteps):
        """nsteps Strang steps D(dt/2) R D(dt/2); the inner half diffusions are merged."""
        if nsteps <= 0:
            return u, v
        u, v = self.diffuse(u, v, 0.5)
        for n in range(nsteps):
            u, v = self.react(u, v)
            u, v = self.diffuse(u, v, 0.5 if n == nsteps - 1 else 1.0)
        return u, v


def pearson_initial(N, L, seed=0, batch=None):
    """Pearson's start: u = 1, v = 0 everywhere except a centred square of side 0.195 L/2.5
    (20 of 256 points in his grid) set to u = 1/2, v = 1/4; then +-1 % multiplicative noise."""
    rng = np.random.default_rng(seed)
    shape = (N, N) if batch is None else (batch, N, N)
    u, v = np.ones(shape), np.zeros(shape)
    x = (np.arange(N) + 0.5) * L / N
    box = np.abs(x - 0.5 * L) < 0.5 * 20 * 2.5 / 256
    sq = box[:, None] & box[None, :]
    u[..., sq], v[..., sq] = 0.5, 0.25
    u *= 1.0 + 0.01 * (2.0 * rng.random(shape) - 1.0)
    v *= 1.0 + 0.01 * (2.0 * rng.random(shape) - 1.0)
    return u, v


def turing_initial(N, F, k, amp=1e-3, seed=0):
    """Uniform Turing-unstable state (u*, v*) plus small additive white noise."""
    rng = np.random.default_rng(seed)
    us, vs = uniform_states(F, k)[1]
    return (us + amp * (2.0 * rng.random((N, N)) - 1.0),
            vs + amp * (2.0 * rng.random((N, N)) - 1.0))


def radial_spectrum(f, L):
    """Shell-averaged power spectrum of a periodic field (mean removed).
    Shell m collects wave vectors with |q| L / (2 pi) in [m - 1/2, m + 1/2).
    Returns q_m = 2 pi m / L and the mean |f_hat|^2 per shell."""
    N = f.shape[0]
    P = np.abs(np.fft.fft2(f - f.mean())) ** 2
    m = np.fft.fftfreq(N, 1.0 / N)
    shell = np.rint(np.hypot(m[:, None], m[None, :])).astype(int).ravel()
    nmax = N // 2
    sel = shell <= nmax
    sums = np.bincount(shell[sel], P.ravel()[sel], minlength=nmax + 1)
    cnt = np.bincount(shell[sel], minlength=nmax + 1)
    with np.errstate(invalid="ignore"):
        spec = np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)
    return 2.0 * np.pi * np.arange(nmax + 1) / L, spec


def dominant_wavelength(f, L):
    """Wavelength 2 pi / q of the peak shell of the radial spectrum (shell 0 excluded).
    The resolution is one shell, dq = 2 pi / L."""
    q, s = radial_spectrum(f, L)
    m = 1 + int(np.argmax(s[1:]))
    return 2.0 * np.pi / q[m], q[m]


# ---------------------------------------------------------------------------
# Showcase run and animation
# ---------------------------------------------------------------------------

def frame_steps(t_end, n_frames, dt, t_first):
    """Step numbers of the frames: 0, then geometrically spaced from t_first to t_end."""
    n = np.round(np.geomspace(t_first, t_end, n_frames - 1) / dt).astype(int)
    for i in range(1, len(n)):                   # strictly increasing
        n[i] = max(n[i], n[i - 1] + 1)
    return np.concatenate([[0], n])


def run_case(case, N, t_end, n_frames, dt=1.0, t_first=100.0, dtype=np.float32):
    """One case; returns a list of frames (t, v, <u>, <v>).  Single precision halves the
    memory traffic (the run is memory bound); the tests use double precision."""
    label, F, k, init = case
    sol = GrayScott(N, L_BOX, DU, DV, F, k, dt, dtype=dtype)
    if init == "turing":
        u, v = turing_initial(N, F, k, seed=2)
    else:
        u, v = pearson_initial(N, L_BOX, seed=1)
    u, v = u.astype(dtype), v.astype(dtype)
    frames, n_now = [], 0
    for n in frame_steps(t_end, n_frames, dt, t_first):
        u, v = sol.advance(u, v, int(n - n_now))
        n_now = int(n)
        frames.append((n_now * dt, v.astype(np.float64), float(u.mean(dtype=np.float64)),
                       float(v.mean(dtype=np.float64))))
    return frames


T_END = (24000, 9000, 5000)        # per case: spots spread slowly, the Turing pattern is fastest
N_GRID, N_FRAMES = 400, 52


def render(runs, path, lam_lin):
    """Three panels; each case runs on its own clock (frame j shows each case at its own
    geometric time), so each panel carries its own time stamp."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from .anim import WebPWriter, ANIM_DPI

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
    Lmm = L_BOX * MM_PER_UNIT
    fig = plt.figure(figsize=(7.8, 4.3))
    axes = [fig.add_axes([0.07 + 0.28 * i, 0.30, 0.25, 0.4535]) for i in range(3)]
    cax = fig.add_axes([0.89, 0.30, 0.012, 0.4535])
    ims, txt = [], []
    for i, ax in enumerate(axes):
        im = ax.imshow(runs[i][0][1].T, origin="lower", extent=[0, Lmm, 0, Lmm],
                       cmap="magma", vmin=0.0, vmax=0.45, interpolation="antialiased")
        ims.append(im)
        ax.set_title(f"{CASES[i][0][0]}: {CASES[i][0][3:]}\nF = {CASES[i][1]}, k = {CASES[i][2]}", loc="left")
        ax.set_xlabel("x (mm)", labelpad=1)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0, 10, 20])
        if i == 0:
            ax.set_ylabel("y (mm)")
        else:
            ax.set_yticklabels([])
        txt.append(ax.text(0.0, -0.21, "", transform=ax.transAxes, fontsize=8, va="top",
                           family="monospace", linespacing=1.3))
    cb = fig.colorbar(ims[0], cax=cax)
    cb.set_label("autocatalyst v")
    fig.text(0.02, 0.965, "Gray–Scott reaction–diffusion: same diffusivities, three feed/kill rates",
             fontsize=10.5, va="top", weight="bold")
    fig.text(0.02, 0.905, f"{N_GRID}² periodic grid, 25 mm box, Du = 2 Dv = 2×10⁻⁹ m²/s; "
             f"exact (spectral) diffusion + RK4 reaction, Strang splitting", fontsize=8, va="top")

    def draw(j):
        for i in range(3):
            t, v, um, vm = runs[i][j]
            ims[i].set_data(v.T)
            s = f"t = {t / 3600:5.2f} h\n<u> = {um:.3f}  <v> = {vm:.3f}"
            if CASES[i][3] == "turing":
                if v.std() > 0.01:
                    lam, _ = dominant_wavelength(v, L_BOX)
                    s += f"\nwavelength {lam * MM_PER_UNIT:.2f} mm\n(linear theory {lam_lin:.2f} mm)"
                else:
                    s += "\nwavelength: no pattern yet\n"
            txt[i].set_text(s)
        return ims + txt

    anim = FuncAnimation(fig, draw, frames=len(runs[0]), blit=False)
    anim.save(path, writer=WebPWriter(fps=7, quality=72, hold_last_ms=2500), dpi=ANIM_DPI)
    plt.close(fig)


def main():
    t0 = time.time()
    print(f"Gray-Scott showcase (Pearson 1993: Du = {DU}, Dv = {DV}, box {L_BOX}), {N_GRID}^2 grid")
    Fc, kc = CASES[2][1], CASES[2][2]
    st = uniform_states(Fc, kc)[1]
    qs, ss = fastest_mode(Fc, kc, DU, DV, st)
    print(f"  case C uniform state (u*, v*) = ({st[0]:.4f}, {st[1]:.4f}): growth rate at q = 0 "
          f"{growth_rate(0.0, Fc, kc, DU, DV, st):.2e}, fastest q* = {qs:.2f}, wavelength "
          f"{2 * np.pi / qs:.4f} ({20 * np.pi / qs:.2f} mm), rate {ss:.5f}")
    runs = []
    for case, t_end in zip(CASES, T_END):
        t1 = time.time()
        runs.append(run_case(case, N_GRID, t_end, N_FRAMES))
        _, v, um, vm = runs[-1][-1]
        print(f"  {case[0]:28s} t = {t_end}: <u> = {um:.4f}, <v> = {vm:.4f}, v in "
              f"[{v.min():.3f}, {v.max():.3f}]  [{time.time() - t1:.1f} s]")
    lam, _ = dominant_wavelength(runs[2][-1][1], L_BOX)
    print(f"  case C final dominant wavelength {lam:.4f} vs linear theory {2 * np.pi / qs:.4f} "
          f"({100 * (lam * qs / (2 * np.pi) - 1):+.1f} %; one shell = {100 * 2 * np.pi / L_BOX / qs:.1f} %)")
    os.makedirs(IMG, exist_ok=True)
    path = os.path.join(IMG, "showcase_turing.webp")
    render(runs, path, 20 * np.pi / qs)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1024:.0f} kB)")
    print(f"total runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
