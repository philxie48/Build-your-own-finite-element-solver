"""Cahn-Hilliard phase-field solver on a periodic 2D grid, written to be read.

    dc/dt = M laplace(mu),   mu = f'(c) - kappa laplace(c),   f(c) = (c^2 - 1)^2 / 4

c = +-1 are the two phases, M the mobility, kappa the gradient-energy coefficient.
The free energy  F[c] = integral of  f(c) + kappa/2 |grad c|^2  never increases,
and the total amount of c never changes.

Main process
  1. Free energy: double well f(c) = (c^2-1)^2/4  ->  f'(c) = c^3 - c,  f''(c) = 3c^2 - 1.
  2. Chemical potential mu = dF/dc = f'(c) - kappa laplace(c).
  3. Fourier transform on the periodic grid: laplace -> -k^2, so the equation becomes
       d c_k/dt = -M k^2 ( f'(c)_k + kappa k^4/k^2 c_k )  =  -M k^2 f'(c)_k - M kappa k^4 c_k.
  4. Semi-implicit time stepping (linearly stabilised, Shen & Yang 2010): the stiff
     linear k^4 term is implicit, the non-linear f'(c) is explicit, and a stabilising
     term S k^2 (c^{n+1} - c^n) is added (implicit minus explicit):
       c_k^{n+1} = [ (1 + dt M S k^2) c_k^n - dt M k^2 f'(c^n)_k ] / [ 1 + dt M (S k^2 + kappa k^4) ].
     With S >= L/2, L = max f'' over the values c takes, the discrete free energy decreases
     for ANY dt (energy stable). The quartic f has no global bound on f'', so the proof
     strictly needs f truncated to quadratic growth outside [-1, 1] (L = 2); with S = 2 it
     holds whenever |c| <= sqrt(5/3) ~ 1.29 (in practice |c| stays below ~1.04).
     The k = 0 mode (total mass) is never changed: mass is conserved to round-off.
  5. Reference: explicit finite differences (5-point Laplacian twice), stable only for
       dt <= h^4 / (4 M (8 kappa + h^2 max f''))   ~ h^4 / (32 M kappa).
  6. Checks: mass, monotone energy, linear growth rates, 1D tanh interface, coarsening.
"""

import numpy as np

# ---------------------------------------------------------------------------
# 1. Free energy density
# ---------------------------------------------------------------------------


def f(c):
    """Double-well bulk free energy density, minima f(+-1) = 0, barrier f(0) = 1/4."""
    return 0.25 * (c * c - 1.0) ** 2


def df(c):
    return c ** 3 - c


def d2f(c):
    return 3.0 * c * c - 1.0


# ---------------------------------------------------------------------------
# 2-3. Fourier grid
# ---------------------------------------------------------------------------

def wavenumbers(nx, ny, h):
    """Angular wavenumbers for np.fft.rfft2 of an (nx, ny) array with spacing h.

    Axis 0 = x uses the full FFT frequencies, axis 1 = y the half spectrum (real data).
    Returns kx (nx, 1), ky (1, ny//2+1) and k^2 broadcast to (nx, ny//2+1).
    """
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=h)[:, None]
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=h)[None, :]
    return kx, ky, kx ** 2 + ky ** 2


def free_energy(c, h=1.0, kappa=1.0):
    """F = sum over cells of [ f(c) + kappa/2 |grad c|^2 ] h^2, gradient computed spectrally."""
    kx, ky, _ = wavenumbers(*c.shape, h)
    c_hat = np.fft.rfft2(c)
    cx = np.fft.irfft2(1j * kx * c_hat, s=c.shape)
    cy = np.fft.irfft2(1j * ky * c_hat, s=c.shape)
    return h * h * (f(c) + 0.5 * kappa * (cx ** 2 + cy ** 2)).sum()


def mass(c, h=1.0):
    return h * h * c.sum()


# ---------------------------------------------------------------------------
# 4. Semi-implicit Fourier-spectral Cahn-Hilliard
# ---------------------------------------------------------------------------

class CahnHilliard:
    """Linearly stabilised semi-implicit Fourier-spectral scheme on an nx x ny periodic grid."""

    def __init__(self, nx, ny, h=1.0, M=1.0, kappa=1.0, S=2.0):
        self.shape, self.h, self.M, self.kappa, self.S = (nx, ny), h, M, kappa, S
        _, _, self.k2 = wavenumbers(nx, ny, h)
        self.k4 = self.k2 ** 2

    def step(self, c, dt):
        """One time step c^n -> c^{n+1}."""
        M, S, k2 = self.M, self.S, self.k2
        c_hat = np.fft.rfft2(c)
        f_hat = np.fft.rfft2(df(c))                          # non-linear part, explicit
        numerator = (1.0 + dt * M * S * k2) * c_hat - dt * M * k2 * f_hat
        denominator = 1.0 + dt * M * (S * k2 + self.kappa * self.k4)
        return np.fft.irfft2(numerator / denominator, s=self.shape)

    def free_energy(self, c):
        return free_energy(c, self.h, self.kappa)


# ---------------------------------------------------------------------------
# 5. Explicit finite-difference reference
# ---------------------------------------------------------------------------

def laplacian_fd(c, h):
    """5-point Laplacian with periodic wrap-around (np.roll)."""
    return (np.roll(c, 1, 0) + np.roll(c, -1, 0) + np.roll(c, 1, 1) + np.roll(c, -1, 1) - 4.0 * c) / h ** 2


def explicit_fd_step(c, dt, h=1.0, M=1.0, kappa=1.0):
    """Forward Euler: c <- c + dt M lap(c^3 - c - kappa lap c)."""
    mu = df(c) - kappa * laplacian_fd(c, h)
    return c + dt * M * laplacian_fd(mu, h)


def explicit_dt_limit(h=1.0, M=1.0, kappa=1.0, fpp_max=2.0):
    """Von Neumann limit of the explicit scheme.

    The checkerboard mode has discrete Laplacian eigenvalue -8/h^2, so it is
    multiplied by 1 - dt M (8/h^2)(f'' + 8 kappa/h^2) per step; |.| <= 1 needs
    dt <= h^4 / (4 M (8 kappa + h^2 f'')), with f'' = 2 in the bulk phases c = +-1.
    """
    return h ** 4 / (4.0 * M * (8.0 * kappa + h * h * fpp_max))


# ---------------------------------------------------------------------------
# 6. Analysis
# ---------------------------------------------------------------------------

def growth_rate(k, cbar=0.0, M=1.0, kappa=1.0):
    """Linear stability (Cahn 1961): a mode exp(i k x + omega t) grows with
    omega(k) = -M k^2 (f''(cbar) + kappa k^2). Unstable band 0 < k < sqrt(-f''/kappa)."""
    return -M * k ** 2 * (d2f(cbar) + kappa * k ** 2)


def radial_spectrum(c, h=1.0, nbins=None):
    """Shell-averaged structure factor S(|k|) = <|c_k - mean|^2> over rings of |k|."""
    nx, ny = c.shape
    C = np.fft.fft2(c - c.mean())
    kx = 2 * np.pi * np.fft.fftfreq(nx, h)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(ny, h)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2).ravel()
    S = (np.abs(C) ** 2).ravel()
    dk = 2 * np.pi / (max(nx, ny) * h)
    nbins = int(k.max() / dk) if nbins is None else nbins
    idx = np.rint(k / dk).astype(int)
    keep = (idx > 0) & (idx <= nbins)
    cnt = np.bincount(idx[keep], minlength=nbins + 1)
    Sk = np.bincount(idx[keep], S[keep], minlength=nbins + 1)
    m = cnt > 0
    return (np.arange(nbins + 1) * dk)[m], Sk[m] / cnt[m]


def characteristic_length(c, h=1.0):
    """L = 2 pi / <k>, with <k> = sum k S(k) / sum S(k) the first moment of the structure factor."""
    nx, ny = c.shape
    C = np.fft.fft2(c - c.mean())
    kx = 2 * np.pi * np.fft.fftfreq(nx, h)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(ny, h)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2)
    S = np.abs(C) ** 2
    return 2 * np.pi * S.sum() / (k * S).sum()


def tanh_profile(x, x0=0.0, kappa=1.0):
    """1D equilibrium interface c(x) = tanh((x - x0) / (sqrt(2) sqrt(kappa)))  (for W = 1)."""
    return np.tanh((x - x0) / np.sqrt(2.0 * kappa))


def interface_energy_exact(kappa=1.0):
    """gamma = integral kappa c'(x)^2 dx = (2 sqrt(2) / 3) sqrt(kappa)."""
    return 2.0 * np.sqrt(2.0) / 3.0 * np.sqrt(kappa)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def initial_noise(nx, ny, cbar=0.0, amplitude=0.05, seed=0):
    """Homogeneous mixture c = cbar plus small uniform noise (exact mean cbar)."""
    rng = np.random.default_rng(seed)
    c = amplitude * rng.uniform(-1, 1, size=(nx, ny))
    return c - c.mean() + cbar


def dt_schedule(t, dt_max=2.0):
    """Small steps while the fast early pattern forms, larger ones during coarsening."""
    if t < 20:
        return 0.1
    if t < 200:
        return 0.5
    return dt_max


def run(solver, c, t_end, dt=None, save_times=(), every=1, dt_max=2.0, record=True):
    """Integrate to t_end. dt: fixed step, or None for dt_schedule(t).

    Returns final c, a dict with arrays t, F (free energy), mass, L (characteristic
    length) recorded every `every` steps plus the step count 'steps', and a dict of
    snapshots at (just after) save_times.
    """
    t, n = 0.0, 0
    save_times = sorted(save_times)
    hist = {"t": [], "F": [], "mass": [], "L": []}
    snaps = {}

    def rec():
        hist["t"].append(t); hist["F"].append(solver.free_energy(c))
        hist["mass"].append(mass(c, solver.h)); hist["L"].append(characteristic_length(c, solver.h))

    if record:
        rec()
    while save_times and save_times[0] <= t:
        snaps[save_times.pop(0)] = c.copy()
    while t < t_end - 1e-12:
        step = min(dt if dt is not None else dt_schedule(t, dt_max), t_end - t)
        c = solver.step(c, step)
        t += step; n += 1
        if record and n % every == 0:
            rec()
        while save_times and save_times[0] <= t + 1e-9:
            snaps[save_times.pop(0)] = c.copy()
    hist = {k: np.array(v) for k, v in hist.items()}
    hist["steps"] = n
    return c, hist, snaps
