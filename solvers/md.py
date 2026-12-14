"""Two-dimensional Lennard-Jones molecular dynamics, written to be read.

Reduced units: sigma = epsilon = m = k_B = 1, so lengths are in sigma, energies
in epsilon, temperature in epsilon/k_B and time in tau = sigma sqrt(m/epsilon).
The code is 2D (atoms in a periodic rectangle): every idea is the same as in 3D,
but a few hundred atoms already make a liquid and the tests run in seconds.

Main process
  1. Data:        positions x (N, 2) wrapped into the box, unwrapped copy xu
                  (for the mean-squared displacement), velocities v, forces f.
  2. Start:       triangular lattice (the 2D close-packed crystal) at density rho,
                  Gaussian velocities with zero total momentum, scaled to T exactly.
  3. Forces:      truncated Lennard-Jones pair potential, shifted to zero at r_c
                  ('energy' shift, the usual choice) or with a shifted force
                  ('force' shift, both U and F continuous). Minimum image for PBC.
                  O(N^2) all-pairs reference  ->  cell list + Verlet neighbour list.
  4. Integrator:  velocity-Verlet  (half kick, drift, new forces, half kick).
  5. Thermostats: Berendsen (velocity rescaling, fast but wrong fluctuations) and
                  Langevin with the BAOAB splitting (samples the canonical ensemble).
  6. Observables: kinetic / potential / total energy, temperature, virial pressure,
                  radial distribution function g(r), mean-squared displacement and
                  the diffusion coefficient (MSD = 4 D t in 2D), bond order |psi_6|.
"""

import numpy as np

DIM = 2


# ---------------------------------------------------------------------------
# 1-2. Initial configuration
# ---------------------------------------------------------------------------

def triangular_lattice(nx, ny, rho):
    """nx * ny atoms on a triangular lattice with number density rho (ny even).

    Rows are a*sqrt(3)/2 apart and every other row is shifted by a/2. The area per
    atom of this lattice is a^2 sqrt(3)/2, so a = sqrt(2 / (sqrt(3) rho)).
    Returns positions x (N, 2) and the box lengths (Lx, Ly).
    """
    if ny % 2:
        raise ValueError("ny must be even for a periodic triangular lattice")
    a = np.sqrt(2.0 / (np.sqrt(3.0) * rho))
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    x = a * (i + 0.5 * (j % 2) + 0.25)
    y = a * np.sqrt(3.0) / 2.0 * (j + 0.5)
    box = np.array([nx * a, ny * a * np.sqrt(3.0) / 2.0])
    return np.column_stack([x.ravel(), y.ravel()]), box


def random_velocities(N, T, rng, dof=None):
    """Gaussian velocities, zero total momentum, kinetic temperature exactly T."""
    v = rng.normal(size=(N, DIM))
    v -= v.mean(axis=0)                      # total momentum = 0 (all masses are 1)
    dof = DIM * N - DIM if dof is None else dof
    T_now = (v ** 2).sum() / dof
    return v * np.sqrt(T / T_now)


def minimum_image(d, box):
    """Shift separation vectors to the nearest periodic image: d - L round(d/L)."""
    return d - box * np.round(d / box)


# ---------------------------------------------------------------------------
# 3. The pair potential and the forces
# ---------------------------------------------------------------------------

class LennardJones:
    """U(r) = 4 (r^-12 - r^-6) for r < rc, made continuous at the cut-off.

    shift = 'energy':  U(r) - U(rc)                       (U continuous, F jumps by F(rc))
    shift = 'force' :  U(r) - U(rc) + (r - rc) F(rc)      (U and F both continuous)
    """

    def __init__(self, rc=2.5, shift="energy"):
        if shift not in ("energy", "force"):
            raise ValueError("shift must be 'energy' or 'force'")
        self.rc, self.rc2, self.shift = rc, rc * rc, shift
        self.u_rc, self.f_rc = self._lj(np.array([rc * rc]))
        self.f_rc = self.f_rc * rc                       # F(rc) itself, not F/r

    @staticmethod
    def _lj(r2):
        """Plain LJ: energy U(r) and F(r)/r, both from r^2 (no square root needed)."""
        ir6 = 1.0 / r2 ** 3
        return 4.0 * ir6 * (ir6 - 1.0), 24.0 * ir6 * (2.0 * ir6 - 1.0) / r2

    def __call__(self, r2):
        """Energy u and F/r for squared distances r2 < rc^2."""
        u, f_over_r = self._lj(r2)
        u = u - self.u_rc
        if self.shift == "force":
            r = np.sqrt(r2)
            u = u + (r - self.rc) * self.f_rc
            f_over_r = f_over_r - self.f_rc / r
        return u, f_over_r


def pair_forces(x, box, pot, i, j):
    """Forces, potential energy and virial from a list of candidate pairs (i, j).

    Each pair is counted once. Newton's third law is built in: the pair force is
    added to atom i and subtracted from atom j. Virial W = sum over pairs r_ij . F_ij.
    """
    d = minimum_image(x[i] - x[j], box)
    r2 = np.einsum("ij,ij->i", d, d)
    inside = r2 < pot.rc2
    i, j, d, r2 = i[inside], j[inside], d[inside], r2[inside]
    u, f_over_r = pot(r2)
    fij = d * f_over_r[:, None]                      # force on i due to j
    N = len(x)
    F = np.empty_like(x)
    for k in range(DIM):
        F[:, k] = (np.bincount(i, fij[:, k], minlength=N)
                   - np.bincount(j, fij[:, k], minlength=N))
    return F, u.sum(), (r2 * f_over_r).sum()


def all_pairs(N):
    """Every pair i < j: the O(N^2) reference."""
    return np.triu_indices(N, k=1)


def forces_allpairs(x, box, pot):
    """O(N^2) reference force calculation (used by the tests)."""
    i, j = all_pairs(len(x))
    return pair_forces(x, box, pot, i, j)


def potential_energy(x, box, pot):
    return forces_allpairs(x, box, pot)[1]


# ---------------------------------------------------------------------------
# 4. Cell list -> Verlet neighbour list
# ---------------------------------------------------------------------------

# Half of the 3x3 block of neighbouring cells: each pair of cells is visited once.
HALF_SHELL = ((0, 0), (1, 0), (1, 1), (0, 1), (-1, 1))


def cell_list_pairs(x, box, rlist):
    """All pairs closer than rlist, found with a cell list in O(N) work.

    The box is cut into nc[0] x nc[1] cells of side >= rlist, so a partner of an
    atom can only sit in the same or one of the 8 surrounding cells. The cells are
    stored as a padded table cells[c, slot] (-1 = empty slot), which lets numpy
    form all atom pairs of two cells at once.
    """
    N = len(x)
    nc = np.floor(box / rlist).astype(int)
    if (nc < 3).any():                               # box too small for 3 cells:
        i, j = all_pairs(N)                          # fall back to all pairs
    else:
        cxy = np.floor(x / box * nc).astype(int) % nc          # cell coordinates
        cid = cxy[:, 0] + nc[0] * cxy[:, 1]                    # cell number
        ncell = nc[0] * nc[1]
        order = np.argsort(cid, kind="stable")
        counts = np.bincount(cid, minlength=ncell)
        first = np.cumsum(counts) - counts                     # first slot of each cell
        cells = np.full((ncell, counts.max()), -1)
        cells[cid[order], np.arange(N) - first[cid[order]]] = order

        cx, cy = np.arange(ncell) % nc[0], np.arange(ncell) // nc[0]
        I, J = [], []
        for dx, dy in HALF_SHELL:
            nb = (cx + dx) % nc[0] + nc[0] * ((cy + dy) % nc[1])
            a = cells[:, :, None]                    # atoms of cell c
            b = cells[nb][:, None, :]                # atoms of the neighbour cell
            ok = (a >= 0) & (b >= 0)
            if dx == 0 and dy == 0:
                ok &= a < b                          # same cell: each pair once
            a, b = np.broadcast_arrays(a, b)
            I.append(a[ok]); J.append(b[ok])
        i, j = np.concatenate(I), np.concatenate(J)
    d = minimum_image(x[i] - x[j], box)
    keep = np.einsum("ij,ij->i", d, d) < rlist * rlist
    return i[keep], j[keep]


class NeighbourList:
    """Verlet list of pairs within rc + skin, rebuilt only when needed.

    A pair outside rc + skin cannot come inside rc before some atom has moved
    more than skin/2, so the list stays valid until the largest displacement
    since the last build exceeds skin/2.
    """

    def __init__(self, rc, skin=0.3, use_cells=True):
        self.rlist, self.skin, self.use_cells = rc + skin, skin, use_cells
        self.pairs, self.x_build, self.builds = None, None, 0

    def update(self, x, xu, box):
        if self.pairs is not None:
            moved = np.einsum("ij,ij->i", xu - self.x_build, xu - self.x_build).max()
            if moved < (0.5 * self.skin) ** 2:
                return
        if self.use_cells:
            self.pairs = cell_list_pairs(x, box, self.rlist)
        else:
            i, j = all_pairs(len(x))
            d = minimum_image(x[i] - x[j], box)
            keep = np.einsum("ij,ij->i", d, d) < self.rlist ** 2
            self.pairs = (i[keep], j[keep])
        self.x_build = xu.copy()
        self.builds += 1


# ---------------------------------------------------------------------------
# 5. The system, velocity-Verlet and the thermostats
# ---------------------------------------------------------------------------

class System:
    """Positions, velocities, forces and the bookkeeping that goes with them."""

    def __init__(self, x, v, box, pot=None, skin=0.3, use_cells=True):
        self.x = np.mod(np.array(x, dtype=float), box)   # wrapped into the box
        self.xu = self.x.copy()                          # unwrapped (for the MSD)
        self.v = np.array(v, dtype=float)
        self.box = np.asarray(box, dtype=float)
        self.pot = LennardJones() if pot is None else pot
        self.nlist = NeighbourList(self.pot.rc, skin, use_cells)
        self.compute_forces()

    @property
    def N(self):
        return len(self.x)

    @property
    def area(self):
        return self.box.prod()

    def compute_forces(self):
        self.nlist.update(self.x, self.xu, self.box)
        self.f, self.U, self.W = pair_forces(self.x, self.box, self.pot, *self.nlist.pairs)

    def kick(self, dt):                                  # v += dt F / m   (m = 1)
        self.v += dt * self.f

    def drift(self, dt):                                 # x += dt v, then wrap
        dx = dt * self.v
        self.xu += dx
        self.x = np.mod(self.x + dx, self.box)

    def verlet_step(self, dt):
        self.kick(0.5 * dt)
        self.drift(dt)
        self.compute_forces()
        self.kick(0.5 * dt)

    def kinetic_energy(self):
        return 0.5 * (self.v ** 2).sum()


class NVE:
    """Plain velocity-Verlet: energy and momentum are conserved."""
    conserves_momentum = True

    def step(self, s, dt):
        s.verlet_step(dt)


class Berendsen:
    """Weak coupling: scale v by lambda = sqrt(1 + dt/tau (T0/T - 1)) every step.

    Drives <T> to T0 with relaxation time tau, but suppresses the kinetic energy
    fluctuations, so it does NOT sample the canonical ensemble.
    """
    conserves_momentum = True

    def __init__(self, T0, tau=0.1):
        self.T0, self.tau = T0, tau

    def step(self, s, dt):
        s.verlet_step(dt)
        T = 2.0 * s.kinetic_energy() / (DIM * s.N - DIM)
        s.v *= np.sqrt(1.0 + dt / self.tau * (self.T0 / T - 1.0))


class Langevin:
    """Langevin dynamics  dv = F dt - gamma v dt + sqrt(2 gamma T0) dW,  BAOAB splitting.

    B: half kick,  A: half drift,  O: exact Ornstein-Uhlenbeck update of v
    (v <- c1 v + sqrt(1 - c1^2) sqrt(T0) xi,  c1 = exp(-gamma dt)),  A,  B.
    Samples the canonical (NVT) distribution; friction and noise act on every
    atom independently, so total momentum is not conserved (all 2N dof are thermal).
    """
    conserves_momentum = False

    def __init__(self, T0, gamma=1.0, seed=0):
        self.T0, self.gamma = T0, gamma
        self.rng = np.random.default_rng(seed)

    def step(self, s, dt):
        c1 = np.exp(-self.gamma * dt)
        s.kick(0.5 * dt)                                             # B
        s.drift(0.5 * dt)                                            # A
        s.v = c1 * s.v + np.sqrt((1.0 - c1 ** 2) * self.T0) * self.rng.normal(size=s.v.shape)  # O
        s.drift(0.5 * dt)                                            # A
        s.compute_forces()
        s.kick(0.5 * dt)                                             # B


def degrees_of_freedom(N, thermostat):
    return DIM * N - (DIM if thermostat.conserves_momentum else 0)


def run(s, nsteps, dt, thermostat=None, sample_every=10, keep_positions=False, T_schedule=None):
    """Advance the system nsteps and record observables every sample_every steps.

    T_schedule: optional function step -> target temperature (for heating ramps).
    Returns a dict of arrays: t, KE, U, E, T, P, momentum (|sum v|) and, if asked,
    unwrapped positions 'xu' and wrapped positions 'x' at the sample times.
    """
    thermostat = NVE() if thermostat is None else thermostat
    dof = degrees_of_freedom(s.N, thermostat)
    rec = {k: [] for k in ("t", "KE", "U", "E", "T", "P", "momentum", "xu", "x")}

    def sample(n):
        ke = s.kinetic_energy()
        rec["t"].append(n * dt)
        rec["KE"].append(ke); rec["U"].append(s.U); rec["E"].append(ke + s.U)
        rec["T"].append(2.0 * ke / dof)
        rec["P"].append(pressure(ke, s.W, s.area))
        rec["momentum"].append(np.abs(s.v.sum(axis=0)).max())
        if keep_positions:
            rec["xu"].append(s.xu.copy()); rec["x"].append(s.x.copy())

    sample(0)
    for n in range(1, nsteps + 1):
        if T_schedule is not None:
            thermostat.T0 = T_schedule(n)
        thermostat.step(s, dt)
        if n % sample_every == 0:
            sample(n)
    return {k: np.array(val) for k, val in rec.items() if len(val)}


# ---------------------------------------------------------------------------
# 6. Observables
# ---------------------------------------------------------------------------

def pressure(ke, W, area):
    """Virial pressure in 2D:  P = (2 KE + sum_pairs r_ij . F_ij) / (2 A)."""
    return (2.0 * ke + W) / (DIM * area)


def rdf(frames, box, rmax, nbins=150):
    """Radial distribution function g(r) averaged over a list of configurations.

    g(r) = (number of pairs with distance in [r, r+dr]) / (number expected for an
    ideal gas at the same density) = n_pairs / (N (N-1)/2 * 2 pi r dr / A).
    """
    frames = np.asarray(frames)
    N = frames.shape[1]
    i, j = all_pairs(N)
    edges = np.linspace(0.0, rmax, nbins + 1)
    hist = np.zeros(nbins)
    for x in frames:
        d = minimum_image(x[i] - x[j], box)
        hist += np.histogram(np.sqrt(np.einsum("ij,ij->i", d, d)), bins=edges)[0]
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    ideal = len(frames) * 0.5 * N * (N - 1) * shell / box.prod()
    return r, hist / ideal


def msd(xu_frames, max_lag=None):
    """Mean-squared displacement <|x(t0 + lag) - x(t0)|^2>, averaged over atoms and
    over all time origins t0. xu_frames: (n_frames, N, 2) UNWRAPPED positions."""
    X = np.asarray(xu_frames)
    X = X - X.mean(axis=1, keepdims=True)            # remove centre-of-mass motion
    max_lag = len(X) - 1 if max_lag is None else max_lag
    out = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        d = X[lag:] - X[:-lag]
        out[lag] = (d ** 2).sum(axis=2).mean()
    return out


def diffusion_coefficient(t, msd_values, t_min):
    """Fit MSD = 4 D t + b for t >= t_min (2D Einstein relation). Returns D, b."""
    m = t >= t_min
    slope, b = np.polyfit(t[m], msd_values[m], 1)
    return slope / (2 * DIM), b


def bond_order_psi6(x, box, rcut=1.5):
    """Bond-orientational order psi_6 per atom: mean over neighbours of exp(6 i theta).

    Complex: |psi_6| = 1 for an atom in a perfect triangular crystal, and
    angle(psi_6)/6 is the local orientation of its lattice. The global order
    |mean(psi_6)| is ~1 in a single crystal and ~0 in a liquid (orientations random).
    """
    i, j = all_pairs(len(x))
    d = minimum_image(x[j] - x[i], box)
    r2 = np.einsum("ij,ij->i", d, d)
    m = r2 < rcut * rcut
    i, j, d = i[m], j[m], d[m]
    z = np.exp(6j * np.arctan2(d[:, 1], d[:, 0]))    # bond i->j; j->i has angle + pi: same exp(6i.)
    N = len(x)
    s = np.bincount(i, z.real, N) + np.bincount(j, z.real, N) \
        + 1j * (np.bincount(i, z.imag, N) + np.bincount(j, z.imag, N))
    n = np.bincount(i, minlength=N) + np.bincount(j, minlength=N)
    return s / np.maximum(n, 1)


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def make_system(nx, ny, rho, T, seed=0, pot=None, skin=0.3, use_cells=True, jitter=0.0):
    """Triangular lattice at density rho with random velocities at temperature T."""
    rng = np.random.default_rng(seed)
    x, box = triangular_lattice(nx, ny, rho)
    if jitter:
        x = x + jitter * rng.normal(size=x.shape)
    v = random_velocities(len(x), T, rng)
    return System(x, v, box, pot=pot, skin=skin, use_cells=use_cells)
