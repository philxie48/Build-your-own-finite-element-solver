"""Phase-field fracture (AT2) solved by staggered alternate minimisation, P1 triangles.

Unknowns: displacement u (2 per node) and damage d (1 per node, 0 = intact, 1 = broken).

Main process
  1. Energy:     Pi(u, d) = int g(d) psi+(eps) + psi-(eps) dA
                          + Gc int ( d^2 / (2 l) + l/2 |grad d|^2 ) dA
                 g(d) = (1 - d)^2 + k   (k ~ 1e-6 keeps the broken material's matrix regular)
  2. Split:      psi = psi+ + psi-  (spectral split, Miehe et al. 2010):
                   psi+- = lam/2 <tr eps>+-^2 + mu sum_i <e_i>+-^2,  e_i = principal strains,
                 so only tension drives damage and a crack can still carry compression.
  3. Euler-Lagrange equations
                 u:  div[ g(d) sigma+ + sigma- ] = 0          (nonlinear only through the split)
                 d:  Gc/l d - Gc l lap d = 2 (1 - d) H
  4. History:    H(x) = max over the load history of psi+(eps(x))  -> cracks cannot heal,
                 and the d-equation is LINEAR in d.
  5. Staggered loop per load step (alternate minimisation):
                 solve u with d frozen -> update H -> solve d with u frozen ->
                 repeat until the mechanical residual R_u(u, d) and the change in d are small.
  6. Mesh:       h <~ l/2 along the crack path, or the crack energy is overestimated.

Discretisation details
  * P1 triangles; strain, psi+-, H are constant per element. Gradients grad N = J^{-T} grad_xi N
    come from solvers/fem.py (element_geometry).
  * The terms without derivatives are integrated with NODAL (lumped) quadrature:
      int g(d) psi+ dA ~ sum_e A_e psi+_e mean_a g(d_a),   int d^2 dA ~ sum_a m_a d_a^2.
    Both half-steps then minimise the same discrete energy, and the damage matrix is an
    M-matrix on these right-angled meshes, so 0 <= d <= 1 holds without any clamping and
    d grows whenever H grows.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import fem

VOIGT_I = np.array([1.0, 1.0, 0.0])          # identity in stress-Voigt form [xx, yy, xy]


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------

def graded_side(length, h_fine, h_coarse, growth=1.2):
    """Distances 0 < s_1 < ... < s_n = length whose spacing starts at h_fine and grows
    geometrically (factor `growth`) up to h_coarse, rescaled to end exactly at `length`."""
    s, h = [], h_fine
    while not s or s[-1] < length:
        h = min(h * growth, h_coarse)
        s.append((s[-1] if s else 0.0) + h)
    s = np.array(s)
    if len(s) > 1 and s[-1] - length > 0.5 * (s[-1] - s[-2]):
        s = s[:-1]                                   # drop a nearly empty last cell
    return s * (length / s[-1])


def tensor_mesh(x, y):
    """Triangles on the tensor grid x (nx+1) by y (ny+1); alternating diagonals.

    All triangles are right-angled, so the P1 Laplacian has no positive off-diagonal
    entries (an M-matrix): the damage solution then obeys a discrete maximum principle.
    """
    nx, ny = len(x) - 1, len(y) - 1
    X, Y = np.meshgrid(x, y, indexing="xy")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    i, j = i.ravel(), j.ravel()
    n00 = i + j * (nx + 1)
    n10, n01, n11 = n00 + 1, n00 + nx + 1, n00 + nx + 2
    even = (i + j) % 2 == 0
    t1 = np.where(even[:, None], np.column_stack([n00, n10, n11]), np.column_stack([n00, n10, n01]))
    t2 = np.where(even[:, None], np.column_stack([n00, n11, n01]), np.column_stack([n10, n11, n01]))
    tris = np.vstack([t1, t2])
    return nodes, fem.fix_orientation(nodes, tris)


def sen_mesh(h_fine=0.5 / 64, h_coarse=0.04, band=0.0625, x_pre=0.03125, growth=1.2):
    """Single-edge-notched unit square, notch = slit from (0, 0.5) to the tip (0.5, 0.5).

    Fine spacing h_fine for x >= 0.5 - x_pre and |y - 0.5| <= band (the expected path of a
    tension crack), graded to h_coarse elsewhere. The slit is made by DUPLICATING the nodes
    on y = 0.5, x < 0.5: triangles above the slit use the copies, so the two faces can open.
    Returns nodes, tris, and a dict with boundary node sets 'bottom', 'top'.
    """
    n_tail = round((0.5 + x_pre) / h_fine)
    xs = 0.5 - x_pre
    xf = xs + h_fine * np.arange(n_tail + 1)                    # fine part, ends at x = 1
    xl = xs - graded_side(xs, h_fine, h_coarse, growth)[::-1]   # graded part, starts at 0
    x = np.concatenate([xl, xf])
    x[0] = 0.0
    nb = round(band / h_fine)
    yf = 0.5 + h_fine * np.arange(-nb, nb + 1)
    yo = graded_side(0.5 - nb * h_fine, h_fine, h_coarse, growth)
    y = np.concatenate([yf[0] - yo[::-1], yf, yf[-1] + yo])
    y[0], y[-1] = 0.0, 1.0
    nodes, tris = tensor_mesh(x, y)
    # --- cut the slit ---
    on_slit = np.flatnonzero((np.abs(nodes[:, 1] - 0.5) < 1e-12) & (nodes[:, 0] < 0.5 - 1e-12))
    copy = {n: len(nodes) + k for k, n in enumerate(on_slit)}
    nodes = np.vstack([nodes, nodes[on_slit]])
    upper = nodes[tris].mean(axis=1)[:, 1] > 0.5
    for e in np.flatnonzero(upper):
        tris[e] = [copy.get(n, n) for n in tris[e]]
    bnd = {"bottom": np.flatnonzero(np.isclose(nodes[:, 1], 0.0)),
           "top": np.flatnonzero(np.isclose(nodes[:, 1], 1.0))}
    return nodes, tris, bnd


# ---------------------------------------------------------------------------
# Energy split (vectorised over elements)
# ---------------------------------------------------------------------------

def spectral_split(eps, lam, mu, tangent=True):
    """Spectral tension/compression split of the plane-strain energy.

    eps: (n, 3) strains in Voigt form [e_xx, e_yy, gamma_xy = 2 e_xy].
    Returns psi+, psi-, sigma+, sigma- (stress Voigt [s_xx, s_yy, s_xy]) and, if asked,
    D+ = d sigma+/d eps, D- (n, 3, 3), with D+ + D- = the elastic matrix.
    The out-of-plane principal strain is 0 (plane strain) and contributes nothing.
    """
    exx, eyy, exy = eps[:, 0], eps[:, 1], 0.5 * eps[:, 2]
    tr = exx + eyy
    c = 0.5 * tr
    r = np.sqrt((0.5 * (exx - eyy)) ** 2 + exy**2)
    e1, e2 = c + r, c - r
    th = 0.5 * np.arctan2(2 * exy, exx - eyy)
    cs, sn = np.cos(th), np.sin(th)
    M1 = np.column_stack([cs * cs, sn * sn, cs * sn])           # n1 (x) n1, Voigt
    M2 = np.column_stack([sn * sn, cs * cs, -cs * sn])          # n2 (x) n2, n2 = (-sn, cs)
    S = np.column_stack([-2 * cs * sn, 2 * cs * sn, cs * cs - sn * sn])   # n1(x)n2 + n2(x)n1
    pos, neg = (lambda a: np.maximum(a, 0.0)), (lambda a: np.minimum(a, 0.0))
    psi_p = 0.5 * lam * pos(tr) ** 2 + mu * (pos(e1) ** 2 + pos(e2) ** 2)
    psi_m = 0.5 * lam * neg(tr) ** 2 + mu * (neg(e1) ** 2 + neg(e2) ** 2)
    sig_p = lam * pos(tr)[:, None] * VOIGT_I + 2 * mu * (pos(e1)[:, None] * M1 + pos(e2)[:, None] * M2)
    sig_m = lam * neg(tr)[:, None] * VOIGT_I + 2 * mu * (neg(e1)[:, None] * M1 + neg(e2)[:, None] * M2)
    if not tangent:
        return psi_p, psi_m, sig_p, sig_m
    H1, H2, Ht = (e1 > 0).astype(float), (e2 > 0).astype(float), (tr > 0).astype(float)
    gap = e1 - e2
    safe = np.where(gap > 1e-14, gap, 1.0)
    th_p = np.where(gap > 1e-14, (pos(e1) - pos(e2)) / safe, H1)   # divided difference of <.>+
    outer = lambda a, b: a[:, :, None] * b[:, None, :]
    II = np.outer(VOIGT_I, VOIGT_I)[None]
    MM1, MM2, SS = outer(M1, M1), outer(M2, M2), 0.5 * outer(S, S)
    P_p = H1[:, None, None] * MM1 + H2[:, None, None] * MM2 + th_p[:, None, None] * SS
    P_m = (1 - H1)[:, None, None] * MM1 + (1 - H2)[:, None, None] * MM2 + (1 - th_p)[:, None, None] * SS
    D_p = lam * Ht[:, None, None] * II + 2 * mu * P_p
    D_m = lam * (1 - Ht)[:, None, None] * II + 2 * mu * P_m
    return psi_p, psi_m, sig_p, sig_m, D_p, D_m


# ---------------------------------------------------------------------------
# The coupled model
# ---------------------------------------------------------------------------

class PhaseFieldModel:
    """AT2 phase-field fracture on a P1 mesh (plane strain, unit thickness)."""

    def __init__(self, nodes, tris, E, nu, Gc, ell, k=1e-6):
        self.nodes, self.tris = np.asarray(nodes, float), np.asarray(tris)
        self.E, self.nu, self.Gc, self.ell, self.k = E, nu, Gc, ell, k
        self.mu = E / (2 * (1 + nu))
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        n, ne = len(self.nodes), len(self.tris)
        self.n, self.ndof = n, 2 * n
        G = np.empty((ne, 3, 2))
        self.A = np.empty(ne)
        for e, tri in enumerate(self.tris):
            _, area, Ge = fem.element_geometry(self.nodes[tri])     # Ge = J^{-T} grad_xi N
            G[e], self.A[e] = Ge.T, area
        self.G = G
        # strain-displacement matrices, local dof order (a, i) -> 2a + i
        B = np.zeros((ne, 3, 6))
        B[:, 0, 0::2] = G[:, :, 0]; B[:, 1, 1::2] = G[:, :, 1]
        B[:, 2, 0::2] = G[:, :, 1]; B[:, 2, 1::2] = G[:, :, 0]
        self.B = B
        self.edofs = np.stack([2 * self.tris, 2 * self.tris + 1], axis=2).reshape(ne, 6)
        self.urows = np.repeat(self.edofs, 6, axis=1).ravel()
        self.ucols = np.tile(self.edofs, (1, 6)).ravel()
        # damage operators: Laplacian L (constant) and lumped mass m_a = sum A_e / 3
        Le = self.A[:, None, None] * np.einsum("eaJ,ebJ->eab", G, G)
        rows = np.repeat(self.tris, 3, axis=1).ravel(); cols = np.tile(self.tris, (1, 3)).ravel()
        self.L = sp.coo_matrix((Le.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        self.mass = np.bincount(self.tris.ravel(), weights=np.repeat(self.A / 3, 3), minlength=n)

    # -- helpers ------------------------------------------------------------
    def strain(self, u):
        return np.einsum("eij,ej->ei", self.B, u[self.edofs])

    def g_elem(self, d):
        """Element degradation = nodal-quadrature average of g(d) = (1 - d)^2 + k."""
        return ((1 - d[self.tris]) ** 2).mean(axis=1) + self.k

    def psi_plus(self, u):
        return spectral_split(self.strain(u), self.lam, self.mu, tangent=False)[0]

    # -- mechanics ----------------------------------------------------------
    def internal_force(self, u, d):
        _, _, sp_, sm = spectral_split(self.strain(u), self.lam, self.mu, tangent=False)
        sig = self.g_elem(d)[:, None] * sp_ + sm
        fe = self.A[:, None] * np.einsum("eij,ei->ej", self.B, sig)
        return np.bincount(self.edofs.ravel(), weights=fe.ravel(), minlength=self.ndof)

    def tangent(self, u, d):
        *_, Dp, Dm = spectral_split(self.strain(u), self.lam, self.mu)
        D = self.g_elem(d)[:, None, None] * Dp + Dm
        Ke = self.A[:, None, None] * np.einsum("eki,ekl,elj->eij", self.B, D, self.B)
        return sp.coo_matrix((Ke.ravel(), (self.urows, self.ucols)), shape=(self.ndof, self.ndof)).tocsr()

    def solve_u(self, u, d, fixed, tol=1e-9, maxit=20):
        """Equilibrium with d frozen. Newton (the split makes it piecewise linear in eps);
        u must already carry the prescribed values on the fixed dofs."""
        free = ~fixed
        f0 = np.linalg.norm(self.internal_force(u, np.zeros(self.n)))     # undamaged force scale
        for it in range(maxit):
            R = -self.internal_force(u, d)[free]
            if np.linalg.norm(R) <= tol * max(f0, 1e-300):
                return u, it
            K = self.tangent(u, d)
            u = u.copy()
            u[free] += spla.splu(K[free][:, free].tocsc()).solve(R)
        return u, maxit

    def energies(self, u, d):
        """Elastic (stored) energy and fracture (surface) energy, in the same discrete form."""
        pp, pm, _, _ = spectral_split(self.strain(u), self.lam, self.mu, tangent=False)
        elastic = np.sum(self.A * (self.g_elem(d) * pp + pm))
        surface = self.Gc * (0.5 / self.ell * self.mass @ d**2 + 0.5 * self.ell * d @ (self.L @ d))
        return elastic, surface

    # -- damage -------------------------------------------------------------
    def solve_d(self, H):
        """(Gc l L + diag(Gc/l m + sum 2H A/3)) d = sum 2H A/3   (u frozen, H fixed)."""
        h2 = np.bincount(self.tris.ravel(), weights=np.repeat(2 * H * self.A / 3, 3), minlength=self.n)
        Kd = self.Gc * self.ell * self.L + sp.diags(self.Gc / self.ell * self.mass + h2)
        return spla.spsolve(Kd.tocsc(), h2)

    # -- one load step ------------------------------------------------------
    def staggered_step(self, u, d, H_old, fixed, tol_u=1e-5, tol_d=1e-5, maxit=2000, history=True,
                       callback=None):
        """Alternate minimisation at a fixed load (u carries the new prescribed values).

        Converged when BOTH  |R_u(u, d)| / |f_int(u, d = 0)| < tol_u  (mechanics in equilibrium
        with the latest damage) and  max |d_new - d_old| < tol_d.
        history=False uses psi+ of the current strain instead of H (WRONG: lets cracks heal;
        kept only so the test can show the difference).
        Returns u, d, H, info.
        """
        free = ~fixed
        res, dds = [], []
        for it in range(1, maxit + 1):
            u, _ = self.solve_u(u, d, fixed)
            pp = self.psi_plus(u)
            H = np.maximum(H_old, pp) if history else pp
            d_new = self.solve_d(H)
            dd = np.abs(d_new - d).max()
            d = d_new
            f0 = np.linalg.norm(self.internal_force(u, np.zeros(self.n)))
            r = np.linalg.norm(self.internal_force(u, d)[free]) / max(f0, 1e-300)
            res.append(r); dds.append(dd)
            if callback is not None:
                callback(it, u, d)
            if r < tol_u and dd < tol_d:
                return u, d, H, dict(converged=True, iters=it, res=res, dd=dds)
        return u, d, H, dict(converged=False, iters=maxit, res=res, dd=dds)


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------

def run_displacement_path(model, fixed, prescribe, deltas, reaction_dofs, snapshots=(),
                          verbose=False, iter_callback=None, **step_kw):
    """Quasi-static loading along a displacement path.

    prescribe(delta) -> full-length vector whose fixed entries are the prescribed values.
    reaction_dofs: dofs whose internal forces are summed into the reported reaction.
    iter_callback(step, it, u, d), if given, is called after every staggered iteration.
    Returns dict with delta, force, iterations, convergence flags, final staggered residuals,
    damage snapshots (nearest to the requested displacements) and the final state.
    """
    u = np.zeros(model.ndof)
    d = np.zeros(model.n)
    H = np.zeros(len(model.tris))
    out = dict(delta=[], force=[], iters=[], converged=[], res=[], dd=[], d_max=[],
               elastic=[], surface=[], snaps={}, d_min_change=[])
    snaps = list(snapshots)
    for k, delta in enumerate(deltas):
        u = u.copy()
        target = prescribe(delta)
        u[fixed] = target[fixed]
        d_prev = d
        cb = None if iter_callback is None else (lambda it, uu, dd, k=k: iter_callback(k, it, uu, dd))
        u, d, H, info = model.staggered_step(u, d, H, fixed, callback=cb, **step_kw)
        f = model.internal_force(u, d)[reaction_dofs].sum()
        el, su = model.energies(u, d)
        record = dict(delta=delta, force=f, iters=info["iters"], converged=info["converged"],
                      res=info["res"][-1], dd=info["dd"][-1], d_max=d.max(), elastic=el,
                      surface=su, d_min_change=(d - d_prev).min())
        for key, val in record.items():
            out[key].append(val)
        out.setdefault("history", []).append((np.array(info["res"]), np.array(info["dd"])))
        for s in snaps:
            if s not in out["snaps"] and delta >= s - 1e-12:
                out["snaps"][s] = (delta, d.copy(), u.copy())
        if verbose:
            print(f"  step {k:3d}  delta = {delta:.5f}  F = {f:.5f}  staggered its = {info['iters']:4d}"
                  f"  max d = {d.max():.3f}")
    for key in ("delta", "force", "iters", "res", "dd", "d_max", "elastic", "surface", "d_min_change"):
        out[key] = np.array(out[key])
    out["converged"] = np.array(out["converged"])
    out["u"], out["d"], out["H"] = u, d, H
    return out


def sen_tension_setup(ell=0.016, E=210.0, nu=0.3, Gc=2.7e-3, **mesh_kw):
    """Single-edge-notched tension test on the unit square.

    Units: lengths in mm (specimen 1 mm x 1 mm), E in kN/mm^2 (= GPa), Gc in kN/mm, so
    forces are in kN (per mm of thickness). Bottom edge fixed, top edge pulled up by delta
    (u_x = 0 there). Returns model, fixed mask, prescribe(delta), reaction dofs.
    """
    nodes, tris, bnd = sen_mesh(**mesh_kw)
    model = PhaseFieldModel(nodes, tris, E, nu, Gc, ell)
    fixed = np.zeros(model.ndof, bool)
    for s in ("bottom", "top"):
        fixed[2 * bnd[s]] = fixed[2 * bnd[s] + 1] = True
    top_y = 2 * bnd["top"] + 1

    def prescribe(delta):
        v = np.zeros(model.ndof)
        v[top_y] = delta
        return v

    return model, fixed, prescribe, top_y


def at2_peak_stress(E, Gc, ell, k=0.0):
    """Peak stress of a homogeneous AT2 bar under uniaxial tension (stress-free lateral edges).

    Homogeneous minimiser: d = psi / (psi + Gc/(2 l)), psi = E eps^2 / 2, sigma = g(d) E eps.
    With k = 0:  sigma_c = (9/16) sqrt(E Gc / (3 l))  at  eps_c = sqrt(Gc / (3 E l)).
    For k > 0 the maximum is found numerically (it differs by O(k)).
    """
    if k == 0:
        return 9.0 / 16.0 * np.sqrt(E * Gc / (3 * ell))
    eps = np.linspace(0, 3, 300001) * np.sqrt(Gc / (3 * E * ell))
    psi = 0.5 * E * eps**2
    d = psi / (psi + Gc / (2 * ell))
    return np.max(((1 - d) ** 2 + k) * E * eps)
