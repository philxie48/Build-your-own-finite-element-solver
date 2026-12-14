"""Nonlinear FEM: finite-deformation hyperelasticity solved with Newton-Raphson.

Plane strain, compressible neo-Hookean material, P1 (linear) triangles.

Main process
  1. Kinematics:   x = X + u.  Deformation gradient  F = I + grad_X u.
                   On a P1 triangle  F = I + sum_a u_a (x) grad_X N_a  is constant,
                   with grad_X N = J^{-T} grad_xi N taken from solvers/fem.py.
  2. Energy:       W(F) = mu/2 (tr C - 2) - mu ln J + lam/2 (ln J)^2,   C = F^T F, J = det F
                   (plane strain: F33 = 1, so the "3" of 3-D becomes "2" here).
  3. Stress:       P = dW/dF = mu (F - F^{-T}) + lam ln J F^{-T}     (first Piola-Kirchhoff)
  4. Residual:     R(u) = f_ext - f_int(u),   f_int[a, i] = A_e sum_J P_iJ dN_a/dX_J
  5. Tangent:      K = d f_int / d u,  with the 4th-order tensor
                     A_iJkL = dP_iJ/dF_kL = mu d_ik d_JL + lam Finv_Ji Finv_Lk
                                           + (mu - lam ln J) Finv_Li Finv_Jk
                   K[(a,i),(b,k)] = A_e sum_JL dN_a/dX_J A_iJkL dN_b/dX_L.
                   This single tensor contains BOTH the material and the geometric
                   (initial-stress) stiffness: it is the exact derivative of P.
  6. Newton:       K du = R,  u <- u + eta du  until |R| and |du . R| are small.
  7. Globalisation: load stepping, backtracking line search, displacement control
                   and Crisfield's arc-length method for limit points.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import fem


class InvertedElement(Exception):
    """Raised when some element has det F <= 0 (the trial state is inadmissible)."""


def lame(E, nu):
    """Lame constants (mu, lam) from Young's modulus and Poisson's ratio."""
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------

def rect_mesh(Lx, Ly, nx, ny, x0=0.0, y0=0.0):
    """Rectangle [x0, x0+Lx] x [y0, y0+Ly], nx x ny cells, each cut into 2 triangles.

    The diagonal alternates from cell to cell (a 'union-jack' pattern), which
    avoids the directional bias of the all-same-diagonal mesh in bending.
    Node k = i + j (nx + 1).
    """
    x = np.linspace(x0, x0 + Lx, nx + 1)
    y = np.linspace(y0, y0 + Ly, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="xy")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    tris = []
    for j in range(ny):
        for i in range(nx):
            n00 = i + j * (nx + 1)
            n10, n01, n11 = n00 + 1, n00 + nx + 1, n00 + nx + 2
            if (i + j) % 2 == 0:
                tris += [[n00, n10, n11], [n00, n11, n01]]
            else:
                tris += [[n00, n10, n01], [n10, n11, n01]]
    return nodes, fem.fix_orientation(nodes, np.array(tris))


def arch_mesh(span=20.0, rise=1.0, thick=0.25, nx=80, ny=4):
    """HALF of a shallow cosine arch, x in [0, span/2], centre line y0 = rise cos(pi x / span).

    Built by shifting a rectangle mesh vertically: node (x, t) -> (x, y0(x) + t),
    t in [-thick/2, thick/2]. x = 0 is the symmetry plane (crown), x = span/2 the support.
    """
    nodes, tris = rect_mesh(span / 2, thick, nx, ny, 0.0, -thick / 2)
    nodes[:, 1] += rise * np.cos(np.pi * nodes[:, 0] / span)
    return nodes, fem.fix_orientation(nodes, tris)


# ---------------------------------------------------------------------------
# The material point: F -> W, P, A   (vectorised over elements)
# ---------------------------------------------------------------------------

def inverse_2x2(F):
    """det and inverse of a stack of 2x2 matrices, F[..., i, J]."""
    J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
    Finv = np.empty_like(F)
    Finv[..., 0, 0] = F[..., 1, 1]
    Finv[..., 1, 1] = F[..., 0, 0]
    Finv[..., 0, 1] = -F[..., 0, 1]
    Finv[..., 1, 0] = -F[..., 1, 0]
    return J, Finv / J[..., None, None]


def energy_density(F, mu, lam):
    """W(F) = mu/2 (F:F - 2) - mu ln J + lam/2 (ln J)^2   (plane-strain neo-Hookean)."""
    J, _ = inverse_2x2(F)
    if np.any(J <= 0):
        raise InvertedElement
    lnJ = np.log(J)
    return 0.5 * mu * (np.einsum("...ij,...ij->...", F, F) - 2) - mu * lnJ + 0.5 * lam * lnJ**2


def piola_stress(F, mu, lam):
    """P = dW/dF = mu (F - F^{-T}) + lam ln J F^{-T}."""
    J, Finv = inverse_2x2(F)
    if np.any(J <= 0):
        raise InvertedElement
    FinvT = np.swapaxes(Finv, -1, -2)
    return mu * (F - FinvT) + lam * np.log(J)[..., None, None] * FinvT


def material_tangent(F, mu, lam):
    """A_iJkL = dP_iJ / dF_kL  (consistent tangent; material + geometric parts)."""
    J, Finv = inverse_2x2(F)
    lnJ = np.log(J)
    I = np.eye(2)
    A = mu * np.einsum("ik,JL->iJkL", I, I)[None]
    A = A + lam * np.einsum("eJi,eLk->eiJkL", Finv, Finv)
    A = A + (mu - lam * lnJ)[:, None, None, None, None] * np.einsum("eLi,eJk->eiJkL", Finv, Finv)
    return A


# ---------------------------------------------------------------------------
# The discrete model: u -> energy, f_int, K
# ---------------------------------------------------------------------------

class NeoHookeanModel:
    """P1 plane-strain neo-Hookean body. DOF numbering: dof 2*node + i (i = 0: x, 1: y)."""

    def __init__(self, nodes, tris, mu, lam, thickness=1.0):
        self.nodes, self.tris = np.asarray(nodes, float), np.asarray(tris)
        self.mu, self.lam = mu, lam
        ne = len(self.tris)
        self.ndof = 2 * len(self.nodes)
        self.G = np.empty((ne, 3, 2))           # G[e, a, J] = dN_a / dX_J (reference config.)
        self.A = np.empty(ne)                   # reference areas
        for e, tri in enumerate(self.tris):
            _, area, G = fem.element_geometry(self.nodes[tri])   # G = J^{-T} grad_xi N  (2 x 3)
            self.G[e], self.A[e] = G.T, area * thickness
        # element dof list in the local order (a, i) -> 2a + i
        self.edofs = np.stack([2 * self.tris, 2 * self.tris + 1], axis=2).reshape(ne, 6)
        self.rows = np.repeat(self.edofs, 6, axis=1).ravel()
        self.cols = np.tile(self.edofs, (1, 6)).ravel()
        # Round-off level of |f_int|: P = mu (F - F^-T) + ... is evaluated with O(1) terms,
        # so its absolute error is ~ eps (mu + lam) whatever the load. Newton cannot push
        # the residual below this; it is accepted as converged.
        gnorm = np.sqrt(np.einsum("eaJ,eaJ->e", self.G, self.G))
        self.force_floor = 50 * np.finfo(float).eps * (mu + abs(lam)) * np.linalg.norm(self.A * gnorm)

    # -- kinematics ---------------------------------------------------------
    def deformation_gradient(self, u):
        """F[e] = I + sum_a u_a (x) grad_X N_a   (constant per P1 element)."""
        ue = u.reshape(-1, 2)[self.tris]                         # (ne, 3, 2): u_a,i
        return np.eye(2)[None] + np.einsum("eai,eaJ->eiJ", ue, self.G)

    # -- energy, force, tangent ---------------------------------------------
    def strain_energy(self, u):
        return float(np.sum(self.A * energy_density(self.deformation_gradient(u), self.mu, self.lam)))

    def internal_force(self, u):
        """f_int[(a, i)] = sum_e A_e P_iJ dN_a/dX_J."""
        P = piola_stress(self.deformation_gradient(u), self.mu, self.lam)
        fe = self.A[:, None, None] * np.einsum("eiJ,eaJ->eai", P, self.G)     # (ne, 3, 2)
        return np.bincount(self.edofs.ravel(), weights=fe.ravel(), minlength=self.ndof)

    def tangent(self, u):
        """Consistent tangent K = d f_int / d u (sparse CSR)."""
        F = self.deformation_gradient(u)
        if np.any(inverse_2x2(F)[0] <= 0):
            raise InvertedElement
        Atan = material_tangent(F, self.mu, self.lam)
        Ke = np.einsum("eaJ,eiJkL,ebL->eaibk", self.G, Atan, self.G) * self.A[:, None, None, None, None]
        Ke = Ke.reshape(-1, 6, 6)
        return sp.coo_matrix((Ke.ravel(), (self.rows, self.cols)), shape=(self.ndof, self.ndof)).tocsr()

    def potential(self, u, f_ext):
        """Total potential energy  Pi = sum W A - f_ext . u   (dead loads)."""
        return self.strain_energy(u) - f_ext @ u


def linear_elastic_stiffness(nodes, tris, E, nu):
    """INDEPENDENT small-strain plane-strain stiffness, K = sum A_e B^T D B (Voigt form).

    Written with the classic B-matrix so it shares no code with the neo-Hookean
    tangent; the small-strain test compares the two.
    """
    D = E / ((1 + nu) * (1 - 2 * nu)) * np.array([[1 - nu, nu, 0],
                                                    [nu, 1 - nu, 0],
                                                    [0, 0, (1 - 2 * nu) / 2]])
    n = 2 * len(nodes)
    rows, cols, vals = [], [], []
    for tri in tris:
        _, area, G = fem.element_geometry(nodes[tri])
        B = np.zeros((3, 6))
        B[0, 0::2] = G[0]; B[1, 1::2] = G[1]
        B[2, 0::2] = G[1]; B[2, 1::2] = G[0]
        dofs = np.ravel(np.column_stack([2 * tri, 2 * tri + 1]))
        rows.extend(np.repeat(dofs, 6)); cols.extend(np.tile(dofs, 6))
        vals.extend((area * B.T @ D @ B).ravel())
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


# ---------------------------------------------------------------------------
# Newton-Raphson with load stepping and line search
# ---------------------------------------------------------------------------

def _split(K, free, fixed):
    return K[free][:, free].tocsc(), K[free][:, fixed]


def line_search(model, u, du, R, free, f_ext, c=1e-4, max_halvings=14):
    """Backtracking: try eta = 1, 1/2, 1/4, ... until the step is admissible and decreases the merit.

    Merit = total potential energy Pi when du is a descent direction (du . R > 0, since
    grad Pi = -R); otherwise the residual norm |R|. A trial with det F <= 0 anywhere
    is rejected outright. Returns (eta, number of halvings).
    """
    slope = du[free] @ R[free]                      # = -dPi/deta at eta = 0
    use_energy = slope > 0
    if use_energy:
        m0 = model.potential(u, f_ext)
    else:
        m0 = np.linalg.norm(R[free])
    eta = 1.0
    for h in range(max_halvings + 1):
        try:
            ut = u + eta * du
            if use_energy:
                if model.potential(ut, f_ext) <= m0 - c * eta * slope:
                    return eta, h
            else:
                Rt = f_ext - model.internal_force(ut)
                if np.linalg.norm(Rt[free]) <= (1 - c * eta) * m0:
                    return eta, h
        except InvertedElement:
            pass
        eta *= 0.5
    return eta, max_halvings


def newton(model, u0, fixed, u_target, f_ext, tol_r=1e-10, tol_e=1e-20, maxit=40,
           modified=False, use_line_search=False, verbose=False):
    """Solve f_int(u) = f_ext with u[fixed] = u_target[fixed].

    fixed:     boolean mask of prescribed dofs. The prescribed INCREMENT
               u_target - u0 on those dofs is applied in the first iteration
               (K_ff du_f = R_f - K_fb du_b), so displacement control is just
               a Dirichlet condition that changes from step to step.
    Convergence (both must hold):
        residual  |R_f| <= tol_r * max(|f_ext|, |reactions|)
        energy    |du_f . K_ff du_f| of the last correction <= tol_e * that of the first,
    or the residual has reached the round-off floor of f_int (model.force_floor).
    modified:  keep the tangent of the first iteration (modified Newton).
    Returns u, info dict with residual / energy histories.
    """
    fixed = np.asarray(fixed, bool)
    free = ~fixed
    u = u0.copy()
    du_b = (u_target - u0)[fixed]
    hist_r, hist_e, etas = [], [], []
    lu = None
    e0 = None
    for k in range(maxit + 1):
        fint = model.internal_force(u)
        R = f_ext - fint
        r = np.linalg.norm(R[free])
        ref = max(np.linalg.norm(f_ext[free]), np.linalg.norm(fint[fixed]), 1e-30)
        hist_r.append(r)
        if verbose:
            print(f"    it {k:2d}  |R| = {r:.3e}")
        prescribed = k == 0 and np.any(du_b != 0)
        if not prescribed and (r <= model.force_floor or
                               (r <= tol_r * ref and (k == 0 or hist_e[-1] <= tol_e * e0))):
            return u, dict(converged=True, iters=k, res=hist_r, energy=hist_e, eta=etas, ref=ref)
        if k == maxit:
            break
        if lu is None or not modified:
            K = model.tangent(u)
            Kff, Kfb = _split(K, free, fixed)
            lu = spla.splu(Kff)
        rhs = R[free] - (Kfb @ du_b if prescribed else 0.0)
        du = np.zeros_like(u)
        du[free] = lu.solve(rhs)
        if prescribed:
            du[fixed] = du_b
        e = abs(du[free] @ rhs)                     # energy norm of the correction
        if e0 is None:
            e0 = max(e, 1e-300)
        hist_e.append(e)
        eta = 1.0
        if use_line_search and not prescribed:
            eta, _ = line_search(model, u, du, R, free, f_ext)
        etas.append(eta)
        unew = u + eta * du
        # an inverted element makes ln J undefined: plain Newton has nowhere to go
        try:
            model.internal_force(unew)
        except InvertedElement:
            return u, dict(converged=False, iters=k + 1, res=hist_r, energy=hist_e, eta=etas, ref=ref,
                           failure="inverted element (det F <= 0)")
        u = unew
    return u, dict(converged=False, iters=maxit, res=hist_r, energy=hist_e, eta=etas, ref=ref,
                   failure="no convergence")


def load_stepping(model, f_hat, loads, fixed, u0=None, **newton_kw):
    """Apply f_ext = load * f_hat in increments; each step starts from the last solution.

    Returns the list of converged states [(load, u, info), ...]; stops at the first
    failed step.
    """
    u = np.zeros(model.ndof) if u0 is None else u0.copy()
    path = []
    for lam in loads:
        u_new, info = newton(model, u, fixed, u, lam * f_hat, **newton_kw)
        if not info["converged"]:
            path.append((lam, u_new, info))
            break
        u = u_new
        path.append((lam, u, info))
    return path


# ---------------------------------------------------------------------------
# Arc-length (Crisfield, cylindrical) for limit points
# ---------------------------------------------------------------------------

def arc_length(model, f_hat, fixed, ds, nsteps, ds_max=None, maxit=20, tol=1e-9,
               target_iters=5, lam_stop=None, verbose=False):
    """Follow the equilibrium path f_int(u) = lam f_hat through limit points.

    Unknowns per step: displacement increment Du and load increment Dlam, with the
    extra (cylindrical) constraint |Du|^2 = ds^2. Each corrector iteration solves
    K du_R = R and K du_F = f_hat with the same tangent, then picks dlam from the
    quadratic |Du + du_R + dlam du_F|^2 = ds^2 (root closest to the previous direction).
    Fixed dofs stay at zero. Returns arrays lam[i], u[i] and the iteration counts.
    """
    fixed = np.asarray(fixed, bool)
    free = ~fixed
    fh = f_hat[free]
    nf = np.linalg.norm(fh)
    u = np.zeros(model.ndof)
    lam = 0.0
    lams, us, its = [0.0], [u.copy()], [0]
    Du_prev = None
    ds_max = ds_max or 4 * ds
    for step in range(nsteps):
        ok = False
        for attempt in range(10):
            try:
                K = model.tangent(u)
                lu = spla.splu(K[free][:, free].tocsc())
                dut = lu.solve(fh)
                sgn = 1.0 if Du_prev is None else np.sign(dut @ Du_prev) or 1.0
                Dlam = sgn * ds / np.linalg.norm(dut)
                Du = Dlam * dut
                lam_ref = max(abs(lam), abs(Dlam))
                for it in range(1, maxit + 1):
                    ut = u.copy(); ut[free] += Du
                    R = (lam + Dlam) * fh - model.internal_force(ut)[free]
                    if np.linalg.norm(R) <= tol * nf * max(abs(lam + Dlam), lam_ref):
                        ok = True
                        break
                    lu = spla.splu(model.tangent(ut)[free][:, free].tocsc())
                    duR, duF = lu.solve(R), lu.solve(fh)
                    a = duF @ duF
                    b = 2 * duF @ (Du + duR)
                    c = (Du + duR) @ (Du + duR) - ds**2
                    disc = b * b - 4 * a * c
                    if disc < 0:
                        break
                    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)]
                    # choose the root whose new increment points most along the old one
                    dl = max(roots, key=lambda q: (Du + duR + q * duF) @ Du)
                    Du = Du + duR + dl * duF
                    Dlam += dl
            except InvertedElement:
                ok = False
            if ok:
                break
            ds *= 0.5
        if not ok:
            if verbose:
                print("  arc-length: step failed, stopping")
            break
        u[free] += Du
        lam += Dlam
        Du_prev = Du
        lams.append(lam); us.append(u.copy()); its.append(it)
        if verbose:
            print(f"  step {step:3d}  lam = {lam:.5g}  iters = {it}  ds = {ds:.3g}")
        ds = min(ds * np.sqrt(target_iters / max(it, 1)), ds_max)
        if lam_stop is not None and lam > lam_stop and step > 5:
            break
    return np.array(lams), np.array(us), np.array(its)
