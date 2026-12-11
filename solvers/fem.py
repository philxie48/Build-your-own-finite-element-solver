"""Finite Element Method (FEM) with P1 linear triangles.

Main process (Poisson / steady heat,  -div(grad u) = f)
  1. Weak form:  find u with  integral grad(u).grad(v) dA = integral f v dA
                 for every test function v that vanishes on the Dirichlet boundary.
  2. Mesh:       split the domain into triangles; unknowns at the NODES.
  3. Shape functions on the reference triangle (xi, eta) in {(0,0), (1,0), (0,1)}:
                   N1 = 1 - xi - eta,   N2 = xi,   N3 = eta
                 u inside an element = sum_a N_a u_a  (linear, continuous).
  4. Map:        x(xi, eta) = sum_a N_a(xi, eta) x_a.  Its Jacobian
                   J_ij = dx_i / dxi_j      (row = physical coord, col = reference coord)
                 gives the physical gradients  grad N = J^{-T} grad_xi N
                 and the area  A_e = det(J) / 2.
  5. Element matrices:  Ke = A_e G^T G   (G = 2x3 matrix of shape-function gradients)
                        Fe = integral f N dA   (3-point quadrature, exact for quadratics)
  6. Assembly:   scatter every Ke, Fe into the global K, F (COO triplets, duplicates summed).
  7. Dirichlet:  split nodes into free (f) and boundary (b):
                   K_ff u_f = F_f - K_fb u_b
  8. Solve:      sparse direct solve for u_f.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import benchmark

# Gradients of the reference shape functions: row a = node a, columns = (d/dxi, d/deta).
# They are constant on the element because N_a is linear.
DN_REF = np.array([[-1.0, -1.0],
                   [ 1.0,  0.0],
                   [ 0.0,  1.0]])

# 3-point quadrature on the triangle (degree 2). Points in barycentric coordinates
# (L1, L2, L3) = values of (N1, N2, N3) at the point; each weight is 1/3 of the area.
QUAD_BARY = np.array([[2/3, 1/6, 1/6],
                      [1/6, 2/3, 1/6],
                      [1/6, 1/6, 2/3]])
QUAD_W = np.array([1/3, 1/3, 1/3])


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------

def fix_orientation(nodes, tris):
    """Reorder nodes of clockwise triangles so every element has det(J) > 0."""
    tris = tris.copy()
    p0, p1, p2 = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    det = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
           - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    cw = det < 0
    tris[cw] = tris[cw][:, [0, 2, 1]]        # swap the 2nd and 3rd node
    return tris


def structured_mesh(N, perturb=0.0, seed=0):
    """Unit square: (N+1)^2 nodes, each of the N^2 squares cut into 2 triangles.

    perturb > 0 moves every INTERIOR node by a random offset of up to
    +-perturb*h/2 in x and y, giving an irregular ('unstructured-looking') mesh.
    Keep perturb <= 0.5 so no triangle turns inside out.

    Returns nodes (n x 2), tris (m x 3, counter-clockwise) and a boolean
    array marking the boundary nodes.
    """
    h = 1.0 / N
    x = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(x, x, indexing="xy")          # node k = i + j (N+1)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    on_bnd = ((np.isclose(nodes[:, 0], 0) | np.isclose(nodes[:, 0], 1)
               | np.isclose(nodes[:, 1], 0) | np.isclose(nodes[:, 1], 1)))

    if perturb > 0:
        rng = np.random.default_rng(seed)
        shift = perturb * h * rng.uniform(-0.5, 0.5, size=nodes.shape)
        nodes[~on_bnd] += shift[~on_bnd]

    tris = []
    for j in range(N):
        for i in range(N):
            n00 = i + j * (N + 1)            # bottom-left corner of the square
            n10, n01, n11 = n00 + 1, n00 + N + 1, n00 + N + 2
            tris.append([n00, n10, n11])     # lower-right triangle
            tris.append([n00, n11, n01])     # upper-left triangle
    tris = np.array(tris)
    return nodes, tris, on_bnd


def plate_hole_mesh(L=1.0, a=0.35, n_theta=64, n_r=12, grading=1.4):
    """Square plate [-L, L]^2 with a central circular hole of radius a.

    Built by mapping a structured polar-like grid: ring j = 0 lies on the hole,
    ring j = n_r on the square. Outer nodes are spaced evenly along the square's
    perimeter (n_theta must be a multiple of 8 so the corners are nodes); the
    matching hole node sits at the same angle. Points in between are blended
      p = (1 - s) p_hole + s p_square,   s = (j / n_r)^grading
    (grading > 1 packs elements near the hole). Each quad -> 2 triangles.

    Returns nodes, tris, and a dict of boundary node index arrays
    'hole', 'left', 'right', 'top', 'bottom'.
    """
    assert n_theta % 8 == 0, "n_theta must be a multiple of 8"
    # Perimeter parameter t in [0, 8L), starting at (L, 0) and going counter-clockwise.
    t = np.arange(n_theta) * (8.0 * L / n_theta)
    outer = np.empty((n_theta, 2))
    for k, tk in enumerate(t):
        s = (tk + L) % (8 * L)               # shift so s = 0 at corner (L, -L)
        side, d = int(s // (2 * L)), s % (2 * L)
        if side == 0:   outer[k] = [L, -L + d]       # right edge, going up
        elif side == 1: outer[k] = [L - d, L]        # top edge, going left
        elif side == 2: outer[k] = [-L, L - d]       # left edge, going down
        else:           outer[k] = [-L + d, -L]      # bottom edge, going right
    theta = np.arctan2(outer[:, 1], outer[:, 0])
    inner = a * np.column_stack([np.cos(theta), np.sin(theta)])

    s = (np.arange(n_r + 1) / n_r) ** grading
    nodes = np.zeros((n_theta * (n_r + 1), 2))
    idx = lambda k, j: (k % n_theta) * (n_r + 1) + j
    for k in range(n_theta):
        for j in range(n_r + 1):
            nodes[idx(k, j)] = (1 - s[j]) * inner[k] + s[j] * outer[k]

    tris = []
    for k in range(n_theta):                 # wraps around: last column joins first
        for j in range(n_r):
            A, B = idx(k, j), idx(k + 1, j)
            C, D = idx(k + 1, j + 1), idx(k, j + 1)
            tris.append([A, B, C]); tris.append([A, C, D])
    tris = fix_orientation(nodes, np.array(tris))

    outer_ids = np.array([idx(k, n_r) for k in range(n_theta)])
    ox, oy = nodes[outer_ids, 0], nodes[outer_ids, 1]
    tol = 1e-9 * L
    bnd = {
        "hole": np.array([idx(k, 0) for k in range(n_theta)]),
        "left": outer_ids[ox <= -L + tol],
        "right": outer_ids[ox >= L - tol],
        "top": outer_ids[oy >= L - tol],
        "bottom": outer_ids[oy <= -L + tol],
    }
    return nodes, tris, bnd


# ---------------------------------------------------------------------------
# Element routines
# ---------------------------------------------------------------------------

def element_geometry(xy):
    """Jacobian, area and physical shape-function gradients of one triangle.

    xy: 3 x 2 array of node coordinates.
    J[i, j] = dx_i/dxi_j = sum_a x_a,i dN_a/dxi_j   ->   J = xy^T DN_REF.

    WHY THE TRANSPOSE: the chain rule gives, for each shape function,
        dN/dxi_j = sum_i (dN/dx_i)(dx_i/dxi_j) = sum_i J_ij dN/dx_i,
    i.e.  grad_xi N = J^T grad_x N.  Inverting:  grad_x N = J^{-T} grad_xi N.
    Using J^{-1} instead of J^{-T} is a classic bug: it only gives the right
    answer where J happens to be symmetric. On a structured mesh the error can
    still go unnoticed (a linear-field patch test may pass), so a patch test on
    a distorted mesh is what exposes it.
    """
    J = xy.T @ DN_REF                         # 2 x 2
    detJ = np.linalg.det(J)
    if detJ <= 0:
        raise ValueError("inverted or degenerate element (det J <= 0)")
    area = 0.5 * detJ                         # reference triangle has area 1/2
    G = np.linalg.solve(J.T, DN_REF.T)        # 2 x 3: column a = grad N_a = J^{-T} grad_xi N_a
    return J, area, G


def element_stiffness(xy):
    """Ke[a, b] = integral grad N_a . grad N_b dA = area * (G^T G)[a, b]."""
    _, area, G = element_geometry(xy)
    return area * (G.T @ G)


def element_load(xy, f):
    """Fe[a] = integral f N_a dA by the 3-point (degree-2) quadrature rule."""
    _, area, _ = element_geometry(xy)
    Fe = np.zeros(3)
    for Nq, w in zip(QUAD_BARY, QUAD_W):
        xq = Nq @ xy                          # physical point x(xi_q) = sum_a N_a x_a
        Fe += area * w * f(xq[0], xq[1]) * Nq
    return Fe


# ---------------------------------------------------------------------------
# Assembly, boundary conditions, solve
# ---------------------------------------------------------------------------

def assemble(nodes, tris, f=None):
    """Global stiffness K and load F by looping over elements (COO assembly)."""
    n = len(nodes)
    rows, cols, vals = [], [], []
    F = np.zeros(n)
    for tri in tris:
        xy = nodes[tri]
        Ke = element_stiffness(xy)
        # scatter the 3x3 block: local (a, b) -> global (tri[a], tri[b])
        rows.extend(np.repeat(tri, 3)); cols.extend(np.tile(tri, 3)); vals.extend(Ke.ravel())
        if f is not None:
            F[tri] += element_load(xy, f)
    # COO -> CSR sums the duplicate (row, col) entries: that IS the assembly.
    K = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return K, F


def solve_dirichlet(K, F, fixed, u_fixed):
    """Eliminate Dirichlet nodes:  K_ff u_f = F_f - K_fb u_b.

    fixed:   boolean mask of nodes with a prescribed value.
    u_fixed: the prescribed values, in the order of np.flatnonzero(fixed).
    Returns the full nodal solution and the reduced matrix K_ff.
    """
    is_fixed = np.asarray(fixed, dtype=bool)
    free = ~is_fixed
    u = np.zeros(K.shape[0])
    u[is_fixed] = u_fixed
    K_ff = K[free][:, free]
    K_fb = K[free][:, is_fixed]
    rhs = F[free] - K_fb @ u[is_fixed]
    u[free] = spla.spsolve(K_ff.tocsc(), rhs)
    return u, K_ff


def drop_zeros(A, tol=1e-12):
    """Remove stored entries that are zero up to round-off (|a| < tol max|A|)."""
    A = A.tocsr().copy()
    A.data[np.abs(A.data) < tol * np.abs(A.data).max()] = 0.0
    A.eliminate_zeros()
    return A


def solve_poisson(N, perturb=0.0, f=benchmark.source, g=None, seed=0):
    """Solve -laplace(u) = f on the (optionally perturbed) unit-square mesh.

    g(x, y): Dirichlet data on the boundary (default 0).
    Returns nodes, tris, u (nodal values) and the reduced matrix K_ff.

    Note: on the UNPERTURBED right-triangle mesh the diagonal couplings in K
    cancel exactly, so K_ff equals h^2 times the FDM 5-point matrix.
    """
    nodes, tris, on_bnd = structured_mesh(N, perturb, seed)
    K, F = assemble(nodes, tris, f)
    xb = nodes[on_bnd]
    ub = np.zeros(on_bnd.sum()) if g is None else g(xb[:, 0], xb[:, 1])
    u, K_ff = solve_dirichlet(K, F, on_bnd, ub)
    return nodes, tris, u, drop_zeros(K_ff)


def lumped_weights(nodes, tris):
    """Area associated with each node: one third of every touching triangle."""
    w = np.zeros(len(nodes))
    for tri in tris:
        _, area, _ = element_geometry(nodes[tri])
        w[tri] += area / 3.0
    return w


def element_gradients(nodes, tris, u):
    """Centroids and (constant) gradient of u in every element."""
    cent = nodes[tris].mean(axis=1)
    grad = np.zeros((len(tris), 2))
    for e, tri in enumerate(tris):
        _, _, G = element_geometry(nodes[tri])
        grad[e] = G @ u[tri]
    return cent, grad


def solve_plate_hole_heat(T_left=1.0, T_right=0.0, **mesh_kw):
    """Steady heat conduction (k = 1, no source) in a plate with a hole.

    Left edge T = T_left, right edge T = T_right (Dirichlet). The top, bottom and
    hole are insulated: zero normal flux is the NATURAL boundary condition of the
    weak form, so nothing at all has to be done for those edges.

    Returns a dict with nodes, tris, T, centroids and heat flux q = -grad T.
    """
    nodes, tris, bnd = plate_hole_mesh(**mesh_kw)
    K, F = assemble(nodes, tris, f=None)
    fixed = np.concatenate([bnd["left"], bnd["right"]])
    T_fixed = np.concatenate([np.full(len(bnd["left"]), T_left),
                              np.full(len(bnd["right"]), T_right)])
    is_fixed = np.zeros(len(nodes), dtype=bool)
    is_fixed[fixed] = True
    # values must be listed in the order of the boolean mask
    T_b = np.zeros(len(nodes)); T_b[fixed] = T_fixed
    T, _ = solve_dirichlet(K, F, is_fixed, T_b[is_fixed])
    cent, grad = element_gradients(nodes, tris, T)
    return {"nodes": nodes, "tris": tris, "T": T, "centroids": cent,
            "q": -grad, "boundary": bnd}
