"""Kohn-Sham DFT electron densities of small molecules for the website's 3D viewer.

    python -m solvers.dft_densities            # full run: optimise geometries, SCF, export (~5-10 min)
    python -m solvers.dft_densities --skip-opt # reuse the optimised geometries stored in the manifest

Needs PySCF and geomeTRIC (see requirements-dft.txt). Writes
    docs/assets/data/dft/manifest.json   grids, atoms, bonds, energies, charges, dipoles, quantisation
    docs/assets/data/dft/<key>.bin       quantised volumes, one byte per grid point and field

Main process (for every molecule)
  1. Level of theory: PBE0 hybrid functional (Perdew-Burke-Ernzerhof GGA with 25 % exact exchange,
     Adamo & Barone 1999) in the def2-TZVPD Gaussian basis (def2-TZVP of Weigend & Ahlrichs 2005 plus the diffuse
     functions of Rappoport & Furche 2010, needed for good dipole moments), all electrons,
     closed-shell restricted Kohn-Sham (RKS), PySCF integration grid level 4.
  2. Geometry: start from a textbook geometry in a chosen orientation, optimise it at the same level
     with geomeTRIC, then rotate the result back onto the start orientation (Kabsch) so that planar
     molecules stay in the xy plane and linear ones on the x axis.
  3. Final SCF at the optimised geometry: total energy, orbital energies, dipole moment.
  4. Free atoms: spherically averaged, spin-restricted atomic KS calculations with the same
     functional and basis (PySCF atom_ks, the same routine that builds PySCF's 'atom' initial guess).
     Their density matrices placed block-diagonally in the molecular AO basis give the
     "promolecule" density  rho_pro = sum_A rho_A^free(r - R_A)  (neutral, non-interacting atoms).
  5. On a uniform box grid (atoms +- 3.5 A, spacing 0.18 A, at most 80 points per axis):
       rho        total density = 2 sum_occ |psi_i|^2                       [e / bohr^3]
       drho       deformation density rho - rho_pro                        [e / bohr^3]
       homo, lumo frontier Kohn-Sham orbitals (signed; degenerate sets rotated to be axis-aligned)
                                                                           [bohr^-3/2]
       elf        electron localisation function (Becke & Edgecombe 1990) from the KS orbitals:
                  D = tau - |grad rho|^2 / (8 rho),  D_h = (3/10)(3 pi^2)^(2/3) rho^(5/3),
                  ELF = 1 / (1 + (D/D_h)^2),  tau = 1/2 sum_i f_i |grad psi_i|^2
  6. On the molecular DFT integration grid (accurate quadrature): electron count, Hirshfeld charges
     q_A = Z_A - int w_A rho dV with w_A = rho_A^free / rho_pro (Hirshfeld 1977), the number of
     electrons outside the box, and reference values of int_{rho < c} rho dV used to validate the
     viewer's "fraction of electrons inside the isosurface".
  7. Quantise: rho -> uint8 on a log10 scale; drho, homo, lumo -> int8 on a symmetric asinh scale
     v = s sinh(q/127 * A); elf -> uint8 linear on [0, 1]. Parameters go into the manifest.

Checks printed: SCF convergence, electrons on the integration grid and on the box grid, int drho ~ 0,
orbital norms on the box grid, ELF = 1 for H2 (a single doubly occupied orbital), the enclosed-electron
estimate against the integration grid, dipole moments against experiment.
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

try:
    from pyscf import dft, gto
    from pyscf.scf import atom_ks
except ImportError:  # pragma: no cover
    sys.exit("PySCF is needed: pip install -r requirements-dft.txt")

BOHR = 0.529177210903          # Angstrom per bohr
HARTREE_EV = 27.211386245988
XC = "PBE0"
BASIS = "def2-TZVPD"
GRID_LEVEL = 4
SPACING = 0.18                 # Angstrom
MARGIN = 3.5                   # Angstrom around the atoms
MAXDIM = 80                    # cap on grid points per axis (spacing grows if needed)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "assets", "data", "dft")

# Experimental gas-phase dipole moments (Debye), NIST CCCBDB (Computational Chemistry Comparison and
# Benchmark DataBase, Release 22 (May 2022), NIST Standard Reference Database 101), experimental dipole list:`n# H2O 1.857, NH3 1.476, HF 1.827 (mu_0); LiF 6.284 (mu_e, equilibrium value).
# Molecules with zero dipole by symmetry have exp = 0.
CCCBDB = "NIST CCCBDB Release 22 (2022), experimental dipole moments (LiF: equilibrium value)"

# ---------------------------------------------------------------------------
# 1. Molecules: start geometries (Angstrom) in the orientation used by the viewer
# ---------------------------------------------------------------------------


def _ring(n, r, phase):
    return [(r * np.cos(phase + 2 * np.pi * k / n), r * np.sin(phase + 2 * np.pi * k / n)) for k in range(n)]


def start_geometries():
    b, c = 1.09 * np.sin(np.radians(54.7356)), 1.09 * np.cos(np.radians(54.7356))
    nh3 = [("N", (0.0, 0.0, 0.0))]
    for k in range(3):
        a = 2 * np.pi * k / 3
        nh3.append(("H", (0.94 * np.cos(a), -0.37, 0.94 * np.sin(a))))
    c6 = [("C", (x, y, 0.0)) for x, y in _ring(6, 1.39, np.pi / 2)]
    h6 = [("H", (x, y, 0.0)) for x, y in _ring(6, 2.48, np.pi / 2)]
    return {
        "h2":   [("H", (-0.37, 0, 0)), ("H", (0.37, 0, 0))],
        "n2":   [("N", (-0.55, 0, 0)), ("N", (0.55, 0, 0))],
        "hf":   [("H", (-0.92, 0, 0)), ("F", (0.0, 0, 0))],
        "lif":  [("Li", (0.0, 0, 0)), ("F", (1.56, 0, 0))],
        "h2o":  [("O", (0, 0, 0)), ("H", (0.757, -0.587, 0)), ("H", (-0.757, -0.587, 0))],
        "nh3":  nh3,
        "ch4":  [("C", (0, 0, 0)), ("H", (b, c, 0)), ("H", (-b, c, 0)), ("H", (0, -c, b)), ("H", (0, -c, -b))],
        "c2h4": [("C", (0.666, 0, 0)), ("C", (-0.666, 0, 0)), ("H", (1.23, 0.923, 0)), ("H", (1.23, -0.923, 0)),
                 ("H", (-1.23, 0.923, 0)), ("H", (-1.23, -0.923, 0))],
        "c6h6": c6 + h6,
    }


MOLECULES = {
    "h2": dict(name="Hydrogen", formula="H₂", exp_dipole=0.0,
               note="Two protons share one pair of electrons: a covalent σ bond. The deformation density shows "
                    "charge moved from the outer ends into the region between the nuclei."),
    "n2": dict(name="Nitrogen", formula="N₂", exp_dipole=0.0,
               note="A triple bond (one σ, two π). Charge piles up in the bond and in the lone pairs on the "
                    "outside of each N; the LUMO is a π* orbital with a node between the atoms."),
    "hf": dict(name="Hydrogen fluoride", formula="HF", exp_dipole=1.827,
               note="A strongly polar covalent bond: F pulls density away from H. The HOMO is an F 2p lone pair "
                    "(one of a degenerate pair)."),
    "lif": dict(name="Lithium fluoride (gas-phase molecule)", formula="LiF", exp_dipole=6.284,
                note="Nearly ionic: Li gives most of its 2s electron to F. In Δρ the gain on F is compact and "
                     "strong, while the loss from the large, diffuse Li 2s cloud is spread thinly around Li "
                     "(lower the iso-value to see it) — compare with the shared bond charge of H₂."),
    "h2o": dict(name="Water", formula="H₂O", exp_dipole=1.857,
                note="Two O–H bonds and two lone pairs on O. Choose Δρ at an iso-value near 0.05 e/bohr³ (or the "
                     "ELF near 0.9) and the slice x = 0, perpendicular to the molecule: the lone pairs are two "
                     "separate lobes above O, one on each side of the molecular plane."),
    "nh3": dict(name="Ammonia", formula="NH₃", exp_dipole=1.476,
                note="A pyramid with one lone pair on N, pointing up. The HOMO is that lone pair — it is "
                     "why ammonia is a base."),
    "ch4": dict(name="Methane", formula="CH₄", exp_dipole=0.0,
                note="Four equivalent sp³ C–H bonds in a tetrahedron; no lone pairs, no dipole. The HOMO is "
                     "triply degenerate (one of the three is shown)."),
    "c2h4": dict(name="Ethylene", formula="C₂H₄", exp_dipole=0.0,
                 note="A C=C double bond: σ in the plane plus a π bond whose HOMO has lobes above and below "
                      "the molecular plane, which is a nodal plane (slice y = 0 to see them)."),
    "c6h6": dict(name="Benzene", formula="C₆H₆", exp_dipole=0.0,
                 note="Six equivalent C–C bonds: the π electrons are delocalised around the ring, above and "
                      "below the plane. HOMO and LUMO are both degenerate pairs."),
}

COV_RADIUS = {"H": 0.31, "Li": 1.28, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57}


# ---------------------------------------------------------------------------
# 2. Geometry optimisation and orientation
# ---------------------------------------------------------------------------


def make_mol(atoms, verbose=0):
    return gto.M(atom=[(el, tuple(xyz)) for el, xyz in atoms], basis=BASIS, unit="Angstrom",
                 symmetry=False, verbose=verbose)


def make_rks(mol):
    mf = dft.RKS(mol)
    mf.xc = XC
    mf.grids.level = GRID_LEVEL
    mf.conv_tol = 1e-10
    mf.max_cycle = 200
    return mf


def kabsch_onto(P, Q, w):
    """Rotate/translate P (n,3) onto Q (n,3) with weights w; returns the moved P."""
    pc = (w[:, None] * P).sum(0) / w.sum()
    qc = (w[:, None] * Q).sum(0) / w.sum()
    H = ((P - pc) * w[:, None]).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (P - pc) @ R.T + qc


def optimise(atoms):
    from pyscf.geomopt.geometric_solver import optimize
    mol = make_mol(atoms)
    mf = make_rks(mol)
    mf.conv_tol = 1e-9
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mol_eq = optimize(mf, maxsteps=60)          # geomeTRIC's own log is silenced
    xyz = mol_eq.atom_coords(unit="Angstrom")
    ref = np.array([a[1] for a in atoms], float)
    masses = mol.atom_mass_list()
    xyz = kabsch_onto(xyz, ref, masses)
    return [(el, tuple(p)) for (el, _), p in zip(atoms, xyz)]


def centre_on_mass(atoms):
    mol = make_mol(atoms)
    m = mol.atom_mass_list()
    xyz = np.array([a[1] for a in atoms], float)
    com = (m[:, None] * xyz).sum(0) / m.sum()
    xyz = xyz - com
    xyz[np.abs(xyz) < 1e-7] = 0.0
    return [(el, tuple(p)) for (el, _), p in zip(atoms, xyz)]


# ---------------------------------------------------------------------------
# 3. Free atoms and the promolecule density matrix
# ---------------------------------------------------------------------------


def free_atom_dms(mol):
    """Block-diagonal density matrices of the spherically averaged free atoms (one per atom)."""
    res = atom_ks.get_atm_nrks(mol, xc=XC)
    nao = mol.nao
    blocks = []
    for ia in range(mol.natm):
        el = mol.atom_symbol(ia)
        _, _, c, occ = res[el]
        dm_a = (c * occ) @ c.T
        p0, p1 = mol.aoslice_by_atom()[ia, 2:]
        P = np.zeros((nao, nao))
        P[p0:p1, p0:p1] = dm_a
        blocks.append(P)
    return blocks


# ---------------------------------------------------------------------------
# 4. Field evaluation on points
# ---------------------------------------------------------------------------


def frontier(mf, mol):
    """HOMO / LUMO coefficient vectors; degenerate sets rotated to diagonalise x^2+2y^2+3z^2
    (axis-aligned members); the member with the smallest value is shown."""
    e, C, occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    ih = int(np.where(occ > 0)[0][-1])
    il = ih + 1
    mol.set_common_orig((0, 0, 0))
    rr = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    F = rr[0, 0] + 2 * rr[1, 1] + 3 * rr[2, 2]
    out = {}
    for name, i in (("homo", ih), ("lumo", il)):
        idx = np.where(np.abs(e - e[i]) < 2e-4)[0]
        sub = C[:, idx]
        if len(idx) > 1:
            M = sub.T @ F @ sub
            w, U = np.linalg.eigh(M)
            vec = sub @ U[:, 0]
        else:
            vec = sub[:, 0]
        out[name] = dict(coeff=vec, energy=float(e[i]), degeneracy=int(len(idx)), index=i)
    return out


def eval_fields(mol, mf, P_pro_blocks, orbs, pts, chunk=12000):
    """rho, rho_pro, homo, lumo, elf at points (bohr)."""
    occ = mf.mo_occ
    Cocc = mf.mo_coeff[:, occ > 0] * np.sqrt(occ[occ > 0])
    P_pro = sum(P_pro_blocks)
    n = len(pts)
    rho = np.empty(n); rpro = np.empty(n); homo = np.empty(n); lumo = np.empty(n); elf = np.empty(n)
    cf = (3.0 / 10.0) * (3 * np.pi ** 2) ** (2.0 / 3.0)
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        ao = dft.numint.eval_ao(mol, pts[sl], deriv=1)            # (4, m, nao)
        phi = ao[0] @ Cocc                                         # sqrt(f_i) psi_i
        dphi = np.einsum("dmp,pi->dmi", ao[1:4], Cocc)
        r = (phi * phi).sum(1)
        g = 2 * (phi[None] * dphi).sum(2)                          # grad rho (3, m)
        tau = 0.5 * (dphi * dphi).sum((0, 2))
        rs = np.maximum(r, 1e-14)
        D = np.maximum(tau - (g * g).sum(0) / (8 * rs), 0.0)
        chi = D / (cf * rs ** (5.0 / 3.0))
        rho[sl] = r
        elf[sl] = 1.0 / (1.0 + chi * chi)
        rpro[sl] = np.einsum("mp,pq,mq->m", ao[0], P_pro, ao[0], optimize=True)
        homo[sl] = ao[0] @ orbs["homo"]["coeff"]
        lumo[sl] = ao[0] @ orbs["lumo"]["coeff"]
    return rho, rpro, homo, lumo, elf


def hirshfeld(mol, mf, P_pro_blocks, chunk=20000):
    """Hirshfeld charges, electron count and rho on the molecular integration grid."""
    coords, weights = mf.grids.coords, mf.grids.weights
    dm = mf.make_rdm1()
    n = len(weights)
    rho = np.empty(n)
    rho_a = np.empty((mol.natm, n))
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        ao = dft.numint.eval_ao(mol, coords[sl], deriv=0)
        rho[sl] = np.einsum("mp,pq,mq->m", ao, dm, ao, optimize=True)
        for ia, P in enumerate(P_pro_blocks):
            p0, p1 = mol.aoslice_by_atom()[ia, 2:]
            a = ao[:, p0:p1]
            rho_a[ia, sl] = np.einsum("mp,pq,mq->m", a, P[p0:p1, p0:p1], a, optimize=True)
    rpro = np.maximum(rho_a.sum(0), 1e-30)
    pop = (rho_a / rpro * rho * weights).sum(1)
    q = mol.atom_charges() - pop
    return q, float((rho * weights).sum()), float((rpro * weights).sum()), coords, weights, rho


# ---------------------------------------------------------------------------
# 5. Box grid and quantisation
# ---------------------------------------------------------------------------


def box_grid(xyz_ang):
    lo = xyz_ang.min(0) - MARGIN
    hi = xyz_ang.max(0) + MARGIN
    h = max(SPACING, float((hi - lo).max()) / (MAXDIM - 1))
    dims = np.ceil((hi - lo) / h).astype(int) + 1
    centre = 0.5 * (lo + hi)
    origin = centre - 0.5 * (dims - 1) * h
    return origin, h, dims


def quant_log(v, lmin, lmax):
    t = (np.log10(np.maximum(v, 10 ** lmin)) - lmin) / (lmax - lmin)
    return np.clip(np.rint(255 * t), 0, 255).astype(np.uint8)


def dequant_log(q, lmin, lmax):
    v = 10 ** (lmin + q.astype(float) / 255 * (lmax - lmin))
    return np.where(q == 0, 0.0, v)            # q = 0 means "below 10^lmin": decoded as 0


def quant_asinh(v, s, vmax):
    A = np.arcsinh(vmax / s)
    return np.clip(np.rint(127 * np.arcsinh(v / s) / A), -127, 127).astype(np.int8)


def dequant_asinh(q, s, vmax):
    A = np.arcsinh(vmax / s)
    return s * np.sinh(q.astype(float) / 127 * A)


def bonds_of(atoms):
    out = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            d = np.linalg.norm(np.subtract(atoms[i][1], atoms[j][1]))
            if d < 1.3 * (COV_RADIUS[atoms[i][0]] + COV_RADIUS[atoms[j][0]]):
                out.append([i, j, round(float(d), 4)])
    return out


# ---------------------------------------------------------------------------
# 6. One molecule
# ---------------------------------------------------------------------------


def run_molecule(key, atoms, do_opt):
    info = MOLECULES[key]
    t0 = time.time()
    if do_opt:
        atoms = optimise(atoms)
    atoms = centre_on_mass(atoms)
    t_opt = time.time() - t0

    mol = make_mol(atoms)
    mf = make_rks(mol)
    e_tot = mf.kernel()
    assert mf.converged, f"{key}: SCF did not converge"
    dip = mf.dip_moment(unit="Debye", verbose=0)
    mull = mf.mulliken_pop(verbose=0)[1]
    orbs = frontier(mf, mol)
    P_blocks = free_atom_dms(mol)
    q_h, n_int, n_pro_int, gcoords, gweights, grho = hirshfeld(mol, mf, P_blocks)

    xyz = np.array([a[1] for a in atoms], float)
    origin, h, dims = box_grid(xyz)
    nx, ny, nz = (int(d) for d in dims)
    xs = origin[0] + h * np.arange(nx)
    ys = origin[1] + h * np.arange(ny)
    zs = origin[2] + h * np.arange(nz)
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")              # x fastest after ravel
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1) / BOHR   # bohr
    rho, rpro, homo, lumo, elf = eval_fields(mol, mf, P_blocks, orbs, pts)
    elf_dev_single = None
    if int((mf.mo_occ > 0).sum()) == 1:
        # One doubly occupied orbital (H2): tau equals the von Weizsaecker value, so ELF = 1 exactly.
        # Numerically it deviates only in the far tail (rho < 1e-6, box corners) where the AO values lose
        # precision;
        # record the deviation where the density matters, then store the exact value.
        elf_dev_single = float(np.abs(elf[rho > 1e-6] - 1).max())
        elf[:] = 1.0
    drho = rho - rpro
    dV = (h / BOHR) ** 3

    # sign convention for the orbitals: the largest-magnitude grid value is positive
    for arr, name in ((homo, "homo"), (lumo, "lumo")):
        if arr[np.argmax(np.abs(arr))] < 0:
            arr *= -1

    # electrons outside the box, from the integration grid
    gang = gcoords * BOHR
    outside = np.any((gang < origin) | (gang > origin + (dims - 1) * h), axis=1)
    n_out = float((grho * gweights)[outside].sum())

    # quantisation
    lmin, lmax = -5.0, float(np.ceil(np.log10(rho.max()) * 10) / 10)
    q_rho = quant_log(rho, lmin, lmax)
    sc = {"drho": 2e-3, "homo": 1e-2, "lumo": 1e-2}
    fields = {"rho": rho, "drho": drho, "homo": homo, "lumo": lumo}
    qs = {"rho": q_rho}
    meta = {"rho": dict(type="uint8", scale="log10", lmin=lmin, lmax=lmax, unit="e/bohr³")}
    for f in ("drho", "homo", "lumo"):
        vmax = float(np.abs(fields[f]).max())
        qs[f] = quant_asinh(fields[f], sc[f], vmax)
        meta[f] = dict(type="int8", scale="asinh", s=sc[f], vmax=vmax,
                       unit="e/bohr³" if f == "drho" else "bohr^-3/2")
    qs["elf"] = np.clip(np.rint(255 * elf), 0, 255).astype(np.uint8)
    meta["elf"] = dict(type="uint8", scale="linear", vmin=0.0, vmax=1.0, unit="dimensionless")

    # ---- checks ----
    N = mol.nelectron
    rho_q = dequant_log(q_rho, lmin, lmax)
    checks = dict(
        electrons=N,
        n_integration_grid=n_int,
        n_promolecule_integration_grid=n_pro_int,
        n_box_grid_raw=float(rho.sum() * dV),
        n_box_grid_quantised=float(rho_q.sum() * dV),
        n_outside_box=n_out,
        int_drho_box=float(drho.sum() * dV),
        int_drho_box_quantised=float(dequant_asinh(qs["drho"], sc["drho"], meta["drho"]["vmax"]).sum() * dV),
        homo_norm_box=float((homo ** 2).sum() * dV),
        lumo_norm_box=float((lumo ** 2).sum() * dV),
        elf_min_where_rho_gt_1em3=float(elf[rho > 1e-3].min()),
        enclosed_check=[],
    )
    # A plain grid sum misses the sharp 1s cores (the cusp at each nucleus is ~0.05 A wide).
    # For water, show that it converges to N when the spacing is refined (density only).
    if key == "h2o":
        dm = mf.make_rdm1()
        conv = []
        for k in (1, 2, 4):
            hk = h / k
            nk = (dims - 1) * k + 1
            axes = [origin[a] + hk * np.arange(nk[a]) for a in range(3)]
            tot = 0.0
            for zk in axes[2]:                                       # one z-plane at a time
                Yp, Xp = np.meshgrid(axes[1], axes[0], indexing="ij")
                p = np.stack([Xp.ravel(), Yp.ravel(), np.full(Xp.size, zk)], 1) / BOHR
                ao = dft.numint.eval_ao(mol, p, deriv=0)
                tot += float(np.einsum("mp,pq,mq->", ao, dm, ao, optimize=True))
            conv.append(dict(spacing=round(hk, 4), n=tot * (hk / BOHR) ** 3))
        checks_extra = dict(riemann_refinement=conv)
    else:
        checks_extra = {}
    # the viewer estimates the electrons inside rho > c as N - (sum of grid rho below c) - n_outside
    for c in (1e-3, 1e-2, 5e-2, 0.2):
        exact_below = float((grho * gweights)[grho < c].sum())
        grid_below = float(rho_q[rho_q < c].sum() * dV) + n_out
        checks["enclosed_check"].append(dict(iso=c, inside_exact=N - exact_below, inside_viewer=N - grid_below))

    checks.update(checks_extra)
    if elf_dev_single is not None:
        checks["elf_single_orbital_max_deviation_rho_gt_1e-6"] = elf_dev_single
    elapsed = time.time() - t0
    entry = dict(
        key=key, name=info["name"], formula=info["formula"], note=info["note"],
        atoms=[dict(el=el, Z=int(gto.charge(el)), xyz=[round(float(v), 5) for v in p]) for el, p in atoms],
        bonds=bonds_of(atoms),
        nelectron=N,
        grid=dict(origin=[round(float(v), 5) for v in origin], spacing=round(float(h), 5),
                  dims=[nx, ny, nz], order="x fastest, then y, then z", length_unit="Å"),
        fields=meta,
        energy_hartree=float(e_tot),
        homo=dict(energy_eV=orbs["homo"]["energy"] * HARTREE_EV, degeneracy=orbs["homo"]["degeneracy"],
                  index=orbs["homo"]["index"]),
        lumo=dict(energy_eV=orbs["lumo"]["energy"] * HARTREE_EV, degeneracy=orbs["lumo"]["degeneracy"],
                  index=orbs["lumo"]["index"]),
        occupied_eV=[round(float(e) * HARTREE_EV, 3) for e in mf.mo_energy[mf.mo_occ > 0]],
        dipole_debye=[round(float(v), 4) for v in dip],
        dipole_abs_debye=round(float(np.linalg.norm(dip)), 3),
        exp_dipole_debye=info["exp_dipole"],
        charges_hirshfeld=[round(float(v), 4) for v in q_h],
        charges_mulliken=[round(float(v), 4) for v in mull],
        n_outside_box=n_out,
        default_plane=dict(axis="z", value=0.0),
        checks=checks,
        timing_s=dict(optimisation=round(t_opt, 1), total=round(elapsed, 1)),
    )
    raw = b"".join(qs[f].tobytes() for f in ("rho", "drho", "homo", "lumo", "elf"))
    return entry, raw


# ---------------------------------------------------------------------------
# 7. Driver
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-opt", action="store_true", help="reuse geometries from the existing manifest")
    ap.add_argument("--only", nargs="*", help="molecule keys to (re)compute")
    args = ap.parse_args(argv)
    # exact-exchange builds allocate per-thread buffers; on many-core machines cap the threads so the
    # benzene step stays within ~1-2 GB of memory
    from pyscf import lib
    lib.num_threads(min(lib.num_threads(), 8))
    os.makedirs(OUT, exist_ok=True)
    man_path = os.path.join(OUT, "manifest.json")
    old = {}
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as fh:
            old = {m["key"]: m for m in json.load(fh)["molecules"]}

    starts = start_geometries()
    keys = list(MOLECULES)
    T0 = time.time()
    entries = []
    for key in keys:
        if args.only and key not in args.only and key in old:
            entries.append(old[key])
            continue
        if args.skip_opt and key in old:
            atoms, do_opt = [(a["el"], tuple(a["xyz"])) for a in old[key]["atoms"]], False
        else:
            atoms, do_opt = starts[key], True
        print(f"--- {key}: {'optimising + ' if do_opt else ''}SCF ...", flush=True)
        entry, raw = run_molecule(key, atoms, do_opt)
        fname = f"{key}.bin"
        with open(os.path.join(OUT, fname), "wb") as fh:
            fh.write(raw)
        entry["file"] = fname
        entry["bytes"] = len(raw)
        entries.append(entry)
        report(entry)

    manifest = dict(
        description="Kohn-Sham DFT electron densities, deformation densities, frontier orbitals and ELF "
                    "on uniform grids, generated by solvers/dft_densities.py",
        level_of_theory=f"{XC}/{BASIS}, all-electron restricted Kohn-Sham, PySCF, integration grid level {GRID_LEVEL}",
        geometry=f"optimised at {XC}/{BASIS} with geomeTRIC (gas phase, 0 K, no zero-point motion)",
        free_atoms="spherically averaged, spin-restricted atomic KS with the same functional and basis "
                   "(PySCF atom_ks); fractional occupations of open shells",
        charges="Hirshfeld (free-atom weights above, integration grid); Mulliken listed for comparison",
        dipole_reference=CCCBDB,
        units=dict(length="Å", rho="e/bohr³ (1 e/bohr³ = 6.748 e/Å³)", orbital="bohr^-3/2",
                   energy="hartree (total), eV (orbitals)", dipole="debye"),
        quantisation=dict(
            log10="v = 10^(lmin + q/255 (lmax - lmin)), q uint8; q = 0 means below 10^lmin (decode as 0)",
            asinh="v = s sinh(q/127 asinh(vmax/s)), q int8",
            linear="v = vmin + q/255 (vmax - vmin), q uint8"),
        field_order=["rho", "drho", "homo", "lumo", "elf"],
        field_labels=dict(rho="total density ρ", drho="deformation density Δρ = ρ − ρ_free atoms",
                          homo="HOMO", lumo="LUMO", elf="electron localisation function (ELF)"),
        generated=time.strftime("%Y-%m-%d"),
        runtime_s=round(time.time() - T0, 1),
        molecules=entries,
    )
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    total = sum(e["bytes"] for e in entries) + os.path.getsize(man_path)
    print(f"\nwrote {man_path} and {len(entries)} volume files, {total / 1e6:.2f} MB in total; "
          f"runtime {time.time() - T0:.0f} s")


def report(e):
    c = e["checks"]
    N = c["electrons"]
    print(f"  E = {e['energy_hartree']:.6f} Ha, HOMO {e['homo']['energy_eV']:.3f} eV (x{e['homo']['degeneracy']}),"
          f" LUMO {e['lumo']['energy_eV']:.3f} eV (x{e['lumo']['degeneracy']}),"
          f" gap {e['lumo']['energy_eV'] - e['homo']['energy_eV']:.3f} eV")
    print(f"  grid {e['grid']['dims']} h = {e['grid']['spacing']} A, file {e['bytes'] / 1e3:.0f} kB,"
          f" {e['timing_s']['total']} s (opt {e['timing_s']['optimisation']} s)")
    print(f"  electrons: N = {N}; integration grid {c['n_integration_grid']:.5f}"
          f" (free atoms {c['n_promolecule_integration_grid']:.5f});"
          f" box grid raw {c['n_box_grid_raw']:.4f} ({100 * (c['n_box_grid_raw'] / N - 1):+.2f} %),"
          f" quantised {c['n_box_grid_quantised']:.4f}; outside box {c['n_outside_box']:.2e}")
    print(f"  int drho box = {c['int_drho_box']:+.4f} e (quantised {c['int_drho_box_quantised']:+.4f});"
          f" |HOMO|^2 = {c['homo_norm_box']:.4f}, |LUMO|^2 = {c['lumo_norm_box']:.4f};"
          f" min ELF (rho>1e-3) = {c['elf_min_where_rho_gt_1em3']:.4f}")
    if "elf_single_orbital_max_deviation_rho_gt_1e-6" in c:
        print(f"    single orbital: max |ELF - 1| where rho > 1e-6 = {c['elf_single_orbital_max_deviation_rho_gt_1e-6']:.2e}"
              " (stored as exactly 1)")
    for rc in c.get("riemann_refinement", []):
        print(f"    plain grid sum at spacing {rc['spacing']} A: {rc['n']:.4f} electrons")
    for ec in c["enclosed_check"]:
        print(f"    rho > {ec['iso']:g}: inside exact {ec['inside_exact']:.4f}, viewer estimate {ec['inside_viewer']:.4f}")
    print(f"  dipole {e['dipole_abs_debye']:.3f} D (exp {e['exp_dipole_debye']} D);"
          f" Hirshfeld {e['charges_hirshfeld']}; Mulliken {e['charges_mulliken']}")
    print(f"  bonds {[(b[0], b[1], b[2]) for b in e['bonds']]}", flush=True)


if __name__ == "__main__":
    main()
