# Reference solvers

Small, from-scratch solvers written to be read. Each one belongs to a project on the website
(`docs/projects/`) and has its own verification tests in `tests/` (plain asserts, no pytest needed).

## Project 1 — one problem, three discretisations

The same benchmark solved three ways:

    −∇²u = f  on the unit square,  u = 0 on the boundary
    u = sin(πx) sin(πy),  f = 2π² sin(πx) sin(πy)

Everything is dimensionless (unit square, unit conductivity).

| File | What it is |
|---|---|
| `benchmark.py` | exact solution, source term, discrete L2 / max error norms, observed convergence rate |
| `fdm.py` | finite differences: 5-point stencil on (N+1)² nodes, Dirichlet values moved to the right-hand side, sparse solve. `heat_transient_explicit` = forward-Euler heat equation (stable for r = Δt/h² ≤ 1/4) |
| `fvm.py` | cell-centred finite volumes on N² cells: two-point fluxes, half-cell distance to the wall, midpoint-rule source. `advection_1d` = periodic 1D advection with upwind, central (FTCS) and Lax–Wendroff fluxes, total mass recorded every step. `shallow_water_2d` = 2D shallow-water equations, MUSCL (minmod) + HLL Riemann solver + SSP-RK2, reflective walls; `stoker_exact` = exact 1D dam break |
| `fem.py` | P1 linear triangles: structured (optionally perturbed) mesh, reference element, Jacobian J = ∂x/∂ξ, ∇N = J⁻ᵀ∇_ξN, Ke = A GᵀG, 3-point load quadrature, COO assembly, Dirichlet elimination. `solve_plate_hole_heat` = steady heat in a plate with a hole |
| `run_all.py` | runs everything and writes the website figures (`docs/assets/img/solvers/`) and data (`docs/assets/data/convergence.json`) |

Tests (`tests/test_solvers.py`): second-order L2 convergence of all three methods, the FEM patch test (a linear field
reproduced to round-off on a distorted mesh), exact mass conservation of the finite-volume upwind scheme, and the
r ≤ 1/4 stability limit of the explicit heat scheme.

## Project 2 — a molecular dynamics code

| File | What it is |
|---|---|
| `md.py` | 2D Lennard-Jones MD in reduced units: triangular-lattice start, zero-momentum velocities, minimum image, energy- or force-shifted cut-off, O(N²) reference forces, cell list + Verlet neighbour list, velocity-Verlet, Berendsen and Langevin (BAOAB) thermostats, virial pressure, g(r), MSD and diffusion coefficient |
| `run_md.py` | writes the `md_*` figures and the melting animation (`docs/assets/img/projects/`) |

Tests (`tests/test_md.py`): NVE energy error ∝ Δt², forces = −∇U (finite differences), cell list = all pairs to
round-off, momentum conservation, thermostat mean kinetic energy and fluctuations.

## Project 3 — a phase-field microstructure solver

| File | What it is |
|---|---|
| `phasefield.py` | 2D Cahn–Hilliard on a periodic grid: linearly stabilised semi-implicit Fourier-spectral scheme, explicit finite-difference reference and its stability limit, dispersion relation ω(k), structure-factor length L(t), tanh interface and interfacial energy |
| `run_phasefield.py` | writes the `pf_*` figures and the spinodal animation |

Tests (`tests/test_phasefield.py`): mass conservation, monotone energy decay, linear growth rates vs ω(k), equilibrium
interface width and energy, coarsening exponent, explicit stability limit.

## Project 4 — nonlinear FEM with Newton–Raphson

| File | What it is |
|---|---|
| `nlfem.py` | plane-strain compressible neo-Hookean on P1 triangles (reuses `fem.py`): deformation gradient, first Piola–Kirchhoff stress, consistent tangent, Newton with line search, load stepping, displacement control, Crisfield arc-length |
| `run_nlfem.py` | cantilever (with elastica reference), full vs modified Newton, line search on a hard step, shallow-arch snap-through |

Tests (`tests/test_nlfem.py`): tangent vs finite-difference Jacobian, patch test, small-strain limit, quadratic
convergence, frame indifference.

## Project 5 — a coupled multiphysics solver (phase-field fracture)

| File | What it is |
|---|---|
| `fracture.py` | AT2 phase-field fracture on P1 triangles (reuses `fem.py`): spectral tension/compression split, history field for irreversibility, staggered alternate minimisation, single-edge-notched mesh with a slit and refinement along the crack path |
| `run_fracture.py` | notched-specimen tension test, coarser-mesh comparison, one-pass (no iteration) pitfall, optional plate-with-hole demo (`--no-bracket` to skip) |

Tests (`tests/test_fracture.py`): 1D bar strength vs the analytical AT2 value, irreversibility under load–unload,
energy split, staggered convergence at every accepted step.

## Run

From the repository root:

```
pip install -r requirements.txt

python -m tests.test_solvers       # ~5 s
python -m tests.test_shallow_water # ~3 s
python -m tests.test_md            # ~10 s
python -m tests.test_phasefield    # ~10 s
python -m tests.test_nlfem         # ~1 s
python -m tests.test_fracture      # ~5 s

python -m solvers.run_all          # ~2 min: Project 1 figures, animations and convergence.json (--anims: animations only)
python -m solvers.run_md           # ~1 min
python -m solvers.run_phasefield   # ~1.5 min
python -m solvers.run_nlfem        # ~10 s
python -m solvers.run_fracture     # ~2.5 min
```

Dependencies: numpy, scipy, matplotlib, Pillow. Animations are written as animated WebP with Pillow (`solvers/anim.py`; no ffmpeg needed): about five times smaller than a GIF at the same size, and in full colour.

## Electron densities for the DFT viewer

| file | what it does |
|---|---|
| `dft_densities.py` | Kohn–Sham DFT (PBE0/def2-TZVPD, all-electron, PySCF) for nine molecules (H₂, N₂, HF, LiF, H₂O, NH₃, CH₄, C₂H₄, C₆H₆), geometries optimised at the same level with geomeTRIC. Exports on a 3D grid: total density ρ, deformation density Δρ = ρ − Σ free atoms, HOMO, LUMO and the electron localisation function, compressed to one byte per value, plus energies, Hirshfeld/Mulliken charges and dipoles (`docs/assets/data/dft/`) |

No `tests/` file: the script checks itself and prints the checks: electron count on PySCF's integration grid (exactly N),
convergence of the display-grid sum under refinement (water), ∫Δρ ≈ 0, orbital norms ≈ 1, ELF = 1 for H₂, the
viewer's enclosed-electron count, and dipoles against experiment (NIST CCCBDB: H₂O 1.857 vs 1.857 D, NH₃ 1.514 vs
1.476 D, HF 1.805 vs 1.827 D, LiF 6.253 vs 6.284 D).

```
pip install -r requirements-dft.txt
python -m solvers.dft_densities    # ~3 min (--skip-opt: ~30 s with stored geometries; --only h2o,nh3)
```