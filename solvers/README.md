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

## Project 6 — a CFD solver (lid-driven cavity)

| File | What it is |
|---|---|
| `cfd.py` | 2D incompressible Navier–Stokes on a staggered grid: projection method, Adams–Bashforth 2, central differences, pressure by a cosine transform; streamfunction, vorticity, main-vortex fit; Taylor–Green solution and published cavity benchmark values |
| `run_cfd.py` | one step in detail, steady flows at Re = 100, 400, 1000, centreline profiles, convergence, start-up animation (`--quick` skips the 256 × 256 run, `--anim` writes only the animation) |

Tests (`tests/test_cfd.py`): cell-by-cell mass balance, pressure solver vs a direct solve, checkerboard modes, order of
accuracy on the Taylor–Green vortex, centreline velocities vs Ghia et al. (1982), main vortex vs a spectral benchmark,
explicit time-step limit.

## Physics showcases — one recorded simulation per field

Each Physics page (`docs/physics/`) has a live browser demo plus one larger recorded simulation, written to
`docs/assets/img/physics/` as animated WebP. Every script prints its own checks; every one has a test file.

| file | what it does | run time |
|---|---|---|
| `showcase_heat.py` | the Modelling bracket through one machine cycle: 2D finite volumes on 500 × 150 cells with the hole masked, Crank–Nicolson with Rannacher steps at the kinks of the machine curve, face convection; energy ledger; 1D fin check | ~1.5 min |
| `showcase_waves.py` | P-SV elastic waves from an explosive source scattering off a free hole in aluminium: Virieux velocity–stress staggered grid, vacuum-formalism hole, split-field PML; exact 2D explosive-source solution | ~4 min |
| `showcase_kh.py` | Kelvin–Helmholtz roll-up and vortex pairing: pseudo-spectral 2D Navier–Stokes (vorticity form, 2/3 de-aliasing, integrating-factor RK4), 384², Re 2000, passive dye; Rayleigh-equation linear-stability solver | ~6.5 min |
| `showcase_turing.py` | Gray–Scott reaction–diffusion (Pearson 1993): spots, labyrinth and a Turing instability; exact spectral diffusion + RK4 reaction (Strang splitting), 400²; linear Turing analysis | ~4.5 min |
| `showcase_hotspot.py` | copper strip with a hole and a notch carrying 120 A: steady conduction with σ(T) and transient heat with the Joule source, two-way coupled (cut-cell finite volumes, Crank–Nicolson, LU-preconditioned CG) | ~3 min |
| `showcase_fdtd.py` | 2D Yee FDTD (TMz) with CPML: a 10 GHz plane wave through a double slit, compared with Fraunhofer/Young | ~2 min |
| `showcase_spinodal3d.py` | 3D Cahn–Hilliard on a periodic 96³ grid (same stabilised semi-implicit spectral scheme as `phasefield.py`, `rfftn`, growing Δt ≤ 1): 50/50 and 30/70 mixtures, c = 0 isosurface (marching cubes), L = 2π/⟨k⟩ and V/A length scales, periodic domain count | ~4 min |

Tests (`tests/test_showcase_<name>.py`, each under 30 s):
- heat: 1D fin solution (far/near ratio 1/cosh mL), energy balance, steady state at the end of the hold, symmetry;
- waves: P and S wave speeds, exact 2D solution, discrete energy conservation without PML, monotone decay with PML, CFL blow-up, mirror symmetry;
- kh: Taylor–Green decay, inviscid energy/enstrophy conservation, Michalke's growth rate from the full solver;
- turing: exact diffusion of a Fourier mode and a Gaussian, second-order splitting, fastest-growing Turing wavelength, no instability for equal diffusivities;
- hotspot: current-crowding factors against the exact strip-with-hole table, steady energy balance, 1D fin and two-way plateau;
- fdtd: Yee phase speed, PEC-cavity energy and TM11 frequency, fringe spacing against λL/d and the two-source result;
- spinodal3d: half-spectrum Parseval energy, mass conservation, monotone energy at Δt up to 100, linear growth rates against Cahn's ω(k), coarsening exponent window, periodic domain count.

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
python -m tests.test_cfd           # ~30 s
python -m tests.test_showcase_heat        # ~3 s
python -m tests.test_showcase_waves       # ~10-20 s
python -m tests.test_showcase_kh          # ~5 s
python -m tests.test_showcase_turing      # ~9 s
python -m tests.test_showcase_hotspot     # ~9 s
python -m tests.test_showcase_fdtd        # ~12 s
python -m tests.test_showcase_spinodal3d  # ~23 s

python -m solvers.run_all          # ~2 min: Project 1 figures, animations and convergence.json (--anims: animations only)
python -m solvers.run_md           # ~1 min
python -m solvers.run_phasefield   # ~1.5 min
python -m solvers.run_nlfem        # ~10 s
python -m solvers.run_fracture     # ~2.5 min
python -m solvers.run_cfd          # ~5 min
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