# Simulation Encyclopedia — build your own solver

An interactive guide to how physics simulations are built, from electrons to engineering parts, plus six solvers written from scratch, each with its own verification tests.

## [→ Open the website](https://philxie48.github.io/simulation-encyclopedia/)

It runs in your browser, with nothing to install: https://philxie48.github.io/simulation-encyclopedia/

## What's inside

The site has six sections, in the order you would build a simulation:

| Section | Question | Pages and live demos |
|---|---|---|
| **1 · Modelling** | How do I build the physics? | Seven steps, one running case study (an aluminium bracket that heats up — will it crack at the bolt hole?): problem to model (phenomenon checklist) · choosing the scale (length–time map) · choosing the equations (equation builder) · simplifying (dimensionless numbers decide which terms to drop) · boundary conditions, parameters & data (sensitivity tornado and Monte Carlo life estimate) · coupling decisions (coupling-strength estimator) · verification & validation (validation plot) |
| **2 · Levels** | What does each scale simulate? | Electronic (1D Schrödinger, band formation) · Atomistic (Lennard-Jones MD, Ising Monte Carlo) · Mesoscale / microstructure (model families, Cahn–Hilliard, Potts grain growth) · Continuum (heated plate, waves vs diffusion) |
| **3 · Physics** | Which fields and laws? | Overview with a coupling matrix · heat · solid mechanics · fluid flow · mass transport · electricity · magnetism and EM waves · phase field (Allen–Cahn vs Cahn–Hilliard, dendrites, phase-field crystal); every page with balance law, material law, PDE type, couplings and a live demo |
| **4 · Methods** | How do equations become numbers? | A catalogue of 8 groups, every method with its own section: FDM, FVM (with a 2D dam break), FEM · spectral, DG, isogeometric, BEM · SPH, peridynamics, MPM, lattice Boltzmann · MD integrators, thermostats, Metropolis and kinetic Monte Carlo, Langevin, cellular automata · plane waves, LCAO, real-space, tight-binding, SCF mixing · time integration and stability · direct, Krylov, multigrid and eigenvalue solvers · nonlinear solvers ([`solving_methods.md`](solving_methods.md)) · multiscale coupling and homogenisation · verification (MMS, convergence, GCI, Jacobian checks) · machine learning (MLIPs, PINNs, surrogates, learned solver acceleration). Most sections have a live widget. |
| **5 · Projects** | Can I build it? | 1 · one heat problem, three discretisations · 2 · a molecular dynamics code · 3 · a phase-field solver · 4 · nonlinear FEM with Newton–Raphson and arc-length · 5 · a coupled phase-field fracture solver · 6 · a CFD solver (lid-driven cavity, projection method) |
| **6 · Map** | Which method where? | Levels × methods and physics × methods grids generated from the catalogue |

## Repository layout

```
docs/                 the website (static HTML/CSS/JS, no build step)
  index.html          home: sections overview and multiscale map
  modelling/          how to build the physics (overview + 7 steps)
  levels/             electronic, atomistic, mesoscale, continuum
  physics/            overview + coupling matrix and 7 field pages (heat ... phase field)
  methods/            catalogue (index.html) and the method pages
  projects/           project list and the 6 project pages
  map.html            levels x methods and physics x methods grids
  contact.html        contact page (linked from the footer of every page)
  assets/             css, js (site.js, catalogue.js, physics-catalogue.js), figures, data
  content/            markdown rendered by the site
solvers/              the project solvers (see solvers/README.md)
tests/                verification tests, one file per project
solving_methods.md    nonlinear solution methods and coupling strategies
```

## Run the solvers and tests

```
pip install -r requirements.txt
python -m tests.test_solvers       # Project 1: FDM / FVM / FEM
python -m tests.test_shallow_water # FVM page: 2D shallow-water dam break
python -m tests.test_md            # Project 2: molecular dynamics
python -m tests.test_phasefield    # Project 3: Cahn–Hilliard
python -m tests.test_nlfem         # Project 4: nonlinear FEM
python -m tests.test_fracture      # Project 5: phase-field fracture
python -m tests.test_cfd           # Project 6: incompressible flow

# Physics pages: one recorded showcase simulation per field
python -m tests.test_showcase_heat        # heat: bracket through a machine cycle
python -m tests.test_showcase_waves       # solid mechanics: elastic waves at a hole
python -m tests.test_showcase_kh          # fluid flow: Kelvin–Helmholtz instability
python -m tests.test_showcase_turing      # mass transport: Gray–Scott / Turing patterns
python -m tests.test_showcase_hotspot     # electricity: electro-thermal hot spot
python -m tests.test_showcase_fdtd        # magnetism & EM waves: FDTD double slit
python -m tests.test_showcase_spinodal3d  # phase field: 3D spinodal decomposition
```

Each project also has a script that regenerates its figures in `docs/assets/` (`python -m solvers.run_all`, `run_md`, `run_phasefield`, `run_nlfem`, `run_fracture`, `run_cfd`); each showcase has its own (`python -m solvers.showcase_<name>`). See [`solvers/README.md`](solvers/README.md) for what each file does and how long each run takes.

The electron densities in the 3D viewer on the electronic-structure page come from real DFT calculations (PBE0/def2-TZVPD, PySCF):

```
pip install -r requirements-dft.txt
python -m solvers.dft_densities          # ~3 min; --skip-opt reuses stored geometries (~30 s), --only h2o,nh3 redoes single molecules
```

## View the site locally

```
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000. Some pages fetch data files, which browsers block when a page is opened directly as `file://`, so use the local server.

## Licence

© 2026 BX. Code: [MIT](LICENSE). Text, figures and data: [CC BY 4.0](LICENSE-CONTENT.md) — reuse them freely, with credit. The libraries in `docs/assets/vendor/` keep their own MIT licences.
