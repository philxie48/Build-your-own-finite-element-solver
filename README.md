# Simulation Encyclopedia — build your own solver

An interactive guide to how physics simulations are built, from electrons to engineering parts, plus three solvers written from scratch (FDM, FVM, FEM) that solve the same problem side by side.

**Website:** https://philxie48.github.io/Build-your-own-finite-element-solver/ (served from the `docs/` folder by GitHub Pages)

## What's inside

| Part | Pages | Live demos (run in the browser) |
|---|---|---|
| **Levels** | Electronic (DFT) · Atomistic (MD / MC) · Mesoscale (phase-field) · Continuum | 1D Schrödinger eigenstates and band formation · Lennard-Jones MD and Ising Monte Carlo · Cahn–Hilliard spinodal decomposition and grain growth · heated plate |
| **Solvers** | Finite Difference · Finite Volume · Finite Element · head-to-head comparison | stencils and matrices, stability limits, flux balance and advection schemes, shape functions, the Jacobian, assembly |
| **Reference** | Nonlinear solvers and multiphysics coupling | Newton–Raphson; the catalogue in [`solving_methods.md`](solving_methods.md) |

Each level page covers the governing equations, the main algorithm, and what that level passes to the next one. Each solver page walks through the method's main process, from the PDE to the matrix, the solve and the verification.

## Repository layout

```
docs/                 the website (static HTML/CSS/JS, no build step)
  index.html          home: multiscale map and overview
  levels/             electronic, atomistic, mesoscale, continuum
  methods/            fdm, fvm, fem, compare, solving-methods
  assets/             css, js, figures, data
  content/            markdown rendered by the site
solvers/              reference Python solvers (FDM, FVM, FEM) and run_all.py
tests/                verification tests (convergence rates, patch test, conservation, stability)
solving_methods.md    nonlinear solution methods and coupling strategies
```

## Run the solvers

```
pip install -r requirements.txt
python -m solvers.run_all        # regenerates every figure and data file in docs/assets
python -m tests.test_solvers     # verification tests
```

All three solvers solve −∇²u = f on the unit square with the exact solution u = sin(πx) sin(πy), so their accuracy and convergence can be compared directly.

## View the site locally

```
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000. Some pages fetch data files, which browsers block when a page is opened directly as `file://`, so use the local server.
