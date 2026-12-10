# Simulation Encyclopedia — build your own solver

An interactive guide to how physics simulations are built, from electrons to engineering parts, plus three solvers written from scratch (FDM, FVM, FEM) that solve the same problem side by side.

**Website:** https://philxie48.github.io/Build-your-own-finite-element-solver/ (served from the `docs/` folder by GitHub Pages)

## What's inside

The site has five sections, in the order you would build a simulation:

| Section | Question | Pages and live demos |
|---|---|---|
| **1 · Modelling** | How do I build the physics? | From problem to model (phenomenon checklist) · choosing the scale (place phenomena on the length–time map) · choosing the equations (interactive equation builder). Running case study: a bracket that heats up — will it crack? |
| **2 · Levels** | What does each scale simulate? | Electronic (1D Schrödinger, band formation) · Atomistic (Lennard-Jones MD, Ising Monte Carlo) · Mesoscale (Cahn–Hilliard, grain growth, phase-field fracture) · Continuum (heated plate, waves vs diffusion) |
| **3 · Methods** | How do equations become numbers? | Catalogue in 8 groups (discretising fields, particles, electronic structure, time integration, solving the algebra, coupling & multiscale, verification, machine learning). Full pages so far: FDM, FVM, FEM, nonlinear solvers & coupling ([`solving_methods.md`](solving_methods.md)) |
| **4 · Projects** | Can I build it? | Project 1: one heat problem, three discretisations (`solvers/`). More planned: MD code, phase-field solver, nonlinear FEM, coupled fracture solver |
| **5 · Map** | Which method at which level? | Levels × methods grid |

## Repository layout

```
docs/                 the website (static HTML/CSS/JS, no build step)
  index.html          home: sections overview and multiscale map
  modelling/          how to build the physics (steps 1-3 so far)
  levels/             electronic, atomistic, mesoscale, continuum
  methods/            catalogue (index.html), fdm, fvm, fem, solving-methods
  projects/           project list, three-discretisations comparison
  map.html            levels x methods grid
  assets/             css, js (site.js, catalogue.js), figures, data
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
