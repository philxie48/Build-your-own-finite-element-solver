# Reference solvers

Three small, from-scratch solvers for the same benchmark, written to be read:

    −∇²u = f  on the unit square,  u = 0 on the boundary
    u = sin(πx) sin(πy),  f = 2π² sin(πx) sin(πy)

Everything is dimensionless (unit square, unit conductivity).

| File | What it is |
|---|---|
| `benchmark.py` | exact solution, source term, discrete L2 / max error norms, observed convergence rate |
| `fdm.py` | finite differences: 5-point stencil on (N+1)² nodes, Dirichlet values moved to the right-hand side, sparse solve. `heat_transient_explicit` = forward-Euler heat equation (stable for r = Δt/h² ≤ 1/4) |
| `fvm.py` | cell-centred finite volumes on N² cells: two-point fluxes, half-cell distance to the wall, midpoint-rule source. `advection_1d` = periodic 1D advection with upwind, central (FTCS) and Lax–Wendroff fluxes, total mass recorded every step |
| `fem.py` | P1 linear triangles: structured (optionally perturbed) mesh, reference element, Jacobian J = ∂x/∂ξ, ∇N = J⁻ᵀ∇_ξN, Ke = A GᵀG, 3-point load quadrature, COO assembly, Dirichlet elimination. `solve_plate_hole_heat` = steady heat in a plate with a hole |
| `run_all.py` | runs everything and writes the website figures (`docs/assets/img/solvers/`) and data (`docs/assets/data/convergence.json`) |

## Run

From the repository root:

```
pip install -r requirements.txt
python -m solvers.run_all        # about 30 s; regenerates every figure, GIF and convergence.json
python -m tests.test_solvers     # verification tests (no pytest needed)
```

The tests check: second-order L2 convergence of all three methods, the FEM patch
test (a linear field reproduced to round-off on a distorted mesh), exact mass
conservation of the finite-volume upwind scheme, and the r ≤ 1/4 stability limit
of the explicit heat scheme.
