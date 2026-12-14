"""Reference solvers for the Simulation Encyclopedia.

Three from-scratch solvers for the same benchmark problem

    -laplace(u) = f  on the unit square,  u = 0 on the boundary,
    u_exact = sin(pi x) sin(pi y),  f = 2 pi^2 sin(pi x) sin(pi y)

  benchmark.py  exact solution, source term, error norms
  fdm.py        finite differences (5-point stencil) + explicit transient heat
  fvm.py        cell-centred finite volumes + 1D advection schemes
  fem.py        P1 linear-triangle finite elements + plate-with-a-hole example
  run_all.py    regenerates every figure / data file used by the website
"""
