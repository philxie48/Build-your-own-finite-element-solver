/* Physics × methods: which numerical method is used for which field theory.
   Read by map.html together with catalogue.js (rows = the methods of window.CATALOGUE, matched by href).
   PHYSICS_FIELDS: the seven field pages (href relative to docs/).
   PHYSICS_USE:    per method href, per field id: "core" (standard choice) or "some" (used in some codes / niche);
                   a missing entry means the method is not used to solve that field's equations.
   PHYSICS_NOTES:  optional short remark shown in the cell tooltip.                                              */
window.PHYSICS_FIELDS = [
  { id: "heat",  name: "Heat",            href: "physics/heat.html" },
  { id: "solid", name: "Solid mechanics", href: "physics/solid-mechanics.html" },
  { id: "fluid", name: "Fluid flow",      href: "physics/fluid-flow.html" },
  { id: "mass",  name: "Mass transport",  href: "physics/mass-transport.html" },
  { id: "elec",  name: "Electricity",     href: "physics/electricity.html" },
  { id: "mag",   name: "Magnetism & EM waves", href: "physics/magnetism.html" },
  { id: "pf",    name: "Phase field",     href: "physics/phase-field.html" },
];

window.PHYSICS_USE = {
  // ---- discretising fields ----
  "methods/fdm.html": { heat: "core", mass: "core", pf: "core", mag: "core", solid: "some", fluid: "some", elec: "some" },
  "methods/fvm.html": { fluid: "core", mass: "core", heat: "core", solid: "some", elec: "some", mag: "some", pf: "some" },
  "methods/fem.html": { solid: "core", heat: "core", elec: "core", mag: "core", pf: "core", fluid: "some", mass: "some" },
  "methods/advanced-discretisation.html#dg": { fluid: "some", mag: "some", solid: "some" },
  "methods/advanced-discretisation.html#iga": { solid: "some", fluid: "some", pf: "some" },
  "methods/advanced-discretisation.html#spectral": { pf: "core", fluid: "some", solid: "some", heat: "some" },
  "methods/advanced-discretisation.html#bem": { elec: "some", mag: "some", solid: "some", heat: "some", fluid: "some" },
  "methods/meshless-particle.html": { fluid: "some", solid: "some" },
  "methods/meshless-particle.html#lbm": { fluid: "some", mass: "some" },
  // ---- particles & sampling (models of discrete entities, not solvers for field PDEs) ----
  "methods/sampling-dynamics.html#langevin": { fluid: "some" },
  // ---- time integration ----
  "methods/time-integration.html#euler": { heat: "core", mass: "core", pf: "core", fluid: "core", mag: "core", solid: "some", elec: "some" },
  "methods/time-integration.html#rk": { fluid: "core", heat: "some", mass: "some", mag: "some", pf: "some" },
  "methods/time-integration.html#theta": { heat: "core", mass: "core", fluid: "some", elec: "some", mag: "some", pf: "some" },
  "methods/time-integration.html#newmark": { solid: "core", mag: "some" },
  "methods/time-integration.html#symplectic": { solid: "some", mag: "some" },
  "methods/time-integration.html#imex": { pf: "core", fluid: "core", mass: "some", heat: "some" },
  "methods/time-integration.html#stability": { heat: "core", solid: "core", fluid: "core", mass: "core", mag: "core", pf: "core", elec: "some" },
  // ---- solving the algebra ----
  "methods/linear-algebra.html#direct": { solid: "core", heat: "core", elec: "core", mag: "core", fluid: "some", mass: "some", pf: "some" },
  "methods/linear-algebra.html#krylov": { heat: "core", solid: "core", fluid: "core", mass: "core", elec: "core", mag: "core", pf: "core" },
  "methods/linear-algebra.html#multigrid": { heat: "core", solid: "core", fluid: "core", elec: "core", mag: "core", mass: "some", pf: "some" },
  "methods/linear-algebra.html#eigen": { solid: "core", mag: "some", fluid: "some" },
  "methods/solving-methods.html": { solid: "core", fluid: "core", pf: "core", mag: "core", heat: "some", mass: "some", elec: "some" },
  // ---- coupling & multiscale ----
  "methods/multiscale-coupling.html#staggered": { heat: "core", solid: "core", fluid: "core", mass: "core", elec: "core", mag: "core", pf: "core" },
  "methods/multiscale-coupling.html#hierarchical": { solid: "core", pf: "core", heat: "some", fluid: "some", mass: "some", elec: "some", mag: "some" },
  "methods/multiscale-coupling.html#concurrent": { solid: "some", fluid: "some", pf: "some" },
  "methods/multiscale-coupling.html#homogenisation": { solid: "core", heat: "core", fluid: "some", mass: "some", elec: "some", mag: "some" },
  // ---- verification ----
  "methods/verification.html#mms": { heat: "core", solid: "core", fluid: "core", mass: "core", elec: "core", mag: "core", pf: "core" },
  "methods/verification.html#convergence": { heat: "core", solid: "core", fluid: "core", mass: "core", elec: "core", mag: "core", pf: "core" },
  "methods/verification.html#patch": { solid: "core", heat: "some", elec: "some" },
  // ---- machine learning ----
  "methods/machine-learning.html#pinn": { heat: "some", solid: "some", fluid: "some", mass: "some", pf: "some" },
  "methods/machine-learning.html#operators": { heat: "some", solid: "some", fluid: "some", pf: "some" },
  "methods/machine-learning.html#acceleration": { solid: "some", fluid: "some" },
};

window.PHYSICS_NOTES = {
  "methods/fdm.html": { mag: "FDTD (Yee staggered grid) for EM waves", pf: "explicit or semi-implicit on regular grids", fluid: "staggered (MAC) grids, DNS codes" },
  "methods/fvm.html": { fluid: "the workhorse of CFD", mass: "conservative advection–diffusion", heat: "conjugate heat transfer in CFD codes", pf: "e.g. FiPy" },
  "methods/fem.html": { mag: "Nédélec edge elements for the curl–curl equation", pf: "mixed form for Cahn–Hilliard; phase-field fracture", fluid: "stabilised (SUPG/PSPG) or inf–sup stable pairs" },
  "methods/advanced-discretisation.html#spectral": { pf: "semi-implicit Fourier spectral on periodic boxes", fluid: "DNS of turbulence in simple domains", solid: "FFT solvers for polycrystal RVEs" },
  "methods/advanced-discretisation.html#bem": { elec: "capacitance, open-domain electrostatics", mag: "open-boundary magnetostatics, scattering", solid: "linear elasticity, fracture", fluid: "potential flow (panel methods), Stokes flow" },
  "methods/advanced-discretisation.html#dg": { mag: "DGTD for Maxwell's equations", fluid: "high-order compressible flow" },
  "methods/meshless-particle.html": { fluid: "SPH: free surfaces, sloshing", solid: "peridynamics, MPM: fragmentation, large deformation" },
  "methods/meshless-particle.html#lbm": { fluid: "complex geometry, porous media", mass: "transport in porous media" },
  "methods/sampling-dynamics.html#langevin": { fluid: "DPD: mesoscale hydrodynamics of soft matter" },
  "methods/time-integration.html#newmark": { solid: "structural dynamics, vibration, impact" },
  "methods/time-integration.html#imex": { pf: "stiff linear part implicit, nonlinear part explicit", fluid: "projection / fractional-step methods" },
  "methods/linear-algebra.html#multigrid": { mag: "needs curl-aware (auxiliary-space) multigrid", fluid: "pressure Poisson equation" },
  "methods/linear-algebra.html#eigen": { solid: "vibration modes, buckling", mag: "cavity and waveguide modes", fluid: "linear stability analysis" },
  "methods/solving-methods.html": { solid: "plasticity, contact, large strain", mag: "saturating B–H curves", fluid: "convective nonlinearity" },
};
