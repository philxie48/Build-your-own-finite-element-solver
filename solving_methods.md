# FEM Solving Methods - Detailed Implementation

## Table of Contents
1. [Linear System Solving](#linear-system-solving)
2. [Nonlinear System Solving](#nonlinear-system-solving)
3. [Multiphysics Coupling Strategies](#multiphysics-coupling-strategies)
4. [Convergence Criteria](#convergence-criteria)

---

## Notation and Sign Convention

Used throughout this document:
- Residual (out-of-balance force): `{R}({u}) = {F}_ext - {F}_int({u})`; equilibrium is `{R} = 0`
- Tangent stiffness: `[K_T] = ∂{F}_int/∂{u} = -∂{R}/∂{u}`
- Newton step: `[K_T]{Δu} = {R}`
- For conservative problems `{R} = -∇Π`, where `Π({u})` is the total potential energy, so `{R}` points downhill in energy

---

## Linear System Solving

### Linear Problems: Assembly (Direct Stiffness Method) and Solve

**Fundamental Equation:**
```
[K]{u} = {F}
```

**Term Definitions:**
- `[K]` = Global stiffness matrix (n×n). Singular until Dirichlet conditions remove the rigid-body modes; symmetric positive definite after that for linear elasticity/diffusion (non-symmetric for convection, follower loads, non-associative plasticity)
- `{u}` = Unknown displacement vector (n×1)
- `{F}` = Known force vector (n×1)
- `n` = Total degrees of freedom in the system

**Assembly Process:**
```
Global assembly:
[K] = Σₑ [K]ₑ    (assemble all element stiffness matrices)
{F} = Σₑ {F}ₑ    (assemble all element force vectors)

Element stiffness matrix:
[K]ₑ = ∫_Ωₑ [B]ᵀ[D][B] dΩ
```

**Where:**
- `[B]` = Strain-displacement matrix (relates strains to nodal displacements)
- `[D]` = Material constitutive matrix (stress-strain relationship, constant for linear materials)
- `Ωₑ` = Element domain

**Characteristics:**
- **Matrix properties**: [K] is constant (independent of displacement)
- **Solution**: Direct, single-step solution
- **Uniqueness**: Unique solution for well-posed problems

### Linear Solution Methods

#### 1. Direct Methods

**LU Decomposition:**
```
[K] = [L][U]
Solve: [L]{y} = {F}  →  [U]{u} = {y}
```
- `[L]` = Lower triangular matrix
- `[U]` = Upper triangular matrix
- **Use**: General matrices, multiple right-hand sides

**Cholesky Decomposition:**
```
[K] = [L][L]ᵀ
Solve: [L]{y} = {F}  →  [L]ᵀ{u} = {y}
```
- **Requirement**: [K] must be symmetric positive definite
- **Advantage**: ~50% fewer operations than LU

**LDLT Decomposition:**
```
[K] = [L][D][L]ᵀ
```
- `[D]` = Diagonal matrix
- **Use**: Symmetric indefinite matrices (e.g., with Lagrange multipliers); needs symmetric pivoting (Bunch–Kaufman)

#### 2. Iterative Methods

**Conjugate Gradient (CG):**
```
Iteration: {u}ₖ₊₁ = {u}ₖ + αₖ{p}ₖ
```
- `αₖ` = Step size parameter
- `{p}ₖ` = Search direction vector
- **Requirement**: [K] symmetric positive definite
- **Convergence**: Iterations scale with √κ, κ = λₘₐₓ/λₘᵢₙ; for FE stiffness matrices κ = O(h⁻²), so preconditioning (Jacobi, ILU, AMG) is essential

**GMRES (Generalized Minimal Residual):**
```
Minimize: ||{F} - [K]{u}ₖ||₂ over Krylov subspace
```
- **Use**: General nonsymmetric matrices
- **Memory**: Requires storage of Krylov vectors

**BiCGSTAB (Biconjugate Gradient Stabilized):**
```
Combines BiCG with stabilization
```
- **Use**: Nonsymmetric, indefinite matrices
- **Advantage**: Often faster than GMRES, less memory

---

## Nonlinear System Solving

### 1. Nonlinear Equilibrium (Residual Form)

**Fundamental Equation:**
```
{R}({u}) = {F}_external - {F}_internal({u}) = 0
```

**Term Definitions:**
- `{R}({u})` = Residual vector (function of displacement, must be zero at equilibrium)
- `{F}_external` = Applied external forces (independent of displacement)
- `{F}_internal({u})` = Internal forces (depend on current displacement state)
- `{u}` = Current displacement state

**Internal Force Calculation:**
```
{F}_internal({u}) = Σₑ ∫_Ωₑ [B]ᵀ{σ}({u}) dΩ
```

**Where:**
- `{σ}({u})` = Stress vector (nonlinear function of displacement)
- `[B]` = Strain-displacement matrix (may depend on {u} for large deformations)

**Characteristics:**
- **Matrix properties**: Stiffness depends on current displacement state
- **Solution**: Iterative process required
- **Equilibrium**: Must satisfy force balance at convergence

### 2. Newton-Raphson Method

**Linearization Equation:**
```
[K_T]ⁱ{Δu}ⁱ = {R}ⁱ
```

**Term Definitions:**
- `[K_T]ⁱ` = Tangent stiffness matrix at iteration i (∂{F}_int/∂{u}|_{uⁱ} = -∂{R}/∂{u}|_{uⁱ})
- `{Δu}ⁱ` = Displacement increment for iteration i
- `{R}ⁱ` = Residual vector at current displacement state uⁱ

**Tangent Stiffness Components:**
```
[K_T] = [K_M] + [K_G]

Material tangent: [K_M] = Σₑ ∫_Ωₑ [B]ᵀ[D_T][B] dΩ
Geometric stiffness: [K_G] = Σₑ ∫_Ωₑ [G]ᵀ[S][G] dΩ
```

**Where:**
- `[D_T]` = Material tangent modulus (∂{σ}/∂{ε}, depends on current stress state)
- `[S]` = Current stress matrix
- `[G]` = Geometric matrix (for large deformation effects)

**Algorithm:**
```
1. Initialize: {u}⁰ = initial guess
2. For iteration i = 0, 1, 2, ...
   a) Compute: {R}ⁱ = {F}_ext - {F}_int({u}ⁱ)
   b) Check convergence: if ||{R}ⁱ|| < tolerance, STOP
   c) Compute: [K_T]ⁱ = ∂{F}_int/∂{u}|_{uⁱ}  (re-assembled every iteration)
   d) Solve: [K_T]ⁱ{Δu}ⁱ = {R}ⁱ  with Δu = 0 on Dirichlet boundaries
   e) Update: {u}ⁱ⁺¹ = {u}ⁱ + {Δu}ⁱ
```

**Convergence**: Quadratic near the solution, provided the tangent is exact/consistent (∂F_int/∂u of the *discrete* algorithm, e.g. the consistent algorithmic tangent in plasticity), non-singular at the solution and Lipschitz continuous nearby. Far from the solution there is no guarantee (see line search, trust region, arc-length below)

### 3. Modified Newton-Raphson Method

**Equation:**
```
[K_T]⁰{Δu}ⁱ = {R}ⁱ
```

**Term Definitions:**
- `[K_T]⁰` = Initial tangent stiffness (computed once at {u}⁰, kept constant)
- `{R}ⁱ` = Current residual (updated each iteration)

**Characteristics:**
- **Matrix**: Fixed throughout iterations (reduce computational cost)
- **Convergence**: Linear (slower than full Newton-Raphson)
- **Use**: When tangent matrix computation is expensive

### 4. Picard Iteration (Successive Substitution)

**Equation:**
```
[K({u}ⁱ)]{u}ⁱ⁺¹ = {F}_ext
```

**Term Definitions:**
- `[K({u}ⁱ)]` = Secant stiffness evaluated at the current iterate (re-assembled every iteration)
- `{u}ⁱ⁺¹` = New iterate

**Note:** Keeping a fixed initial stiffness instead, `[K₀]{Δu}ⁱ = {R}ⁱ`, is the *initial-stiffness method* (a variant of modified Newton), not Picard iteration.

**Characteristics:**
- **Matrix**: Secant matrix, no derivatives of the material law needed
- **Convergence**: Linear, may be slow for highly nonlinear problems
- **Stability**: More robust than Newton methods for some problems

### 5. Arc-Length Method

**Augmented System:**
```
[K_T   -{f}] [{Δu}] = [{R}         ]
[{a}ᵀ   b  ] [Δλ ]   [-g({u}, λ)]
```

**Term Definitions:**
- `[K_T]` = Tangent stiffness matrix
- `{f}` = Reference load vector
- `Δλ` = Load factor increment
- `{a}ᵀ, b` = Constraint equation coefficients
- `g({u}, λ)` = Constraint function

**Constraint Equation (Crisfield's spherical arc-length; Riks uses a linearised normal-plane constraint):**
```
g = {Δu}ᵀ{Δu} + Δλ²{f}ᵀ{f} - Δs² = 0
```

**Where:**
- `Δs` = Arc-length step size (prescribed)
- Controls both displacement and load increments simultaneously

**Purpose**: Handle limit points, snap-through, and snap-back behavior

### 6. Displacement Control Method

**Constrained System:**
```
[K_T   -{f}] [{Δu}] = [{R}            ]
[{e}ᵀ   0  ] [Δλ ]   [u_target - u_current]
```

**Term Definitions:**
- `{e}ᵀ` = Unit vector selecting controlled degree of freedom
- `u_target = u_start + Δu_prescribed` = Target value of the controlled DOF at the end of the step (`Δu_prescribed` = prescribed increment, `u_start` = value at the start of the step)
- `u_current` = Current displacement at controlled DOF (so the right-hand side is non-zero only in the first iteration of a step)
- `Δλ` = Unknown load factor increment

**Purpose**: Control specific displacement when load control fails

### 7. Operator Splitting

**Additive Splitting:**
```
∂{u}/∂t = L₁({u}) + L₂({u})

Split into:
∂{u₁}/∂t = L₁({u₁})  →  Solve: [K₁]{Δu₁} = {R₁}
∂{u₂}/∂t = L₂({u₂})  →  Solve: [K₂]{Δu₂} = {R₂}
```

**Term Definitions:**
- `L₁, L₂` = Differential operators (different physics)
- `[K₁], [K₂]` = Separate stiffness matrices for each subproblem
- `{R₁}, {R₂}` = Separate residual vectors

**Multiphysics Example:**
```
Thermal: [K_T]{ΔT} = {R_T}
Mechanical: [K_M]{Δu} = {R_M}
```

**Coupling**: Explicit through field updates between solves

### 8. Implicit-Explicit (IMEX) Schemes

**Time Integration Equation:**
```
([M]/Δt² + [C]/Δt + [K_implicit]){u}^(n+1) = {F}^(n+1) - [K_explicit]{u}^n + {F_inertial}
```

**Term Definitions:**
- `[M]` = Mass matrix
- `[C]` = Damping matrix  
- `[K_implicit]` = Implicitly treated stiffness (critical for stability)
- `[K_explicit]` = Explicitly treated stiffness (known from previous time step)
- `{F_inertial}` = Inertial forces from previous time steps
- `Δt` = Time step size

**Stability:**
- **Implicit part**: Unconditionally stable only for suitable schemes (e.g. backward Euler, average-acceleration Newmark) on linear problems
- **Explicit part**: Conditionally stable (CFL limit)

**Applications**: Structural dynamics, wave propagation, multiphysics

### 9. Line Search Methods

**Enhanced Newton Equation:**
```
{u}^(i+1) = {u}^i + α^i {Δu}^i
```

**Term Definitions:**
- `α^i` = Step size parameter (optimized at each iteration)
- `{Δu}^i` = Newton direction from `[K_T]^i{Δu}^i = {R}^i`

**Merit Function Minimization:**
```
Minimize: Π({u}^i + α{Δu}^i)   (energy, for conservative problems)
or:       φ(α) = ||{R}({u}^i + α{Δu}^i)||²   (merit function, general case)
```

**Where:**
- `φ(α)` = Merit function to be minimized along search direction
- Improves robustness far from the solution: with a sufficient-decrease condition and a non-singular Jacobian the merit function decreases every iteration; it can still stall at a local minimum of ||R||² that is not a root, so it does not guarantee convergence from any starting guess

**Variants:**
- **Backtracking**: Start α=1, reduce (e.g. halve) until sufficient decrease — the Armijo condition φ(α) ≤ φ(0) + c₁ α φ'(0), with c₁ ≈ 10⁻⁴; for φ = ½||R||² along the Newton direction φ'(0) = −||R||²
- **Wolfe conditions**: Armijo + curvature conditions
- **Golden section**: Systematic optimization

### 10. Trust Region Methods

**Constrained Minimization:**
```
Minimize: ||{R} - [K_T]{Δu}||² subject to ||{Δu}|| ≤ Δ^i
```

**Term Definitions:**
- `Δ^i` = Trust region radius at iteration i
- `||{Δu}||` = Norm of displacement increment
- Constraint bounds the step size based on model reliability

**Radius Update:**
```
If ρ^i > η₁: Δ^(i+1) = min(γ₁Δ^i, Δ_max)  (expand)
If ρ^i < η₂: Δ^(i+1) = γ₂Δ^i              (contract)
If ρ^i < η₀: reject the step (keep u^i) and re-solve with the smaller radius
```

**Where:**
- `ρ^i` = Ratio of actual to predicted reduction
- `η₀ ≤ η₂ < η₁` = Threshold parameters (typical η₀ ≈ 10⁻⁴, η₂ ≈ 0.25, η₁ ≈ 0.75)
- `γ₁, γ₂` = Expansion/contraction factors

### 11. Continuation/Homotopy Methods

**Homotopy Equation:**
```
H({u}, λ) = λ{R}_target({u}) + (1-λ){R}_easy({u}) = 0
```

**Term Definitions:**
- `λ` = Continuation parameter (0 to 1)
- `{R}_target({u})` = Target nonlinear residual
- `{R}_easy({u})` = Easy/linear starting residual
- `H({u}, λ)` = Homotopy function

**Path Following:**
```
d{u}/dλ = -[∂H/∂{u}]^(-1)[∂H/∂λ]
```

**Implementation:**
- Start: λ=0, solve easy problem
- Gradually increase λ to 1 (target problem)
- Track solution path continuously

### 12. Secant Methods

**Secant Approximation:**
```
[K_secant]^i ≈ -({R}^i - {R}^(i-1)) / ({u}^i - {u}^(i-1))     (1-D; minus sign because K_T = -∂R/∂u)
```

**Term Definitions:**
- `[K_secant]^i` = Secant approximation to tangent stiffness
- Uses difference quotients instead of derivatives
- No exact Jacobian computation required

**Broyden's Update:**
```
[B]^(i+1) = [B]^i + ({y}^i - [B]^i{s}^i){w}^i^T / ({w}^i^T{s}^i)     (secant condition [B]^(i+1){s}^i = {y}^i)
```

**Where:**
- `[B]` ≈ ∂{R}/∂{u} = -[K_T] (Newton-like step: [B]^i{Δu}^i = -{R}^i)
- `{s}^i = {u}^(i+1) - {u}^i` = Displacement difference
- `{y}^i = {R}^(i+1) - {R}^i` = Residual difference
- Convergence: superlinear near the solution (no quadratic rate, but no Jacobian assembly)
- `{w}^i` = Weight vector (w = s gives "good" Broyden); this is a rank-one update. BFGS and DFP are symmetric rank-two updates

### 13. Anderson Acceleration

**Accelerated Update:**
```
{u}^(i+1) = Σ_(j=0)^m α_j G({u}^(i-j))        (G = fixed-point map, e.g. one staggered sweep)
```

**Term Definitions:**
- `α_j` = Acceleration coefficients
- `m` = Number of previous iterations to use
- `{u}^(i-j)` = Solution from j iterations ago

**Coefficient Calculation:**
```
Minimize: ||Σ_(j=0)^m α_j {F}^(i-j)||² subject to Σ_(j=0)^m α_j = 1
```

**Where:**
- `{F}^(i-j) = G({u}^(i-j)) - {u}^(i-j)` = Fixed-point residual (Walker & Ni 2011)
- Accelerates slowly converging fixed-point methods

### 14. Multigrid Methods

**Full Approximation Scheme (FAS):**
```
Coarse grid: {R}_H({u}_H) = {R}_H(Î_h^H {u}_h) - I_h^H {R}_h({u}_h)
Correction:  {u}_h ← {u}_h + I_H^h ({u}_H - Î_h^H {u}_h)
```

**Term Definitions:**
- `{u}_H` = Coarse grid solution
- `{u}_h` = Fine grid solution
- `I_h^H` = Restriction operator for residuals (fine to coarse), `I_H^h` = interpolation (coarse to fine)
- `Î_h^H` = Restriction of the solution itself (e.g. injection)
- `{R}_H(Î_h^H {u}_h) - I_h^H {R}_h({u}_h)` = coarse right-hand side containing the fine-to-coarse defect correction τ_h^H; when the fine residual is zero the coarse solution is just Î_h^H {u}_h, so the fine solution is a fixed point

**V-Cycle Algorithm:**
1. Pre-smooth on fine grid
2. Restrict to coarse grid
3. Recurse: apply the same cycle on the coarse grid (solve exactly only on the coarsest level)
4. Interpolate back to fine grid
5. Post-smooth on fine grid

### 15. Pseudo-Transient Continuation

**Artificial Time Evolution:**
```
[M] d{u}/dt = {R}({u})          (R = F_ext - F_int; for conservative problems this is a gradient flow downhill in Π)
```

**Term Definitions:**
- `[M]` = Artificial mass matrix (diagonal)
- `d{u}/dt` = Artificial time derivative
- Drives system toward steady-state solution

**Time Stepping:**
```
([M]/Δt + [K_T]^i){Δu}^i = {R}^i
```

**Where:**
- `Δt` = Pseudo time step: small initially, increased as the residual drops (e.g. Δt_(k+1) = Δt_k ||R_(k-1)|| / ||R_k||); as Δt → ∞ the update becomes Newton (Kelley & Keyes 1998)
- Provides global convergence for difficult problems

### 16. Powell's Dog-Leg Method

**Combined Step:**
```
If ||{Δu}_Newton|| ≤ Δ: {Δu} = {Δu}_Newton
Else if ||{Δu}_Cauchy|| ≥ Δ: {Δu} = (Δ/||{Δu}_Cauchy||){Δu}_Cauchy
Else: {Δu} = τ{Δu}_Cauchy + (1-τ){Δu}_Newton, with τ chosen so that ||{Δu}|| = Δ
```

**Term Definitions:**
- `{Δu}_Newton` = Full Newton step
- `{Δu}_Cauchy` = Steepest descent step
- `τ` = Interpolation parameter
- `Δ` = Trust region radius

**Steepest Descent Step:**
```
{Δu}_Cauchy = -α∇(½||{R}||²) = +α[K_T]^T{R}
```

### 17. Nonlinear Conjugate Gradient

**Update Equations:**
```
{u}_(k+1) = {u}_k + α_k {p}_k
{p}_(k+1) = {R}_(k+1) + β_k {p}_k        (R = -∇Π is the steepest-descent direction)
```

**Term Definitions:**
- `α_k` = Step size (line search parameter)
- `{p}_k` = Search direction
- `β_k` = Conjugate direction parameter

**Beta Formulas:**
```
Fletcher-Reeves: β_k = ||{R}_(k+1)||² / ||{R}_k||²
Polak-Ribiere: β_k = {R}_(k+1)^T({R}_(k+1) - {R}_k) / ||{R}_k||²
```

### 18. Inexact Newton Methods

**Inexact Linear Solve:**
```
||[K_T]^i{Δu}^i - {R}^i|| ≤ η_i ||{R}^i||
```

**Term Definitions:**
- `η_i` = Forcing parameter (controls solve accuracy)
- Right side = Required residual reduction
- Allows approximate solution of Newton system

**Adaptive Forcing:**
```
η_i = min(η_max, ||{R}^i||^s)
```

**Where:**
- `s` = Superlinear convergence parameter
- `η_max` = Maximum forcing parameter
- Reduces computational cost while maintaining convergence

### 19. Hybrid Methods

**Newton-Picard Switching:**
```
If ||{R}^i|| > switching_threshold: Use Picard iteration
Else: Switch to Newton-Raphson
```

**Adaptive Selection:**
```
Choose method based on:
- Convergence rate monitoring
- Residual reduction ratio
- Computational cost estimates
```

**Multi-Level Approach:**
- Coarse grid: Robust but slow methods
- Fine grid: Fast but sensitive methods
- Automatic method adaptation

### 20. Updated Lagrangian Method

**Incremental Formulation:**
```
∫_(Ω^i) [B_L^i]^T {S}^i dΩ + ∫_(Ω^i) [B_NL^i]^T {τ}^i dΩ = {F}_ext - {F}_int^i
```

**Term Definitions:**
- `Ω^i` = Current deformed configuration at iteration i
- `[B_L^i]` = Linear strain-displacement matrix (updated geometry)
- `[B_NL^i]` = Nonlinear strain-displacement matrix
- `{S}^i` = Second Piola-Kirchhoff stress
- `{τ}^i` = Kirchhoff stress

**Reference Update:**
```
Reference configuration updated after each converged load step: Ω^(n+1) = Ω^n + Δu^(n)
(within the Newton iterations of a step, integrals are evaluated on the current iterate's geometry)
```

**Characteristics:**
- **Reference**: Last converged configuration (updated each load step)
- **Note**: A full finite-strain formulation; uses Cauchy/Kirchhoff stress with spatial B-matrices (the equation above schematically mixes measures)
- **Use**: Large deformation problems

### 21. Total Lagrangian Method

**Total Formulation:**
```
∫_(Ω^0) [B_0]^T {S} dΩ + ∫_(Ω^0) [B_NL0]^T {S} dΩ = {F}_ext - {F}_int
```

**Term Definitions:**
- `Ω^0` = Original undeformed configuration (fixed reference)
- `[B_0]` = Strain-displacement matrix in original configuration
- `[B_NL0]` = Nonlinear terms referred to original configuration
- All quantities referred to initial configuration

**Total Deformation:**
```
[F_def] = [I] + ∇₀{u}_total
```

**Where:**
- `[F_def]` = Total deformation gradient (not the force vector {F})
- `{u}_total` = Total displacement from original configuration
- `[I]` = Identity matrix

**Characteristics:**
- **Reference**: Original configuration (never updated)
- **Advantage**: Clear physical interpretation
- **Challenge**: Severe mesh distortion (TL itself handles large strains)

### 22. Arbitrary Lagrangian-Eulerian (ALE)

**ALE Equation:**
```
∫_(Ω_mesh) [B]^T {σ} dΩ = {F}_ext - ∫_(Ω_mesh) ρ {a}_mesh dΩ
```

**Term Definitions:**
- `Ω_mesh` = Current mesh configuration
- `{a}_mesh` = Acceleration relative to mesh motion
- `ρ` = Material density
- Mesh can move independently of material

**Mesh Velocity:**
```
{v}_mesh = d{x}_mesh/dt (prescribed mesh motion)
{v}_material = {v}_mesh + {v}_relative
```

**Where:**
- `{v}_mesh` = Mesh point velocity
- `{v}_relative` = Material velocity relative to mesh
- Allows optimization of mesh quality

**Applications**: Fluid-structure interaction, free surfaces, contact

### 23. Active Set Methods

**Constraint Classification:**
```
Active set: A^i = {j : g_j({u}^i) = 0}
Inactive set: I^i = {j : g_j({u}^i) < 0}
```

**Term Definitions:**
- `g_j({u})` = j-th inequality constraint function
- `A^i` = Set of active constraints at iteration i
- `I^i` = Set of inactive constraints
- Only active constraints affect solution

**Equality Constrained Subproblem:**
```
[K_T   C_A^T] [{Δu}] = [{R} ]
[C_A   0   ] [{λ} ]   [{0} ]
```

**Where:**
- `C_A` = Jacobian of active constraints
- `{λ}` = Lagrange multipliers for active constraints
- Solve only for currently active constraints

### 24. Interior Point Methods

**Barrier Function:**
```
Minimize: Π({u}) - μ Σ_j ln(-g_j({u}))
```

**Term Definitions:**
- `μ` = Barrier parameter (μ → 0)
- `g_j({u}) < 0` = Inequality constraints
- `ln(-g_j)` = Logarithmic barrier (prevents constraint violation)

**KKT System:**
```
[K_T + μ H_barrier] {Δu} = {R} - μ ∇barrier
```

**Where:**
- `H_barrier` = Hessian of barrier function
- `∇barrier` = Gradient of barrier function
- Path-following approach as μ decreases

### 25. Augmented Lagrangian Method

**Augmented Objective:**
```
L_A({u}, {λ}, r) = Π({u}) + {λ}^T{g}({u}) + (r/2)||{g}({u})||²
```

**Term Definitions:**
- `{λ}` = Lagrange multiplier estimates
- `{g}({u})` = Constraint functions
- `r` = Penalty parameter
- Combines penalty method with Lagrange multipliers

**Multiplier Updates:**
```
{λ}^(k+1) = {λ}^k + r{g}({u}^k)
```

**Characteristics:**
- **Exact solution**: At finite penalty parameter
- **Robustness**: Less sensitive to penalty parameter choice
- **Convergence**: Linear in the multiplier updates (rate improves with larger r)

### 26. Sequential Quadratic Programming (SQP)

**Quadratic Subproblem:**
```
Minimize: (1/2){Δu}^T [H^k] {Δu} + {∇f}^T {Δu}
Subject to: {g}({u}^k) + [J_g^k]{Δu} = 0
```

**Term Definitions:**
- `[H^k]` = Approximation to Hessian of Lagrangian
- `{∇f}` = Gradient of objective function
- `[J_g^k]` = Jacobian of constraints
- `{Δu}` = Step in design variables

**BFGS Hessian Update:**
```
[H^(k+1)] = [H^k] + {y}{y}^T/{y}^T{s} - [H^k]{s}{s}^T[H^k]/{s}^T[H^k]{s}
```

**Where:**
- `{s} = {u}^(k+1) - {u}^k` = Step in variables
- `{y} = ∇L^(k+1) - ∇L^k` = Gradient difference

### 27. Gradient Projection Methods

**Projected Gradient:**
```
{u}^(k+1) = P({u}^k - α^k ∇f({u}^k))
```

**Term Definitions:**
- `P(·)` = Projection operator onto feasible set
- `α^k` = Step size parameter
- `∇f({u}^k)` = Gradient of objective function

**Projection Operation:**
```
For box constraints: u_i^min ≤ u_i ≤ u_i^max
P(u_i) = max(u_i^min, min(u_i, u_i^max))
```

**Active Set Identification:**
```
If u_i = u_i^min or u_i = u_i^max: constraint is active
Else: constraint is inactive
```

**Applications**: Bound-constrained optimization, contact problems

---

## Multiphysics Coupling Strategies

### 1. Staggered Coupling (Weak Coupling)

#### Algorithm
```
For each time step:
1. Solve Physics 1: [K₁]{Δu₁} = {R₁}
2. Update coupling terms
3. Solve Physics 2: [K₂]{Δu₂} = {R₂}
4. Check coupling convergence
5. Repeat if not converged
```

#### Jacobian Structure
```
Separate matrices:
Thermal: [K_T]{ΔT} = {R_T}
Mechanical: [K_M]{Δu} = {R_M}
```

### 2. Monolithic Coupling (Strong Coupling)

#### Algorithm
```
For each time step:
1. Form coupled residual: {R} = [{R_T}, {R_M}]ᵀ
2. Form coupled Jacobian: [J] = [J_TT  J_TM]
                               [J_MT  J_MM]
3. Solve: [J]{Δx} = -{R}
4. Update: {x} = {x} + {Δx}
```

#### Coupled Jacobian Blocks
```
J_TT: ∂R_T/∂T (thermal-thermal)
J_TM: ∂R_T/∂u (thermal-mechanical)
J_MT: ∂R_M/∂T (mechanical-thermal)
J_MM: ∂R_M/∂u (mechanical-mechanical)
```

### Comparison
| Aspect | Staggered | Monolithic |
|--------|-----------|------------|
| **Implementation** | Simpler | More complex |
| **Memory** | Lower | Higher |
| **Convergence** | May need sub-iterations (or diverge) for strong coupling | Quadratic near the solution; needs line search or other globalisation far from it, especially for non-convex energies |
| **Coupling Strength** | Weak to moderate | Strong |

---

## Convergence Criteria

### Linear Systems
```
Relative residual: ||r||/||b|| < tolerance (typically 1e-6 to 1e-12)
where r = b - Ax
```

### Nonlinear Systems
```
Force convergence: ||R||/||F_ext|| < 1e-6
Displacement convergence: ||Δu||/||u|| < 1e-6  
Energy convergence: |Δu⁽ⁱ⁾ᵀR⁽ⁱ⁾| / |Δu⁽⁰⁾ᵀR⁽⁰⁾| < 1e-8   (energy increment relative to the first iteration)
```

### Multiphysics Systems

#### Staggered Coupling
```
Field-wise: ||ΔT||/||T|| < tol_T and ||Δu||/||u|| < tol_u
Combined: only after scaling each field (e.g. relative to its own initial residual or after non-dimensionalisation); otherwise the field with the largest units dominates
```

#### Monolithic Coupling
```
Unified: ||R_coupled||/||F_coupled|| < tol_R
         ||Δx_coupled||/||x_coupled|| < tol_x
```

---

## Method Summary

All FEM solving methods share the **direct stiffness method for assembly** (K = Σₑ Aₑᵀ Kₑ Aₑ) and, at their core, repeated linear solves:

```
[Matrix] × [Unknown] = [RHS]
```

**Method Hierarchy:**
1. **Single linear solve**: Linear problems
2. **Newton-Raphson**: Tangent re-assembled every iteration (nonlinear)
3. **Picard Iteration**: Secant matrix re-assembled every iteration (mildly nonlinear)
4. **Arc-Length**: Bordered Newton system (limit points, snap-back)
5. **Displacement Control**: Bordered Newton system (post-peak response)
6. **Operator Splitting / Staggered**: Sequential solves per field (multiphysics)
7. **Implicit-Explicit**: Mixed time integration (dynamics)

The choice depends on problem characteristics: linearity, coupling strength, time dependence, and computational requirements.
