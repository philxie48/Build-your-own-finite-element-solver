# Standard FEM Solving Procedure - Simplified Flow

## Essential Components Checklist

### 1. **Problem Setup**
- [ ] Domain geometry
- [ ] Boundary conditions (Dirichlet/Neumann)
- [ ] Initial conditions (if time-dependent)
- [ ] Material properties
- [ ] Loading conditions

### 2. **Mathematical Formulation**
- [ ] Weak form derivation from PDE
- [ ] Coordinate transformation (physical ↔ reference)
- [ ] Shape functions selection
- [ ] Integration scheme (Gauss quadrature)

### 3. **Discretization**
- [ ] Element type selection (1D/2D/3D, linear/quadratic)
- [ ] Mesh generation
- [ ] Element size determination
- [ ] Node numbering

### 4. **Physics Coupling & Analysis Type**
- [ ] **Single Physics**: One governing equation
- [ ] **Multiphysics**: Multiple coupled physics fields
  - **Staggered Approach**: Solve physics sequentially
  - **Monolithic Approach**: Solve all physics simultaneously
- [ ] **Linear Analysis**: `[K]{u} = {F}`
- [ ] **Nonlinear Analysis**: Choose solution method
  - Newton-Raphson
  - Modified Newton
  - Arc-length (for instability)
  - Load/displacement control

### 5. **Solution Process**
- [ ] Element matrix assembly
- [ ] Global system formation
- [ ] Boundary condition application
- [ ] System solving
- [ ] Convergence check (nonlinear only)

### 6. **Post-processing**
- [ ] Result extraction (displacement, stress, strain)
- [ ] Error estimation
- [ ] Visualization

## User Input Template

```yaml
# Minimal User Input Required
problem_type: "static/dynamic/thermal"
analysis_type: "linear/nonlinear"
dimension: "1D/2D/3D"

# Physics coupling
physics_type: "single/multiphysics"
# For multiphysics only
coupling_method: "staggered/monolithic"

geometry: "user_function()"
boundary_conditions: "user_function()"
material_properties: "user_function()"
loading: "user_function()"

# For nonlinear only
nonlinear_method: "newton_raphson/modified_newton/arc_length"  # or any other method from solving_methods.md
convergence_tolerance: 1e-6
max_iterations: 50

# For multiphysics
physics_fields: ["thermal", "mechanical", "fluid", "electromagnetic"]
coupling_terms: "user_function()"  # Define coupling between fields
```

## FEM Solving Procedure Flowchart

The following flowchart illustrates the complete FEM solving process from user input to final results:

```mermaid
flowchart TD
    A["🚀 START: User Problem Input"] --> B["📝 Problem Definition"]
    B --> C["📐 Geometry & Domain"]
    C --> D["🧮 Mathematical Formulation"]
    
    D --> MP{"🔬 Physics Type?"}
    MP -->|Single Physics| E{"🔀 Analysis Type?"}
    MP -->|Multiphysics| CP{"🔗 Coupling Method?"}
    
    CP -->|Staggered| ST["📈 Staggered Coupling"]
    CP -->|Monolithic| MT["🔄 Monolithic Coupling"]
    
    E -->|Linear| F["⚡ Linear Solver"]
    E -->|Nonlinear| G{"🎯 Nonlinear Method?"}
    
    G -->|Newton-Raphson| H["🔄 Newton-Raphson"]
    G -->|Modified Newton| I["🔄 Modified Newton"]
    G -->|Arc-Length| J["📈 Arc-Length Method"]
    
    ST --> ST1["Solve Physics 1"]
    ST1 --> ST2["Update Coupling Terms"]
    ST2 --> ST3["Solve Physics 2"]
    ST3 --> STC{"Coupling Converged?"}
    STC -->|No| ST1
    STC -->|Yes| CONV1["✅ Staggered Complete"]
    
    MT --> MTJ["🧮 Form Coupled Jacobian"]
    MTJ --> MTS["💻 Solve Monolithic System"]
    MTS --> MTC{"✅ Converged?"}
    MTC -->|No| MTO["🔄 Update All Fields"]
    MTO --> MTJ
    MTC -->|Yes| CONV2["✅ Monolithic Complete"]
    
    F --> K["🏗️ System Assembly"]
    H --> K
    I --> K
    J --> K
    
    K --> L["🔧 Apply Boundary Conditions"]
    L --> M["💻 Solve System"]
    
    M --> N{"✅ Converged?"}
    N -->|No| O["🔄 Update Solution"]
    O --> K
    N -->|Yes| CONV3["✅ Single Physics Complete"]
    
    CONV1 --> P["📊 Post-Processing"]
    CONV2 --> P
    CONV3 --> P
    
    P --> Q["📈 Results & Visualization"]
    Q --> R["🏁 END"]
    
    %% Detailed substeps
    B --> B1["Problem Type<br/>Static/Dynamic/Thermal"]
    B --> B2["Analysis Type<br/>Linear/Nonlinear"]
    B --> B3["Dimension<br/>1D/2D/3D"]
    B --> B4["Physics Type<br/>Single/Multiphysics"]
    
    C --> C1["Domain Geometry"]
    C --> C2["Boundary Conditions"]
    C --> C3["Material Properties"]
    C --> C4["Loading Conditions"]
    
    CP --> CP1["Define Coupling Terms"]
    CP1 --> ST
    CP1 --> MT
    
    D --> D1["Weak Form Derivation"]
    D --> D2["Coordinate Transform"]
    D --> D3["Shape Functions"]
    D --> D4["Gauss Integration"]
    D --> D5["Element Selection"]
    D --> D6["Mesh Generation"]
    
    MTJ --> MTJ1["∂R1/∂u1, ∂R1/∂u2"]
    MTJ --> MTJ2["∂R2/∂u1, ∂R2/∂u2"]
    MTJ --> MTJ3["Assemble Coupled Matrix"]
    
    K --> K1["Element Matrices"]
    K --> K2["Global Assembly"]
    
    P --> P1["All Field Variables"]
    P --> P2["Stress/Strain/Temperature"]
    P --> P3["Reaction Forces"]
    P --> P4["Error Estimation"]
    
    %% Styling
    classDef startEnd fill:#e1f5fe,stroke:#01579b,stroke-width:3px
    classDef process fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef decision fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef solver fill:#e8f5e8,stroke:#1b5e20,stroke-width:2px
    classDef multiphysics fill:#fff8e1,stroke:#f57f17,stroke-width:2px
    classDef substep fill:#fafafa,stroke:#616161,stroke-width:1px
    
    class A,R startEnd
    class B,C,D,K,L,M,O,P,Q process
    class MP,CP,E,G,N,STC,MTC decision
    class F,H,I,J solver
    class ST,ST1,ST2,ST3,MT,MTJ,MTS,MTO multiphysics
    class CONV1,CONV2,CONV3 process
    class B1,B2,B3,B4,C1,C2,C3,C4,CP1,D1,D2,D3,D4,D5,D6,K1,K2,P1,P2,P3,P4,MTJ1,MTJ2,MTJ3 substep
```

## Key Decision Points in the Flow

1. **Physics Type Selection**: Single physics vs multiphysics simulation
2. **Coupling Method Choice**: For multiphysics, choose between staggered or monolithic approach
3. **Analysis Type Selection**: Determines whether to use linear or nonlinear solution approach
4. **Nonlinear Method Choice**: For nonlinear problems, select appropriate solution strategy, more solution is in the file solving_methods.md
5. **Convergence Check**: Critical feedback loop for nonlinear analysis and multiphysics coupling. For Newton-type methods the loop returns to **assembly**: the tangent K_T and residual R are recomputed at every iteration, and the increments Δu satisfy homogeneous Dirichlet conditions (Δu = 0 on Γ_D) after the first iteration. Linear problems need no loop.

## Key Formula: Shape-Function Gradients

With the isoparametric map x(ξ) = Σ Nᵢ(ξ) xᵢ and Jacobian J = ∂x/∂ξ (J_ij = ∂x_i/∂ξ_j):

```
∂N/∂x = J⁻ᵀ ∂N/∂ξ        dΩ = det(J) dξ
```

Using J⁻¹ instead of J⁻ᵀ is a common bug; a **patch test** (a linear field must be reproduced exactly on every element) detects it immediately.

## Multiphysics Coupling Approaches

### Staggered Coupling (Weak Coupling)
- **Process**: Solve each physics field sequentially
- **Advantages**: 
  - Uses existing single-physics solvers
  - Memory efficient
  - Easy to implement
- **Disadvantages**: 
  - May require sub-iterations for strong coupling
  - Potentially slower convergence
- **Example**: Solve thermal field → update material properties → solve mechanical field

### Monolithic Coupling (Strong Coupling)
- **Process**: Solve all physics fields simultaneously in one large system
- **Advantages**: 
  - Quadratic (Newton) convergence of the coupled system near the solution
  - Faster convergence for tight coupling
- **Caveat**: For non-convex energies (e.g. phase-field fracture), monolithic Newton can fail without line search or other safeguards; staggered alternate minimisation is often the more robust choice there
- **Disadvantages**: 
  - Requires coupled Jacobian matrix
  - Higher memory requirements
  - More complex implementation

### Coupled Jacobian Formation (Monolithic Approach)

For a two-physics system (u₁, u₂), the coupled Jacobian matrix is:

```
J = [∂R₁/∂u₁  ∂R₁/∂u₂]
    [∂R₂/∂u₁  ∂R₂/∂u₂]
```

Where:
- **∂R₁/∂u₁**: Primary Jacobian for physics 1
- **∂R₁/∂u₂**: Coupling derivatives (how physics 2 affects physics 1)
- **∂R₂/∂u₁**: Coupling derivatives (how physics 1 affects physics 2)  
- **∂R₂/∂u₂**: Primary Jacobian for physics 2

**Implementation Steps:**
1. Compute individual physics Jacobians
2. Compute cross-coupling derivatives
3. Assemble into block matrix structure
4. Apply coupled boundary conditions
5. Solve coupled system

## Summary

This simplified procedure provides the essential framework for any FEM solver. The user only needs to provide:
- Problem definition and geometry
- Boundary/initial conditions  
- Material properties
- Loading conditions

The remaining steps (weak form, discretization, assembly, boundary conditions, solution and verification) follow the checklist and flowchart above.
