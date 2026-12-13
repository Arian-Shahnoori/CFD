# Numerical Simulation of Two-Dimensional Incompressible Lid-Driven Cavity Flow

A modular Python implementation for the numerical simulation of two-dimensional incompressible lid-driven cavity flow. The project solves the governing continuity and momentum equations using an artificial-compressibility formulation and a cell-centered finite-volume discretization. Three numerical solution methods are implemented and compared: approximate factorization (APF), a direct sparse solution method (DIRECT), and classical fourth-order Runge-Kutta integration (RK4). The project also examines grid convergence, solver performance, and the effects of Reynolds number, cavity aspect ratio, and upper-wall velocity on the flow structure.

## Quick links

- [Main program](CFD_04_2D_Navier_Stokes/code/main.py)
- [Source code](CFD_04_2D_Navier_Stokes/code/src/)
- [Solver implementations](CFD_04_2D_Navier_Stokes/code/src/solvers/)
- [Study scripts](CFD_04_2D_Navier_Stokes/code/studies/)
- [Post-processing and visualization](CFD_04_2D_Navier_Stokes/code/src/postprocessing.py)
- [LaTeX report](CFD_04_2D_Navier_Stokes/report/main.tex)
- [Report sections](CFD_04_2D_Navier_Stokes/report/sections/)
- [Report figures](CFD_04_2D_Navier_Stokes/report/figures/)
- [Compiled report (PDF)](CFD_04_2D_Navier_Stokes/report/CFD%234_NS_Cavity.pdf)

## Overview

The project considers two-dimensional incompressible flow in a rectangular cavity. Three walls are stationary, while the upper wall moves horizontally with a prescribed velocity.

The dimensionless governing equations are the continuity equation and the two momentum equations:

$$
\frac{\partial u}{\partial x}+\frac{\partial v}{\partial y}=0,
$$

$$
\frac{\partial u}{\partial t}
+\frac{\partial (u^2)}{\partial x}
+\frac{\partial (uv)}{\partial y}
=-\frac{\partial p}{\partial x}
+\frac{1}{Re}\left(\frac{\partial^2u}{\partial x^2}+\frac{\partial^2u}{\partial y^2}\right),
$$

$$
\frac{\partial v}{\partial t}
+\frac{\partial (uv)}{\partial x}
+\frac{\partial (v^2)}{\partial y}
=-\frac{\partial p}{\partial y}
+\frac{1}{Re}\left(\frac{\partial^2v}{\partial x^2}+\frac{\partial^2v}{\partial y^2}\right).
$$

An artificial-compressibility term is introduced into the continuity equation to couple pressure and velocity in the pseudo-time formulation:

$$
\beta\frac{\partial p}{\partial t}
+\frac{\partial u}{\partial x}
+\frac{\partial v}{\partial y}=0,
$$

where $\beta$ is the artificial-compressibility parameter. The added pressure derivative is numerical; the time-like variable is used to obtain a steady solution and does not represent the physical transient evolution of the flow.

The computational domain is a rectangular cavity:

$$
0\leq x\leq W,\qquad 0\leq y\leq H.
$$

The cavity aspect ratio is defined as

$$
AR=\frac{H}{W}.
$$

The baseline configuration is a square cavity with $W=H=1$. Rectangular cavities are also considered in the aspect-ratio study.

![Geometry of the two-dimensional lid-driven cavity](CFD_04_2D_Navier_Stokes/report/figures/computational_domain.png)

*Computational domain and moving upper wall.*

The initial velocity field is zero throughout the cavity:

$$
u(x,y,0)=0,\qquad v(x,y,0)=0.
$$

A constant horizontal velocity $U_{\mathrm{wall}}$ is imposed at the upper boundary. The remaining walls are stationary and satisfy no-slip conditions:

$$
u(x,H)=U_{\mathrm{wall}},\qquad v(x,H)=0,
$$

$$
u(x,0)=v(x,0)=0,
$$

$$
u(0,y)=v(0,y)=0,\qquad u(W,y)=v(W,y)=0.
$$

The Reynolds number is defined by

$$
Re=\frac{U_{\mathrm{ref}}L_{\mathrm{ref}}}{\nu},
$$

where $U_{\mathrm{ref}}$ and $L_{\mathrm{ref}}$ are characteristic velocity and length scales, and $\nu$ is the kinematic viscosity.

## Features

- Two-dimensional incompressible Navier-Stokes equations in conservative form.
- Artificial-compressibility formulation for pressure-velocity coupling.
- Second-order, cell-centered finite-volume spatial discretization on a structured Cartesian grid.
- Collocated storage of pressure and both velocity components.
- Central interpolation of face values and central-difference viscous fluxes.
- Ghost-cell boundary treatment for the moving lid and stationary walls.
- Pressure reference treatment and artificial pressure diffusion to suppress non-physical pressure oscillations.
- Approximate factorization method (APF).
- Direct sparse solution method (DIRECT).
- Classical fourth-order explicit Runge-Kutta method (RK4).
- Iterative pseudo-time integration to steady state.
- Update-based convergence criterion and right-hand-side residual monitoring.
- Grid-refinement study and estimation of observed spatial order.
- Solver comparison based on iteration count, elapsed time, and final RMS residuals.
- Vorticity and streamfunction post-processing for vortex-center identification.
- Parametric studies of Reynolds number, cavity aspect ratio, and upper-wall velocity.
- Velocity-component and velocity-magnitude contours, streamlines, and convergence-history plots.

## Numerical method

The solution is stored in a three-component vector:

$$
\mathbf{U}_{i,j}=\begin{bmatrix}p_{i,j}&u_{i,j}&v_{i,j}\end{bmatrix}^{T}.
$$

A uniform Cartesian grid is used, with $N_x$ and $N_y$ cells in the horizontal and vertical directions. The grid spacings are

$$
\Delta x=\frac{W}{N_x},\qquad \Delta y=\frac{H}{N_y}.
$$

Pressure and both velocity components are stored at the same cell centers. One layer of ghost cells surrounds the physical domain and is used to impose the boundary conditions and evaluate fluxes near the walls.

The governing equations are integrated over each control volume. Face fluxes are evaluated using central interpolation, while viscous contributions are approximated using central differences. This produces a semi-discrete system that is advanced in pseudo-time until the steady-state convergence criterion is met.

### Pressure treatment

Homogeneous Neumann pressure conditions are applied at the cavity walls:

$$
\frac{\partial p}{\partial n}=0.
$$

A single ghost-cell pressure value is fixed to zero to provide a pressure reference. Since the variables are stored in a collocated arrangement, an artificial pressure-diffusion contribution is added to the discrete continuity residual to suppress non-physical pressure oscillations:

$$
R^{\mathrm{diff}}_{p,i,j}=A(\Delta x)^2\nabla_h^2p_{i,j},
$$

where $A$ controls the amount of pressure-diffusion stabilization.

### Solution methods

Three numerical methods are used to advance the discretized equations:

1. **Approximate factorization (APF):** The two-dimensional implicit operator is split into horizontal and vertical factors. The resulting block-tridiagonal systems are solved through successive row-wise and column-wise sweeps.
2. **Direct sparse solution (DIRECT):** The full two-dimensional sparse system is assembled and solved in one coupled linear-system solve.
3. **Runge-Kutta method (RK4):** The semi-discrete equations are advanced explicitly using the classical four-stage, fourth-order Runge-Kutta scheme. Boundary conditions are reapplied at the intermediate stages and after each update.

### Convergence procedure

The numerical solution is advanced iteratively in pseudo-time. Convergence is declared when the update norms of pressure and both velocity components all fall below the prescribed tolerance:

$$
\max\left(e_p,e_u,e_v\right)<\varepsilon.
$$

Right-hand-side residual norms are also calculated and recorded to monitor the remaining imbalance in the discretized equations. These residuals are diagnostic quantities; they are not the stopping criterion. The pseudo-time integration is a numerical procedure for obtaining steady-state solutions, not a prediction of physical transient flow.

## Repository structure

```text
.
├── Code/
│   ├── main.py
│   │
│   ├── src/
│   │   ├── solvers/
│   │   │   ├── rk4_solver.py
│   │   │   ├── apf_solver.py
│   │   │   └── direct_solver.py
│   │   │
│   │   ├── config.py
│   │   ├── state.py
│   │   ├── grid.py
│   │   ├── boundary_conditions.py
│   │   ├── fluxes.py
│   │   ├── rhs.py
│   │   ├── diagnostics.py
│   │   ├── postprocessing.py
│   │   └── simulation.py
│   │
│   └── studies/
│       ├── s00_run_study.py
│       ├── s01_stability.py
│       ├── s02_basic_solution.py
│       ├── s03_grid_convergence.py
│       ├── s04_increase_height.py
│       ├── s05_vortex_center.py
│       ├── s06_compare_solver.py
│       ├── s07_parameter_study_re.py
│       ├── s08_parameter_study_aspect_ratio.py
│       └── s09_parameter_study_lid_velocity.py
│
├── Report/
│   ├── figures/
│   │   └── ...
│   ├── sections/
│   │   └── ...
│   ├── main.tex
│   └── packages.tex
│
├── results/
│   ├── s06_solver_comparison/
│   ├── s07_reynolds_number/
│   ├── s08_aspect_ratio/
│   ├── s09_lid_velocity/
│   └── ...
│
└── README.md
```

The reusable numerical components are implemented in `Code/src/`. The solver-specific implementations are located in `Code/src/solvers/`, while the scripts in `Code/studies/` define and execute individual numerical investigations. Simulation outputs are stored separately under `results/` and include solution fields, grid coordinates, simulation parameters, convergence histories, performance data, and figures. The LaTeX report is organized through `Report/main.tex` and the individual files in `Report/sections/`.

### Main source modules

| File | Role |
|---|---|
| `config.py` | Defines the simulation parameters. |
| `state.py` | Initializes and manages the solution variables. |
| `grid.py` | Constructs the Cartesian computational grid. |
| `boundary_conditions.py` | Implements the cavity boundary conditions. |
| `fluxes.py` | Calculates numerical fluxes and flux Jacobians. |
| `rhs.py` | Evaluates the discretized governing-equation residuals. |
| `diagnostics.py` | Calculates update norms and residual-based convergence measures. |
| `postprocessing.py` | Provides plotting and flow-field visualization utilities. |
| `simulation.py` | Runs the selected solver and records convergence history and elapsed time. |

### Study scripts

| File | Investigation |
|---|---|
| `s01_stability.py` | Auxiliary numerical stability study. |
| `s02_basic_solution.py` | Baseline lid-driven cavity flow. |
| `s03_grid_convergence.py` | Grid refinement and observed spatial order. |
| `s04_increase_height.py` | Flow structure in a tall cavity. |
| `s05_vortex_center.py` | Vorticity, streamfunction, and vortex-center identification. |
| `s06_compare_solver.py` | Comparison of RK4, APF, and DIRECT. |
| `s07_parameter_study_re.py` | Effect of Reynolds number. |
| `s08_parameter_study_aspect_ratio.py` | Effect of cavity aspect ratio. |
| `s09_parameter_study_lid_velocity.py` | Effect of upper-wall velocity. |

The stability script is an auxiliary numerical investigation with a separate setup. The main report focuses on the cavity-flow simulations, verification, solver comparison, and the three parametric studies.

## Requirements

- Python 3
- NumPy
- SciPy
- Matplotlib

Install the main dependencies with:

```bash
python -m pip install numpy scipy matplotlib
```

## Running the project

The main entry point is `Code/main.py`. From the project root, run:

```bash
cd Code
python main.py
```

Individual studies are available in `Code/studies/`. The study scripts define their own simulation configurations, execute the selected cases, and save the corresponding numerical results under `results/`.

## Studies and results

### 1. Baseline cavity-flow solution

The baseline case considers a square cavity with $Re=100$ on a $20\times20$ grid, using RK4. The simulation converges after 834 iterations, with an elapsed computational time of approximately 0.875 s. The report presents pressure, horizontal velocity, vertical velocity, and velocity-magnitude contours with streamlines, together with the evolution of the right-hand-side residual norms.

![Baseline cavity-flow solution: pressure and velocity fields](CFD_04_2D_Navier_Stokes/report/figures/basic_solution.png)

![Baseline pressure and velocity residual histories](CFD_04_2D_Navier_Stokes/report/figures/basic_solution_convergence.png)

### 2. Grid convergence

Grid refinement is examined using $10\times10$, $20\times20$, and $40\times40$ grids. Since an exact solution for the complete velocity field is not available, the observed spatial order is estimated by comparing successive numerical solutions. The calculated value is

$$
p_{\mathrm{obs}}=1.566.
$$

The solutions become closer as the grid is refined. The estimated order is below the nominal second-order accuracy of the spatial discretization, so further refinement and verification would be required to assess the accuracy more precisely.

![Differences between successive grid solutions](CFD_04_2D_Navier_Stokes/report/figures/grid_differences.png)

![Horizontal velocity profiles along the cavity mid-plane](CFD_04_2D_Navier_Stokes/report/figures/velocity_profiles.png)

### 3. Tall-cavity flow

A rectangular cavity with $H/W=3$ is simulated on a $10\times30$ grid at $Re=100$. The velocity field contains two distinct vortical structures, while the lower part of the cavity exhibits more complex recirculation. The vortex-center identification procedure locates the two main centers at approximately

$$
C_1=(0.6089,\,2.7417),\qquad C_2=(0.5355,\,1.4260).
$$

The simulation converges after 7985 iterations, with an elapsed time of approximately 7.07 s.

![Velocity magnitude and residual convergence for the tall cavity](CFD_04_2D_Navier_Stokes/report/figures/tall_cavity.png)

![Tall-cavity streamlines and identified vortex centers](CFD_04_2D_Navier_Stokes/report/figures/velocity_streamlines_vortex_centers.png)

### 4. Numerical solver comparison

RK4, APF, and DIRECT are compared on the same $20\times20$ square cavity at $Re=100$, with a pseudo-time step of 0.01 and a convergence tolerance of $10^{-6}$. Each method starts from the same initially stationary flow field.

| Method | Iterations | Elapsed time (s) | Final total RMS residual | Converged |
|---|---:|---:|---:|---|
| RK4 | 3228 | 3.6167 | $7.851\times10^{-5}$ | Yes |
| APF | 2569 | 122.0686 | $8.548\times10^{-5}$ | Yes |
| DIRECT | 2570 | 94.7950 | $8.577\times10^{-5}$ | Yes |

APF and DIRECT require fewer iterations, but their iterations are substantially more expensive. RK4 has the lowest total elapsed time for this particular grid and set of parameters. This ranking is specific to the tested implementation and configuration.

### 5. Effect of Reynolds number

The Reynolds-number study considers $Re=50$, $100$, $200$, and $400$ on a $40\times40$ grid. The RK4 method is used with the other simulation parameters held constant.

| Reynolds number | Iterations | Elapsed time (s) | Total RMS residual | Converged |
|---:|---:|---:|---:|---|
| 50 | 4034 | 6.568 | $1.671\times10^{-4}$ | Yes |
| 100 | 6040 | 9.857 | $1.593\times10^{-4}$ | Yes |
| 200 | 7715 | 12.464 | $1.699\times10^{-4}$ | Yes |
| 400 | 10109 | 16.304 | $1.650\times10^{-4}$ | Yes |

As Reynolds number increases, the secondary vortices become larger and the primary vortex center shifts. The iteration count and elapsed computational time also increase. The final total RMS residuals remain within a relatively narrow range and do not vary monotonically with Reynolds number.

![Effect of Reynolds number on velocity magnitude and streamlines](CFD_04_2D_Navier_Stokes/report/figures/velocity_magnitude_streamlines.png)

### 6. Effect of cavity aspect ratio

The cavity width is fixed at 1, while the height-to-width ratio is varied between 0.5 and 4. The horizontal resolution is fixed at 20 cells, and the vertical resolution is increased with the cavity height to maintain approximately square cells.

| Aspect ratio $H/W$ | Grid | Iterations | Elapsed time (s) | Maximum speed | Total RMS residual |
|---:|---:|---:|---:|---:|---:|
| 0.5 | $20\times10$ | 3021 | 2.634 | 0.80668 | $1.520\times10^{-4}$ |
| 1.0 | $20\times20$ | 5655 | 5.833 | 0.83974 | $1.714\times10^{-4}$ |
| 2.0 | $20\times40$ | 7541 | 8.997 | 0.83946 | $1.637\times10^{-4}$ |
| 4.0 | $20\times80$ | 9205 | 14.642 | 0.83947 | $1.626\times10^{-4}$ |

The flow evolves from a dominant primary vortex at $H/W=0.5$ to two distinct vortices at $H/W=2$. At $H/W=4$, two developed vortices are visible, with an additional structure beginning to form. The maximum velocity changes little for aspect ratios greater than or equal to unity. Computational time increases with aspect ratio because both the domain height and the number of grid cells increase.

![Effect of cavity aspect ratio on velocity magnitude and streamlines](CFD_04_2D_Navier_Stokes/report/figures/parameter_studies_aspect_ratio.png)

### 7. Effect of upper-wall velocity

The upper-wall velocity is varied between 0.5 and 2.0 on a $40\times40$ square grid at $Re=100$.

| Upper-wall velocity | Iterations | Elapsed time (s) | Maximum speed | Total RMS residual | Converged |
|---:|---:|---:|---:|---:|---|
| 0.50 | 3093 | 5.039 | 0.46305 | $8.342\times10^{-5}$ | Yes |
| 1.00 | 3337 | 5.412 | 0.92323 | $8.756\times10^{-5}$ | Yes |
| 1.50 | 3231 | 5.592 | 1.37470 | $8.393\times10^{-5}$ | Yes |
| 2.00 | 3081 | 5.237 | 1.81804 | $8.949\times10^{-5}$ | Yes |

Increasing the upper-wall velocity strengthens the circulation and makes the secondary vortices near the cavity corners more pronounced. The maximum velocity magnitude increases approximately in proportion to the imposed wall velocity. Iteration counts, elapsed times, and final residual levels remain relatively similar for the cases considered.

![Effect of upper-wall velocity on velocity magnitude and streamlines](CFD_04_2D_Navier_Stokes/report/figures/parameter_study_lid_velocity.png)

## Vortex-center identification

For detailed flow analysis, the out-of-plane vorticity is calculated from the velocity field:

$$
\omega_z=\frac{\partial v}{\partial x}-\frac{\partial u}{\partial y}.
$$

The streamfunction is reconstructed by solving

$$
-\nabla^2\psi=\omega_z,
$$

with zero streamfunction prescribed on the cavity walls. Candidate vortex centers are identified from local maxima and minima of the streamfunction. Small extrema are filtered using a threshold, and the remaining locations are refined through a local quadratic fit. The identified centers are marked on the velocity-magnitude and streamline plots, and their coordinates are saved for further analysis.

## Notes on numerical interpretation

- The pseudo-time variable is a numerical device for reaching a steady solution; it is not the physical time of a transient cavity-flow simulation.
- The convergence tolerance applies to the update norms. The reported right-hand-side RMS residuals are monitored separately and are not the stopping criterion.
- The grid-convergence estimate is based on successive numerical solutions because an exact solution for the complete cavity velocity field is not available.
- The solver comparison uses one grid and one parameter set. Its timing results should not be interpreted as a universal ranking of the methods.
- In the aspect-ratio study, the total number of cells changes with the cavity height, so the computational-time trend reflects both the change in geometry and the increase in grid size.

## Purpose

This project provides a modular numerical framework for two-dimensional incompressible lid-driven cavity flow. It combines finite-volume discretization, artificial-compressibility pressure-velocity coupling, and multiple numerical solution methods. The verification and parametric studies examine the behavior of the computed flow fields and the computational cost of obtaining steady-state solutions under different numerical and physical conditions.
