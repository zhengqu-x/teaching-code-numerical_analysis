# Numerical Analysis Teaching Code

Julia examples for the 2026 Numerical Analysis course at Shenzhen University.
Download the whole repository using **Code > Download ZIP** and extract it.
Keep `helper.jl` beside the lecture folders; downloading only a support file is
not enough. The LaTeX lecture sources are not required to run this code.

## Setup

Use Julia 1.10 or later. From the repository folder, run once in a terminal:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then start Julia with this project:

```sh
julia --project=.
```

`Plots` is the only external package. `LinearAlgebra`, `Printf`, `Random`, and `Test` are
Julia standard libraries. A local `Manifest.toml` records the resolved versions
and is excluded from Git so students can use different supported Julia versions.

## Classroom activities

Load the relevant support file from the repository folder:

```julia
include("Lecture2/lecture2_support.jl")
# or
include("Lecture3/Lecture3_support.jl")
# or
include("Lecture4/Lecture4_support.jl")
# or
include("Lecture7/Lecture7_support.jl")
# or
include("Lecture8/Lecture8_support.jl")
# or
include("Lecture9/Lecture9_support.jl")
# or
include("Lecture10/Lecture10_support.jl")
# or
include("Lecture11/Lecture11_support.jl")
# or
include("Lecture12/Lecture12_support.jl")
# or
include("Lecture13/Lecture13_support.jl")
# or
include("Lecture14/Lecture14_support.jl")
# or
include("Lecture15/Lecture15_support.jl")
```

Loading these files defines the shared functions without running the activities.
Select the code **inside** a `#= ... =#` block and run it, or remove those two
comment markers and load the file again. Run one activity at a time in lecture
order. Lecture 2 Activity 1 contains three related parts; run them together.

If Julia is already open, activate the project with `using Pkg; Pkg.activate(".")`
from the repository folder before loading a file. If you start inside a lecture
folder instead, use `julia --project=..` and include its support file by name.

| Lecture | Student file | Contents |
| --- | --- | --- |
| 1 | `Lecture1/test.jl` | Newton iteration and floating-point precision |
| 2 | `Lecture2/lecture2_support.jl` | Monomial and Lagrange bases, divided differences, error bounds, Hermite interpolation |
| 3 | `Lecture3/Lecture3_support.jl` | Five activities on Hermite, Runge, and piecewise interpolation |
| 4 | `Lecture4/Lecture4_support.jl` | Seven activities on cubic splines, B-splines, Chebyshev nodes, and least squares |
| 7 | `Lecture7/Lecture7_support.jl` | Four activities on composite quadrature, endpoint corrections, Romberg, and periodic integration |
| 8 | `Lecture8/Lecture8_support.jl` | Six activities on adaptive Simpson, Gaussian rules, Gaussian averages and integral equations |
| 9 | `Lecture9/Lecture9_support.jl` | Six activities on tensor quadrature, Monte Carlo, Jacobi, Gauss-Seidel and graph propagation |
| 10 | `Lecture10/Lecture10_support.jl` | Five activities on spectral radius, convergence orders, bisection and scalar Newton |
| 11 | `Lecture11/Lecture11_support.jl` | Six activities on nonlinear fixed points, system Newton, secant, Broyden, dense runtime comparisons and equilibrium layers |
| 12 | `Lecture12/Lecture12_support.jl` | Six activities on Broyden convergence, DFT, radix-2 FFT, spectra, convolution and Fourier multipliers |
| 13 | `Lecture13/Lecture13_support.jl` | Four activities on trigonometric interpolation, DFT versus FFT timing, Euler/midpoint and convergence orders of Taylor/RK2 methods |
| 14 | `Lecture14/Lecture14_support.jl` | Four activities on Euler methods, local and global error, second-order Taylor, and two-stage Runge–Kutta |
| 15 | `Lecture15/Lecture15_support.jl` | Three activities on RK2 conditions, RK4 accuracy/work and Adams predictor-corrector |

Lecture 4 Activities 1–3 cover natural and clamped cubic splines, 4–5 cover
B-spline bases, 6 compares equispaced and Chebyshev nodes, and 7 fits a
least-squares cubic. Its unnumbered illustration blocks reproduce the single
cubic B-spline and ReLU Remez plots.

The Lecture 2 support file previously had a `.txt` extension. Its Julia filename
now matches the lecture slides. `Lecture3/hermite_comparison.jl` remains a small
compatibility entry point for loading the shared plotting functions.

## Lecture 7

Load `include("Lecture7/Lecture7_support.jl")`. Run the four commented activity
blocks in the same order as the slides:

1. Error and Function Evaluations.
2. Correcting the Endpoints.
3. Romberg and a Smoothness Test.
4. Periodic Endpoints.

## Lectures 8 and 9

Lecture 8 has six activities: adaptive Simpson, Gaussian precision, Gauss versus
composite Simpson, weighted Gaussian rules, Gaussian averages, and Nystrom
integral equations. The residual of the discrete solve and the error against
the known continuous solution are reported separately.

Lecture 9 has six activities in slide order:

1. Tensor Simpson and Gauss quadrature on a rectangle.
2. Monte Carlo and tensor Gauss for a smooth eight-dimensional integral.
3. A threshold probability, including variation across 100 separate runs.
4. Jacobi and Gauss-Seidel on a four-equation system.
5. Spectral radii, a positive definite matrix where Jacobi diverges, and residual versus error.
6. Graph-prediction propagation and two solvers for the same fixed-point system.

An optional example after Activity 3 samples all 784 coordinates of a noisy
classifier input. Monte Carlo confidence intervals are approximate. Graph
propagation is an illustrative numerical example with supplied initial scores,
not a trained APPNP model. It uses row normalization; the cited APPNP paper
uses symmetric normalization.

The shared `stationary_solve` stops on `norm(b-A*x,Inf) <= atol + rtol*norm(b,Inf)`.
Its flag records a residual test, not a forward-error certificate. Iterates are
stored as columns for classroom plots; column 1 is the initial vector.
Use `stationary_matrix` to inspect either iteration matrix. The notation is
`A=D-L-U`; no explicit inverse is formed by these helpers.


## Notation and interpretation

- Mathematical node `x_i` is stored at Julia index `i+1`.
- For Gaussian nodes `x_0,...,x_n`, call `gauss_rule(family,n+1)`;
  the precision is `2n+1`. The integration helpers also take `n+1` nodes.
- `L(nodes,j,z)` uses the mathematical basis index `j=0,...,n`.
  `lagrange_basis(nodes,j,z)` retains the one-based interface used in the
  Lecture 2 instructor checks.
- For B-splines, `p` is the degree and `nsegments` counts intervals.
  `bspline_basis(x,i,p,knots)` uses Julia index `i` for mathematical `N_(i-1,p)`.
- `spline_slopes` returns first derivatives `m_i=S'(x_i)`, not second derivatives.
- Errors sampled on a plotting grid are not certified uniform error bounds.
- `adaptive_simpson(f,a,b,n;atol=1e-8)` uses an even `n >= 2` on each current
  interval, compares `S_n` with `S_{2n}`, and keeps `n` fixed when bisecting.
  It reuses all sampled values. Omitting `n` gives the previous default `n=2`.
  Lecture 8 Activity 1 integrates two interior peaks on a smooth background,
  uses `n=4`, and compares `n=2,4,8`. Its five-point missed-peak example uses `n=2`.
- `tensor_quadrature(f,rules)` accepts a vector of one-dimensional rules and
  evaluates a vector-input integrand at every tensor node. `fill(rule,d)` uses
  the same rule in all coordinates; three nodes give `3^d` evaluations.
- `uniform_simpson(f,a,b,n;atol=1e-8)` doubles the global subinterval count from
  an initial even `n`, reuses every sample, and stops using the Simpson-difference
  estimate. It returns the corrected value and a history of evaluation counts.
  Activity 1 compares both methods at the same tolerance with the exact integral.

## Checks and figure generation

Run the regression tests from the repository folder:

```sh
julia --project=. test/runtests.jl
```

The tests cover the retained helper functions and run the classroom activities
both in order and independently. They use headless plotting and do not export
figures.

Instructor scripts can also be run separately:

```sh
julia --project=. Lecture2/lecture2_activities.jl
julia --project=. Lecture3/lecture3_activities.jl
julia --project=. Lecture4/lecture4_spline_checks.jl
```

The latter two commands export figures to `figures/Lecture3/` and
`figures/Lecture4/`. Optional exports in the classroom files use the same
`figures/` folder. Generated figures and local metadata are excluded from Git.
No script needs the original Dropbox folder or writes into the lecture sources.

## Additional Lecture 9 research readings

- Klicpera, Bojchevski and Guennemann, [Predict then Propagate](https://arxiv.org/abs/1810.05997), ICLR 2019.
- Jie Chen, [Graph Neural Preconditioners for Iterative Solutions of Sparse Linear Systems](https://proceedings.iclr.cc/paper_files/paper/2025/file/3bb7e33e4da1fd19ebc6f0899e45a9dc-Paper-Conference.pdf), ICLR 2025.

## Lecture 10 (20 November 2026)

Activities 1–5 follow the retained 30-slide lecture: the positive-definite Jacobi
counterexample; model convergence orders; bisection; scalar Newton compared
with bisection; and different starting points for Newton's method.
The fixed-point theory ends this lecture. Nonlinear-system examples and the
remaining activities are in Lecture 11.

The shared helpers are `bisect_root`, `fixedpoint_solve`, `newton_solve`, and
`newton_system`. Bisection reports a bracket half-width. A supplied contraction
constant makes the fixed-point error bound conditional on the proven
contraction and invariant-set hypotheses. Without that argument, fixed-point
iteration uses a residual test. Scalar and system Newton use residual tests.
A `converged` flag does not by itself certify the solution error.

## Lecture 11 (27 November 2026)

Activities 1–6 follow the slides:

1. The three-variable fixed-point map, a computable error bound, and an exercise
   on the other square-root branch.
2. Newton and fixed-point iteration for the same nonlinear system.
3. Secant slopes, comparison with scalar Newton, and BigFloat checks of the
   convergence order and normalized-error logarithmic recurrence before rounding dominates.
4. Broyden and Newton for the same three-variable system. Broyden uses one
   initial Jacobian evaluation and then only function values for its updates.
5. A composite-midpoint discretization of the Chandrasekhar H-equation, comparing
   measured wall time for dense analytic Newton and inverse good Broyden at
   dimensions 128, 256, 512 and 1024. The integral equation comes from Atkinson
   (1992), Eq. (1.3); the parameter c=0.9, discretization and timings are ours.
6. A two-state equilibrium layer solved by fixed-point iteration, Newton and
   Broyden. This is a fixed-coefficient illustration, not a training benchmark.

The square-root map in Activities 1/2 selects `x[2] >= -0.1`; the exercise after
Activity 1 asks students to choose the negative branch and verify the original
equations. The derivative bound alone does not prove that a map preserves its
chosen domain.

The new shared helpers are `secant_solve(f,x0,x1; ...)`,
`broyden_system(F,A0,x0; ...)` and `inverse_broyden_system(F,H0,x0; ...)`. All three stop when the equation residual is at most
`atol`. Secant caches function values and normally records both initial points;
its `iterations` field counts only points computed after these starts. If the
first start already passes the test, it returns that point immediately.
Broyden copies the initial matrix, solves a linear system at each step, and
updates the matrix with a rank-one correction. It forms no explicit inverse.
The residual is checked before an update, so successful termination skips the
unneeded final matrix update. The returned `A`, `last_step` and `last_difference`
let students check the most recent stored secant equation; the vectors are zero
if no update was needed. A singular approximation, zero secant slope, nonfinite value
or stagnation is reported by the solver's `status` rather than as convergence.

The direct Broyden implementation still solves a dense system at each step.
`inverse_broyden_system` instead stores an inverse approximation and uses only
matrix-vector products and a rank-one update, costing O(n²) per dense update.
Its `store_history=false` option omits vector histories while retaining residuals.
It reports `:update_breakdown` if the update denominator vanishes relative to
its vector-norm scale at working precision.

Activity 5 uses seven warmed solves per method and dimension, a common residual
tolerance of 1e-10, and one BLAS thread. It includes construction and copying of
Broyden's initial identity matrix and Newton's analytic Jacobian/factorization.
Common kernel setup, compilation and plotting are excluded. Newton retains its
short vector history; timed inverse Broyden does not. Original BLAS settings are
restored even if a solve fails. Printed timings and speedups depend on the local
computer; iteration counts alone do not compare runtime. This comparison uses
dense solvers, rather than an optimized solver specialized to this equation.

Reading: Bai, Kolter and Koltun, [Deep Equilibrium Models](https://proceedings.neurips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html), NeurIPS 2019;
Bai, Koltun and Kolter, [Stabilizing Equilibrium Models by Jacobian Regularization](https://proceedings.mlr.press/v139/bai21b.html), ICML 2021.

Geng and Kolter, [TorchDEQ: A Library for Deep Equilibrium Models](https://arxiv.org/abs/2310.18605), 2023.

Benchmark source: Atkinson, [A Survey of Numerical Methods for Solving Nonlinear Integral Equations](https://homepage.math.uiowa.edu/~atkinson/papers/NonlinearSurvey.pdf), Journal of Integral Equations and Applications 4(1), 1992, Eq. (1.3).

Secant proof reference: F. A. Potra, [On Q-order and R-order of convergence](https://doi.org/10.1007/BF00939805), J. Optim. Theory Appl. 63 (1989), 415–431, Section 3, pp. 427–428, Eqs. (35)–(39). The slide specializes this general recurrence argument.

Published runtime comparison discussed in the slides: Yan, Jin, Wang and Kotulski, [Numerical Study of a Time-Domain Finite Element Method for Nonlinear Magnetic Problems in Three Dimensions](https://doi.org/10.2528/PIER15091006), Progress In Electromagnetics Research 153 (2015), 69–91, Section 4 and Table 4. These published measurements are separate from Activity 5 timings on the student’s computer.

## Lecture 12 (4 December 2026)

The lecture restores the original FFT slides and their notation. Activity 1
accompanies the Broyden convergence proof. Activities 2–6 below remain optional
FFT examples; they are not numbered activities in the restored slides:

1. Broyden convergence at a known two-variable root. At 256-bit precision,
   compare the full Frobenius matrix error `eta`, the directional error `psi`,
   and successive Euclidean solution-error ratios. Check the exact identity
   `eta_next^2 = eta^2 - psi^2 + beta^2`. The initial approximation is close to
   the root Jacobian; this illustrates a local theorem.
2. Direct DFT, inverse DFT, conjugate symmetry and Parseval’s identity for a
   four-point vector. Mathematical entry `a_j` is stored as `a[j+1]`.
3. Compare the direct DFT and recursive radix-2 FFT at lengths 64–1024. Both
   compute the same transform. Print numerical differences and warmed median
   times, and plot the operation-count model alongside measured times.
4. Resolve frequencies 3 and 5 in 64 periodic samples and reconstruct the
   samples. A second check shows that frequencies 3 and 19 alias at 16 nodes.
5. Ordinary and circular convolution. Zero padding to length 8 recovers all
   five product coefficients; length 4 wraps the last coefficient to index 0.
6. A prescribed Fourier multiplier removes frequency 23 while retaining 3 and 7.
   Check its equality with circular convolution by the inverse-transformed
   weights. This isolates the linear spectral operation discussed in FNO; no
   neural network is trained in the activity.

`dft_direct` and `idft_direct` accept any positive length. `fft_radix2` and
`ifft_radix2` require a positive power of two, including one. The forward
transform uses a negative exponent and no scaling, and the inverse divides by
N. These classroom functions return `ComplexF64`, leave their inputs unchanged,
and require no additional package. They illustrate the algorithm rather than
replace an optimized FFT library. `circular_convolution_fft` requires two equal
power-of-two lengths; `linear_convolution_fft` pads automatically to the next
power of two at least `length(f)+length(g)-1`.

References: Dennis and Moré, [Quasi-Newton Methods, Motivation and Theory](https://doi.org/10.1137/1019005), SIAM Review 19 (1977), 46–89;
Dennis and Moré, [A Characterization of Superlinear Convergence and Its Application to Quasi-Newton Methods](https://doi.org/10.1090/S0025-5718-1974-0343589-1), Math. Comp. 28 (1974), 549–560;
Cooley and Tukey, [An Algorithm for the Machine Calculation of Complex Fourier Series](https://doi.org/10.1090/S0025-5718-1965-0178586-1), Math. Comp. 19 (1965), 297–301.

Optional further reading: Li et al., [Fourier Neural Operator for Parametric Partial Differential Equations](https://openreview.net/forum?id=c8P9NQVtmnO), ICLR 2021;
Guibas et al., [Efficient Token Mixing for Transformers via Adaptive Fourier Neural Operators](https://openreview.net/forum?id=EXHG-A3jlM), ICLR 2022.

## Lecture 13 (11 December 2026)

The lecture retains DFT and trigonometric interpolation, then extends the IVP
material from the 2025 lectures: well-posedness, forward/backward/central Euler,
local and global error analysis with proofs, higher-order Taylor formulas and
two-stage Runge–Kutta order conditions. The same scalar example is used throughout.
Load `include("Lecture13/Lecture13_support.jl")` and run the four blocks:

1. Real trigonometric interpolation from four samples, then nine samples of a
   degree-four trigonometric polynomial. The extra sine term is invisible on
   the four-point grid; the nine-point interpolant recovers the full polynomial.
2. Direct DFT versus radix-2 FFT at lengths 32, 64, ..., 4096. Use the same
   input for both methods at each length and report the median of five warmed
   runs. Print a formatted table of milliseconds, speedups, doubling ratios
   and relative output differences; plot timings against scaled `n^2` and
   `n*log2(n)` references and plot the measured speedup. Input generation,
   accuracy checks, printing and plotting are outside the timers. Both
   algorithms compute the same DFT; small-input overhead and allocations can
   make measured timing ratios depart from the asymptotic growth model.
3. Forward Euler, backward Euler and explicit midpoint on the same scalar IVP.
4. Compare Euler, Taylor2, midpoint and modified Euler at N=10,20,40,80,160.
   Print maximum grid errors, successive error ratios and observed orders, with
   blank first-row ratios. Plot the errors with order-one and order-two references.
   Report calls to `f` and calls to `f_x`/`f_y` separately; equal meshes have
   different evaluation costs. Ratios tend to two for Euler and four for the
   three second-order methods.

`trig_value(c,x)` evaluates the trigonometric interpolant from the unnormalized
forward DFT coefficients `c=dft_direct(a)`. It uses positive and negative
frequencies and, for even N, a single Nyquist cosine term. Real sample data give
real values up to rounding error; the helper returns complex values. Do not
repeat the periodic endpoint when constructing sample nodes.

The shared `ode_solve(f,a,b,y0,N;method=...)` uses N equal subintervals and
returns `x`, `y`, `h`, `rhs_calls` and `derivative_calls`. Mathematical `y_i` is
stored at `y[i+1]`. Activity 3 uses `:euler` and `:midpoint`; backward Euler is
solved with a short problem-specific loop. Activity 4 also uses `:taylor2` and
`:modified_euler`; Taylor2 receives `fx` and `fy`. Each activity defines its own
data and runs independently after the support file is loaded.

No additional package is needed. Activity 2 timings depend on the computer;
compare the growth and speedup rather than expecting the same milliseconds as
in class. To save a figure, run `mkpath(lecture13_figure_dir)` and the optional
`savefig` line at the end of that activity. Figures are written to
`figures/Lecture13/` and are not required to run subsequent activities.

## Lecture 14 (18 December 2026)

Load `include("Lecture14/Lecture14_support.jl")` from the repository root.
The four activity blocks use the same initial-value problem,
`y' = y - x^2 + 1` with `y(0) = 0.5` on `[0, 2]`.

1. Compare forward, backward and central Euler with explicit midpoint.
2. Compare Euler's local defect with its maximum global grid error as the step size is halved.
3. Compare second-order Taylor with Euler and count evaluations of `f` and its derivatives.
4. Compare the observed orders of four two-stage Runge–Kutta formulas.

Each block defines its own data. The exact solution is provided as a reference
for computing errors. In the refinement comparisons, the error ratio divides
the error at `N` steps by the error at `2N` steps.

## Lecture 15 (25 December 2026)

Lecture 14 stopped at page 30, the Runge–Kutta history slide. Lecture 15 opens
with a recap of local truncation error and global error, then continues the
unfinished two-stage derivation, RK4 with its order proof, Adams methods and
the ODE connections to AI.
Load `include("Lecture15/Lecture15_support.jl")` and run Activities 1–3 in order:

1. Check the RK2 conditions for midpoint, modified Euler, a two-thirds stage
   and a deliberately invalid order-two choice. Print errors and refinement
   ratios `E_N/E_(2N)`; the first three ratios approach 4 and the last approaches 2.
2. Compare Euler, midpoint and RK4 on the common smooth IVP. Print errors,
   observed orders, function-evaluation counts and an equal-budget comparison.
3. Compare AB4, AB4 with one AM3 correction, and RK4 on the same IVP.
   `adams_solve` takes three RK4 startup steps and caches the four initial
   slopes. Each subsequent AB4/predictor-corrector step uses one/two new
   evaluations. The counts include the startup and final cached slope, giving
   `N+13` / `2N+10` calls. One correction is not an exact implicit solve.

The exact solutions are supplied reference functions for the error comparisons;
neither `ode_solve` nor `adams_solve` receives them. `adams_solve` is defined in
`helper.jl`; no new package is required. All activity blocks run independently.
Optional exports use `figures/Lecture15/`; create it with `mkpath` first.
