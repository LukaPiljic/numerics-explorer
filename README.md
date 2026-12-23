# numerics-explorer

> Interactive, tested from-scratch implementations of the core algorithms of
> numerical computing, from floating point to iterative solvers and
> hardware-aware numerics, runnable in your browser.

[![Open in browser](https://img.shields.io/badge/open_in-browser-2a78d6)](https://lukapiljic.github.io/numerics-explorer/)
[![CI](https://github.com/LukaPiljic/numerics-explorer/actions/workflows/ci.yml/badge.svg)](https://github.com/LukaPiljic/numerics-explorer/actions/workflows/ci.yml)

The project covers the contents of a first numerics course (Numerisches
Programmieren) in eight chapters:

- **[Part 1 · Foundations](#part-1--foundations)** (chapters 1–8): floating
  point, interpolation and the FFT, quadrature, direct and iterative solvers,
  ODEs, eigenvalues and hardware-aware numerics.

> **Further parts and more you will find in my next project:
> [Numerics Simulator](https://lukapiljic.github.io/numerics-simulator/).** It builds on
> these chapters with simulating PDEs, trees, particles and parallel machines
> ([source](https://github.com/LukaPiljic/numerics-simulator)).

Every chapter is one [marimo](https://marimo.io) notebook on top of the tested
package `numprog`, with sliders, live experiments and generated practice
exercises.

## Start here

**In the browser:** open the [website](https://lukapiljic.github.io/numerics-explorer/)
and pick a chapter. Nothing to install; the first start takes a few seconds.

**Locally** (needs [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/LukaPiljic/numerics-explorer.git
cd numerics-explorer
uv sync                      # Python, NumPy, marimo and the test tools
uv run numprog list          # all chapters
uv run numprog open 1        # chapter 1 in marimo (editable)
```

The `numprog` command knows every chapter by its number:

| Command | What it does |
|---|---|
| `numprog list` | the table of contents, with sections and course numbers |
| `numprog info 8` | modules, tests, practice exercises, notebook and bonus notebook paths, web link |
| `numprog open 8 [--app] [--bonus]` | open the notebook in marimo (`--app`: code hidden; `--bonus`: the chapter's bonus notebook) |
| `numprog test 8 [--notebook]` | run the chapter's tests (and both of its notebooks as scripts) |
| `numprog worksheet 2 7 -n 6 --format html -o sheet.html` | a printable practice sheet with solutions (also `--format markdown`, or `--format pdf -o sheet.pdf`) |
| `numprog coverage` | which chapters cover each topic code of the curriculum outline, and the open gaps |

Run them with `uv run numprog …` (or `uv run python -m numprog …`).

## Part 1 · Foundations

Chapters 1–8 follow the topics of a first course in numerical methods.
Notebooks: [`notebooks/part1/`](notebooks/part1).
Each chapter has a companion bonus notebook, `NN_bonus_<name>.py` next to
it, with the methods that go beyond the course; the *Key algorithms*
column covers both.

| # | Topic | Key algorithms | Key insight | Notebook |
|---|-------|----------------|-------------|----------|
| 1 | Floating point, condition, stability | IEEE 754 bit decomposition (double and single), toy float system, machine epsilon, stable quadratic formula, Kahan summation, float16/bfloat16 summation, stochastic rounding | Condition belongs to the problem, stability to the algorithm; the optimal forward difference step is about √eps | [`01_floating_point.py`](notebooks/part1/01_floating_point.py) |
| 2 | Interpolation, least squares, FFT | Newton/Neville, barycentric Lagrange, Hermite, Chebyshev nodes, natural cubic spline, Bézier / de Casteljau, least squares via QR (modified Gram–Schmidt), ridge regression and the L-curve, recursive and iterative (bit-reversal) FFT, DCT via FFT, FFT/DCT image compression | The basis decides cost and stability, not the polynomial; good nodes beat more nodes | [`02_interpolation.py`](notebooks/part1/02_interpolation.py) |
| 3 | Quadrature | Composite trapezoid/Simpson, Romberg extrapolation, Gauss–Legendre via Golub–Welsch, adaptive Simpson, Monte Carlo and Halton quasi-Monte Carlo vs. tensor rules in d dimensions | Order is a slope that needs smoothness; count function evaluations, not intervals | [`03_quadrature.py`](notebooks/part1/03_quadrature.py) |
| 4 | Direct solvers | Forward/back substitution, LU with partial pivoting, growth factor | Pivoting makes elimination stable; a small residual means a small error only if cond(A) is small | [`04_direct_solvers.py`](notebooks/part1/04_direct_solvers.py) |
| 5 | ODEs | Butcher-tableau-driven explicit Runge–Kutta (Euler, Heun, RK4), Adams–Bashforth 2, weakly stable two-step midpoint rule, implicit Euler (linear, and nonlinear with Newton and an exact or finite-difference Jacobian), stability functions (also of fully implicit Gauss and Radau IIA tableaus), embedded pairs (Bogacki–Shampine, Dormand–Prince) with step-size control, symplectic Störmer–Verlet | A convergent method can still amplify errors at the step you use; for stiff problems stability, not accuracy, sets the step | [`05_odes.py`](notebooks/part1/05_odes.py) |
| 6 | Iterative methods | Jacobi, Gauss–Seidel, SOR (all also on a CSR sparse matrix), steepest descent, CG and SSOR-preconditioned CG on a matrix-free Poisson operator, 2D multigrid V-cycles, GMRES(m) and BiCGSTAB on convection–diffusion; bisection, secant, Newton, Newton fractal | Iteration counts are governed by the spectrum: Jacobi needs O(N²) sweeps, CG O(N); Newton is quadratic but only locally | [`06_iterative_methods.py`](notebooks/part1/06_iterative_methods.py) |
| 7 | Symmetric eigenvalue problem | Power/inverse/Rayleigh quotient iteration, deflation, Givens QR, Householder tridiagonalisation, QR iteration with Wilkinson shift, Gershgorin discs, PageRank, SVD via AᵀA and PCA, Lanczos (with ghost eigenvalues), spectral clustering, randomized SVD | Iterate, never factor the characteristic polynomial; the rate is an eigenvalue ratio, and symmetric eigenvalues are well-conditioned | [`07_eigenvalues.py`](notebooks/part1/07_eigenvalues.py) |
| 8 | Hardware-aware numerics | ijk/ikj/jki loop orders, cache-blocked and recursive (cache-oblivious) matmul, Hilbert and Morton curves, parallel Jacobi vs. red-black Gauss–Seidel (Numba prange), roofline model from the stored measurements, Amdahl fit and Karp–Flatt metric of the measured speedups, a set-associative LRU cache simulator fed with the kernels' own address streams and with stencil sweeps along space-filling curves, Numba benchmarks with a documented protocol | Moving data costs more than computing; the access order decides the speed of the same O(n³) algorithm | [`08_hardware.py`](notebooks/part1/08_hardware.py) |

### Gallery: Part 1

![Forward difference error: truncation vs. rounding](assets/ch1_vplot.png)

*Chapter 1: making the step size h of a difference quotient smaller only helps
until rounding error takes over. The best h is about √eps ≈ 10⁻⁸.*

![Runge effect: equidistant vs. Chebyshev nodes vs. spline](assets/ch2_runge.png)

*Chapter 2: 15 samples of a smooth function. A degree-14 polynomial
through equidistant nodes oscillates wildly; sampling at Chebyshev nodes
instead, or a cubic spline through the same equidistant samples, fixes it.
Good nodes beat more nodes.*

![FFT image compression at 1 %, 5 % and 20 % of the coefficients](assets/ch2_compression.png)

*Chapter 2: keep only the largest Fourier coefficients of an image (the JPEG
idea). Smooth regions and periodic texture are cheap, sharp edges are not.*

![Quadrature error vs. number of function evaluations](assets/ch3_error_vs_cost.png)

*Chapter 3: four ways to integrate the same smooth function. Trapezoid and
Simpson follow their slopes −2 and −4; Romberg and Gauss (nodes computed as
eigenvalues, Golub–Welsch) reach machine precision with a few dozen evaluations.*

![Hilbert systems: condition, error and residual](assets/ch4_hilbert.png)

*Chapter 4: Gaussian elimination with pivoting on the Hilbert matrix. The
residual stays at machine precision for every size, while the error grows
with the (exactly computed) condition number until, from n = 13 on, it
exceeds 100 % and no correct digit is left.*

![Stability regions of Runge-Kutta methods and a stiff problem](assets/ch5_stability.png)

*Chapter 5: every explicit Runge–Kutta method is only stable for λδt inside a
bounded region. On a stiff problem (λ = −1000) explicit Euler explodes just
beyond |λ|δt = 2, while implicit Euler stays accurate with ten times larger steps.*

![Newton fractal: basins of attraction for z³ = 1](assets/ch6_newton_fractal.png)

*Chapter 6: Newton's method for z³ = 1, started from every point of the plane
and coloured by the root it reaches. Near a root it converges in a few steps;
along the basin boundaries the smallest change of the start picks another root.*

![PageRank of a small web graph and its convergence for several damping factors](assets/ch7_pagerank.png)

*Chapter 7: PageRank of a self-made 40-page web, computed by power iteration on
the Google matrix. The convergence rate is the damping factor α: α = 0.99 needs
2025 steps where α = 0.5 needs 30, and the link farm (orange) gains rank as α → 1.*

![GFLOP/s of matrix multiplication with different loop orders, cache blocking and BLAS over the matrix size](assets/ch8_gflops.png)

*Chapter 8: the same 2n³ flops of a matrix product, measured on one pinned
core. The loop order alone makes up to 35× difference (ikj against jki at
n = 512, jki not drawn), cache blocking loses
less speed at large n than the plain loops, and single-threaded BLAS is still about 5× ahead.*

## Where next: further parts and more

Further parts and more you will find in my next project:
**[Numerics Simulator](https://lukapiljic.github.io/numerics-simulator/)**. It
continues from these eight chapters with Parts 2 and 3; a later project with
Parts 4 and 5 is in the works:

| Part | Theme | Where |
|------|-------|-------|
| 2 | Simulating PDEs (with a heat-equation capstone) | [open](https://lukapiljic.github.io/numerics-simulator/part2.html) |
| 3 | Trees, particles and parallel machines | [open](https://lukapiljic.github.io/numerics-simulator/part3.html) |
| 4 | Uncertainty and learning (with a second capstone) | in the works |
| 5 | Inverse problems and data-driven models | in the works |

Chapter numbers stay fixed across both projects. On the website the end of
every chapter links to the chapters it builds on and leads to, read from the
imports of the code.

## Practice

Every notebook ends with a **practice** section: hand-calculation exercises
(IEEE 754 encoding and special values, divided differences, Cholesky, one CG
step, Gershgorin discs, GFLOP/s from a timing, ... at least three per chapter)
with fresh numbers on demand, answers checked as you type and a worked
solution. Typical mistakes are recognised and explained: the bias 128 instead
of 127, a forgotten pivot, Jacobi and Gauss–Seidel swapped, the 1/n of the
inverse DFT. They are generated by `numprog.exercises` (generator modules grouped by
chapter in `src/numprog/exercises/`), whose answers
come from the same tested functions, so the checker cannot disagree with the
code. Printable worksheets with a separate solution page come from the
notebooks' download button or the command line:

```bash
uv run numprog worksheet 2 7 -n 6 --seed 1 --format html -o sheet.html
```

The HTML sheet loads its fonts and math rendering from a CDN when opened;
`--format pdf -o sheet.pdf` needs no network. Integers and fractions (`3/4`)
are checked exactly, decimals within a relative 10⁻³ (a box that asks for
the exact value takes only the fraction); type `3/2`, not the mixed number
`1 1/2`.

## Repository layout

```
src/numprog/              the package (NumPy and matplotlib only)
├── part1/                Part 1: one package per chapter, named like its notebook
│   ├── ch01_floating_point/      floating_point.py, formats.py, error_analysis.py
│   ├── ch02_interpolation/       interpolation.py, least_squares.py, fourier.py
│   ├── ...
│   └── ch08_hardware/            hardware.py, sfc.py, ecm.py
├── exercises/            practice generators (grouped by chapter) and worksheets
├── data/                 stored measurements and precomputed runs (CSV, shipped)
├── viz.py                shared plotting helpers and color roles
├── chapters.py           table of contents: chapters, parts, notebooks, tests
└── cli.py                the numprog command
tests/                    pytest; mirrors the package (tests/part1/ch08_hardware/test_sfc.py
                          tests numprog/part1/ch08_hardware/sfc.py); SciPy only as reference
notebooks/part1/          Part 1 notebooks (marimo, plain .py), chapters 01–08
benchmarks/               local benchmark scripts (Numba), write to src/numprog/data/
scripts/                  README figures, website build
assets/                   images for this README (made by scripts/make_figures.py)
web/                      website: landing page template, chapters.json (card texts), CSS, JS
```

### Using the package

Every topic module lives in the package of the chapter that introduces it,
and the notebooks and later chapters import it from there:

```python
import numpy as np

from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch05_odes import ode

A = it.poisson_2d(64)  # matrix-free 2D Poisson operator
res = it.cg(A, np.ones(A.n))  # solvers return the residual history
print(res.converged, res.iterations)  # True 119

rk4 = ode.explicit_rk(ode.RK4)  # methods are data: a Butcher tableau
t, Y = ode.integrate(rk4, lambda t, y: -y, (0.0, 1.0), 1.0, dt=0.1)
print(abs(Y[-1, 0] - np.exp(-1)))  # 3.3e-07
```

`numprog info <chapter>` names the modules and test files of a chapter, and
`help(numprog.part1)` lists the chapters and
`help(numprog.part1.ch08_hardware)` the modules of one chapter.

## Development

```bash
uv run pytest                                  # unit tests (about a minute; -n auto halves it)
uv run pytest -m notebooks -n auto             # every notebook as a script, in parallel
NUMPROG_FAST=1 uv run pytest -m notebooks -n auto   # the same with shorter runs (as in CI)
uv run ruff check . && uv run ruff format .    # lint + format
uv run python scripts/make_figures.py [ch8]    # regenerate README figures (all, or by prefix)
bash scripts/build_site.sh                     # build the browser version into site/
```

A new notebook is registered in `src/numprog/chapters.py`, and
`tests/test_chapters.py` checks that the README, the website and the
notebook folders agree with it.

`numprog coverage` maps the topic codes of the curriculum outline to the
chapters: nothing is open in Part 1. The other topics belong to the later parts:
Parts 2 and 3 are in [Numerics Simulator](https://lukapiljic.github.io/numerics-simulator/).

## Design decisions

- **From scratch, checked against references.** Every algorithm is written in
  plain NumPy in `src/numprog/`. `np.linalg` appears there for norms and for
  helpers that are not the topic at hand (for example a Vandermonde solve in
  chapter 2, a moment solve for the Clenshaw–Curtis weights in chapter 3,
  the 2-norm condition number from `svd` in chapter 4, spectral radii in
  chapter 6); SciPy appears only in the tests and as clearly labelled
  baselines in the notebooks.
- **Tests on behaviour, not only on values.** Besides comparing results, the tests
  measure what the theory predicts: empirical convergence orders from log-log
  slopes, stability limits, iteration counts that grow like N² or N, and exact
  equality where every summation order is exact (integer-valued matrices).
- **Methods as data.** An explicit Runge–Kutta method is a validated Butcher
  tableau, and one tested loop runs all of them; adding a method means adding a
  tableau.
- **Matrix-free operators.** The 2D Poisson problem is an object that applies the
  5-point stencil, so the iterative solvers never store the N² × N² matrix, and
  memory stays O(N²), proportional to the number of unknowns.
- **Numba-ready kernels in a NumPy-only package.** The chapter 8 kernels are
  written in the subset of Python that `numba.njit` compiles unchanged, but the
  package never imports Numba: benchmarks run locally on one pinned core and
  store their measurements (with a hardware header) inside the package, and the
  browser notebooks plot those.

## Disclaimer

This is an unofficial personal project. It is not affiliated with or endorsed by
the Technical University of Munich (TUM), any of its chairs or any lecture.
Course numbers such as IN0019 only say which public course topics a chapter
overlaps with. The project contains no lecture slides, exercise
sheets, solutions or exams.

## License

- Code, including docstrings and the exercise generators: [MIT](LICENSE)
- Notebook prose, documentation, website texts and figures:
  [CC BY 4.0](LICENSE-docs)
- Fonts in `notebooks/part1/public/fonts/`: SIL Open Font License (texts next
  to the files)
