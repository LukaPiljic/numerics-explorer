import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 6 - Iterative Methods",
    css_file="../numerics.css",
    html_head_file="../chrome.html",
)


@app.cell
async def _():
    import sys

    import marimo as mo

    if sys.platform == "emscripten":
        # In the browser (Pyodide) the local package is not installed. The site
        # build (scripts/build_site.sh) puts its wheel next to this notebook.
        import micropip

        _wheel = "numprog-0.6.0-py3-none-any.whl"
        await micropip.install(
            str(mo.notebook_location() / "public" / _wheel), deps=False
        )

    from numprog import viz
    from numprog.part1.ch02_interpolation import fourier as ft
    from numprog.part1.ch02_interpolation import interpolation as ip
    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part1.ch06_iterative_methods import multigrid as mg
    from numprog.part1.ch06_iterative_methods import roots as rt

    return ft, ip, it, mg, mo, rt, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()

    def plot_errors(ax, k, e, floor, **kw):
        """Errors on a log axis; exact zeros as triangles at height floor.

        A log axis has no place for 0: an iterate that equals x* to the last
        bit is marked at the bottom instead of being drawn on a made-up
        floor. Returns True if there was such an iterate.
        """
        k, e = np.asarray(k), np.asarray(e, dtype=float)
        zero = e == 0
        (line,) = ax.semilogy(k, np.where(zero, np.nan, e), **kw)
        if zero.any():
            ax.semilogy(
                k[zero],
                np.full(zero.sum(), floor),
                "v",
                color=line.get_color(),
                markersize=6,
                zorder=4,
            )
        return bool(zero.any())

    def zero_legend_entry(ax):
        """Legend entry for the triangles of plot_errors."""
        ax.plot(
            [], [], "v", color=viz.COLORS["guide"], markersize=6,
            label="error exactly 0",
        )  # fmt: skip

    return inspect, np, plot_errors, plt, zero_legend_entry


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 6 · Iterative Methods

    Chapter 4 solved $Ax = b$ exactly, in $O(n^3)$ operations and $O(n^2)$
    memory. For the matrices that come out of partial differential
    equations, with millions of unknowns and only a handful of nonzeros per
    row, both numbers are out of reach. Iterative methods only need the
    product $Ax$: they improve a guess step by step until the residual is
    small enough. The second half of the chapter does the same for
    nonlinear equations $f(x) = 0$.

    **In this chapter**

    - splitting methods: Jacobi, Gauss–Seidel and SOR, and when they
      converge;
    - gradient methods for symmetric positive definite systems: steepest
      descent, conjugate gradients and preconditioning;
    - multigrid: smoothing plus coarse grids, at a cost per digit that
      does not grow with the grid;
    - nonlinear equations: bisection, fixed points, secant and regula
      falsi, Newton and its cheaper cousins for systems.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    The model problem is the Poisson equation $-\Delta u = f$ on the unit
    square, discretised on an $N \times N$ grid of interior points with mesh
    width $h = 1/(N+1)$. The 5-point stencil couples every unknown to its
    four neighbours,

    $$\frac{4u_{ij} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1}}{h^2} = f_{ij},$$

    so the matrix has $n = N^2$ rows but only 5 nonzeros per row. A grid of
    $1000 \times 1000$ points means $10^6$ unknowns: the dense matrix would
    need 8 TB, its LU factorisation about $10^{18}$ flops. The stencil
    itself fits in one line of code. That is the HPC argument for
    *matrix-free* methods: never store $A$, only apply it.

    An iterative method starts from a guess $x_0$ and uses the residual
    $r_k = b - Ax_k$, which is cheap to compute, to correct it. It stops when
    the **relative** residual $\|r_k\| / \|b\|$ is small enough.

    The residual is the only computable trace of the error. With the error
    $e_k = x_k - x^*$ (iterate minus solution) it is $r_k = A x^* - A x_k =
    -A e_k$. Some texts define the error the other way round,
    $e_k = x^* - x_k$; then $r_k = A e_k$, and every formula below holds with
    that sign flipped.
    """)
    return


@app.cell(hide_code=True)
def _(it, mo, np):
    # two 3 x 3 matrices on which only one of Jacobi and Gauss-Seidel converges
    _only_j = np.array([[2.0, 1, 3], [3, 1, -3], [-3, -1, 1]])
    _only_gs = np.array([[2.0, -2, 2], [3, 1, -1], [0, -3, 4]])
    _rho = {
        _name: (
            it.spectral_radius(it.iteration_matrix(_A, "jacobi")),
            it.spectral_radius(it.iteration_matrix(_A, "gauss_seidel")),
        )
        for _name, _A in (("only_j", _only_j), ("only_gs", _only_gs))
    }
    # the converging iteration matrix is nilpotent here: rho = 0 exactly, and
    # eigvals only returns rounding noise; report the power that vanishes
    _nil = {
        _name: next(
            _k
            for _k in range(1, 4)
            if np.max(np.abs(np.linalg.matrix_power(it.iteration_matrix(_A, _m), _k)))
            < 1e-12
        )
        for _name, _A, _m in (
            ("only_j", _only_j, "jacobi"),
            ("only_gs", _only_gs, "gauss_seidel"),
        )
    }

    _nil_steps = (
        f"{_nil['only_j']}"
        if _nil["only_j"] == _nil["only_gs"]
        else f"{_nil['only_j']} and {_nil['only_gs']}"
    )

    def _tex(A):
        _rows = r" \\ ".join(" & ".join(f"{int(v)}" for v in row) for row in A)
        return r"\begin{pmatrix}" + _rows + r"\end{pmatrix}"

    # the energy identity, checked on a small SPD example
    _A = np.array([[3.0, 1.0], [1.0, 2.0]])
    _b = np.array([1.0, -1.0])
    _x_star = np.linalg.solve(_A, _b)
    _e = np.array([0.5, -0.25])

    def _f(x):
        return 0.5 * x @ _A @ x - _b @ x

    _gap = _f(_x_star + _e) - _f(_x_star)
    _half = 0.5 * _e @ _A @ _e

    # one SOR sweep component by component vs. the splitting form x + M^-1 r
    _As = np.array([[4.0, -1, 1], [-2, 5, 1], [1, -1, 3]])
    _bs, _xs, _ws = np.array([2.0, -1, 3]), np.array([1.0, 1, -1]), 1.25
    _sweep = _xs.copy()
    for _i in range(3):
        _sweep[_i] += _ws * (_bs[_i] - _As[_i] @ _sweep) / _As[_i, _i]
    _Ms = np.diag(np.diag(_As)) / _ws + np.tril(_As, -1)
    _sor_gap = np.max(np.abs(_sweep - (_xs + np.linalg.solve(_Ms, _bs - _As @ _xs))))
    _sor_agree = "exactly" if _sor_gap == 0 else f"up to {_sor_gap:.0e}"

    # A-Gram-Schmidt on the unit vectors vs. Gaussian elimination A = L D L^T
    _Ac = np.array([[5.0, 2, 0, 1], [2, 6, 1, 0], [0, 1, 4, 2], [1, 0, 2, 7]])
    _bc = np.array([1.0, -2, 3, 0])
    _P = np.eye(4)
    for _i in range(4):
        for _j in range(_i):
            _p = _P[:, _j]
            _P[:, _i] -= (_p @ _Ac @ _P[:, _i]) / (_p @ _Ac @ _p) * _p
    _Dc = _P.T @ _Ac @ _P
    _conj = np.max(np.abs(_Dc - np.diag(np.diag(_Dc))))
    _U, _L = _Ac.copy(), np.eye(4)
    for _k in range(3):
        for _i in range(_k + 1, 4):
            _L[_i, _k] = _U[_i, _k] / _U[_k, _k]
            _U[_i] -= _L[_i, _k] * _U[_k]
    _elim_gap = np.max(np.abs(np.linalg.inv(_P).T - _L))
    _elim_agree = "agree exactly" if _elim_gap == 0 else f"differ by {_elim_gap:.0e}"
    _pivot_gap = np.max(np.abs(np.diag(_Dc) - np.diag(_U)))
    _xc, _rc = np.zeros(4), _bc.copy()
    for _i in range(4):
        _p = _P[:, _i]
        _alpha = (_p @ _rc) / (_p @ _Ac @ _p)
        _xc, _rc = _xc + _alpha * _p, _rc - _alpha * (_Ac @ _p)
    _cd_err = np.max(np.abs(_xc - np.linalg.solve(_Ac, _bc)))

    # one steepest-descent step from many random starts vs. its bound
    _Qk, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))
    _lam = np.array([1.0, 3.0, 10.0])
    _Ak = _Qk @ np.diag(_lam) @ _Qk.T
    _E0 = np.random.default_rng(4).standard_normal((2000, 3))
    _R0 = -_E0 @ _Ak  # residuals r = -A e (A symmetric)
    _al = np.sum(_R0 * _R0, 1) / np.sum(_R0 * (_R0 @ _Ak), 1)
    _E1 = _E0 + _al[:, None] * _R0

    def _anorm(E):
        return np.sqrt(np.sum(E * (E @ _Ak), 1))

    _sd_ratio = np.max(_anorm(_E1) / _anorm(_E0))
    _kap = _lam[-1] / _lam[0]
    _sd_q = (_kap - 1) / (_kap + 1)
    _big = 1000.0
    _sd_digit = -1 / np.log10((_big - 1) / (_big + 1))
    _cg_digit = -1 / np.log10((np.sqrt(_big) - 1) / (np.sqrt(_big) + 1))

    _splitting = mo.md(r"""
    ## 2. Mechanism

    **Splitting methods.** Write $A = M - (M - A)$ with an $M$ that is easy
    to invert and iterate

    $$x_{k+1} = x_k + M^{-1}(b - Ax_k), \qquad
      e_{k+1} = (I - M^{-1}A)\, e_k = G\, e_k.$$

    A fixed point of this iteration solves the system: $x = x +
    M^{-1}(b - Ax)$ forces $b - Ax = 0$. The choice of $M$ is a compromise.
    $M = A$ would be perfect (one step), but applying $M^{-1}$ would mean
    solving the original problem; $M = I$ costs nothing but approximates
    $A$ badly. The useful choices are diagonal or triangular, so that
    $M^{-1}r$ is a cheap substitution.

    The error is multiplied by the iteration matrix $G$ in every step, so
    the method converges for every start vector **if and only if the
    spectral radius** $\rho(G) < 1$, and each step gains about
    $-\log_{10}\rho(G)$ digits (`iteration_matrix` and `spectral_radius`
    compute both for a small matrix). The choices of $M$:

    - Richardson: $M = \tfrac{1}{\omega} I$,
    - Jacobi: $M = D$ (the diagonal), every component from the *old* vector;
      damped Jacobi: $M = \tfrac{1}{\omega}D$ with $0 < \omega < 1$,
    - Gauss–Seidel: $M = D + L$ (lower triangle), components updated in place,
    - SOR: $M = \tfrac{1}{\omega}D + L$, the Gauss–Seidel step extrapolated
      by $\omega \in (0, 2)$.

    Component $i$ of a Jacobi or Gauss–Seidel step is chosen so that
    equation $i$ holds exactly for the current values of the others,
    $x_i = (b_i - \sum_{j \ne i} a_{ij}x_j)/a_{ii}$. Jacobi computes all $n$
    of them from the old vector and replaces it at the end of the sweep;
    Gauss–Seidel overwrites $x_i$ at once, so the rows below already use it.

    For the Poisson matrix everything is known in closed form:
    $\rho_J = \cos(\pi h) \approx 1 - \tfrac{\pi^2 h^2}{2}$,
    $\rho_{GS} = \rho_J^2$, and the best SOR parameter is
    $\omega_{opt} = 2 / (1 + \sqrt{1 - \rho_J^2})$ with
    $\rho_{SOR} = \omega_{opt} - 1 \approx 1 - 2\pi h$. On fine grids
    $\rho \to 1$: Jacobi needs $O(N^2)$ steps, optimal SOR $O(N)$.
    """)
    _criteria = mo.callout(
        mo.md(rf"""
    **Key idea.** When does a splitting converge without computing
    $\rho(G)$? Sufficient conditions:

    - $A$ strictly diagonally dominant: Jacobi and Gauss–Seidel converge.
    - $A$ symmetric positive definite: Gauss–Seidel and SOR with
      $0 < \omega < 2$ converge; Jacobi converges if $2D - A$ is SPD too.
    - SOR can only converge for $0 < \omega < 2$, for every $A$:
      $|\det G_{{SOR}}| = |1 - \omega|^n$ is the product of the eigenvalues.

    Gauss–Seidel is often about twice as fast as Jacobi, but not always
    better: for ${_tex(_only_j)}$ Jacobi has $\rho_J = 0$ and Gauss–Seidel
    $\rho_{{GS}} = {_rho["only_j"][1]:.3g}$, for ${_tex(_only_gs)}$ it is the
    other way round, $\rho_J = {_rho["only_gs"][0]:.3f}$ and
    $\rho_{{GS}} = 0$.

    Both zero radii are exact: the converging iteration
    matrix is nilpotent, $G_J^{{{_nil["only_j"]}}} = 0$ for the first matrix
    and $G_{{GS}}^{{{_nil["only_gs"]}}} = 0$ for the second, so that method
    reaches $x^*$ exactly after {_nil_steps} steps. (A numerical eigenvalue
    routine reports tiny nonzero values such as {_rho["only_j"][0]:.1e}
    instead: the eigenvalue $0$ of a defective matrix is very sensitive to
    rounding.)
    """),
        kind="info",
    )
    _gradient = mo.md(r"""
    **Gradient methods.** For symmetric positive definite (SPD) $A$, solving
    $Ax = b$ is the same as minimising

    $$f(x) = \tfrac12 x^T A x - b^T x, \qquad \nabla f(x) = Ax - b = -r.$$

    *Steepest descent* walks along the residual with the exact step length
    $\alpha = r^T r / r^T A r$. Consecutive directions are orthogonal, so the
    path zig-zags. In the energy norm $\|e\|_A = \sqrt{e^T A e}$ the error
    shrinks by at least the factor $(\kappa - 1)/(\kappa + 1)$ per step, with
    $\kappa = \operatorname{cond}(A)$, and the worst start attains it. The
    new residual can be computed as $b - Ax$ (two products with $A$ per
    step) or updated as $r \leftarrow r - \alpha Ar$, reusing the product
    $Ar$ of the step length (one product; `recursive_residual=True`).

    The *conjugate gradient method* (CG) makes every new direction $A$-conjugate
    to all previous ones ($p_i^T A p_j = 0$), so it never walks a direction
    twice. In exact arithmetic it finishes after at most $n$ steps (after $m$
    steps if $A$ has only $m$ distinct eigenvalues), and long before that
    $\|e_k\|_A \le 2\left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^k \|e_0\|_A$.
    For Poisson
    $\kappa \sim N^2$, so CG needs $O(N)$ steps. Both need SPD: on other
    matrices they run off silently, which is why the implementation checks.
    """)
    _derivations = mo.accordion(
        {
            "Derivations: step length, energy identity, Ax = b as a root": mo.md(
                rf"""
    *Step length.* Along the line $x + \alpha r$ the function
    $\varphi(\alpha) = f(x + \alpha r) = f(x) - \alpha\, r^T r +
    \tfrac{{\alpha^2}}{{2}} r^T A r$ is a parabola in $\alpha$;
    $\varphi'(\alpha) = -r^T r + \alpha\, r^T A r = 0$ gives
    $\alpha = r^T r / r^T A r$.

    *Energy identity.* For the solution $x^*$ and any $e$,
    $f(x^* + e) = f(x^*) + \tfrac12 e^T A e$, because the linear term
    $e^T(Ax^* - b)$ vanishes. For SPD $A$ the last term is positive for
    $e \ne 0$, so $x^*$ is the unique minimum and the level sets of $f$ are
    ellipsoids around it. Check for $A = \begin{{pmatrix}} 3 & 1 \\ 1 & 2
    \end{{pmatrix}}$, $b = (1, -1)$, $e = (0.5, -0.25)$:
    $f(x^* + e) - f(x^*) = {_gap:.6f}$ and $\tfrac12 e^T A e = {_half:.6f}$.
    Minimising $f$ is minimising the $A$-norm of the error.

    *$Ax = b$ as a root.* $x^*$ is the root of $F(x) = Ax - b$. Its Jacobian
    is $A$ itself, so Newton's method, $x_1 = x_0 - A^{{-1}}(Ax_0 - b) =
    A^{{-1}}b$, lands on the solution in one step from any start: Newton is
    exact for linear functions, and every linear solver is a root finder
    for a linear $F$.
    """
            ),
            "SOR as a splitting, and the memory of a sweep": mo.md(
                r"""
    SOR updates component $i$ with the values the sweep has already
    changed: $x_i \leftarrow x_i + \frac{\omega}{a_{ii}}\big(b_i -
    \sum_{j<i} a_{ij}x_j^{new} - \sum_{j \ge i} a_{ij}x_j^{old}\big)$.
    Multiply by $a_{ii}/\omega$ and collect the new values on the left:
    $(\tfrac1\omega D + L)\,x^{new} = b - \big(U + (1 - \tfrac1\omega)D\big)
    x^{old}$. The left matrix is $M$ and the right one $A - M$, so a sweep is
    $x^{new} = x^{old} + M^{-1}(b - Ax^{old})$; $\omega = 1$ gives
    Gauss–Seidel's $M = D + L$.
    """
                + rf"""
    On a $3 \times 3$ example with $\omega = {_ws}$ the sweep component by
    component and the splitting form agree {_sor_agree}. Every variant makes
    one pass over the nonzeros of $A$; they differ in memory. Jacobi needs
    the old vector until the sweep ends and keeps two vectors of length $n$,
    Gauss–Seidel and SOR overwrite $x_i$ at once and keep one.
    """
            ),
            "Conjugate directions, Gram–Schmidt and elimination": mo.md(
                rf"""
    Let $p_0, \dots, p_{{n-1}}$ be $A$-conjugate and step along each once,
    $x \leftarrow x + \alpha_i p_i$ with $\alpha_i = p_i^T r / p_i^T A p_i$,
    the exact line search along $p_i$ (the same calculation as for the step
    length above). Expand $e_0$ in the basis $p_i$: step $i$ removes exactly
    the coefficient of $p_i$ and leaves the others alone, so $x_n = x^*$.
    Such methods are direct in exact arithmetic but are run as iterations,
    which is why they are called *semi-iterative*.

    Conjugate directions come from Gram–Schmidt with the inner product
    $u^T A v$. From the unit vectors it gives a unit upper triangular $P$
    with $P^T A P = \tilde D$ diagonal, so $A = P^{{-T}} \tilde D P^{{-1}}$:
    Gaussian elimination's $A = \tilde L \tilde D \tilde L^T$ with
    $\tilde L = P^{{-T}}$. (The tildes mark the factors of elimination:
    $\tilde D$ holds the pivots, not the diagonal $D$ of $A$, and $\tilde L$
    is unit lower triangular, not the lower part $L$ of $A$ from the
    splittings.) On a $4 \times 4$ SPD example $P^T A P$ is diagonal up to
    {_conj:.0e}, $P^{{-T}}$ and the elimination factor $\tilde L$
    {_elim_agree}, $\tilde D$ holds the pivots (to {_pivot_gap:.0e}), and
    four steps along the columns of $P$ hit $x^*$ up to {_cd_err:.0e}.
    Building $P$ costs $O(n^3)$, like elimination.

    CG conjugates the residuals instead. $r_{{k+1}}$ is already conjugate to
    every earlier direction except $p_k$, so a single coefficient $\beta_k$
    is enough. One step, starting from $p_0 = r_0$:

    - $\alpha_k = r_k^T r_k / p_k^T A p_k$ (the same as $p_k^T r_k / p_k^T A
      p_k$, because $p_k^T r_k = r_k^T r_k$),
    - $x_{{k+1}} = x_k + \alpha_k p_k$ and $r_{{k+1}} = r_k - \alpha_k Ap_k$,
    - $\beta_k = r_{{k+1}}^T r_{{k+1}} / r_k^T r_k$ and
      $p_{{k+1}} = r_{{k+1}} + \beta_k p_k$.

    Per step that is one product $Ap_k$, two dot products, three vector
    updates and four stored vectors: steepest descent with the recursive
    residual plus the update of $p$.
    """
            ),
            "Why steepest descent shrinks the error by at least a factor "
            "(κ − 1)/(κ + 1) per step": mo.md(
                rf"""
    A step moves along $r = -Ae$, so the new error is $(I - \alpha A)e$.
    Because $f(x) = f(x^*) + \tfrac12\|e\|_A^2$, the exact line search picks
    the $\alpha$ that makes $\|(I - \alpha A)e\|_A$ smallest. Every fixed
    $\alpha$ does at most as well, in particular Richardson's best step
    $\alpha = 2/(\lambda_{{min}} + \lambda_{{max}})$.

    In the eigenbasis of $A$, $I - \alpha A$ multiplies the component along
    the eigenvalue $\lambda$ by $1 - \alpha\lambda$, and $\|e\|_A^2 = \sum
    \lambda_i e_i^2$ weights the components without mixing them. With that
    $\alpha$ every factor is at most
    $(\lambda_{{max}} - \lambda_{{min}})/(\lambda_{{max}} + \lambda_{{min}})
    = (\kappa - 1)/(\kappa + 1)$ in modulus, so
    $\|e_{{k+1}}\|_A \le \frac{{\kappa - 1}}{{\kappa + 1}}\|e_k\|_A$, and
    after $k$ steps the factor is its $k$-th power.

    Check on a $3 \times 3$ SPD matrix with $\kappa = {_kap:.0f}$: over
    {len(_E0)} random starts the largest one-step ratio is
    {_sd_ratio:.4f}, the bound {_sd_q:.4f}. For large $\kappa$ the factor is
    about $1 - 2/\kappa$, so one more digit costs about
    $\tfrac{{\ln 10}}{{2}}\kappa$ steps: {_sd_digit:.0f} at
    $\kappa = {_big:.0f}$, against {_cg_digit:.0f} for CG's bound with
    $\sqrt\kappa$.
    """
            ),
        }
    )
    _rest = mo.md(r"""
    **Multigrid.** A damped Jacobi sweep multiplies each Fourier mode of the
    error by a factor $S(\theta)$: oscillatory modes ($\theta \ge \pi/2$)
    shrink by at least the *smoothing factor* $\mu < 1$ per sweep, smooth
    ones hardly at all. A few sweeps leave a smooth error, which a grid with
    mesh width $2h$ represents well and solves for at a quarter of the
    cost (in 2D); recursing once per level gives the V-cycle, twice the
    W-cycle (4.2.2 spells out one coarse-grid correction).

    **Nonlinear equations.** For $f(x) = 0$: bisection halves an interval
    with a sign change (safe; the bound on the error halves), regula falsi
    cuts it at the chord's zero instead (linear when one end sticks),
    fixed-point iteration
    $x \leftarrow g(x)$ converges if $g$ maps an interval into itself and is
    a contraction there (Banach), Newton
    $x \leftarrow x - f(x)/f'(x)$ converges quadratically near a simple root,
    the secant method replaces $f'$ by a difference quotient and has order
    $(1 + \sqrt5)/2 \approx 1.618$. Newton is the secant method in the limit
    where its two points coincide.

    Two words make these statements precise. A method converges with
    **order** $p \ge 1$ if $|e_{k+1}| \le c\,|e_k|^p$ for all large $k$; for
    $p = 1$ (linear) this needs $c < 1$, and $c$ is the factor per step. It
    converges **locally** if it converges from every start close enough to
    the solution, **globally** if from every start. Bisection is global,
    and the *bound* on its error halves in every step: it is linear in the
    bound, not in the error itself, which can grow from one step to the
    next (4.5). Newton and the secant method are fast but local.
    """)
    mo.vstack([_splitting, _criteria, _gradient, _derivations, _rest])
    return


@app.cell(hide_code=True)
def _(inspect, it, mo):
    _items = {
        "`iterative.cg`": it.cg,
        "`iterative.jacobi`": it.jacobi,
        "`iterative.Poisson2D.sor_sweep`": it.Poisson2D.sor_sweep,
    }
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch06_iterative_methods/`) and tested in
    `tests/part1/ch06_iterative_methods/`. Gauss–Seidel and SOR on the
    Poisson grid sweep in *red-black* order: points of one colour of a
    chessboard only have neighbours of the other colour, so each
    half-sweep is one vectorised update.
    """),
            mo.accordion(
                {
                    _name: mo.md(f"```python\n{inspect.getsource(_f)}```")
                    for _name, _f in _items.items()
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(it, mo, np, plt, viz):
    _P = it.poisson_2d(32)
    _b = np.ones(_P.n)
    _lo, _hi = _P.eigenvalue_bounds()
    _rho_j = 1 - _lo / (4 / _P.h**2)
    _w_opt = 2 / (1 + np.sqrt(1 - _rho_j**2))
    _kw = {"tol": 1e-8, "maxiter": 4000}
    _relax = {
        "richardson": ("Richardson", it.richardson(_P, _b, 2 / (_lo + _hi), **_kw)),
        "jacobi": ("Jacobi", it.jacobi(_P, _b, **_kw)),
        "gauss_seidel": ("Gauss–Seidel", it.gauss_seidel(_P, _b, **_kw)),
        "sor": (f"SOR, ω = {_w_opt:.3f}", it.sor(_P, _b, _w_opt, **_kw)),
    }
    _krylov = {
        "steepest_descent": ("steepest descent", it.steepest_descent(_P, _b, **_kw)),
        "cg": ("CG", it.cg(_P, _b, **_kw)),
    }

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for _ax, _group, _title in (
        (_ax1, _relax, "splitting methods"),
        (_ax2, _krylov, "gradient methods"),
    ):
        for _role, (_label, _res) in _group.items():
            _ax.semilogy(
                _res.residuals,
                color=viz.COLORS[_role],
                label=f"{_label} ({_res.iterations} it.)"
                if _res.converged
                else f"{_label} (stopped at {_res.iterations} it.)",
            )
        _ax.axhline(1e-8, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
        _ax.set(xlabel="iteration", title=_title)
        _ax.legend(fontsize=8, loc="upper right")
    _ax1.set_ylabel("relative residual")
    _fig.suptitle(f"2D Poisson problem, N = 32 (n = {_P.n} unknowns)")
    _fig.tight_layout()

    # CG minimises the A-norm of the error, not the residual: say so if the
    # residual history goes up anywhere
    _r_cg = _krylov["cg"][1].residuals
    _cg_up = np.flatnonzero(np.diff(_r_cg) > 0)
    _cg_rise = (
        f"CG's residual is not monotone: it rises in {len(_cg_up)} of its "
        f"{len(_r_cg) - 1} steps and reaches {_r_cg.max() / _r_cg[0]:.2f} times its "
        "starting value. CG minimises the error in the $A$-norm, not the "
        "residual."
        if len(_cg_up)
        else ""
    )

    mo.vstack(
        [
            mo.md(r"""
    ## 4. Experiments

    ### 4.1 Six solvers on the Poisson problem

    $-\Delta u = 1$ on a $32 \times 32$ grid, start vector 0, tolerance
    $10^{-8}$ on the relative residual, at most 4000 iterations.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** Jacobi and Richardson (with the best $\omega$ they
    coincide here) gain only $-\log_{{10}}\rho_J = {-np.log10(_rho_j):.4f}$
    correct digits per step and stop at the iteration limit. Gauss–Seidel (in
    red-black ordering, as every Gauss–Seidel and SOR run on the Poisson
    grid here; lexicographic ordering has the same $\rho$ on this matrix) is
    twice as fast ($\rho_{{GS}} = \rho_J^2$), still slow. SOR with $\omega_{{opt}}$
    needs {_relax["sor"][1].iterations} sweeps. CG needs
    {_krylov["cg"][1].iterations} steps, and steepest descent, its greedy
    cousin, behaves like Jacobi: following the gradient alone is not enough.
    {_cg_rise}
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(it, np, viz):
    # Jacobi and CG iteration counts over N, computed once (the slow part)
    gs_Ns_j = np.array([4, 8, 16, 32, 64])
    gs_Ns_c = np.array([4, 8, 16, 32, 64, 128])
    gs_its_j = np.array(
        [
            it.jacobi(
                it.poisson_2d(int(_N)), np.ones(_N * _N), tol=1e-6, maxiter=50_000
            ).iterations
            for _N in gs_Ns_j
        ]
    )
    gs_its_c = np.array(
        [
            it.cg(it.poisson_2d(int(_N)), np.ones(_N * _N), tol=1e-6).iterations
            for _N in gs_Ns_c
        ]
    )
    gs_p_j = viz.empirical_order(gs_Ns_j[1:], gs_its_j[1:])
    gs_p_c = viz.empirical_order(gs_Ns_c[1:], gs_its_c[1:])
    return gs_Ns_c, gs_Ns_j, gs_its_c, gs_its_j, gs_p_c, gs_p_j


@app.cell
def _(mo):
    gs_cycle = mo.ui.dropdown(
        options={"V-cycle": "V", "W-cycle": "W"},
        value="V-cycle",
        label="multigrid",
    )
    mo.md(r"""
    ### 4.2 Iterations vs. grid size

    $-\Delta u = 1$ on $N \times N$ grids, tolerance $10^{-6}$ on the
    relative residual, for Jacobi, CG and multigrid (`multigrid_2d` on grids
    with $N = 2^L - 1$). Choose the multigrid cycle: the V-cycle recurses to
    the next coarser grid once per level, the W-cycle twice, so it visits the
    grid $k$ levels down $2^k$ times.
    """)
    return (gs_cycle,)


@app.cell(hide_code=True)
def _(
    gs_Ns_c,
    gs_Ns_j,
    gs_cycle,
    gs_its_c,
    gs_its_j,
    gs_p_c,
    gs_p_j,
    mg,
    mo,
    np,
    plt,
    viz,
):
    _cycle = gs_cycle.value
    _Ns_m = 2 ** np.arange(2, 8) - 1
    _mg_runs = [
        mg.multigrid_2d(np.ones(_N * _N), tol=1e-6, cycle=_cycle) for _N in _Ns_m
    ]
    _its_m = np.array([_run.iterations for _run in _mg_runs])
    # average residual reduction per cycle (geometric mean over the run)
    _mg_rate = np.array(
        [
            (_run.residuals[-1] / _run.residuals[0]) ** (1 / _run.iterations)
            for _run in _mg_runs
        ]
    )
    _mg_label = f"multigrid {_cycle}-cycles"
    _other = "W" if _cycle == "V" else "V"
    _its_other = mg.multigrid_2d(
        np.ones(_Ns_m[-1] ** 2), tol=1e-6, cycle=_other
    ).iterations

    _fig, _ax = plt.subplots(figsize=(7, 4.2))
    _ax.loglog(
        gs_Ns_j,
        gs_its_j,
        "o-",
        color=viz.COLORS["jacobi"],
        label=f"Jacobi (slope {gs_p_j:.2f})",
    )
    _ax.loglog(
        gs_Ns_c,
        gs_its_c,
        "o-",
        color=viz.COLORS["cg"],
        label=f"CG (slope {gs_p_c:.2f})",
    )
    _ax.loglog(_Ns_m, _its_m, "o-", color=viz.COLORS["multigrid"], label=_mg_label)
    viz.loglog_reference(_ax, [4, 128], 2, (8, gs_its_j[1] * 0.5), label="slope 2")
    # the second reference line dotted, so that the two legend entries differ
    viz.loglog_reference(
        _ax, [4, 128], 1, (8, gs_its_c[1] * 0.5), label="slope 1"
    ).set_linestyle(":")
    _ax.set(
        xlabel="grid size N (n = N² unknowns in 2D)",
        ylabel="iterations to 1e-6",
        title="Iterations vs. grid size",
    )
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    _lo_c, _hi_c = int(_its_m[2:].min()), int(_its_m[2:].max())
    _mg_count = f"{_lo_c}" if _lo_c == _hi_c else f"{_lo_c} to {_hi_c}"
    _mg_note = rf"""
    The {_cycle}-cycle line stays flat at {_its_m.min()} to {_its_m.max()}
    cycles. In 2D a W-cycle still costs $O(n)$ (each coarser grid has a
    quarter of the points and is visited only twice as often), so either
    cycle makes multigrid an $O(n)$ solver, optimal. The W-cycle solves the
    coarse error equation more accurately: at $N = {_Ns_m[-1]}$ the
    {_cycle}-cycle needs {_its_m[-1]} cycles, the {_other}-cycle
    {_its_other}.

    The reason is a convergence factor that does not depend on $h$: on
    average each {_cycle}-cycle multiplies the residual by
    {_mg_rate[2:].min():.2f} to {_mg_rate[2:].max():.2f} on every grid from
    $N = {_Ns_m[2]}$ to $N = {_Ns_m[-1]}$, so six digits take {_mg_count}
    cycles on each of these grids, however fine.
    """

    viz.experiment(
        [gs_cycle],
        _fig,
        mo.md(
            rf"""
    Halving $h$ multiplies Jacobi's iteration count by 4 and CG's by 2
    (at $N = 64$: {gs_its_j[-1]} against {gs_its_c[-2]}), exactly as
    $\rho_J \approx 1 - \pi^2 h^2/2$ and $\sqrt\kappa \sim N$ predict. Each
    iteration costs $O(n)$, so Jacobi's total work grows like $n^2$ and CG's
    like $n^{{1.5}}$. The finer the grid, the worse the iteration: the
    smoothest error modes are multiplied by $\cos \pi h \approx 1$ and barely
    move. A smoother such as damped Jacobi or Gauss–Seidel kills the
    oscillatory modes in a few sweeps, but not the smooth ones (4.2.1 shows
    why). Multigrid treats the smooth errors on coarser grids, where they
    are oscillatory again.
    """
            + _mg_note
        ),
        readout=(f"{_mg_label} at N = {_Ns_m[-1]}", f"{_its_m[-1]}"),
    )
    return


@app.cell(hide_code=True)
def _(mo, np):
    # work of one cycle in units of the work on the finest grid: level l has
    # 2^(-d l) of the points and is visited gamma^l times (V: 1, W: 2)
    _levels = np.arange(60)
    _rows = []
    for _d in (1, 2, 3):
        _v = np.sum((1.0 / 2**_d) ** _levels)
        _w = np.sum((2.0 / 2**_d) ** _levels) if _d > 1 else None
        _w_text = f"{_w:.4g}" if _w is not None else "≈ log₂ n (grows)"
        _rows.append(f"| {_d}D | {_v:.4g} | {_w_text} | {_v - 1:.4g} |")
    mo.callout(
        mo.md(
            r"""
    **Key idea.** A cycle costs a fixed multiple of the work on the finest
    grid. Each coarser grid has $2^{-d}$ of the points in $d$ dimensions, so
    a V-cycle adds up the geometric series $\sum_l 2^{-dl} = 2^d/(2^d - 1)$;
    a W-cycle visits level $l$ $2^l$ times, $\sum_l 2^{(1-d)l}$, which
    converges for $d \ge 2$ only. The coarse grids also need only that
    fraction of extra memory.

    | | V-cycle work | W-cycle work | extra memory |
    |---|---|---|---|
    """
            + "\n".join(_rows)
        ),
        kind="info",
    )
    return


@app.cell
def _(mo):
    em_omega = mo.ui.slider(
        steps=sorted([round(0.1 * _k, 1) for _k in range(1, 13)] + [2 / 3]),
        value=2 / 3,
        label="damping ω",
    )
    em_nu = mo.ui.slider(
        0, 8, step=1, value=2, label="smoothing steps ν", show_value=True
    )
    mo.md(r"""
    ### 4.2.1 Error modes: why smoothing and coarse grids fit together

    Take the 1D model problem $-u'' = f$ with $N = 63$ interior points and
    a random initial error $e_0$. Damped Jacobi (`jacobi(..., omega=ω)`),
    $x \leftarrow x + \tfrac{\omega}{2}(b - Ax)$ for
    $A = \operatorname{tridiag}(-1, 2, -1)$,
    multiplies the error by $I - \tfrac{\omega}{2}A$. Its eigenvectors are
    the sine modes $\sin(k\pi x_j)$, frequency $\theta_k = k\pi/(N+1)$, so
    the discrete sine transform (`dst1` from chapter 2) shows exactly what
    happens to every mode: its coefficient is multiplied by
    $S(\theta) = 1 - \omega(1 - \cos\theta)$ per step. The coarse grid
    can only represent $\theta < \pi/2$; the smoother has to take care of
    the rest, and the **smoothing factor**
    $\mu(\omega) = \max_{\theta \ge \pi/2} |S(\theta)|$ (`smoothing_factor`)
    says how well it does.
    """)
    return em_nu, em_omega


@app.cell(hide_code=True)
def _(mg, np):
    # the smoothing-factor curves do not depend on the sliders: compute once
    em_omegas = np.union1d(np.linspace(0.05, 1.25, 121), [2 / 3, 4 / 5])
    em_mu_1d = np.array([mg.smoothing_factor(_o) for _o in em_omegas])
    em_mu_2d = np.array([mg.smoothing_factor(_o, d=2) for _o in em_omegas])
    return em_mu_1d, em_mu_2d, em_omegas


@app.cell(hide_code=True)
def _(em_mu_1d, em_mu_2d, em_nu, em_omega, em_omegas, ft, it, mg, mo, np, plt, viz):
    _N = 63
    _w, _nu = float(em_omega.value), int(em_nu.value)
    _A = 2 * np.eye(_N) - np.eye(_N, k=1) - np.eye(_N, k=-1)
    _x_true = np.ones(_N)
    _e0 = np.random.default_rng(6).standard_normal(_N)
    # damped Jacobi: x <- x + omega D^-1 (b - A x), here D = 2 I
    _e = _e0
    if _nu > 0:
        _run = it.jacobi(
            _A,
            _A @ _x_true,
            x0=_x_true + _e0,
            tol=0.0,
            maxiter=_nu,
            keep_iterates=True,
            omega=_w,
        )
        _e = _run.iterates[-1] - _x_true
    _c0, _c = np.abs(ft.dst1(_e0)), np.abs(ft.dst1(_e))
    _k = np.arange(1, _N + 1)
    _theta = _k * np.pi / (_N + 1)
    _high = _theta >= np.pi / 2
    _ratio = _c / _c0
    _mu = mg.smoothing_factor(_w)
    _omegas, _mu_1d, _mu_2d = em_omegas, em_mu_1d, em_mu_2d
    _best_1d, _best_2d = _omegas[np.argmin(_mu_1d)], _omegas[np.argmin(_mu_2d)]
    _mu_gs = mg.smoothing_factor(1.0, "gauss_seidel")

    _fig, (_ax1, _ax2, _ax3) = plt.subplots(
        1, 3, figsize=(12, 3.7), width_ratios=[1, 1.1, 1]
    )
    _xg = _k / (_N + 1)
    _ax1.plot(_xg, _e0, color=viz.COLORS["faint"], label="before")
    _ax1.plot(_xg, _e, color=viz.COLORS["jacobi"], label=f"after ν = {_nu}")
    _ax1.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax1.set(xlabel="x", ylabel="error", title="the error on the grid")
    _ax1.legend(fontsize=8, loc="upper right")

    _ax2.axvspan(0.5, 1.0, color=viz.COLORS["shade"], zorder=0)
    _ax2.axvline(0.5, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax2.semilogy(
        _theta / np.pi,
        _c0,
        "o",
        color=viz.COLORS["faint"],
        markersize=3,
        label="before",
    )
    _ax2.semilogy(
        _theta / np.pi,
        np.maximum(_c, 1e-16),
        "o",
        color=viz.COLORS["jacobi"],
        markersize=3,
        label=f"after ν = {_nu}",
    )
    _ax2.semilogy(
        _theta / np.pi,
        _c0 * np.abs(1 - _w * (1 - np.cos(_theta))) ** _nu,
        color=viz.COLORS["reference"],
        linewidth=0.8,
        label="before × |S(θ)|^ν",
    )
    _ax2.text(
        0.75,
        0.97,
        "high: coarse grid\ncannot see these",
        ha="center",
        va="top",
        transform=_ax2.get_xaxis_transform(),
        fontsize=8,
        color=viz.TEXT_SECONDARY,
    )
    _ax2.set(
        xlabel="frequency θ / π",
        ylabel="|sine coefficient|",
        ylim=(max(1e-6, 0.3 * np.maximum(_c, 1e-16).min()), 30 * _c0.max()),
        title="the error mode by mode",
    )
    _ax2.legend(fontsize=8, loc="lower left")

    # the 2D curve first: from omega = 0.8 on both curves are 2 omega - 1,
    # and the dashed 1D curve on top keeps both visible there
    _ax3.plot(_omegas, _mu_2d, color=viz.COLORS["series_2"], label="damped Jacobi, 2D")
    _ax3.plot(
        _omegas,
        _mu_1d,
        "--",
        color=viz.COLORS["jacobi"],
        label="damped Jacobi, 1D",
    )
    _ax3.axhline(
        _mu_gs,
        color=viz.COLORS["guide"],
        linestyle=":",
        linewidth=1.2,
        label=f"Gauss–Seidel 1D: {_mu_gs:.3f}",
    )
    _ax3.plot(
        [_w],
        [_mu],
        "o",
        color=viz.COLORS["jacobi"],
        markersize=9,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _ax3.set(
        xlabel="ω",
        ylabel="smoothing factor μ",
        ylim=(0, 1.05),
        title="μ(ω) = max over high θ of |S(θ)|",
    )
    _ax3.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    if _nu == 0:
        _what = (
            "With ν = 0 nothing has happened yet: the random error has all "
            "frequencies in about equal measure. Move ν up."
        )
    else:
        _what = (
            f"After ν = {_nu} step{'' if _nu == 1 else 's'} with ω = {_w:.3f} "
            "every high-frequency coefficient (shaded) has been multiplied by at most "
            f"{_ratio[_high].max():.3g} (the bound is μ^ν = {_mu**_nu:.3g}), "
            f"the smoothest mode by {_ratio[0]:.4f}. "
        )
        if _ratio[_high].max() < 0.5:
            _what += (
                "The error on the grid is smooth now, and a smooth error is "
                "exactly what a grid with twice the mesh width represents well."
            )
        elif _ratio[_high].max() < 1:
            _worst = _theta[_high][np.argmax(_ratio[_high])] / np.pi
            if _worst > 0.75 and _ratio[_high].max() > 0.9:
                _what += (
                    "The modes near θ = π are hardly damped, so the error "
                    "stays rough: this ω is a poor smoother."
                )
            elif _worst > 0.75:
                _what += (
                    "The modes near θ = π are damped least, each multiplied "
                    f"by about |1 − 2ω| = {abs(1 - 2 * _w):.2f} per step: this ω "
                    "over-corrects them (S(π) < 0), so a smaller ω, down to "
                    "2/3, smooths better."
                )
            else:
                _what += (
                    "The slowest oscillatory modes are those near θ = π/2, "
                    f"each multiplied by {1 - _w:.2f} per step: this ω is "
                    "small, so a larger ω or more steps smooth better."
                )
        else:
            _what += (
                "The modes near θ = π grow: this ω over-relaxes them, and the "
                "sweep makes the error rougher instead of smoother."
            )
    viz.experiment(
        [em_omega, em_nu],
        _fig,
        mo.md(
            _what
            + rf"""

    The minimum of the 1D curve lies at $\omega = {_best_1d:.3f}$ with
    $\mu = {_mu_1d.min():.3f}$ (exactly $2/3$ and $1/3$ in theory): one
    sweep removes two thirds of every oscillatory mode. Plain Jacobi,
    $\omega = 1$, has $\mu = {mg.smoothing_factor(1.0):.0f}$: $S(\pi) = -1$,
    the zig-zag mode is not damped at all, which makes it a smoother only
    after damping. In 2D the optimum is $\omega = {_best_2d:.2f}$
    ($\mu = {_mu_2d.min():.2f}$), the value `multigrid_2d` uses. The low
    frequencies barely move for any $\omega$: no smoother fixes those, the
    coarse grid does.
    """
        ),
        readout=("smoothing factor μ", f"{_mu:.3f} at ω = {_w:.3f}"),
    )
    return


@app.cell
def _(mo):
    cgc_restriction = mo.ui.dropdown(
        options={"full weighting": "full_weighting", "injection": "injection"},
        value="full weighting",
        label="restriction",
    )
    cgc_nu = mo.ui.slider(
        0, 4, step=1, value=2, label="smoothing steps ν₁ = ν₂", show_value=True
    )
    mo.md(r"""
    ### 4.2.2 One coarse-grid correction, step by step

    The building block of every multigrid cycle, on the 1D model problem
    $-u'' = f$ with $N = 31$ fine and $15$ coarse points (the coarse points
    are every second fine point). With $f = 0$ the solution is $u^* = 0$, so
    the approximation $u$ *is* the error. One two-grid cycle
    (`two_grid_step_1d`) has six steps:

    1. smooth: $\nu_1$ damped Jacobi sweeps ($\omega = 2/3$);
    2. residual: $r = f - Au$ on the fine grid;
    3. restrict: $r_c = Rr$, by **full weighting**
       $(r_c)_j = \tfrac14(r_{2j-1} + 2r_{2j} + r_{2j+1})$ or by
       **injection** $(r_c)_j = r_{2j}$ (`restrict_1d`);
    4. solve the coarse error equation $A_c e_c = r_c$ with $A_c$ the same
       stencil for mesh width $2h$ (exactly here; recursively in a cycle);
    5. interpolate and correct: $u \leftarrow u + Pe_c$, with $P$ linear
       interpolation (`prolong_1d`);
    6. smooth again: $\nu_2$ sweeps.

    Signs: the code solves $A_c e_c = r_c$ and *adds* $Pe_c$, so $e_c$
    approximates $u^* - u$. With the error defined as $e = u - u^*$ one
    solves $A_c e_c = -r_c$ and subtracts instead: the same vector with both
    signs flipped.
    """)
    return cgc_nu, cgc_restriction


@app.cell(hide_code=True)
def _(cgc_nu, cgc_restriction, mg, mo, np, plt, viz):
    _N = 31
    _nu, _kind = int(cgc_nu.value), cgc_restriction.value
    _x = np.arange(1, _N + 1) / (_N + 1)
    _xc = _x[1::2]
    _zero = np.zeros(_N)
    _e0 = np.sin(2 * np.pi * _x) + 0.4 * np.random.default_rng(6).standard_normal(_N)
    _st = mg.two_grid_step_1d(_e0, _zero, _nu, _nu, restriction=_kind)
    # factor by which the coarse correction alone changes the error norm
    _cgc = {
        _k: float(np.linalg.norm(_s.corrected) / np.linalg.norm(_s.smoothed))
        for _k in ("full_weighting", "injection")
        for _s in [mg.two_grid_step_1d(_e0, _zero, _nu, _nu, restriction=_k)]
    }

    def _tg_matrix(kind, n=_N):
        # the two-grid iteration matrix, column by column
        return np.column_stack(
            [
                mg.two_grid_step_1d(
                    _col, np.zeros(n), _nu, _nu, restriction=kind
                ).result
                for _col in np.eye(n)
            ]
        )

    _G = {_k: _tg_matrix(_k) for _k in ("full_weighting", "injection")}
    _rho = {_k: float(np.max(np.abs(np.linalg.eigvals(_g)))) for _k, _g in _G.items()}
    _gnorm = {_k: float(np.linalg.norm(_g, 2)) for _k, _g in _G.items()}
    _gnorm63 = float(np.linalg.norm(_tg_matrix("injection", 63), 2))
    # R A P for the rediscretised A_c: equal to A_c (full weighting), 2 A_c (injection)
    _h, _m = 1 / (_N + 1), (_N - 1) // 2
    _A = (2 * np.eye(_N) - np.eye(_N, k=1) - np.eye(_N, k=-1)) / _h**2
    _Ac = (2 * np.eye(_m) - np.eye(_m, k=1) - np.eye(_m, k=-1)) / (2 * _h) ** 2
    _P = np.column_stack([mg.prolong_1d(_col) for _col in np.eye(_m)])
    _RAP = np.column_stack([mg.restrict_1d(_A @ _p, "injection") for _p in _P.T])
    _rap_ratio = float(np.round(np.max(np.abs(_RAP)) / np.max(np.abs(_Ac)), 6))
    _lfa = mg.two_grid_factor(2 / 3, nu1=_nu, nu2=_nu)
    _norm = {
        "start": np.linalg.norm(_e0),
        "smoothed": np.linalg.norm(_st.smoothed),
        "corrected": np.linalg.norm(_st.corrected),
        "result": np.linalg.norm(_st.result),
    }

    _fig, _axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    _a = _axes.ravel()
    _a[0].plot(_x, _e0, color=viz.COLORS["faint"], label="start")
    _a[0].plot(_x, _st.smoothed, color=viz.COLORS["jacobi"], label=f"after ν₁ = {_nu}")
    _a[0].set_title("1. smooth: the error u")
    _a[1].plot(_x, _st.residual, color=viz.COLORS["residual"])
    _a[1].set_title("2. residual r = f − Au")
    _a[2].plot(_x, _st.residual, color=viz.COLORS["faint"], label="r (fine)")
    _a[2].plot(
        _xc, _st.coarse_residual, "o-", color=viz.COLORS["series_2"], markersize=4,
        label="r_c (coarse)",
    )  # fmt: skip
    _a[2].set_title("3. restrict to the coarse grid")
    _a[3].plot(_xc, _st.coarse_error, "o-", color=viz.COLORS["series_4"], markersize=4)
    _a[3].set_title("4. solve A_c e_c = r_c")
    _a[4].plot(
        _x, -_st.smoothed, "--", color=viz.COLORS["reference"], linewidth=1,
        label="ideal: −u",
    )  # fmt: skip
    _a[4].plot(_x, _st.correction, color=viz.COLORS["series_4"], label="P e_c")
    _a[4].set_title("5. interpolate the correction")
    _a[5].plot(_x, _st.corrected, color=viz.COLORS["series_3"], label="u + P e_c")
    _a[5].plot(_x, _st.result, color=viz.COLORS["cg"], label=f"after ν₂ = {_nu}")
    _a[5].set_title("6. correct, smooth again")
    for _ax in _a:
        _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
        if _ax.get_legend_handles_labels()[0]:
            _ax.legend(fontsize=7, loc="best")
    for _ax in _axes[1]:
        _ax.set_xlabel("x")
    _fig.tight_layout()

    _name = "full weighting" if _kind == "full_weighting" else "injection"
    _other = "injection" if _kind == "full_weighting" else "full_weighting"
    _other_name = "injection" if _kind == "full_weighting" else "full weighting"
    _nu0 = (
        f"Without smoothing the two-grid factor is {_rho[_kind]:.3f}: the "
        "coarse correction alone cannot reduce the rough part of the error. "
        if _nu == 0
        else ""
    )
    _transient = (
        "With injection a small factor meets a huge norm: transient growth, "
        "the error can grow a lot before the factor takes over. "
        if _rho["injection"] < 0.9 and _gnorm["injection"] > 1
        else ""
    )
    if _kind == "full_weighting":
        _story = r"""In a cycle the smoother removes the rough part of the
        error, the coarse grid the smooth part: panel 5 shows $Pe_c$ on top
        of $-u$ wherever $u$ is smooth."""
    else:
        _grow = (
            f"makes the error {_cgc['injection']:.3g} times *larger*"
            if _cgc["injection"] > 1
            else f"shrinks the error only by the factor {_cgc['injection']:.3g}"
        )
        _story = rf"""Here the coarse correction {_grow} (full weighting:
        factor {_cgc["full_weighting"]:.3g}). Whatever rough part remains has a
        residual of order $1/h^2$; injection passes it to the
        coarse grid unfiltered, where it is aliased onto a smooth mode, and
        the coarse solve turns it into a large smooth correction that the
        last sweeps cannot remove (compare $Pe_c$ with $-u$ in panel 5). The
        more sweeps, the less rough error is left to be blown up. In matrix
        terms, injection with the
        rediscretised $A_c$ gives $R_{{\mathrm{{inj}}}} A P =
        {_rap_ratio:g}\,A_c$, while full weighting gives exactly $A_c$, the
        Galerkin product: a kinked or rough residual is overcorrected."""
    _note = rf"""
    The error norm goes from {_norm["start"]:.3f} to {_norm["smoothed"]:.3f}
    after the smoothing sweeps, to {_norm["corrected"]:.3g} after the coarse
    correction and to {_norm["result"]:.3g} after the last sweeps.
    {_nu0}{_story}

    Repeated, the cycle multiplies the error by a fixed matrix $G$. Its
    spectral radius, the two-grid factor, is {_rho[_kind]:.3f} with
    {_name} and {_rho[_other]:.3f} with {_other_name} (local Fourier
    analysis predicts {_lfa:.3f} for full weighting, for any $N$). The
    factor only describes the long run: the size of one step is
    $\Vert G\Vert_2$, which is {_gnorm["full_weighting"]:.3g} with full
    weighting but {_gnorm["injection"]:.3g} with injection, and
    {_gnorm63:.3g} for injection on $N = 63$ points, growing like $N^2$.
    {_transient}Full weighting, which averages the rough part of the
    residual away, is the standard choice for the residual.
    """
    viz.experiment(
        [cgc_restriction, cgc_nu],
        _fig,
        mo.md(_note),
        readout=("two-grid factor", f"{_rho[_kind]:.3f} ({_name})"),
    )
    return


@app.cell(hide_code=True)
def _(it, np):
    # SOR iteration counts over omega on a 16 x 16 grid, computed once:
    # coarse below omega = 1 (smooth, slow part), fine above (the optimum)
    sor_P = it.poisson_2d(16)
    sor_b = np.ones(sor_P.n)
    sor_omegas = np.concatenate([[0.25, 0.5, 0.75], np.arange(1.0, 1.951, 0.05)])
    sor_its = np.array(
        [
            it.sor(sor_P, sor_b, _w, tol=1e-6, maxiter=1500).iterations
            for _w in sor_omegas
        ]
    )
    _lo, _ = sor_P.eigenvalue_bounds()
    _rho_j = 1 - _lo / (4 / sor_P.h**2)
    sor_w_opt = 2 / (1 + np.sqrt(1 - _rho_j**2))
    return sor_P, sor_b, sor_its, sor_omegas, sor_w_opt


@app.cell
def _(mo):
    sor_omega = mo.ui.slider(
        0.05, 1.95, step=0.05, value=1.0, label="ω", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.3 SOR: one parameter, a sharp optimum

    Iterations to a relative residual of $10^{-6}$ on a $16 \times 16$ grid
    over $\omega$ (at most 1500). $\omega = 1$ is Gauss–Seidel, here in
    red-black ordering (`Poisson2D.sor_sweep`); on this matrix both
    orderings have the same $\rho_{GS} = \rho_J^2$ and the same optimal
    $\omega$, though not on every matrix (4.7 meets a case where the
    ordering matters).
    """),
            sor_omega,
        ]
    )
    return (sor_omega,)


@app.cell(hide_code=True)
def _(it, mo, plt, sor_P, sor_b, sor_its, sor_omega, sor_omegas, sor_w_opt, viz):
    _w = sor_omega.value
    _res = it.sor(sor_P, sor_b, _w, tol=1e-6, maxiter=1500)
    _gs = int(sor_its[sor_omegas == 1.0][0])

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.plot(sor_omegas, sor_its, "o-", color=viz.COLORS["sor"], markersize=4)
    _ax1.axvline(1.0, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax1.axvline(sor_w_opt, color=viz.COLORS["guide"], linestyle="--", linewidth=1)
    _ax1.text(
        1.0, 1450, " Gauss–Seidel", color=viz.TEXT_SECONDARY, fontsize=8, va="top"
    )
    _ax1.text(
        sor_w_opt,
        1300,
        f" ω_opt = {sor_w_opt:.3f}",
        color=viz.TEXT_SECONDARY,
        fontsize=8,
        va="top",
    )
    _ax1.plot(
        [_w],
        [_res.iterations],
        "o",
        color=viz.COLORS["sor"],
        markersize=10,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _ax1.set(xlabel="ω", ylabel="iterations", ylim=(0, 1550), title="iterations over ω")
    _ax2.semilogy(_res.residuals, color=viz.COLORS["sor"])
    _ax2.axhline(1e-6, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax2.set(
        xlabel="iteration",
        ylabel="relative residual",
        title=f"ω = {_w:.2f}: {_res.iterations} iterations",
    )
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    **What to notice:** the curve falls slowly up to about $\omega = 1.6$ and
    then has a sharp minimum of {sor_its.min()} sweeps near the theoretical
    $\omega_{{opt}} = {sor_w_opt:.3f}$, against {_gs} for Gauss–Seidel.
    Overshooting is cheaper than undershooting, but close to $\omega = 2$ the
    method slows down again and diverges at $\omega \ge 2$.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    quad_kappa = mo.ui.slider(
        steps=[1, 2, 3, 5, 10, 20, 50, 100],
        value=20,
        label="condition κ",
        show_value=True,
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.4 Steepest descent vs. CG on a 2D quadratic

    $f(x) = \tfrac12 x^T A x - b^T x$ with $A = R\,\operatorname{diag}(1, \kappa)\,R^T$
    (a $30°$ rotation $R$) and $b$ chosen so that the minimum is
    $(1, -1)$. The start is the worst case for steepest descent: its error
    has components $(\kappa, 1)$ in the eigenbasis of $A$.
    """),
            quad_kappa,
        ]
    )
    return (quad_kappa,)


@app.cell(hide_code=True)
def _(it, mo, np, plt, quad_kappa, viz):
    _k = float(quad_kappa.value)

    def _plural(count, noun):
        return f"{count} {noun}" + ("" if count == 1 else "s")

    _c, _s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    _R = np.array([[_c, -_s], [_s, _c]])
    _A = _R @ np.diag([1.0, _k]) @ _R.T
    _A = (_A + _A.T) / 2
    _x_star = np.array([1.0, -1.0])
    _b = _A @ _x_star
    # the worst start for steepest descent: error ~ (kappa, 1) in the
    # eigenbasis; every step then shrinks it by exactly (kappa-1)/(kappa+1)
    _x0 = _x_star + 8.0 * (_k * _R[:, 0] + _R[:, 1]) / np.hypot(_k, 1.0)
    _sd = it.steepest_descent(
        _A, _b, x0=_x0, tol=1e-8, maxiter=2000, keep_iterates=True
    )
    _cg = it.cg(_A, _b, x0=_x0, tol=1e-8, keep_iterates=True)
    # zoom to the paths so that the zig-zag stays visible for large kappa
    _pts = np.vstack([_sd.iterates, _cg.iterates])
    _span = max(np.ptp(_pts[:, 0]), np.ptp(_pts[:, 1])) / 2 * 1.15
    _mid = (_pts.max(axis=0) + _pts.min(axis=0)) / 2

    _X, _Y = np.meshgrid(
        np.linspace(_mid[0] - _span, _mid[0] + _span, 200),
        np.linspace(_mid[1] - _span, _mid[1] + _span, 200),
    )
    _DX, _DY = _X - _x_star[0], _Y - _x_star[1]
    _F = 0.5 * (_A[0, 0] * _DX**2 + 2 * _A[0, 1] * _DX * _DY + _A[1, 1] * _DY**2)
    _fig, _ax = plt.subplots(figsize=(5.6, 5))
    _ax.contour(
        _X,
        _Y,
        _F,
        levels=np.geomspace(0.05, _F.max(), 14),
        colors=viz.COLORS["guide"],
        linewidths=0.6,
    )
    _ax.plot(
        *_sd.iterates.T,
        "o-",
        color=viz.COLORS["steepest_descent"],
        markersize=3,
        linewidth=1,
        label=f"steepest descent ({_plural(_sd.iterations, 'step')})",
    )
    _ax.plot(
        *_cg.iterates.T,
        "o-",
        color=viz.COLORS["cg"],
        markersize=5,
        linewidth=2,
        label=f"CG ({_plural(_cg.iterations, 'step')})",
    )
    _ax.set(
        xlim=(_mid[0] - _span, _mid[0] + _span),
        ylim=(_mid[1] - _span, _mid[1] + _span),
        aspect="equal",
        xlabel="x₁",
        ylabel="x₂",
        title=f"κ = {_k:g}",
    )
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _main = mo.hstack(
        [
            _fig,
            mo.md(rf"""
    **What to notice:** steepest descent always moves perpendicular to the
    contour line through its current point and then exactly to the lowest
    point on that line, so consecutive steps are at right angles. In a long,
    narrow valley (large κ) that means a zig-zag of many short steps. CG
    reaches the minimum in {_plural(_cg.iterations, "step")}: one per
    distinct eigenvalue of $A$, so 2 for every κ > 1 (its second direction
    is $A$-conjugate to the first and points straight at the centre) and 1
    for κ = 1, where the contours are circles.

    With κ = {_k:g}, steepest descent needs {_plural(_sd.iterations, "step")};
    its rate $(\kappa - 1)/(\kappa + 1) = {(_k - 1) / (_k + 1):.3f}$ per step.
    """),
        ],
        widths=[1.1, 1],
        align="center",
    )

    # Gauss-Seidel = exact line searches along e_1, e_2, e_1, ...
    _gs = it.gauss_seidel(_A, _b, x0=_x0, tol=1e-8, maxiter=5000, keep_iterates=True)
    _stairs = [_gs.iterates[0]]
    for _old, _new in zip(_gs.iterates[:-1], _gs.iterates[1:], strict=True):
        _stairs += [np.array([_new[0], _old[1]]), _new]
    _stairs = np.array(_stairs)
    if _k == 1:
        _gs_vs_sd = (
            "With κ = 1 the contours are circles: every direction through the "
            "start points at the centre, and Gauss–Seidel needs "
            f"{_plural(_gs.iterations, 'sweep')}, steepest descent "
            f"{_plural(_sd.iterations, 'step')}."
        )
    else:
        _gs_vs_sd = (
            f"Here it needs {_plural(_gs.iterations, 'sweep')} against "
            f"{_plural(_sd.iterations, 'steepest descent step')}; the axes are "
            "not adapted to the valley either."
        )
    _fig2, _ax2 = plt.subplots(figsize=(4.6, 4.2))
    _ax2.contour(
        _X, _Y, _F, levels=np.geomspace(0.05, _F.max(), 14), colors=viz.COLORS["guide"],
        linewidths=0.6,
    )  # fmt: skip
    _ax2.plot(
        *_stairs.T, "-", color=viz.COLORS["gauss_seidel"], linewidth=1,
        label=f"Gauss–Seidel ({_plural(_gs.iterations, 'sweep')})",
    )  # fmt: skip
    _ax2.plot(*_gs.iterates.T, "o", color=viz.COLORS["gauss_seidel"], markersize=3)
    _ax2.set(
        xlim=(_mid[0] - _span, _mid[0] + _span),
        ylim=(_mid[1] - _span, _mid[1] + _span),
        aspect="equal",
        xlabel="x₁",
        ylabel="x₂",
        title=f"coordinate directions, κ = {_k:g}",
    )
    _ax2.legend(fontsize=8, loc="lower right")
    _fig2.tight_layout()
    _coord = mo.accordion(
        {
            "Relaxation is minimisation along coordinates": mo.hstack(
                [
                    _fig2,
                    mo.md(rf"""
    Search along the unit vector $e_i$ instead of the residual: the exact
    line search $x \leftarrow x + \alpha e_i$ has
    $\alpha = e_i^T r / e_i^T A e_i = r_i / a_{{ii}}$, which is exactly the
    Gauss–Seidel update of component $i$. One sweep through
    $e_1, \dots, e_n$ is one Gauss–Seidel step, so Gauss–Seidel minimises
    $f$ too, along the axes: every leg of the staircase ends at the lowest
    point of its horizontal or vertical line. {_gs_vs_sd}
    """),
                ],
                widths=[1, 1],
                align="center",
            )
        }
    )
    mo.vstack([_main, _coord])
    return


@app.cell(hide_code=True)
def _(mo, np, plot_errors, plt, rt, viz, zero_legend_entry):
    def _f(x):
        return x**3 - 2 * x - 5

    def _df(x):
        return 3 * x**2 - 2

    _root = rt.newton(_f, _df, 2.0, tol=1e-15).x
    _runs = {
        "bisection": rt.bisection(_f, 2.0, 3.0, tol=1e-15),
        "secant": rt.secant(_f, 3.0, 2.5),
        "newton_root": rt.newton(_f, _df, 3.0),
    }
    _labels = {"bisection": "bisection", "secant": "secant", "newton_root": "Newton"}
    _orders = {}
    _zeros = False
    _fig, _ax = plt.subplots(figsize=(7, 4.2))
    for _key, _res in _runs.items():
        _e = np.abs(_res.iterates - _root)
        if _key == "bisection":
            _label = "bisection (order 1 in the bound)"
        else:
            _orders[_key] = rt.estimated_order(_e[_e > 0])
            _label = f"{_labels[_key]} (order {_orders[_key]:.2f})"
        _zeros |= plot_errors(
            _ax, np.arange(len(_e)), _e, 1e-17, marker="o", markersize=4,
            color=viz.COLORS[_key], label=_label,
        )  # fmt: skip
    _k = np.arange(len(_runs["bisection"].iterates))
    _ax.semilogy(
        _k,
        1.0 / 2.0 ** (_k + 1),
        "--",
        color=viz.COLORS["reference"],
        linewidth=1,
        label="bisection bound (b - a) / 2^(k+1)",
    )
    if _zeros:
        zero_legend_entry(_ax)
    _ax.set(
        xlabel="iteration k",
        ylabel="|x_k - x*|",
        ylim=(2e-18, 3),
        title=r"$x^3 - 2x - 5 = 0$",
    )
    _ax.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 Three root finders, three orders

    $x^3 - 2x - 5 = 0$ has one real root $x^* \approx 2.0946$. Bisection
    starts on $[2, 3]$, the secant method from $3$ and $2.5$, Newton from
    $3$.
    """),
            _fig,
            mo.md(r"""
    **What to notice:** bisection gains one bit per step, but its errors
    jump around: only the *bound* halves reliably. The secant method gains a
    factor 1.618 in the exponent per step, Newton doubles the number of
    correct digits per step once it is close (on a log scale every drop is
    twice as large as the one before, so the curve falls off ever more
    steeply). Newton needs $f'$ and one more evaluation
    per step; per evaluation of $f$ the secant method is often the faster
    one.
    """),
            mo.md(rf"""
    | method | measured order | converges | evaluations per step |
    |---|---|---|---|
    | bisection | 1 (the bound halves) | globally (any sign change) | 1 of $f$ |
    | secant | {_orders["secant"]:.2f} | locally | 1 of $f$ |
    | Newton | {_orders["newton_root"]:.2f} | locally | 1 of $f$, 1 of $f'$ |

    A simple root is well conditioned here. Roots of polynomials in
    general are not: near a multiple or clustered root a tiny change of the
    coefficients moves the roots a lot (Chapter 1 shows this for the
    roots of a characteristic polynomial), which is why eigenvalues are
    never computed that way (Chapter 7).
    """),
            mo.accordion(
                {
                    "Tangent, secant, and what a derivative costs": mo.md(
                        r"""
    Newton linearises: it keeps only the first two terms of
    $f(x_k + s) \approx f(x_k) + f'(x_k)\,s$ and solves this linear model
    for the step $s = -f(x_k)/f'(x_k)$; geometrically it slides down the
    tangent at $x_k$ to the axis. The secant method uses the line through
    the last two points of the graph instead,
    $x_{k+1} = x_k - f(x_k)\,\frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}$;
    only $f(x_k)$ is new in each step.
    """
                        + rf"""
    If $f'$ costs as much as $f$, one Newton step costs as much as two
    secant steps. Two secant steps raise the error to the power
    {_orders["secant"] ** 2:.2f} (the measured order
    {_orders["secant"]:.2f}, squared), one Newton step to the power
    {_orders["newton_root"]:.2f}. Per evaluation the secant method is
    ahead, order {_orders["secant"]:.2f} against Newton's
    {np.sqrt(_orders["newton_root"]):.2f}; Newton pays off when $f'$ comes
    almost for free with $f$.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    fp_c = mo.ui.slider(0.05, 0.85, step=0.05, value=0.2, label="c", show_value=True)
    mo.md(r"""
    ### 4.5.1 Fixed points as cobwebs

    Fixed-point iteration $x_{k+1} = g(x_k)$ for $g(x) = x - c\,(x^2 - 2)$,
    whose fixed points are $\pm\sqrt2$ for every $c$; we look at
    $x^* = \sqrt2$ (the other one always repels). The **cobweb** draws
    each step: go up (or down) to the graph of $g$, then across to the
    diagonal $y = x$, which turns the output into the next input. The slope
    $g'(x^*) = 1 - 2\sqrt2\,c$ decides the local behaviour: a fixed point
    with $|g'(x^*)| < 1$ attracts the iterates that start close enough, and
    the error then shrinks by about $|g'(x^*)|$ per step; with
    $|g'(x^*)| > 1$ it repels them.

    **Banach's fixed-point theorem** gives a guarantee on a whole interval.
    If $g$ maps $[a, b]$ into itself *and* is a contraction there,
    $|g'(x)| \le L < 1$ for all $x \in [a, b]$, then $g$ has exactly one
    fixed point in $[a, b]$, the iteration converges to it from every
    $x_0 \in [a, b]$, and $|x_k - x^*| \le \frac{L^k}{1 - L}|x_1 - x_0|$.
    Both conditions are needed: a contraction can push the iterates out of
    the interval. `contraction_check` tests both on a grid; below it checks
    $[1, 2]$. Newton's method is a fixed-point iteration as well, with
    $g(x) = x - f(x)/f'(x)$, whose fixed points are exactly the roots of $f$.
    """)
    return (fp_c,)


@app.cell(hide_code=True)
def _(fp_c, mo, np, plot_errors, plt, rt, viz, zero_legend_entry):
    _c = float(fp_c.value)

    def _g(x):
        return x - _c * (x * x - 2)

    _root = np.sqrt(2.0)
    _slope = 1 - 2 * np.sqrt(2.0) * _c
    _res = rt.fixed_point(_g, 0.5, tol=1e-14, maxiter=80)
    _chk = rt.contraction_check(_g, 1.0, 2.0, dg=lambda x: 1 - 2 * _c * x)
    _banach = (
        "applies there: convergence from every start in [1, 2] is guaranteed"
        if _chk.contraction
        else "gives no guarantee on [1, 2]"
    )
    _xs = _res.iterates
    _xs = _xs[: np.argmax(np.abs(_xs) > 4) or len(_xs)]  # clip a divergent run
    _err = np.abs(_xs - _root)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1, 1.1])
    _t = np.linspace(0, 3, 300)
    _ax1.plot(_t, _t, color=viz.COLORS["guide"], linewidth=1)
    _ax1.plot(_t, _g(_t), color=viz.COLORS["series_2"], label="g(x)")
    _web_x, _web_y = [_xs[0]], [0.0]
    for _a, _b in zip(_xs[:-1], _xs[1:], strict=True):
        _web_x += [_a, _b]
        _web_y += [_b, _b]
    _ax1.plot(
        _web_x[:61],
        _web_y[:61],
        color=viz.COLORS["series_1"],
        linewidth=1,
        label="cobweb",
    )
    _ax1.plot([_root], [_root], "o", color=viz.TEXT, markersize=5, zorder=5)
    _ax1.set(
        xlim=(0, 3),
        ylim=(0, 3),
        aspect="equal",
        xlabel="x",
        ylabel="g(x)",
        title=f"g'(x*) = {_slope:+.3f}",
    )
    _ax1.legend(fontsize=8, loc="upper left")
    _k = np.arange(len(_err))
    _zeros = plot_errors(
        _ax2, _k, _err, 1e-16, marker="o", markersize=3,
        color=viz.COLORS["series_1"], label="|x_k − √2|",
    )  # fmt: skip
    if 0 < abs(_slope) < 1:
        _ax2.semilogy(
            _k,
            _err[0] * abs(_slope) ** _k,
            "--",
            color=viz.COLORS["guide"],
            linewidth=1,
            label=f"|g'(x*)|^k = {abs(_slope):.3f}^k",
        )
    if _zeros:
        zero_legend_entry(_ax2)
    _ax2.set(xlabel="step k", ylabel="error", ylim=(2e-17, 1e2), title="error")
    _ax2.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    if _res.converged:
        _status = f"converged in {len(_res.iterates) - 1} steps"
    elif (
        abs(_res.iterates[-1] - _res.iterates[-3]) < 1e-2
        and abs(_res.iterates[-1] - _res.iterates[-2]) > 0.1
    ):
        _status = "no convergence: a 2-cycle"
    elif np.isfinite(_res.iterates[-1]) and abs(_res.iterates[-1]) < 4:
        # still moving by more than the step tolerance after 80 steps: say
        # how close it got, which may well be close
        _status = f"stopped after 80 steps, error {abs(_res.iterates[-1] - _root):.0e}"
    else:
        _status = "diverged"
    if abs(_slope) < 1e-12:
        _shape = (
            r"$g'(x^*) = 0$: the graph of $g$ is flat at the fixed point and "
            "the error is squared in every step, the convergence is quadratic. "
            r"Newton's $g = x - f/f'$ has $g'(x^*) = 0$ for every $f$ at a "
            "simple root."
        )
    elif abs(_slope) < 0.05:
        _shape = (
            rf"$|g'(x^*)| \approx {abs(_slope):.3f}$: very fast, but still "
            "linear, every step multiplies the error by about that factor. "
            r"Only the exact value $c = 1/(2\sqrt2) \approx "
            f"{1 / (2 * np.sqrt(2)):.4f}$ makes $g'(x^*) = 0$ and the "
            "convergence quadratic, which Newton's $g = x - f/f'$ achieves for "
            "every $f$ at a simple root."
        )
    elif _slope > 0:
        _shape = (
            r"$0 < g'(x^*) < 1$: the cobweb is a **staircase** that approaches "
            "$x^*$ from one side."
        )
    elif _slope > -1:
        _shape = (
            r"$-1 < g'(x^*) < 0$: the cobweb is a **spiral**, the iterates "
            "jump around $x^*$ and the error alternates in sign."
        )
    else:
        _shape = (
            r"$g'(x^*) < -1$: the spiral winds outwards, $x^*$ repels the "
            "iterates although it is still a fixed point. They do not escape "
            r"to infinity either: they settle on a **2-cycle**, $g(g(x)) = x$, "
            "drawn as a rectangle that the cobweb runs around."
        )
    viz.experiment(
        [fp_c],
        _fig,
        mo.md(
            _shape
            + (
                r" The dashed line has the slope $|g'(x^*)|^k$ that the "
                "theory predicts; once the iterates are close to $x^*$ the "
                "measured errors run parallel to it."
                if abs(_slope) < 1
                else ""
            )
            + rf""" On $[1, 2]$, $g$ takes values in
    $[{_chk.image[0]:.3f}, {_chk.image[1]:.3f}]$
    ({"inside" if _chk.self_map else "not inside"} the interval) and
    $L = \max |g'| = {_chk.lipschitz:.3f}$, so Banach's theorem
    {_banach}.
    Small $c$ means small
    steps and slow, monotone convergence; at $c = 1/(2\sqrt2) \approx
    {1 / (2 * np.sqrt(2)):.3f}$ the convergence is fastest, beyond
    $c = 1/\sqrt2 \approx {1 / np.sqrt(2):.3f}$ the fixed point is
    unstable and the iteration no longer converges to it.
    """
        ),
        readout=("from x₀ = 0.5", _status),
    )
    return


@app.cell
def _(mo):
    rf_problem = mo.ui.dropdown(
        options=["x³ − 2x − 5 on [2, 3]", "x¹⁰ − 1 on [0, 1.3]"],
        value="x¹⁰ − 1 on [0, 1.3]",
        label="f",
    )
    rf_steps = mo.ui.slider(
        1, 8, step=1, value=4, label="chords shown", show_value=True
    )
    mo.md(r"""
    ### 4.5.2 Regula falsi

    Regula falsi keeps bisection's bracket $[a, b]$ with a sign change but
    cuts it where the chord through $(a, f(a))$ and $(b, f(b))$ crosses
    zero, like the secant method. If $f$ is convex or concave on the
    bracket, the cut always lands on the same side of the root, so the other
    endpoint never moves and the method is only linear. Each chord below
    crosses the axis at the new point (dot) and ends above the far end of
    the bracket.
    """)
    return rf_problem, rf_steps


@app.cell(hide_code=True)
def _(mo, np, plot_errors, plt, rf_problem, rf_steps, rt, viz, zero_legend_entry):
    if rf_problem.value.startswith("x³"):

        def _f(x):
            return x**3 - 2 * x - 5

        def _df(x):
            return 3 * x**2 - 2

        _a, _b = 2.0, 3.0
        _root = rt.newton(_f, _df, 2.0, tol=1e-15).x
    else:

        def _f(x):
            return x**10 - 1

        def _df(x):
            return 10 * x**9

        _a, _b = 0.0, 1.3
        _root = 1.0
    _res = rt.regula_falsi(_f, _a, _b, variant="plain")
    _color = viz.COLORS["series_1"]

    def _chords(cs):
        """Segments (x_from, y_from, x_to, y_to) of the chords, from the iterates.

        Chord 1 joins (a, f(a)) and (b, f(b)). Every later chord starts at
        the newest point (c_k, f(c_k)), passes through (c_{k+1}, 0) and ends
        above the other end of the bracket, at the value stored for it.
        """
        _segs = [(_a, _f(_a), _b, _f(_b))]
        for _j in range(len(cs) - 1):
            _p, _q = cs[_j], cs[_j + 1]
            _opp = [
                _x for _x in [_a, _b, *cs[:_j]] if np.sign(_f(_x)) != np.sign(_f(_p))
            ]
            _other = _opp[-1]  # the newest point on the other side of the root
            _fp = _f(_p)
            _y_other = _fp * (_other - _q) / (_p - _q)
            _segs.append((_p, _fp, _other, _y_other))
        return _segs

    _k = int(rf_steps.value)
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), width_ratios=[1, 1.1])
    _t = np.linspace(_a, _b, 300)
    _ax.plot(_t, _f(_t), color=viz.TEXT, linewidth=1.2)
    _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    for _j, (_x0, _y0, _x1, _y1) in enumerate(_chords(_res.iterates)[:_k]):
        _alpha = 0.35 + 0.65 * (_j + 1) / _k
        _ax.plot([_x0, _x1], [_y0, _y1], color=_color, linewidth=1, alpha=_alpha)
        _ax.plot(
            [_res.iterates[_j]], [0], "o", color=_color, markersize=4, alpha=_alpha
        )
    _ax.plot([_root], [0], "o", color=viz.TEXT, markersize=5, zorder=5)
    _ax.set(xlabel="x", ylabel="f(x)", title=f"first {_k} chords")
    _e = np.abs(_res.iterates - _root)
    _order = rt.estimated_order(_e[_e > 1e-14])
    _kb = np.arange(1, len(_e) + 1)  # c_k is the cut of step k
    _zeros = plot_errors(
        _ax2, _kb, _e, 1e-17, marker="o", markersize=3, color=_color,
        label=f"regula falsi: {len(_e)} steps, order {_order:.2f}",
    )  # fmt: skip
    _ax2.semilogy(
        _kb,
        (_b - _a) / 2.0**_kb,
        "--",
        color=viz.COLORS["reference"],
        linewidth=1,
        label="bisection bound (b − a) / 2^k",
    )
    if _zeros:
        zero_legend_entry(_ax2)
    _ax2.set(xlabel="step k", ylabel="|c_k − x*|", ylim=(2e-18, 10), title="error")
    _ax2.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    def _steps_below(res, level=1e-12):
        """Steps until the error stays below level (None if it never does)."""
        _err = np.abs(np.asarray(res.iterates) - _root)
        _above = np.flatnonzero(_err > level)
        if _err[-1] > level:
            return None
        return int(_above[-1]) + 2 if len(_above) else 1

    # the step test of regula_falsi is no error test: count the steps to a
    # true error of 1e-12 on longer runs, for both methods alike
    _long = rt.regula_falsi(_f, _a, _b, variant="plain", tol=1e-15)
    _n_rf = _steps_below(_long)
    _n_bis = _steps_below(rt.bisection(_f, _a, _b, tol=1e-13))
    # the linear factor: measured from the last error ratios above rounding
    # level, predicted from the end s of the bracket that never moves
    _el = np.abs(np.asarray(_long.iterates) - _root)
    _tail = _el[_el > 1e-13][-6:]
    _q = float(np.median(_tail[1:] / _tail[:-1]))
    _sides = {np.sign(_f(_c)) for _c in _long.iterates}
    _s = (
        {np.sign(_f(_a)): _b, np.sign(_f(_b)): _a}[_sides.pop()]  # never moved
        if len(_sides) == 1
        else None
    )
    _factor = (
        rf"""near the root each step multiplies the error by about
    $1 - f'(x^*)(s - x^*)/f(s) = {1 - _df(_root) * (_s - _root) / _f(_s):.2f}$
    for the end $s = {_s:g}$ that never moves (measured: {_q:.2f})"""
        if _s is not None
        else f"near the root each step multiplies the error by about {_q:.2f}"
    )
    _half = "smaller" if _q < 0.5 else "larger"
    if _n_rf is not None and _n_bis is not None:
        _count = (
            f"Its error is below $10^{{-12}}$ for good after {_n_rf} steps, "
            "the error of bisection (which ignores the values of $f$) after "
            f"{_n_bis}."
        )
        _readout = f"{_n_rf} / {_n_bis}"
    else:
        _count, _readout = "", "–"
    viz.experiment(
        [rf_problem, rf_steps],
        _fig,
        mo.md(rf"""
    Every chord swings around the same far endpoint (the bracket end that
    never moves), so the cuts creep towards the root from one side. Regula
    falsi stops after {len(_e)} steps, when two consecutive cuts differ by
    less than about $10^{{-12}}$; its error is then {_e[-1]:.0e}, measured
    order {_order:.2f}. {_count}

    A stuck end makes regula falsi linear too, with a factor that depends
    on $f$: {_factor}, {_half} than bisection's $1/2$. On $x^{{10}} - 1$,
    flat left of the root and steep at the stuck right end, the chords cut
    far short of the root and the factor is large.
    """),
        readout=("steps to error 1e-12: regula falsi / bisection", _readout),
    )
    return


@app.cell
def _(mo):
    nv_m = mo.ui.slider(
        2, 6, step=1, value=3, label="Shamanskii: new Jacobian every m steps",
        show_value=True,
    )  # fmt: skip
    mo.md(r"""
    ### 4.5.3 Newton for systems and its cheaper cousins

    For $F: \mathbb{R}^d \to \mathbb{R}^d$ Newton's step solves the linear
    system $J(x_k)\,s = -F(x_k)$ with the Jacobian $J$ (by LU, never by
    forming $J^{-1}$) and sets $x_{k+1} = x_k + s$. Every step costs a new
    Jacobian and an $O(d^3)$ factorisation. The cheaper variants keep the
    idea and save one of the two:

    - **chord method**: factorise $J(x_0)$ once and reuse the LU factors in
      every step, $O(d^2)$ per step, but only linear convergence;
    - **Shamanskii**: a new Jacobian every $m$ steps, the steps in between
      reuse its factors (`newton_system(..., jacobian_every=m)`);
    - **Broyden**: no Jacobian after the first. The secant information
      $y = F(x_{k+1}) - F(x_k)$ of the step $s$ updates the matrix by the
      smallest change with $B_{k+1}s = y$,
      $B_{k+1} = B_k + (y - B_k s)s^T/(s^T s)$. The Sherman–Morrison formula
      updates $B_k^{-1}$ directly, so a step costs $O(d^2)$
      (`broyden(..., inverse_update=True)`);
    - **inexact Newton**: solve $J s = -F$ only roughly with an iterative
      method such as GMRES, up to a relative residual $\eta$
      (`inexact_newton`); for large sparse systems this replaces the LU.

    The test problem is the intersection of the ellipse
    $x^2 + 4y^2 = 5$ with the cubic $y = x^3 - 1$, from $(1.5, 1.2)$.
    """)
    return (nv_m,)


@app.cell(hide_code=True)
def _(mo, np, nv_m, plot_errors, plt, rt, viz, zero_legend_entry):
    def _F(v):
        return np.array([v[0] ** 2 + 4 * v[1] ** 2 - 5, v[1] - v[0] ** 3 + 1])

    def _J(v):
        return np.array([[2 * v[0], 8 * v[1]], [-3 * v[0] ** 2, 1.0]])

    _m = int(nv_m.value)
    _x0 = np.array([1.5, 1.2])
    _root = rt.newton_system(_F, _J, _x0, tol=1e-15).x
    _runs = {
        "Newton": (
            rt.newton_system(_F, _J, _x0, tol=1e-14),
            lambda k: k,  # Jacobians used for the first k steps
            viz.COLORS["newton_root"],
        ),
        f"Shamanskii, m = {_m}": (
            rt.newton_system(_F, _J, _x0, tol=1e-14, jacobian_every=_m),
            lambda k: -(-k // _m),
            viz.COLORS["series_3"],
        ),
        "chord": (
            rt.newton_system(_F, _J, _x0, tol=1e-14, maxiter=200, jacobian_every=None),
            lambda k: np.minimum(k, 1),
            viz.COLORS["series_1"],
        ),
        "Broyden": (
            rt.broyden(_F, _x0, J0=_J(_x0), tol=1e-14, inverse_update=True),
            lambda k: np.minimum(k, 1),
            viz.COLORS["series_4"],
        ),
    }
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    _info = {}
    _zeros = False
    for _name, (_res, _jac, _color) in _runs.items():
        _e = np.linalg.norm(_res.iterates - _root, axis=1)
        _k = np.arange(len(_e))
        _style = {"marker": "o", "color": _color, "markersize": 3, "label": _name}
        _zeros |= plot_errors(_ax1, _k, _e, 1e-17, **_style)
        plot_errors(_ax2, _jac(_k), _e, 1e-17, **_style)
        _steps = int(np.argmax(_e < 1e-12)) if np.any(_e < 1e-12) else len(_e) - 1
        _info[_name] = (_steps, int(_jac(_steps)))
    if _zeros:
        zero_legend_entry(_ax1)
    _ax1.set(xlabel="step k", ylabel="error ‖x_k − x*‖", ylim=(2e-18, 3),
             title="error per step")  # fmt: skip
    _ax2.set(xlabel="Jacobians evaluated and factorised", title="error per Jacobian")
    _ax1.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    _sh = f"Shamanskii, m = {_m}"
    # Broyden: ratios e_{k+1} / e_k above the rounding floor
    _eb = np.linalg.norm(_runs["Broyden"][0].iterates - _root, axis=1)
    _ok = np.flatnonzero(_eb[1:] > 1e-13)
    _ratios = _eb[1:][_ok] / _eb[:-1][_ok]
    _order_n = rt.estimated_order(
        np.linalg.norm(_runs["Newton"][0].iterates - _root, axis=1)
    )
    viz.experiment(
        [nv_m],
        _fig,
        mo.md(rf"""
    To an error of $10^{{-12}}$: Newton needs {_info["Newton"][0]} steps and
    {_info["Newton"][1]} Jacobians (measured order {_order_n:.2f}), the
    Shamanskii method {_info[_sh][0]} steps but only {_info[_sh][1]}
    Jacobians, the chord method {_info["chord"][0]} steps with a single
    one: its error falls by a constant factor per step, a straight line on
    this scale. Broyden needs {_info["Broyden"][0]} steps and no Jacobian
    after the start; the ratio of consecutive errors $e_{{k+1}}/e_k$ lies
    between {_ratios[:4].min():.2f} and {_ratios[:4].max():.2f} in the first
    four steps but below {_ratios[-3:].max():.0e} in the last three: it
    collapses (superlinear convergence), though more slowly than Newton's
    squaring.
    Per Jacobian (right) the reusing methods
    win, which pays off when $d$ is large and a factorisation costs
    $O(d^3)$. On a $2 \times 2$ system an inexact inner solve brings
    nothing (GMRES is exact after two steps); its place is a large sparse
    system, where no LU is affordable at all.
    """),
        readout=(_sh, f"{_info[_sh][0]} steps, {_info[_sh][1]} Jacobians"),
    )
    return


@app.cell(hide_code=True)
def _(mo, np):
    # the first Broyden step on the 4.5.3 system: both forms of the update,
    # Sherman-Morrison against a fresh inverse, a difference-quotient Jacobian
    def _F(v):
        return np.array([v[0] ** 2 + 4 * v[1] ** 2 - 5, v[1] - v[0] ** 3 + 1])

    def _J(v):
        return np.array([[2 * v[0], 8 * v[1]], [-3 * v[0] ** 2, 1.0]])

    _x0 = np.array([1.5, 1.2])
    _B = _J(_x0)
    _s = np.linalg.solve(_B, -_F(_x0))
    _x1 = _x0 + _s
    _u = (_F(_x1) - _F(_x0) - _B @ _s) / (_s @ _s)
    _form_gap = np.max(np.abs(_u * (_s @ _s) - _F(_x1)))
    _Binv = np.linalg.inv(_B)
    _denom = 1 + _s @ _Binv @ _u
    _H1 = _Binv - np.outer(_Binv @ _u, _s @ _Binv) / _denom
    _B1inv = np.linalg.inv(_B + np.outer(_u, _s))
    _sm_gap = np.max(np.abs(_H1 - _B1inv)) / np.max(np.abs(_B1inv))
    _h = np.sqrt(np.finfo(float).eps)
    _Jd = np.column_stack([(_F(_x0 + _h * _ej) - _F(_x0)) / _h for _ej in np.eye(2)])
    _jd_err = np.max(np.abs(_Jd - _B)) / np.max(np.abs(_B))

    mo.accordion(
        {
            "Sherman–Morrison, Broyden's two forms, Jacobians by differences": mo.md(
                r"""
    A rank-one change $B + uv^T$ of an invertible $B$ is invertible exactly
    when $1 + v^T B^{-1}u \ne 0$, and then (Sherman–Morrison)
    $(B + uv^T)^{-1} = B^{-1} - \frac{B^{-1}u\,v^T B^{-1}}{1 + v^T B^{-1}u}$.
    With $B^{-1}$ known that costs two matrix-vector products and one outer
    product, $O(d^2)$ instead of a new $O(d^3)$ factorisation.
    """
                + rf"""
    Broyden's update is such a change, with $v = s$ and
    $u = (y - B_k s)/(s^T s)$. The step solved $B_k s = -F(x_k)$, so
    $y - B_k s = F(x_{{k+1}})$, and the update is often written
    $B_{{k+1}} = B_k + F(x_{{k+1}})\,s^T/(s^T s)$. In the first step on the
    system above the two forms agree up to {_form_gap:.0e}, and the
    Sherman–Morrison inverse matches a freshly computed $B_1^{{-1}}$ to a
    relative {_sm_gap:.0e}.

    Without a formula for $J$, its columns are difference quotients
    $(F(x + he_j) - F(x))/h$: $d$ extra evaluations of $F$ per Jacobian.
    With $h = \sqrt{{\varepsilon}}$ (Chapter 1's rule, used by Chapter 5's
    `numerical_jacobian`) the relative error at $x_0$ is {_jd_err:.0e},
    about half the digits. Newton then converges linearly near the root,
    but with a factor of that size.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(ip, it, mo, np, plt, viz):
    _x = np.linspace(-1, 1, 50)
    _y = np.sin(2 * np.pi * _x) + 0.1 * np.random.default_rng(6).standard_normal(50)
    _V = ip.vandermonde_matrix(_x, 5)
    _A = _V.T @ _V
    _A = (_A + _A.T) / 2
    _b = _V.T @ _y
    _ev = np.linalg.eigvalsh(_A)  # measuring only: the best parameters need them
    _lo, _hi = _ev[0], _ev[-1]
    _kappa = _hi / _lo
    _runs = {
        # momentum_descent without momentum is plain gradient descent
        "gradient_descent": (
            "gradient descent, best fixed rate",
            it.momentum_descent(_A, _b, 2 / (_lo + _hi), tol=1e-10, maxiter=3000),
        ),
        "cg": ("CG (no parameters)", it.cg(_A, _b, tol=1e-10)),
    }
    _fig, _ax = plt.subplots(figsize=(7, 4.2))
    for _key, (_label, _res) in _runs.items():
        _ax.semilogy(
            _res.residuals,
            "-",
            marker="o" if _key == "cg" else None,
            markersize=5,
            color=viz.COLORS[_key],
            label=f"{_label}: {_res.iterations} it."
            if _res.converged
            else f"{_label}: stopped at {_res.iterations} it. "
            f"(residual {_res.residuals[-1]:.0e})",
        )
    _k = np.arange(3001)
    _ax.semilogy(
        _k,
        ((_kappa - 1) / (_kappa + 1)) ** _k,
        ":",
        color=viz.COLORS["reference"],
        linewidth=1.2,
        label="(κ-1)/(κ+1) per step",
    )
    _q = (np.sqrt(_kappa) - 1) / (np.sqrt(_kappa) + 1)
    _ax.semilogy(
        _k,
        _q**_k,
        "--",
        color=viz.COLORS["reference"],
        linewidth=1.2,
        label="(√κ-1)/(√κ+1) per step, the rate of CG's error bound",
    )
    _floor = min(r.residuals.min() for _, r in _runs.values())
    _ax.set(
        xlabel="iteration",
        ylabel="relative residual",
        ylim=(min(1e-11, 0.2 * _floor), 3),
        xlim=(-30, 3000),
        title="Least squares fit of degree 5 as a quadratic minimisation",
    )
    _ax.legend(fontsize=8, loc="center right")
    _fig.tight_layout()

    _gd = _runs["gradient_descent"][1]
    _gd_end = (
        f"and needs {_gd.iterations} steps"
        if _gd.converged
        else f"and is still at a residual of {_gd.residuals[-1]:.0e} when it "
        f"stops at the limit of {_gd.iterations} steps"
    )
    _r_cg = _runs["cg"][1].residuals
    _up = np.flatnonzero(np.diff(_r_cg) > 0) + 1
    _cg_rise = (
        "Unlike the error, the residual of CG need not decrease: here it "
        f"rises at step {_up[0]}, from {_r_cg[_up[0] - 1]:.3f} to "
        f"{_r_cg[_up[0]]:.3f}. "
        if len(_up)
        else ""
    )

    # CG's orthogonality relations, and how rounding erodes them
    _Q, _ = np.linalg.qr(np.random.default_rng(6).standard_normal((40, 40)))
    _M = _Q @ np.diag(np.geomspace(1, 1e6, 40)) @ _Q.T
    _M = (_M + _M.T) / 2
    _cg40 = it.cg(_M, np.ones(40), tol=1e-10, keep_directions=True)
    _R, _P = _cg40.residual_vectors[:-1], _cg40.directions
    _Rn = _R / np.linalg.norm(_R, axis=1)[:, None]
    _Pn = _P / np.sqrt(np.einsum("ij,jk,ik->i", _P, _M, _P))[:, None]
    _maps = (
        (np.abs(_Rn @ _Rn.T), r"$|r_i^T r_j|$ (normalised)"),
        (np.abs(_Pn @ _M @ _Pn.T), r"$|p_i^T A p_j|$ (normalised)"),
    )
    _fig_o, _axes_o = plt.subplots(1, 2, figsize=(10, 4.2))
    for _axo, (_G, _title) in zip(_axes_o, _maps, strict=True):
        _off = np.where(np.eye(len(_G), dtype=bool), np.nan, _G)
        _im = _axo.imshow(
            np.log10(np.maximum(_off, 1e-17)), cmap="viridis", vmin=-16, vmax=0
        )
        _axo.set(xlabel="step j", ylabel="step i", title=_title)
        _axo.grid(False)
    _fig_o.colorbar(_im, ax=_axes_o, label="log₁₀", shrink=0.85)
    _off_r = np.abs(_Rn @ _Rn.T - np.eye(len(_Rn)))
    _ortho = mo.accordion(
        {
            "CG's orthogonality, and how rounding erodes it": mo.vstack(
                [
                    mo.md(rf"""
    In exact arithmetic CG's residuals are mutually orthogonal,
    $r_i^T r_j = 0$, each residual is orthogonal to all earlier directions,
    and the directions are $A$-conjugate, $p_i^T A p_j = 0$ for $i \ne j$
    (`cg(..., keep_directions=True)` keeps them). That is why it would end
    after $n$ steps. On a $40 \times 40$ SPD matrix with $\kappa = 10^6$
    the first five residuals are orthogonal up to
    {np.max(_off_r[:5, :5]):.0e}, but rounding errors accumulate: among all
    pairs the worst is {np.max(_off_r):.2f}, and CG needs
    {_cg40.iterations} steps instead of 40 to reach $10^{{-10}}$. In the
    maps the dark band along the diagonal is the orthogonality between
    neighbouring steps, which CG keeps; the bright rest shows that the
    orthogonality to steps further back is lost. So CG is used as an
    iterative method with a
    tolerance, not as a direct method that stops after $n$ steps.
    """),
                    _fig_o,
                ]
            )
        }
    )

    mo.vstack(
        [
            mo.md(r"""
    ### 4.6 ★ Gradient descent ↔ CG

    Fitting a polynomial of degree 5 to 50 noisy points by least squares
    (Chapter 2) means minimising $\|Vc - y\|^2$, the quadratic
    $f(c) = \tfrac12 c^T A c - b^T c$ with $A = V^TV$, $b = V^Ty$. This is
    the setting of machine learning: gradient descent with a fixed learning
    rate and CG, both on the same problem.

    It is also the simplest neural network: a single linear neuron with
    the inputs $1, t, \dots, t^5$ and the weights $c_0, \dots, c_5$ outputs
    $\sum_i c_i t^i$. Training it on the 50 samples with a squared loss is
    this minimisation, and the training loop is the gradient-descent curve
    below.
    """),
            _fig,
            mo.md(rf"""
    Here $\kappa = \operatorname{{cond}}(A) = {_kappa:.0f}$ (on $[0, 1]$
    instead of $[-1, 1]$ the monomial basis would give $10^7$, see Chapter 2).

    **What to notice:** the condition number sets the speed of gradient
    descent. With the best possible fixed step it follows $(\kappa -
    1)/(\kappa + 1)$ {_gd_end}. CG needs no parameters. The dashed line
    shows the rate in its error bound,
    $\|e_k\|_A \le 2\left(\frac{{\sqrt\kappa - 1}}{{\sqrt\kappa + 1}}\right)^k
    \|e_0\|_A$. It bounds the error in the energy norm; for the relative
    residual plotted here it only gives $\|r_k\|/\|r_0\| \le 2\sqrt\kappa
    \left(\frac{{\sqrt\kappa - 1}}{{\sqrt\kappa + 1}}\right)^k$, with
    $2\sqrt\kappa = {2 * np.sqrt(_kappa):.0f}$. {_cg_rise}Overall CG does far
    better than the bound and finishes after {_runs["cg"][1].iterations}
    steps: the matrix is only $6 \times 6$, and in exact arithmetic CG ends
    after at most $n = 6$ steps (rounding adds a few). Steepest descent,
    finally, is gradient descent with an exact line search instead of a
    fixed learning rate.
    """),
            _ortho,
        ]
    )
    return


@app.cell(hide_code=True)
def _(it, np):
    # iteration counts, computed once (tol 1e-6 as in 4.2)
    pcg_Ns = np.array([8, 16, 32, 64])
    pcg_its = {"cg": [], "sgs": [], "ssor": []}
    for _N in pcg_Ns:
        _P = it.poisson_2d(int(_N))
        _b = np.ones(_P.n)
        pcg_its["cg"].append(it.cg(_P, _b, tol=1e-6).iterations)
        pcg_its["sgs"].append(
            it.pcg(_P, _b, it.ssor_preconditioner(_P, 1.0), tol=1e-6).iterations
        )
        pcg_its["ssor"].append(
            it.pcg(_P, _b, it.ssor_preconditioner(_P), tol=1e-6).iterations
        )
    pcg_its = {_k: np.array(_v) for _k, _v in pcg_its.items()}

    # iterations over omega on a 32 x 32 grid
    pcg_P = it.poisson_2d(32)
    pcg_b = np.ones(pcg_P.n)
    # coarse where the curve is smooth, fine around the optimum
    pcg_omegas = np.round(np.r_[0.5:1.5:0.1, 1.5:1.951:0.05], 2)
    pcg_omega_its = np.array(
        [
            it.pcg(pcg_P, pcg_b, it.ssor_preconditioner(pcg_P, _w), tol=1e-6).iterations
            for _w in pcg_omegas
        ]
    )
    pcg_w_opt = 2 / (1 + np.sin(np.pi * pcg_P.h))
    return pcg_Ns, pcg_P, pcg_b, pcg_its, pcg_omega_its, pcg_omegas, pcg_w_opt


@app.cell
def _(mo):
    pcg_omega = mo.ui.slider(
        0.5, 1.95, step=0.05, value=1.0, label="SSOR ω", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.7 Preconditioned CG: change the matrix, not the method

    CG needs about $\sqrt{\kappa}$ iterations, and $\kappa(A) = O(h^{-2})$
    for the Poisson matrix. A **preconditioner** $M \approx A$ that is SPD
    and cheap to invert lets CG work on $M^{-1}A$ instead. The code is CG
    plus one line per step, $z = M^{-1} r$ (`pcg` in
    `numprog.part1.ch06_iterative_methods.iterative`).

    The preconditioner here is **SSOR**: one SOR sweep on $Az = r$ from
    $z = 0$, then one sweep in reverse order, so that $M$ is symmetric.
    Lexicographic Gauss–Seidel looks sequential, but point $(i, j)$ only
    waits for $(i-1, j)$ and $(i, j-1)$: all points on an anti-diagonal
    $i + j = k$ are independent, so each sweep is $2N - 1$ vectorised
    steps (a *wavefront*). $\omega = 1$ is symmetric Gauss–Seidel.
    """),
            pcg_omega,
        ]
    )
    return (pcg_omega,)


@app.cell(hide_code=True)
def _(
    it,
    mo,
    np,
    pcg_Ns,
    pcg_P,
    pcg_b,
    pcg_its,
    pcg_omega,
    pcg_omega_its,
    pcg_omegas,
    pcg_w_opt,
    plt,
    viz,
):
    _w = pcg_omega.value
    _run = it.pcg(pcg_P, pcg_b, it.ssor_preconditioner(pcg_P, _w), tol=1e-6)
    _plain = it.cg(pcg_P, pcg_b, tol=1e-6)
    _slope = {_k: viz.empirical_order(pcg_Ns[1:], _v[1:]) for _k, _v in pcg_its.items()}
    _labels = {
        "cg": "CG",
        "sgs": "PCG, symmetric Gauss–Seidel (ω = 1)",
        "ssor": "PCG, SSOR with ω = 2 / (1 + sin πh)",
    }
    _colors = {
        "cg": viz.COLORS["cg"],
        "sgs": viz.COLORS["pcg_sgs"],
        "ssor": viz.COLORS["pcg_ssor"],
    }

    _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for _k, _v in pcg_its.items():
        _axes[0].loglog(
            pcg_Ns,
            _v,
            "o-",
            color=_colors[_k],
            label=f"{_labels[_k]} (slope {_slope[_k]:.2f})",
        )
    viz.loglog_reference(_axes[0], [8, 64], 1, (8, pcg_its["cg"][0] * 0.6), "slope 1")
    viz.loglog_reference(
        _axes[0], [8, 64], 0.5, (8, pcg_its["ssor"][0] * 0.6), "slope 1/2"
    ).set_linestyle(":")
    _axes[0].set(
        xlabel="grid size N",
        ylabel="iterations to 1e-6",
        title="Iterations vs. grid size",
    )
    _axes[0].set_xticks(pcg_Ns, [str(_N) for _N in pcg_Ns])
    _axes[0].minorticks_off()
    _axes[0].legend(fontsize=7, loc="upper left")

    _axes[1].plot(pcg_omegas, pcg_omega_its, "o-", color=_colors["ssor"], markersize=4)
    _axes[1].axvline(
        pcg_w_opt,
        color=viz.COLORS["reference"],
        linestyle="--",
        linewidth=1.2,
        label=f"2 / (1 + sin πh) = {pcg_w_opt:.3f}",
    )
    _axes[1].axhline(
        _plain.iterations, color=_colors["cg"], linewidth=1.2, label="plain CG"
    )
    _axes[1].plot(
        [_w],
        [_run.iterations],
        "o",
        color=_colors["ssor"],
        markersize=10,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _axes[1].set(
        xlabel="ω", ylabel="iterations", ylim=(0, None), title="SSOR-PCG over ω, N = 32"
    )
    _axes[1].legend(fontsize=7, loc="lower left")

    _axes[2].semilogy(_plain.residuals, color=_colors["cg"], label="CG")
    _axes[2].semilogy(
        _run.residuals, color=_colors["ssor"], label=f"SSOR-PCG, ω = {_w:.2f}"
    )
    _axes[2].set(
        xlabel="iteration", ylabel="relative residual", title="Residual history, N = 32"
    )
    _axes[2].legend(fontsize=8)
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    At $N = 32$ and ω = {_w:.2f}: {_run.iterations} PCG iterations instead
    of {_plain.iterations} for CG.

    **What to notice:** symmetric Gauss–Seidel saves about half the
    iterations, but it improves $\kappa$ only by a constant factor, so its
    slope tends to 1 like CG's ({_slope["sgs"]:.2f} on these still small
    grids). With the right ω the slope drops to about 1/2
    ({_slope["ssor"]:.2f}), because SSOR then reduces
    $\kappa(M^{{-1}}A)$ from $O(h^{{-2}})$ to $O(h^{{-1}})$, and the gap
    grows with every refinement. The minimum over ω lies a little below the
    SOR-optimal $2/(1 + \sin\pi h)$ from 4.3 and is flat, so that formula
    is a good default without any tuning.

    One SSOR application costs about two matvecs, so at $N = 32$ the time
    gain is smaller than the iteration count suggests; for larger $N$ the
    $\sqrt{{N}}$ vs. $N$ wins.

    (Red-black ordering would make the sweeps fully parallel, but red-black
    SSOR only improves $\kappa$ by a constant factor, whatever ω is.)
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **Splitting methods converge if and only if $\rho(G) < 1$, and on fine
       grids $\rho \to 1$.** Jacobi needs $O(N^2)$ sweeps, optimal SOR and
       CG $O(N)$; that gap is what multigrid closes.
    2. **Use the relative residual to stop, and respect the assumptions.**
       Steepest descent and CG need a symmetric positive definite matrix;
       on anything else they fail silently unless the code checks.
    3. **Newton is quadratic but local.** Near a simple root it doubles the
       correct digits per step, but only near one (at a multiple root it is
       only linear), so it is combined with a
       robust bracketing method such as bisection or with a good initial
       guess.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Chapter 1, floating point.** Roots of a polynomial can be
      ill-conditioned (near a multiple root, or as eigenvalues through the
      characteristic polynomial); a fast root finder cannot repair that.
    - **Chapter 4, direct solvers.** The direct alternative.
      `newton_system` solves its linear systems with the LU from Chapter 4,
      and the chord and Shamanskii variants reuse its factors.
    - **Chapter 5, ODEs.** Implicit Euler for a nonlinear $y' = f(y)$ needs
      a Newton iteration in every time step.
    - **Chapter 7, eigenvalues.** The convergence rate of every splitting
      method is a spectral radius, CG's rate depends on the condition
      number: both are eigenvalue questions.
    - **Chapter 8, hardware.** Jacobi and red-black Gauss–Seidel update
      all points of one colour independently and parallelise perfectly;
      lexicographic Gauss–Seidel only allows the $2N - 1$ wavefronts of
      4.7, each with at most $N$ independent points.
    - **Machine learning.** Gradient descent and learning rates are
      exactly 4.6; the condition number of the loss landscape decides how
      fast training can be.
    - **[Bonus: Beyond the Core Solvers](../06_bonus_iterative_methods/).**
      It adds full multigrid, a dense LU vs. CG benchmark, momentum, GMRES
      and BiCGSTAB for non-symmetric matrices, the Illinois variant of
      regula falsi, the Newton fractal, damped Newton and self-similar sets
      as fixed points of contractions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(6),
        value=exercises.names(6)[0],
        label="exercise",
    )
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 7. Practice

    Solve the exercise on paper, then type your results into the boxes:
    they are checked as you type (integers and fractions like `3/4`
    exactly, decimals rounded to at least four significant digits). "New
    numbers" draws a fresh exercise of the same kind. The
    answers come from the same tested functions this notebook uses, and a
    typical mistake (Jacobi vs. Gauss–Seidel, a sign in Newton's step, the
    step length upside down, ...) gets a hint instead of just a cross.
    "Printable worksheet" downloads a PDF with six exercises and a
    separate solution page, ready to print.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([6], count=6, seed=practice_new.value),
        filename="worksheet_chapter_6.pdf",
        mimetype="application/pdf",
        label="Printable worksheet (PDF)",
    )
    return (practice_sheet,)


@app.cell(hide_code=True)
def _(exercises, mo, practice_kind, practice_new, practice_sheet):
    practice_ex = exercises.make(practice_kind.value, seed=practice_new.value)
    practice_inputs = mo.ui.dictionary(
        {_f.name: mo.ui.text(label=_f.label) for _f in practice_ex.fields}
    )
    mo.vstack(
        [
            mo.hstack(
                [practice_kind, practice_new, practice_sheet], justify="start", gap=1
            ),
            mo.md(f"**{practice_ex.title}.** {practice_ex.question}"),
            practice_inputs,
        ]
    )
    return practice_ex, practice_inputs


@app.cell(hide_code=True)
def _(mo, practice_ex, practice_inputs):
    mo.vstack(
        [
            mo.md(practice_ex.feedback_markdown(practice_inputs.value)),
            mo.accordion(
                {
                    "Show the solution step by step": mo.md(
                        practice_ex.solution_markdown()
                    )
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
