import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 4 - Direct Solvers",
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
    from numprog.part1.ch01_floating_point.formats import FloatSystem
    from numprog.part1.ch04_direct_solvers import conditioning as cd
    from numprog.part1.ch04_direct_solvers import linear_direct as ld

    return FloatSystem, cd, ld, mo, viz


@app.cell
def _(viz):
    import inspect
    import math
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    eps = np.finfo(float).eps
    fast = viz.fast_mode()
    return eps, fast, inspect, math, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 4 · Direct Solvers

    Behind almost every numerical method sits a linear system $Ax = b$: the
    spline and the least squares fit of Chapter 2, every step of an implicit
    ODE solver, every step of Newton's method, and every discretised
    boundary value problem or partial differential equation, where $n$
    easily reaches millions. This chapter solves it the direct way, by
    Gaussian elimination, and asks two questions: when does the algorithm
    itself spoil the answer, and when is the problem so sensitive that no
    algorithm can save it?

    **In this chapter**

    - Gaussian elimination as the factorisation $PA = LR$: factor once,
      then every further right-hand side costs only $O(n^2)$;
    - pivoting, and why one tiny pivot can ruin a harmless system;
    - norms and the condition number $\kappa(A)$: how far perturbations of
      $A$ and $b$ can move $x$;
    - structure that saves work: Cholesky for symmetric positive definite
      matrices, band solvers, and the fill-in of sparse matrices.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    Given $A \in \mathbb{R}^{n \times n}$ and $b \in \mathbb{R}^n$, find $x$
    with $Ax = b$. There is exactly one solution for every $b$ when $A$ is
    nonsingular, and that has several equivalent faces:

    - $\det A \neq 0$;
    - $\operatorname{rank} A = n$: the columns are linearly independent;
    - $Ax = 0$ only for $x = 0$;
    - the inverse $A^{-1}$ exists.

    Triangular systems are easy: in $Rx = b$ with $R$ upper triangular the
    last equation contains only $x_n$, the one above only $x_{n-1}$ and
    $x_n$, and so on (back substitution, $O(n^2)$). Gaussian elimination
    turns any nonsingular system into a triangular one by subtracting
    multiples of rows from each other and, where needed, swapping rows.

    A *direct* method like this one ends after a fixed, finite number of
    operations with the exact solution, up to rounding. An *iterative*
    method (Chapter 6) produces a sequence $x^{(0)}, x^{(1)}, \dots$ that
    approaches $x$ and stops when it is close enough (conjugate gradients
    would even reach $x$ after at most $n$ steps in exact arithmetic, but
    is usually stopped long before); it pays off for large sparse systems.

    Two different things can go wrong, and the chapter keeps them apart:

    - the **algorithm** can amplify rounding errors (a stability question,
      fixed by pivoting),
    - the **problem** itself can be ill-conditioned, so that even the exact
      solution of a slightly perturbed system is far away (a condition
      question, no algorithm can fix it).

    Indices in the formulas run from 1 to $n$ ($x_1, \dots, x_n$, step 1 is
    the first elimination step). The Python code indexes its arrays from 0,
    but its error messages count steps and pivots from 1, like the
    formulas.
    """)
    return


@app.cell(hide_code=True)
def _(ld, mo, np):
    # a toy room: lamp (ceiling), floor, left wall, right wall
    _F = np.array(
        [
            [0.0, 0.5, 0.2, 0.2],
            [0.3, 0.0, 0.25, 0.25],
            [0.2, 0.3, 0.0, 0.3],
            [0.2, 0.3, 0.3, 0.0],
        ]
    )
    _rho = np.array([0.2, 0.5, 0.8, 0.3])
    _E = np.array([1.0, 0.0, 0.0, 0.0])
    _M = np.eye(4) - _rho[:, None] * _F
    _B = ld.gauss_solve(_M, _E)
    _off = np.max(np.abs(_M).sum(axis=1) - np.abs(np.diag(_M)))
    _x, _bounces = _E.copy(), 0
    while np.max(np.abs(_x - _B)) > 1e-6 * np.max(_B):
        _x = _E + _rho * (_F @ _x)
        _bounces += 1
    _Bs = ", ".join(f"{_v:.3f}" for _v in _B)
    # a camera that sees too much red and too little green: the columns are
    # the (red, green) values of two test patches
    _seen = np.array([[0.8, 0.4], [0.2, 0.5]])
    _true = np.array([[0.7, 0.3], [0.2, 0.6]])
    _H = ld.gauss_solve(_seen.T, _true.T).T
    _tex_H, _tex_seen, _tex_true = (
        r" \\ ".join(" & ".join(f"{_v:.3g}" for _v in _row) for _row in _M2)
        for _M2 in (_H, _seen, _true)
    )
    mo.accordion(
        {
            "Where linear systems come from: light in a room, a colour cast": mo.md(
                rf"""
    **Light in a room (radiosity).** Computer graphics splits the surfaces
    of a scene into patches. The light $B_i$ leaving patch $i$ is the light
    it emits itself, $E_i$, plus the part $\rho_i$ (its reflectance) of
    what reaches it from the other patches:
    $B_i = E_i + \rho_i \sum_j F_{{ij}} B_j$. The *form factor* $F_{{ij}}$
    is the share of patch $i$'s view taken up by patch $j$, so
    $F_{{ii}} = 0$ and every row of $F$ sums to at most 1.

    Collected for all patches this is the linear system
    $(I - \operatorname{{diag}}(\rho) F)\,B = E$. A toy room with a lamp,
    a floor and two walls ($n = 4$, only the lamp emits, $E_1 = 1$) gives
    $B = ({_Bs})$. Because $\rho_i < 1$, every row is strictly diagonally
    dominant: its off-diagonal entries add up to at most {_off:.2f}
    against a diagonal of 1. Elimination needs no pivoting then.

    The iteration $B \leftarrow E + \operatorname{{diag}}(\rho) F B$ adds
    one more bounce of light per step and reaches six digits after
    {_bounces} bounces: it is Jacobi's method of Chapter 6. Real scenes have
    $10^5$ patches, far too many to store $F$ as a dense matrix, and use
    such iterations, computing the form factors as they are needed.

    **A camera with a colour cast.** Under a warm lamp a camera records too
    much red and too little green. A linear correction $y = Hx$ turns the
    recorded channel values $x$ into the true ones $y$. With two channels,
    red and green, $H$ has four entries, and one test patch of known colour
    supplies two equations. Two patches, written as the columns of $X$
    (recorded) and $Y$ (true), therefore fix $H$ through the matrix equation
    $H X = Y$, provided the two recorded colours are not multiples of each
    other. Transposed, $X^T H^T = Y^T$ is a linear system with one matrix
    and two right-hand sides, one per row of $H$: for example

    $$X = \begin{{pmatrix}} {_tex_seen} \end{{pmatrix}}, \quad
    Y = \begin{{pmatrix}} {_tex_true} \end{{pmatrix}}
    \quad\Longrightarrow\quad
    H \approx \begin{{pmatrix}} {_tex_H} \end{{pmatrix}}.$$

    The practice section has an exercise of this kind. A real calibration
    uses three channels and far more patches than unknowns, and fits $H$ by
    least squares (Chapter 2).
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(math, mo, np, plt, viz):
    from matplotlib.colors import ListedColormap as _ListedColormap

    # skeletons of A = L R: 0 = zero, 1 = given (A, unit diagonal), 2 = computed
    _sk = 5
    _i, _j = np.indices((_sk, _sk))
    _panels = [
        ("A", np.ones((_sk, _sk), dtype=int), lambda i, j: f"$a_{{{i}{j}}}$"),
        (
            "L",
            np.where(_i > _j, 2, np.where(_i == _j, 1, 0)),
            lambda i, j: f"$\\ell_{{{i}{j}}}$" if i > j else ("1" if i == j else ""),
        ),
        (
            "R",
            np.where(_i <= _j, 2, 0),
            lambda i, j: f"$r_{{{i}{j}}}$" if i <= j else "",
        ),
    ]
    _sk_cmap = _ListedColormap(
        [viz.COLORS["shade"], viz.COLORS["faint"], viz.COLORS["series_2"]]
    )
    _sk_fig, _sk_axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for _ax, (_name, _S, _label) in zip(_sk_axes, _panels, strict=True):
        _ax.imshow(_S, cmap=_sk_cmap, vmin=0, vmax=2)
        for _r in range(_sk):
            for _c in range(_sk):
                _ax.text(
                    _c,
                    _r,
                    _label(_r + 1, _c + 1),
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=viz.SURFACE if _S[_r, _c] == 2 else viz.TEXT,
                )
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.grid(False)
        _ax.set_title(_name, fontsize=12)
        if _name != "A":
            # one large 0 in the empty triangle
            _z = (3.3, 0.7) if _name == "L" else (0.7, 3.3)
            _ax.text(
                *_z,
                "0",
                ha="center",
                va="center",
                fontsize=28,
                color=viz.TEXT_SECONDARY,
            )
    _sk_fig.tight_layout(w_pad=4)
    for _left, _right, _sym in ((0, 1, "="), (1, 2, "·")):
        _x = (
            _sk_axes[_left].get_position().x1 + _sk_axes[_right].get_position().x0
        ) / 2
        _sk_fig.text(_x, 0.45, _sym, ha="center", va="center", fontsize=30)
    _n_mult = _sk * (_sk - 1) // 2
    _n_r = _sk * (_sk + 1) // 2

    _ns = [5, 10, 20, 100]
    _rows = "".join(
        f"| {_n} | {2 / 3 * _n**3 + 2 * _n**2:.2g} | "
        f"{(_n + 1) * 2 / 3 * _n**3:.2g} | "
        f"{(_n + 1) * math.factorial(_n) * (_n - 1):.2g} |\n"
        for _n in _ns
    )
    _n = 1000
    _left = 2 * (2 * _n**3) + 2 * _n**2
    _right = 3 * 2 * _n**2
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Mechanism

    ### 2.1 Elimination is a factorisation

    Step $k$ subtracts $\ell_{ik}$ times row $k$ from row $i > k$, with
    the multiplier $\ell_{ik} = a_{ik}^{(k)} / a_{kk}^{(k)}$, so column $k$
    becomes zero below the diagonal. After $n - 1$ steps the matrix is
    upper triangular, call it $R$. Collecting the multipliers in a unit
    lower triangular $L$ gives

    $$A = L R.$$

    This works as long as no pivot $a_{kk}^{(k)}$ is zero, which is the
    case exactly when the leading principal submatrices
    $A_{1}, \dots, A_{n-1}$ are nonsingular. With row swaps (below) every
    nonsingular matrix has a factorisation $PA = LR$.
    """),
            _sk_fig,
            mo.md(rf"""
    The skeletons for $n = {_sk}$: $L$ is unit lower triangular, with the
    {_n_mult} multipliers $\ell_{{ij}}$ below a diagonal of ones, and $R$
    is upper triangular with {_n_r} entries $r_{{ij}}$. Together that is
    ${_n_mult} + {_n_r} = {_sk * _sk} = n^2$ numbers, so both fit into the
    array of $A$: the code stores the multipliers below the diagonal and
    $R$ on and above it.
    """),
            mo.md(r"""
    The factorisation with ones on the diagonal of $L$ is **unique**: from
    $L_1 R_1 = L_2 R_2$ follows $L_2^{-1} L_1 = R_2 R_1^{-1}$, a matrix that
    is unit lower and upper triangular at once, so the identity. Every
    way of computing it therefore gives the same $L$ and $R$
    (Section 3.2 computes it row by row), and the symmetric
    factorisations of Section 2.5 rest on it.

    Here the upper factor is called $R$ (German *rechts*); most English
    texts call it $U$. Elimination costs $\tfrac{2}{3}n^3$ flops (one flop
    is one floating-point operation $+, -, \cdot, /$; counting only
    multiplications and divisions gives half of every count here). Once
    $L$ and $R$ are known, every further right-hand side costs only a
    forward substitution $Ly = b$ and a back substitution $Rx = y$,
    together $2n^2$ flops. So factor once, solve often, and never form
    $A^{-1}$.
    """),
            mo.accordion(
                {
                    "Two expensive mistakes: Cramer's rule, product order": mo.md(
                        rf"""
    *Cramer's rule* $x_i = \det A_i / \det A$ ($A_i$ is $A$ with column
    $i$ replaced by $b$) needs $n + 1$ determinants. Each costs a whole
    LU factorisation (the determinant is the product of the pivots), and
    by Laplace expansion about $n!$ products. Flops, from the formulas:

    | $n$ | one LU solve | Cramer with LU | Cramer by expansion |
    |---|---|---|---|
    {_rows}
    So Cramer's rule is a formula for theory, never an algorithm.

    *The order of a product.* $ABCx$ for $n \times n$ matrices can be
    evaluated as $((AB)C)x$, two matrix products of $2n^3$ flops each, or
    as $A(B(Cx))$, three matrix-vector products of $2n^2$ flops each. At
    $n = {_n}$ that is {_left:.1e} against {_right:.1e} flops, a factor of
    about {_left / _right:.0f}. The same holds for $A^{{-1}}b$: solve, do
    not multiply.
    """
                    )
                }
            ),
            mo.callout(
                mo.md(r"""
    **Key idea.** Factor once for $\tfrac{2}{3}n^3$ flops; then every
    right-hand side costs two triangular solves, $2n^2$ flops.
    """),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np):
    # a nonsingular matrix whose second pivot is zero
    _A = np.array([[2.0, 1.0, 1.0], [4.0, 2.0, 3.0], [1.0, 3.0, 1.0]])
    _S = _A.copy()
    for _i in (1, 2):
        _S[_i] -= _S[_i, 0] / _S[0, 0] * _S[0]
    _tex = r" \\ ".join(" & ".join(f"{_v:g}" for _v in _row) for _row in _A)
    _row2 = ", ".join(f"{_v:g}" for _v in _S[1])
    mo.vstack(
        [
            mo.md(r"""
    ### 2.2 Pivoting and the growth factor

    A zero pivot stops elimination, and a tiny one is almost as bad: the
    multiplier divides by the pivot $a_{kk}^{(k)}$. If the pivot is tiny,
    the multipliers and with them the entries of the remaining matrix
    $A^{(k+1)}$ become huge, and their rounding errors swamp the
    information in the small entries. *Partial pivoting* swaps the row
    with the largest $|a_{ik}^{(k)}|$, $i \ge k$, into the pivot position,
    which guarantees $|\ell_{ik}| \le 1$. The swaps are recorded in a
    permutation matrix: $PA = LR$. When rows are swapped, the multipliers
    already computed in earlier columns have to move along.
    """),
            mo.md(rf"""
    A zero pivot can also appear halfway, in a nonsingular matrix. For
    $A = \begin{{pmatrix}} {_tex} \end{{pmatrix}}$ with
    $\det A = {np.linalg.det(_A):.0f}$, the first step turns row 2 into
    $({_row2})$: the pivot of step 2 is zero, the entry below it is
    {_S[2, 1]:g}, and swapping rows 2 and 3 lets elimination go on. No
    swap helps only if the pivot and every entry below it vanish: then
    the first $k$ columns are linearly dependent, $\det A = 0$, and the
    solver stops (in floating point: below a tolerance).
    """),
            mo.md(r"""
    **Growth factor.** Elimination rounds in every step, so the entries of
    all intermediate matrices $A^{(k)}$ count. The *growth factor*
    $\rho = \max_k \max_{i,j} |a_{ij}^{(k)}| / \max_{i,j} |a_{ij}|$
    measures how large they become, and the backward error of LU is
    bounded by a modest multiple of
    $\rho \cdot \mathrm{eps} \cdot \max|a_{ij}|$. The final $R$ alone can
    hide the growth: later steps may cancel the large entries again.

    With partial pivoting $\rho \le 2^{n-1}$, and this bound is attained
    by a Wilkinson-type matrix, but in practice $\rho$ stays small.
    Without pivoting a single tiny pivot makes $\rho$ arbitrarily large.

    *Complete pivoting* searches the whole remaining block for the largest
    entry and moves it to the pivot position by a row and a column swap,
    $PAQ = LR$. The column swaps renumber the unknowns: the triangular
    solves give $z = Q^T x$ from $LRz = Pb$, and $x = Qz$ restores the
    order. The worst-case growth is far smaller than $2^{n-1}$, but the
    search costs $O(n^2)$ comparisons per step, so partial pivoting is the
    default in practice.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, plt, viz):
    # shears (1 s; 0 1): the unit circle becomes ever thinner ellipses of
    # the same area
    _shears = (0.0, 1.0, 3.0)
    _phi = np.linspace(0, 2 * np.pi, 400)
    _circle = np.array([np.cos(_phi), np.sin(_phi)])
    _fig_s, _axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True)
    _shear_rows = []
    for _ax, _s in zip(_axes, _shears, strict=True):
        _A = np.array([[1.0, _s], [0.0, 1.0]])
        _norm, _kap = np.linalg.norm(_A, 2), np.linalg.cond(_A, 2)
        _ax.plot(*_circle, color=viz.COLORS["guide"], linestyle="--", linewidth=1)
        _ax.fill(*(_A @ _circle), color=viz.COLORS["shade"])
        _ax.plot(*(_A @ _circle), color=viz.COLORS["series_2"], linewidth=2)
        _ax.set(
            xlim=(-3.4, 3.4),
            ylim=(-1.3, 1.3),
            aspect="equal",
            title=f"s = {_s:g}: κ₂ = {_kap:.3g}",
        )
        _shear_rows.append(
            f"| {_s:g} | {np.linalg.det(_A):.3g} | {_norm:.4g} | {_kap:.4g} |"
        )
    _fig_s.tight_layout()
    _shear_table = mo.md(
        "| $s$ | $\\det A_s$ | $\\lVert A_s\\rVert_2$ | $\\kappa_2(A_s)$ |\n"
        "|---|---|---|---|\n" + "\n".join(_shear_rows)
    )
    _tiny = 0.1 * np.eye(10)
    mo.vstack(
        [
            mo.md(r"""
    ### 2.3 Norms and the condition number

    To say how *large* an error is, we need norms. For vectors the three
    common ones are

    $$\|x\|_1 = \sum_i |x_i|, \qquad
      \|x\|_2 = \Bigl(\sum_i x_i^2\Bigr)^{1/2}, \qquad
      \|x\|_\infty = \max_i |x_i|.$$

    Each is positive for $x \ne 0$, scales as
    $\|\alpha x\| = |\alpha|\,\|x\|$ and satisfies the triangle inequality
    $\|x + y\| \le \|x\| + \|y\|$. Their unit spheres
    $\{x : \|x\| = 1\}$ in the plane are a diamond, a circle and a square.

    A vector norm induces a matrix norm, the largest stretch factor

    $$\|A\| = \max_{x \ne 0} \frac{\|Ax\|}{\|x\|}.$$

    It is consistent, $\|Ax\| \le \|A\|\,\|x\|$, submultiplicative,
    $\|AB\| \le \|A\|\,\|B\|$, and $\|I\| = 1$. The three induced norms
    are easy to evaluate: $\|A\|_1$ is the largest absolute column sum,
    $\|A\|_\infty$ the largest absolute row sum, and
    $\|A\|_2 = \sqrt{\lambda_{\max}(A^T A)}$ the largest singular value
    (Chapter 7).

    For a diagonal matrix $D$ the 2-norm is the largest $|d_{ii}|$:
    $\|Dx\|_2^2 = \sum_i d_{ii}^2 x_i^2 \le \max_i d_{ii}^2\,\|x\|_2^2$,
    and the unit vector $e_j$ at the largest $|d_{jj}|$ attains the bound.

    The **condition number** compares the largest and the smallest stretch
    of the unit sphere:

    $$\kappa(A) = \|A\|\,\|A^{-1}\|
      = \frac{\max_{\|x\| = 1} \|Ax\|}{\min_{\|x\| = 1} \|Ax\|}.$$

    It is at least 1, $\kappa(I) = 1$, and $\kappa(\alpha A) = \kappa(A)$:
    multiplying a whole system by a number changes nothing. Orthogonal
    matrices ($Q^T Q = I$: rotations and reflections) are the best case:
    $\|Qx\|_2 = \|x\|_2$, so $\|Q\|_2 = 1$ and $\kappa_2(Q) = 1$, and
    $\det(Q)^2 = \det(Q^T Q) = 1$ gives $\det Q = \pm 1$. Experiment 4.3
    draws the unit sphere and its image.
    """),
            mo.accordion(
                {
                    "What the determinant does not tell: a shear": mo.vstack(
                        [
                            mo.md(r"""
    The determinant measures how a matrix changes areas, the condition
    number how much it changes shapes. The shear
    $A_s = \begin{pmatrix} 1 & s \\ 0 & 1 \end{pmatrix}$ keeps every area,
    $\det A_s = 1$ for all $s$, but it squeezes the unit circle (dashed)
    into an ellipse that gets longer and thinner as $s$ grows:
    """),
                            _fig_s,
                            _shear_table,
                            mo.md(rf"""
    Equal areas mean that the shortest stretch is the reciprocal of the
    longest one, so $\kappa_2(A_s) = \|A_s\|_2^2$, with
    $\|A_s\|_2 = \tfrac12\bigl(|s| + \sqrt{{s^2 + 4}}\bigr)$. A tiny
    determinant proves just as little: $\tfrac{{1}}{{10}} I$ of size
    {len(_tiny)} has the determinant {np.linalg.det(_tiny):.0e} and
    $\kappa_2 = {np.linalg.cond(_tiny):g}$. To judge a linear system, look at
    $\kappa$, not at $\det A$.
    """),
                        ]
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
    ### 2.4 Perturbations of $A$ and $b$

    Suppose the data are perturbed, $(A + \delta A)(x + \delta x) =
    b + \delta b$, by relative amounts $\|\delta A\| \le \varepsilon \|A\|$
    and $\|\delta b\| \le \varepsilon \|b\|$: measurement errors, or just
    the rounding of the input ($\varepsilon \approx$ eps). If
    $\varepsilon\,\kappa(A) < 1$, then $A + \delta A$ is still nonsingular
    (because $\|\delta A\| < 1 / \|A^{-1}\|$), and

    $$\frac{\|\delta x\|}{\|x\|} \;\le\;
      \frac{\kappa(A)}{1 - \varepsilon\,\kappa(A)}
      \left(\frac{\|\delta A\|}{\|A\|} + \frac{\|\delta b\|}{\|b\|}\right)
      \;\le\; \frac{2\,\varepsilon\,\kappa(A)}{1 - \varepsilon\,\kappa(A)}.$$
    """),
            mo.accordion(
                {
                    "Derivation": mo.md(r"""
    Subtract $Ax = b$ from the perturbed system:
    $(A + \delta A)\,\delta x = \delta b - \delta A\, x$, so
    $\delta x = (I + A^{-1}\delta A)^{-1} A^{-1} (\delta b - \delta A\, x)$.
    Since $\|A^{-1} \delta A\| \le \|A^{-1}\|\,\varepsilon \|A\| =
    \varepsilon\kappa < 1$, the Neumann series
    $(I + E)^{-1} = I - E + E^2 - \dots$ converges and
    $\|(I + A^{-1}\delta A)^{-1}\| \le 1 / (1 - \varepsilon\kappa)$; in
    particular $I + A^{-1}\delta A$, and with it $A + \delta A$, is
    nonsingular. Hence
    $\|\delta x\| \le \frac{\|A^{-1}\|}{1 - \varepsilon\kappa}
    (\|\delta b\| + \|\delta A\|\,\|x\|)$. Divide by $\|x\|$ and use
    $\|b\| \le \|A\|\,\|x\|$ in the first term.
    """)
                }
            ),
            mo.md(r"""
    The relative error of the data is amplified by up to $2\kappa$. A
    computed solution carries information only while
    $\varepsilon\kappa \ll 1$: with $\kappa \approx 10^k$ about $k$ of the
    16 decimal digits of double precision are lost, and at
    $\varepsilon\kappa \ge 1$ the data no longer determine $x$ at all. The
    condition number belongs to the *problem*; no algorithm can beat it
    (Experiment 4.4).

    **Residual vs. error.** For a computed $\tilde x$ the residual
    $r = b - A\tilde x$ is cheap to check. It bounds the error only
    through the condition number (in any vector norm and the matrix norm
    it induces):

    $$\frac{\|x - \tilde x\|}{\|\tilde x\|} \;\le\; \kappa(A)\,
      \frac{\|r\|}{\|A\|\,\|\tilde x\|}.$$

    Read backwards, $\tilde x$ is the *exact* solution of
    $A\tilde x = b - r$, a system whose right-hand side is perturbed by
    $\delta b = -r$. It also solves $(A + \delta A)\tilde x = b$ for a
    matrix perturbation of relative size
    $\|\delta A\| / \|A\| = \|r\| / (\|A\|\,\|\tilde x\|)$, the
    relative residual above. A relative residual near eps therefore means that
    $\tilde x$ is acceptable in the backward sense of Chapter 1, and
    every backward-stable solver delivers that. How large the error can
    then be is decided by $\kappa(A)$.

    **Scaling the equations.** Multiplying the system by a nonsingular
    $M$, $MAx = Mb$, keeps $x$ but changes the condition. The simplest
    choice divides every row by its absolute row sum (row equilibration,
    Experiment 4.6); Chapter 6 builds far stronger such *preconditioners*
    for iterative methods.
    """),
            mo.callout(
                mo.md(r"""
    **Key idea.** Relative perturbations of size $\varepsilon$ in $A$ and
    $b$ move $x$ by up to about $2\varepsilon\kappa(A)$: with
    $\kappa \approx 10^k$, $k$ digits are lost, whatever the algorithm.
    """),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
    ### 2.5 Symmetric positive definite matrices

    Many matrices are symmetric, $A = A^T$, and positive definite,
    $x^T A x > 0$ for $x \ne 0$: normal equations, stiffness matrices,
    covariance matrices. Then elimination needs no pivoting: the $k$-th
    pivot equals $\det A_k / \det A_{k-1}$, and every leading minor of an
    SPD matrix is positive, so all pivots are positive. And half of the
    work suffices: the **Cholesky factorisation** $A = G G^T$ with $G$
    lower triangular costs $\tfrac{1}{3}n^3$ flops and stores one
    triangle.

    Like $LR$, Cholesky only factors. The system $Ax = b$ is then solved
    by a forward substitution $Gy = b$ and a back substitution
    $G^T x = y$, $2n^2$ flops together.
    """),
            mo.accordion(
                {
                    "From LR to LDLᵀ and GGᵀ": mo.md(r"""
    Split $R = D U$ with $D = \operatorname{diag}(r_{11}, \dots, r_{nn})$
    and $U$ unit upper triangular: $A = L D U$. Transposing gives
    $A = A^T = U^T D L^T$, a second factorisation of the same kind, so by
    uniqueness $U = L^T$ and $A = L D L^T$. For an SPD matrix all
    $d_i > 0$, and $G = L D^{1/2}$ gives $A = G G^T$. Comparing the
    entries column by column, $a_{jj} = \sum_{k \le j} g_{jk}^2$ and
    $a_{ij} = \sum_{k \le j} g_{ik} g_{jk}$ for $i > j$, gives the
    algorithm

    $$g_{jj} = \sqrt{a_{jj} - \textstyle\sum_{k<j} g_{jk}^2}, \qquad
      g_{ij} = \Bigl(a_{ij} - \textstyle\sum_{k<j} g_{ik} g_{jk}\Bigr) /
      g_{jj}.$$

    The radicand stays positive exactly when $A$ is positive definite, so
    Cholesky is also the cheapest test for definiteness. For symmetric
    *indefinite* matrices $L D L^T$ still works, with some $d_i < 0$, as
    long as no leading minor vanishes (`ldlt` in the package).
    """)
                }
            ),
            mo.md(r"""
    ### 2.6 Structure: band and sparse matrices

    A *dense* matrix has $O(n^2)$ nonzero entries. Most large matrices
    are *sparse*, with only $O(n)$ or $O(n \log n)$ nonzeros, in a pattern
    that comes from the problem.

    - **Diagonal:** $n$ divisions solve the system.
    - **Tridiagonal** (splines, 1-D boundary value problems): the Thomas
      algorithm, about $8n$ flops.
    - **Band** with lower and upper bandwidth $p$ and $q$ ($a_{ij} = 0$
      for $i - j > p$ or $j - i > q$; a 2-D grid of $m \times m$ points
      gives $p = q = m$; with $p = q = c$ some texts speak of a band of
      width $2c$): elimination never leaves the band, $L$ keeps
      bandwidth $p$ and $R$ bandwidth $q$, about $2npq$ flops. Row swaps
      would widen the band of $R$ to $p + q$.
    - **Block diagonal:** independent small systems, one per block.

    Outside such patterns elimination creates **fill-in**: entries that
    are zero in $A$ but not in $L$ or $R$. The order of the unknowns
    decides how much; Experiment 4.9 shows an arrow matrix that fills in
    completely in one order and not at all in the reverse order.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(inspect, ld, mo):
    _funcs = [
        ld.lu_partial_pivot,
        ld.lu_solve,
        ld.forward_substitution,
        ld.lu_doolittle,
        ld.band_lu,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch04_direct_solvers/`) and tested in
    `tests/part1/ch04_direct_solvers/`.
    """),
            mo.accordion(
                {
                    f"`{_f.__module__.rsplit('.', 1)[-1]}.{_f.__name__}`": mo.md(
                        f"```python\n{inspect.getsource(_f)}```"
                    )
                    for _f in _funcs
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Elimination step by step

    Two $5 \times 5$ matrices: a random one whose first entry is a small
    $10^{-3}$, and the Wilkinson-type matrix (1 on the diagonal, $-1$ below
    it, 1 in the last column) that attains the bound $2^{n-1}$ for partial
    pivoting. The colour shows $\log_{10}|a_{ij}^{(k)}|$, the size of each
    entry of the working matrix after $k$ steps; entries that are exactly
    zero (eliminated ones, and for the Wilkinson-type matrix the zeros it
    starts with) are blank, the outlined cell is the pivot the chosen
    strategy takes in the next step (before its swap), and the labels show
    where each row and column came from.
    """)
    return


@app.cell
def _(mo):
    elim_k = mo.ui.slider(0, 4, value=0, label="elimination step k", show_value=True)
    elim_pivot = mo.ui.dropdown(
        ["none", "partial", "complete"], value="partial", label="pivoting"
    )
    elim_matrix = mo.ui.dropdown(
        ["tiny first pivot", "Wilkinson 2^(n-1)"],
        value="tiny first pivot",
        label="matrix",
    )
    return elim_k, elim_matrix, elim_pivot


@app.cell(hide_code=True)
def _(elim_k, elim_matrix, elim_pivot, ld, mo, np, plt, viz):
    from matplotlib.patches import Rectangle

    def _elim_matrix(name):
        if name == "tiny first pivot":
            _B = np.random.default_rng(4).standard_normal((5, 5))
            _B[0, 0] = 1e-3
        else:
            _B = np.eye(5) - np.tril(np.ones((5, 5)), -1)
            _B[:, -1] = 1.0
        return _B

    def _next_pivot(M, k, strategy):
        # position (i, j) of the pivot of step k, before the swaps
        if strategy == "none":
            return k, k
        if strategy == "partial":
            return k + int(np.argmax(np.abs(M[k:, k]))), k
        _flat = int(np.argmax(np.abs(M[k:, k:])))
        return k + _flat // (5 - k), k + _flat % (5 - k)

    def _growth_curve(B, strategy):
        # largest |entry| after 0, 1, ..., 4 steps, relative to max|A|
        _st = ld.elimination_stages(B, pivoting=strategy)
        _run = np.maximum.accumulate([np.max(np.abs(_S[0])) for _S in _st])
        return _run / np.max(np.abs(B))

    _strategy = elim_pivot.value
    _A = _elim_matrix(elim_matrix.value)
    _stages = ld.elimination_stages(_A, pivoting=_strategy)
    _k = elim_k.value
    _M, _rows = _stages[_k][0], _stages[_k][1]
    _cols = _stages[_k][2] if _strategy == "complete" else np.arange(5)

    _log = np.log10(np.where(_M == 0, np.nan, np.abs(_M)))
    _fig, _ax = plt.subplots(figsize=(5.2, 4.4))
    _im = _ax.imshow(np.ma.masked_invalid(_log), cmap="viridis", vmin=-3, vmax=3)
    for _i in range(5):
        for _j in range(5):
            if _M[_i, _j] != 0:
                _ax.text(
                    _j,
                    _i,
                    f"{_M[_i, _j]:.2g}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=viz.TEXT if _log[_i, _j] > 0 else viz.SURFACE,
                )
    _outline = viz.COLORS["nopivot" if _strategy == "none" else "pivot"]
    if _k < 4:
        _pi, _pj = _next_pivot(_M, _k, _strategy)
        for _color, _width in ((viz.SURFACE, 5), (_outline, 3)):
            _ax.add_patch(
                Rectangle(
                    (_pj - 0.5, _pi - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=_color,
                    linewidth=_width,
                )
            )
    _ax.set_xticks(range(5), [f"col {_c + 1}" for _c in _cols])
    _ax.set_yticks(range(5), [f"row {_r + 1}" for _r in _rows])
    _ax.grid(False)
    _ax.set_title(
        f"{'no' if _strategy == 'none' else _strategy} pivoting, "
        f"after {_k} step{'s' if _k != 1 else ''}"
    )
    _fig.colorbar(_im, ax=_ax, label="log10 |entry|")
    _fig.tight_layout()

    _curve = _growth_curve(_A, _strategy)
    _final = {
        _s: ld.growth_factor(_A, pivoting=_s) for _s in ("none", "partial", "complete")
    }
    _table = mo.md(
        "| strategy | growth after 1 step | growth factor ρ (all steps) |\n"
        "|---|---|---|\n"
        + "".join(
            f"| {'**' + _s + '**' if _s == _strategy else _s} "
            f"| {_growth_curve(_A, _s)[1]:.3g} | {_final[_s]:.3g} |\n"
            for _s in ("none", "partial", "complete")
        )
    )

    _tiny = _elim_matrix("tiny first pivot")
    _wilk = _elim_matrix("Wilkinson 2^(n-1)")
    _tiny_none = ld.growth_factor(_tiny, pivoting="none")
    _tiny_piv = {
        _s: ld.growth_factor(_tiny, pivoting=_s) for _s in ("partial", "complete")
    }
    _tiny_mult = np.max(np.abs(_tiny[1:, 0])) / abs(_tiny[0, 0])
    _tiny_R = np.max(
        np.abs(ld.elimination_stages(_tiny, pivoting="none")[-1][0])
    ) / np.max(np.abs(_tiny))
    _w = {_s: ld.growth_factor(_wilk, pivoting=_s) for _s in ("partial", "complete")}
    viz.experiment(
        [elim_matrix, elim_pivot, elim_k],
        mo.hstack([_fig, _table], widths=[1.2, 1], align="center"),
        mo.md(rf"""
    Zeros appear column by column. On the matrix with the tiny first pivot,
    elimination without pivoting divides by $10^{{-3}}$ in the first step:
    the largest multiplier is {_tiny_mult:.3g}, and the entries peak at
    $\rho = {_tiny_none:.3g}$ times $\max|a_{{ij}}|$ along the way. The
    final $R$ alone reaches only {_tiny_R:.3g} times $\max|a_{{ij}}|$,
    because later steps cancel part of the growth.
    Partial and complete pivoting both move a large entry up first and end
    at {_tiny_piv["partial"]:.3g} and {_tiny_piv["complete"]:.3g}. The
    Wilkinson-type matrix separates the two: its column maxima are all ties
    of $\pm 1$, so partial pivoting keeps the diagonal (exactly like no
    pivoting) and the last column doubles in every step, up to
    $\rho = {_w["partial"]:.0f} = 2^{{4}}$.
    Complete pivoting picks that growing column as soon as it is the
    largest and stops at $\rho = {_w["complete"]:.3g}$.
    """),
        readout=("growth so far", f"{_curve[_k]:.3g}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 Row by row or column by column

    Elimination works column by column: step $k$ finishes column $k$ of
    $L$ and row $k$ of $R$ and updates the whole remaining block. The
    same factors follow from comparing entries in $a_{ij} =
    \sum_k \ell_{ik} r_{kj}$ row by row (the compact or Doolittle scheme,
    `lu_doolittle`):

    $$\ell_{ij} = \Bigl(a_{ij} - \sum_{k<j} \ell_{ik} r_{kj}\Bigr) / r_{jj}
      \;\; (j < i), \qquad
      r_{ij} = a_{ij} - \sum_{k<i} \ell_{ik} r_{kj} \;\; (j \ge i).$$

    Both schemes subtract exactly the same products from each $a_{ij}$,
    in the same order $k = 1, 2, \dots$; only the order in which the
    entries are visited differs. The slider shows which entries are final
    after a number of steps (columns) or rows.
    """)
    return


@app.cell
def _(mo):
    order_k = mo.ui.slider(0, 5, value=2, label="steps / rows done", show_value=True)
    return (order_k,)


@app.cell(hide_code=True)
def _(ld, mo, np, order_k, plt, viz):
    from matplotlib.colors import ListedColormap

    _n = 5
    _k = order_k.value

    def _state(scheme, k):
        # 2 = final, 1 = touched but not final, 0 = still the entry of A
        S = np.zeros((_n, _n), dtype=int)
        if scheme == "row":
            S[:k, :] = 2
            return S
        _i, _j = np.indices((_n, _n))
        S[:, :] = 1 if k > 0 else 0
        # after k steps: rows 1..k+1 of R and columns 1..k of L are final
        S[(_i <= _j) & (_i <= k)] = 2
        S[(_i > _j) & (_j < k)] = 2
        return S

    def _ops(scheme, k):
        # multiply-subtracts and divisions done so far
        if scheme == "column":
            return sum((_n - s - 1) ** 2 + (_n - s - 1) for s in range(min(k, _n - 1)))
        total = 0
        for r in range(k):
            total += r * (r - 1) // 2 + r + (_n - r) * r
        return total

    _cmap = ListedColormap(
        [viz.COLORS["shade"], viz.COLORS["faint"], viz.COLORS["series_2"]]
    )
    _fig, _axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for _ax, _scheme, _title in zip(
        _axes,
        ("column", "row"),
        ("column by column (elimination)", "row by row (Doolittle)"),
        strict=True,
    ):
        _ax.imshow(_state(_scheme, _k), cmap=_cmap, vmin=0, vmax=2)
        for _i in range(_n):
            for _j in range(_n):
                _ax.text(
                    _j,
                    _i,
                    ("ℓ" if _j < _i else "r") + f"{_i + 1}{_j + 1}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=viz.SURFACE if _state(_scheme, _k)[_i, _j] == 2 else viz.TEXT,
                )
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.grid(False)
        _ax.set_title(_title, fontsize=10)
    _fig.suptitle(
        "blue: final entries, grey: updated, light: still the entry of A",
        fontsize=9,
    )
    _fig.tight_layout()

    _total = _ops("column", _n)
    _A = np.random.default_rng(8).standard_normal((40, 40)) + 5 * np.eye(40)
    _L1, _R1 = ld.lu_nopivot(_A)
    _L2, _R2 = ld.lu_doolittle(_A)
    _same = np.array_equal(_L1, _L2) and np.array_equal(_R1, _R2)
    # elimination of an n x n matrix has n - 1 steps; the slider runs to n
    _steps = min(_k, _n - 1)
    if _k == 0:
        _progress = (
            f"Nothing has been computed yet: every entry is still the entry "
            f"of $A$, and the {_total} operations (multiply-subtracts and "
            f"divisions) are all to come."
        )
    else:
        _row = (
            f"After {_k} of {_n} rows the row-wise scheme has done "
            f"{_ops('row', _k)} of the {_total} operations (multiply-subtracts "
            f"and divisions)"
            + ("" if _k == _n else " and left the rows below untouched")
        )
        if _steps < _n - 1:
            _col = (
                f"after {_steps} step{'s' if _steps != 1 else ''} column-wise "
                f"elimination has done {_ops('column', _k)} and has touched "
                f"every remaining entry"
            )
        else:
            _col = (
                f"column-wise elimination is finished after its {_n - 1} "
                f"steps, with all {_ops('column', _k)}"
            )
        _progress = f"{_row}; {_col}."
    viz.experiment(
        [order_k],
        _fig,
        mo.md(rf"""
    {_progress} Both end with the same {_total} operations. On a random $40 \times 40$
    matrix the two codes return factors that are
    {"bit for bit identical" if _same else "not identical"}: the same
    roundings in another order. Since the factorisation is unique, it
    does not matter which one is used; row-wise is natural for hand
    calculation and for matrices stored by rows.
    """),
        readout=(
            "operations done (row / column)",
            f"{_ops('row', _k)} / {_ops('column', _k)}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(eps, ld, mo, np, plt, viz):
    _tiny = np.logspace(-1, -20, 39)
    _err = {True: [], False: []}
    for _e in _tiny:
        _A = np.array([[_e, 1.0], [1.0, 1.0]])
        _exact = np.array([1 / (1 - _e), (1 - 2 * _e) / (1 - _e)])
        for _piv in (True, False):
            _x = ld.gauss_solve(_A, [1.0, 2.0], pivoting=_piv)
            _err[_piv].append(np.max(np.abs(_x - _exact)) / np.max(np.abs(_exact)))
    _conds = [np.linalg.cond(np.array([[_e, 1.0], [1.0, 1.0]])) for _e in _tiny]
    # an exact zero has no place on a log axis: drawn at 1e-17, open marker
    _zero_floor = 1e-17
    _zeros = {_piv: int(np.sum(np.array(_err[_piv]) == 0)) for _piv in _err}
    _zeros_none = f", and in {_zeros[False]} without pivoting" if _zeros[False] else ""

    _fig, _ax = plt.subplots(figsize=(7, 4))
    for _piv, _role, _label in (
        (False, "nopivot", "without pivoting"),
        (True, "pivot", "partial pivoting"),
    ):
        _e_piv = np.array(_err[_piv])
        _ax.loglog(
            _tiny,
            np.maximum(_e_piv, _zero_floor),
            "o-",
            markersize=4,
            color=viz.COLORS[_role],
            label=_label,
        )
        _ax.loglog(
            _tiny[_e_piv == 0],
            np.full(int(np.sum(_e_piv == 0)), _zero_floor),
            "o",
            markersize=5,
            color=viz.COLORS[_role],
            markerfacecolor=viz.SURFACE,
            zorder=5,
        )
    viz.loglog_reference(_ax, _tiny, -1, (1.0, eps), label=r"eps / $\varepsilon$")
    _ax.invert_xaxis()
    _ax.set(
        xlabel=r"pivot $\varepsilon$",
        ylabel="rel. error",
        ylim=(3e-18, 10),
        title="Gaussian elimination on a well-conditioned 2x2 system",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    _A10 = np.array([[1e-10, 1.0], [1.0, 1.0]])
    _A17 = np.array([[1e-17, 1.0], [1.0, 1.0]])
    _x17 = ld.gauss_solve(_A17, [1.0, 2.0], pivoting=False)
    _x17p = ld.gauss_solve(_A17, [1.0, 2.0])
    _ex17 = np.array([1 / (1 - 1e-17), (1 - 2e-17) / (1 - 1e-17)])
    _e17 = [np.max(np.abs(_v - _ex17)) / np.max(np.abs(_ex17)) for _v in (_x17, _x17p)]
    mo.vstack(
        [
            mo.md(rf"""
    ## 4. Experiments

    ### 4.1 One tiny pivot

    $A = \begin{{pmatrix}} \varepsilon & 1 \\ 1 & 1 \end{{pmatrix}}$,
    $b = (1, 2)^T$, exact solution
    $x = \bigl(\tfrac{{1}}{{1-\varepsilon}},
    \tfrac{{1-2\varepsilon}}{{1-\varepsilon}}\bigr)$. The matrix is
    perfectly harmless: its condition number
    $\kappa_2(A)$ stays between {min(_conds):.2f} and {max(_conds):.2f}
    for every $\varepsilon$ here. Only the pivot $\varepsilon$ in the
    top-left corner gets smaller.
    """),
            viz.experiment(
                [],
                _fig,
                mo.md(rf"""
    Without pivoting the error grows like eps/ε (it stays below that line
    and scatters, because single rounding errors are sometimes small by
    chance) until it saturates near 100 % once $\varepsilon$ drops below
    eps: the multiplier $1/\varepsilon$ turns the entry $1$ into
    $1 - 1/\varepsilon$, which rounds away the information in the second
    row. At $\varepsilon = 10^{{-17}}$ elimination without pivoting returns
    $x = ({_x17[0]:.3g}, {_x17[1]:.3g})$ instead of $(1, 1)$, although
    $\kappa_2(A) = {np.linalg.cond(_A17):.2f}$. The growth factor at
    $\varepsilon = 10^{{-10}}$ is {ld.growth_factor(_A10, pivoting=False):.1e}
    without and {ld.growth_factor(_A10):.1f} with pivoting. With pivoting
    the error stays at machine precision for every $\varepsilon$ (in
    {_zeros[True]} of the {len(_tiny)} pivoted solves it is exactly
    0{_zeros_none}; a log axis cannot show 0, so those points are open
    circles at $10^{{-17}}$). This is
    Chapter 1's lesson again: an unstable *algorithm* on a
    well-conditioned *problem*.
    """),
                readout=(
                    "error at ε = 1e-17 (none / partial)",
                    f"{_e17[0]:.0e} / {_e17[1]:.0e}",
                ),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 The same effect in a few decimal digits

    With few digits every rounding can be followed by hand. The arithmetic
    here is decimal with $t$ significant digits and rounds after each
    operation, and the system is
    $\begin{pmatrix} \delta & 3 \\ 7 & 4 \end{pmatrix} x =
    \begin{pmatrix} 4 \\ 9 \end{pmatrix}$ with a small pivot $\delta$.
    For $\delta \to 0$ its solution tends to $(\tfrac{11}{21}, \tfrac43)$:
    neither number has a finite decimal expansion, so rounding is
    unavoidable, but the matrix is well conditioned.
    """)
    return


@app.cell
def _(mo):
    digits_t = mo.ui.slider(
        2, 6, value=4, label="significant digits t", show_value=True
    )
    digits_k = mo.ui.slider(1, 8, value=4, label="pivot δ = 10^-k, k", show_value=True)
    return digits_k, digits_t


@app.cell(hide_code=True)
def _(FloatSystem, digits_k, digits_t, ld, mo, np, plt, viz):
    from fractions import Fraction as _F

    _sys = FloatSystem(10, digits_t.value, -40, 40)

    def _solve(k, pivoting):
        _d = _F(1, 10**k)
        _r = ld.gauss_solve_rounded([[_d, 3], [7, 4]], [4, 9], _sys, pivoting)
        _exact = _F(11) / (21 - 4 * _d)
        return _r, abs(float(_r.x[0] - _exact) / float(_exact)), _exact

    _ks = np.arange(1, 9)
    _errs = {
        _p: [max(_solve(int(_k), _p)[1], 1e-9) for _k in _ks] for _p in (False, True)
    }
    _fig, _ax = plt.subplots(figsize=(7, 3.8))
    for _p, _role, _label in (
        (False, "nopivot", "without pivoting"),
        (True, "pivot", "with partial pivoting"),
    ):
        _ax.semilogy(
            _ks, _errs[_p], "o-", color=viz.COLORS[_role], markersize=4, label=_label
        )
    # 10^(1-t) is the machine epsilon of t decimal digits (the gap after 1)
    _line = 10.0 ** (_ks + 1 - digits_t.value)
    _ax.semilogy(
        _ks,
        _line,
        "--",
        color=viz.COLORS["reference"],
        linewidth=1.2,
        label=r"$10^{1-t} / \delta$",
    )
    _ax.axvline(digits_k.value, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax.set(
        xlabel=r"k  (pivot $\delta = 10^{-k}$)",
        ylabel=r"rel. error of $x_1$",
        ylim=(1e-7, 1e8),
        title=f"{digits_t.value} significant decimal digits",
    )
    _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()

    _no, _e_no, _exact = _solve(digits_k.value, False)
    _yes, _e_yes, _ = _solve(digits_k.value, True)
    _l21 = _no.multipliers[0][1]
    _kappa = np.linalg.cond([[10.0**-digits_k.value, 3], [7, 4]])
    # how far above the line the error runs once delta <= 10^-t
    _past = _ks >= digits_t.value
    _above = float(np.median(np.array(_errs[False])[_past] / _line[_past]))
    viz.experiment(
        [digits_t, digits_k],
        _fig,
        mo.md(rf"""
    With $t = {digits_t.value}$ digits and $\delta = 10^{{-{digits_k.value}}}$
    the exact $x_1 = {float(_exact):.6g}$, and $\kappa_2 = {_kappa:.2f}$.
    Without pivoting the multiplier is $\ell_{{21}} = {float(_l21):.4g}$, and
    the new entry $4 - \ell_{{21}} \cdot 3$ is rounded to
    {float(_no.R[1][1]):.7g}. Back substitution still finds a good
    $x_2 = {float(_no.x[1]):.6g}$, but then
    $x_1 = (4 - 3 x_2) / \delta$ divides the rounding error of $3 x_2$ by the
    tiny pivot and returns {float(_no.x[0]):.6g}. With the rows swapped
    first, $\delta$ is never a divisor and $x_1 = {float(_yes.x[0]):.6g}$.

    The error without pivoting runs parallel to the dashed line
    $10^{{1-t}} / \delta$, where $10^{{1-t}}$ is the machine epsilon of $t$
    decimal digits (the gap after 1): once $\delta \le 10^{{-t}}$ it lies
    about {_above:.1f} times above the line, ten times larger for every
    tenfold smaller pivot, as in Experiment 4.1. Unlike there it does not
    stop near 100 %: $x_2$ is a $t$-digit number close to $\tfrac43$, so
    $4 - 3x_2$ keeps a rounding error of the size of the last digit, and
    $x_1 = (4 - 3x_2)/\delta$ grows without bound as $\delta \to 0$. One
    more digit moves the curve down by a factor of ten and no further.
    With pivoting the error stays at the rounding level of the $t$ digits.
    """),
        readout=(
            "x₁ without / with pivoting",
            f"{float(_no.x[0]):.4g} / {float(_yes.x[0]):.4g}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 The unit sphere and its image

    The sliders set a $2 \times 2$ matrix $A$. The plot shows the unit
    sphere of the chosen norm (diamond, circle, square) and its image
    under $A$, with the most stretched direction $x_{\max}$ and the least
    stretched $x_{\min}$ and their images.
    """)
    return


@app.cell
def _(mo):
    sph_a11 = mo.ui.slider(-3, 3, step=0.1, value=2.0, label="a₁₁", show_value=True)
    sph_a12 = mo.ui.slider(-3, 3, step=0.1, value=1.0, label="a₁₂", show_value=True)
    sph_a21 = mo.ui.slider(-3, 3, step=0.1, value=0.5, label="a₂₁", show_value=True)
    sph_a22 = mo.ui.slider(-3, 3, step=0.1, value=1.0, label="a₂₂", show_value=True)
    sph_p = mo.ui.dropdown(["1", "2", "∞"], value="2", label="norm p")
    return sph_a11, sph_a12, sph_a21, sph_a22, sph_p


@app.cell(hide_code=True)
def _(cd, mo, np, plt, sph_a11, sph_a12, sph_a21, sph_a22, sph_p, viz):
    _A = np.array([[sph_a11.value, sph_a12.value], [sph_a21.value, sph_a22.value]])
    _p = {"1": 1, "2": 2, "∞": np.inf}[sph_p.value]
    _s = cd.unit_sphere_image(_A, _p, m=400)
    _fig, _ax = plt.subplots(figsize=(5.6, 5.0))
    _ax.fill(*_s.points, color=viz.COLORS["shade"], zorder=0)
    _ax.plot(
        *np.c_[_s.points, _s.points[:, :1]],
        color=viz.COLORS["guide"],
        label=r"unit sphere $\|x\| = 1$",
    )
    _ax.plot(
        *np.c_[_s.image, _s.image[:, :1]],
        color=viz.COLORS["series_2"],
        linewidth=2,
        label=r"image $\{Ax\}$",
    )
    for _x, _role, _name in (
        (_s.x_max, "series_1", r"$x_{\max}$, $Ax_{\max}$"),
        (_s.x_min, "series_3", r"$x_{\min}$, $Ax_{\min}$"),
    ):
        _ax.annotate(
            "",
            xy=_x,
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": viz.COLORS[_role]},
        )
        _y = _A @ _x
        _ax.annotate(
            "",
            xy=_y,
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": viz.COLORS[_role], "linewidth": 2},
        )
        _ax.plot([], [], color=viz.COLORS[_role], label=_name)
    _lim = max(1.2, 1.1 * float(np.max(np.abs(_s.image))))
    _ax.set(
        xlim=(-_lim, _lim),
        ylim=(-_lim, _lim),
        aspect="equal",
        title=f"p = {sph_p.value}",
    )
    _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()

    _det = float(np.linalg.det(_A))
    _rot = np.array([[0.6, -0.8], [0.8, 0.6]])
    _rk = {_q: cd.condition_number(_rot, _q) for _q in (1, 2, np.inf)}
    if _s.min_stretch > 1e-12 * max(_s.max_stretch, 1.0):
        _norm = cd.induced_norm(_A, _p)
        _inv = cd.induced_norm(np.linalg.inv(_A), _p)
        _kappa = f"{_s.stretch_ratio:.4g}"
        _text = rf"""
    The largest stretch is $\|A x_{{\max}}\| = {_s.max_stretch:.4g}$, the
    smallest $\|A x_{{\min}}\| = {_s.min_stretch:.4g}$, their ratio is
    ${_s.stretch_ratio:.4g}$. The formulas give $\|A\| = {_norm:.4g}$ (column
    sums for $p = 1$, row sums for $p = \infty$, the largest singular value
    for $p = 2$) and $\|A^{{-1}}\| = {_inv:.4g}$, so
    $\kappa(A) = \|A\|\,\|A^{{-1}}\| = {_norm * _inv:.4g}$: the same number.
    A long thin image means a large $\kappa$. Try a rotation,
    $a_{{11}} = a_{{22}} = 0.6$, $a_{{21}} = -a_{{12}} = 0.8$: for $p = 2$
    the circle maps onto itself and $\kappa_2 = {_rk[2]:.3g}$, but for
    $p = 1$ and $p = \infty$ the rotated diamond or square is no longer
    the unit sphere of that norm: $\kappa_1 = {_rk[1]:.3g}$,
    $\kappa_\infty = {_rk[np.inf]:.3g}$. A diagonal matrix stretches the
    axes by $|a_{{11}}|$ and $|a_{{22}}|$, so $\|A\|_2 = \max |a_{{ii}}|$.
    """
    else:
        _kappa = "∞"
        _text = rf"""
    $\det A = {_det:.3g}$: $A$ is singular and squeezes the plane onto a
    line (or a point). Some unit vector is mapped to 0, the smallest
    stretch is 0 and $\kappa(A) = \infty$.
    """
    viz.experiment(
        [sph_a11, sph_a12, sph_a21, sph_a22, sph_p],
        _fig,
        mo.md(_text),
        readout=(f"κ_{sph_p.value}(A) = max / min stretch", _kappa),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 The perturbation theorem at work

    Random perturbations $\delta A$, $\delta b$ of relative size exactly
    $\varepsilon$ (in the $\infty$-norm), several for every
    $\varepsilon$, and the observed relative change of $x$ against the bound
    $2\varepsilon\kappa / (1 - \varepsilon\kappa)$.
    """)
    return


@app.cell
def _(mo):
    pert_matrix = mo.ui.dropdown(
        ["Hilbert, n = 4", "Hilbert, n = 7", "random 6 × 6"],
        value="Hilbert, n = 4",
        label="matrix",
    )
    pert_k = mo.ui.slider(1, 14, value=8, label="ε = 10^-k, k", show_value=True)
    return pert_k, pert_matrix


@app.cell(hide_code=True)
def _(cd, ld, mo, np, pert_k, pert_matrix, plt, viz):
    if pert_matrix.value.startswith("Hilbert"):
        _A = ld.hilbert(int(pert_matrix.value[-1]))
    else:
        _A = np.random.default_rng(6).standard_normal((6, 6))
    _b = _A @ np.ones(_A.shape[0])
    _kappa = cd.condition_number(_A, np.inf)
    _top = np.log10(0.9 / _kappa)
    _epss = np.logspace(-15, _top, 14)
    _trials = 20
    _obs = np.array(
        [cd.perturbed_solve_errors(_A, _b, _e, trials=_trials, rng=1) for _e in _epss]
    )
    _bound = np.array([cd.perturbation_bound(_kappa, _e) for _e in _epss])

    _fig, _ax = plt.subplots(figsize=(7, 4.2))
    _ax.loglog(
        np.repeat(_epss, _trials),
        _obs.ravel(),
        ".",
        color=viz.COLORS["faint"],
        markersize=4,
    )
    _ax.loglog(
        _epss,
        np.median(_obs, axis=1),
        "o-",
        markersize=4,
        color=viz.COLORS["error"],
        label=f"observed (median of {_trials})",
    )
    _ax.loglog(
        _epss,
        _bound,
        "-",
        color=viz.COLORS["condition"],
        linewidth=2,
        label=r"bound $2\varepsilon\kappa / (1 - \varepsilon\kappa)$",
    )
    _ax.axvline(1 / _kappa, color=viz.COLORS["guide"], linestyle="--", linewidth=1)
    _ax.text(
        1 / _kappa,
        1e-14,
        r"  $\varepsilon = 1/\kappa$",
        fontsize=8,
        color=viz.COLORS["guide"],
    )
    _ek = 10.0**-pert_k.value
    _ax.axvline(_ek, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax.set(
        xlabel=r"relative perturbation $\varepsilon$",
        ylabel=r"$\|\delta x\|_\infty / \|x\|_\infty$",
        title=f"{pert_matrix.value}, κ∞ = {_kappa:.2e}",
        ylim=(1e-16, 1e3),
    )
    _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()

    _ratio = np.median(np.median(_obs, axis=1) / _bound)
    # the sharp bound for this b is eps kappa (1 + r) / (1 - eps kappa)
    _x = ld.gauss_solve(_A, _b)
    _r = np.max(np.abs(_b)) / (cd.induced_norm(_A, np.inf) * np.max(np.abs(_x)))
    if np.isclose(_r, 1.0):
        _reach = (
            r"only perturbations aligned with the worst directions come close "
            r"to the bound, and even they only because here "
            r"$\|b\|_\infty = \|A\|_\infty \|x\|_\infty$ (true for every "
            r"Hilbert matrix with $x = (1, \dots, 1)$: its entries are positive)"
        )
    else:
        _reach = (
            rf"here $\|b\|_\infty / (\|A\|_\infty \|x\|_\infty) = "
            rf"{_r:.2f} < 1$, so for this $b$ the bound tightens to "
            rf"$\varepsilon\kappa\,(1 + {_r:.2f}) / (1 - \varepsilon\kappa)$, "
            rf"and no perturbation can exceed {(1 + _r) / 2:.0%} of the "
            r"plotted one"
        )
    _below = np.mean(_obs <= _bound[:, None])
    _where = (
        f"All {_obs.size} observed changes lie below the bound"
        if _below == 1
        else f"{_below:.0%} of the {_obs.size} observed changes lie below the bound"
    )
    if _ek * _kappa < 1:
        _read = f"{cd.perturbation_bound(_kappa, _ek):.2e}"
        _at = (
            rf"At $\varepsilon = 10^{{-{pert_k.value}}}$, "
            rf"$\varepsilon\kappa = {_ek * _kappa:.2g}$ and the bound is "
            f"{_read}."
        )
    else:
        _read = "none (εκ ≥ 1)"
        _at = (
            rf"At $\varepsilon = 10^{{-{pert_k.value}}}$, "
            rf"$\varepsilon\kappa = {_ek * _kappa:.2g} \ge 1$: $A + \delta A$ may "
            "be singular, and the theorem says nothing."
        )
    viz.experiment(
        [pert_matrix, pert_k],
        _fig,
        mo.md(rf"""
    {_where} ({_trials} random perturbations for each of {_epss.size}
    values of $\varepsilon$), and both grow linearly in
    $\varepsilon$ with the factor $\kappa$: this matrix costs about
    {np.log10(_kappa):.0f} of the 16 digits. Random perturbations reach
    about {_ratio:.0%} of the bound
    (median); {_reach}. Near $\varepsilon = 1/\kappa$ the denominator
    $1 - \varepsilon\kappa$ goes to 0 and the bound blows up. {_at}
    """),
        readout=("bound at the chosen ε", _read),
    )
    return


@app.cell(hide_code=True)
def _(ld, math, np):
    from fractions import Fraction as _Fraction

    def _hilbert_kappa(n):
        # exact kappa_inf: floating-point cond(H) is itself wrong beyond 1/eps.
        # (H^-1)_ij = (-1)^(i+j) (i+j-1) C(n+i-1, n-j) C(n+j-1, n-i)
        # C(i+j-2, i-1)^2 with i, j = 1..n, all integers; the first row of H
        # has the largest row sum
        _inv_norm = max(
            sum(
                (i + j - 1)
                * math.comb(n + i - 1, n - j)
                * math.comb(n + j - 1, n - i)
                * math.comb(i + j - 2, i - 1) ** 2
                for j in range(1, n + 1)
            )
            for i in range(1, n + 1)
        )
        return float(sum(_Fraction(1, j) for j in range(1, n + 1)) * _inv_norm)

    # Hilbert data: x_true = ones, b = H x_true, tolerance off (see below)
    hilbert_ns = np.arange(2, 15)
    hilbert_cond, hilbert_err, hilbert_res = [], [], []
    for _n in hilbert_ns:
        _H = ld.hilbert(int(_n))
        _x_true = np.ones(_n)
        _b = _H @ _x_true
        _x = ld.gauss_solve(_H, _b, tol=0.0)
        hilbert_cond.append(_hilbert_kappa(int(_n)))
        hilbert_err.append(np.max(np.abs(_x - _x_true)) / np.max(np.abs(_x_true)))
        hilbert_res.append(
            np.max(np.abs(_b - _H @ _x))
            / (np.max(np.sum(np.abs(_H), axis=1)) * np.max(np.abs(_x)))
        )
    hilbert_cond = np.array(hilbert_cond)
    hilbert_err = np.array(hilbert_err)
    hilbert_res = np.array(hilbert_res)  # exact zeros included
    return hilbert_cond, hilbert_err, hilbert_ns, hilbert_res


@app.cell(hide_code=True)
def _(
    eps,
    hilbert_cond,
    hilbert_err,
    hilbert_ns,
    hilbert_res,
    ld,
    mo,
    np,
    plt,
    viz,
):
    try:
        ld.lu_partial_pivot(ld.hilbert(13))
        _msg = "no error"
    except ValueError as _exc:
        _msg = str(_exc)

    _fig, _ax = plt.subplots(figsize=(7, 5.0))
    _ax.semilogy(
        hilbert_ns,
        hilbert_cond,
        "o-",
        markersize=4,
        color=viz.COLORS["condition"],
        label="cond(H), exact",
    )
    _ax.semilogy(
        hilbert_ns,
        hilbert_err,
        "o-",
        markersize=4,
        color=viz.COLORS["error"],
        label="rel. error",
    )
    # an exact zero residual is drawn at eps / 100 as an open circle
    _res_floor = eps / 100
    _zero = hilbert_res == 0
    _ax.semilogy(
        hilbert_ns,
        np.maximum(hilbert_res, _res_floor),
        "o-",
        markersize=4,
        color=viz.COLORS["residual"],
        label="rel. residual",
    )
    _ax.semilogy(
        hilbert_ns[_zero],
        np.full(int(_zero.sum()), _res_floor),
        "o",
        markersize=5,
        color=viz.COLORS["residual"],
        markerfacecolor=viz.SURFACE,
        label="residual exactly 0, drawn at eps / 100",
        zorder=5,
    )
    _ax.axhline(1 / eps, color=viz.GRAY, linestyle="--", linewidth=1)
    _ax.axhline(eps, color=viz.GRAY, linestyle="--", linewidth=1)
    _ax.text(2, 1 / eps * 3, "1 / eps", color=viz.TEXT_SECONDARY, fontsize=8)
    _ax.text(14, eps * 3, "eps", color=viz.TEXT_SECONDARY, fontsize=8, ha="right")
    _ax.axvline(13, color=viz.GRAY, linestyle=":", linewidth=1)
    _ax.set(
        xlabel="n", ylabel="(dimensionless)", title="Hilbert matrix: residual vs. error"
    )
    # below the axes: inside, every free corner is crossed by a curve
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    _fig.tight_layout()

    _n12 = int(np.argmax(hilbert_ns == 12))
    _rel = hilbert_err / (hilbert_cond * eps)
    # the floating-point cond of the largest H, against the exact one
    _np_cond = np.linalg.cond(ld.hilbert(int(hilbert_ns[-1])), np.inf)
    _zero_ns = ", ".join(str(_v) for _v in hilbert_ns[_zero])
    _zero_text = (
        f" At $n = {_zero_ns}$ the residual is exactly 0; a log axis cannot "
        f"show 0, so those points are open circles at eps / 100."
        if _zero.any()
        else ""
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 ★ A small residual is not a small error

    The Hilbert matrix $H_{ij} = 1/(i + j - 1)$, $i, j = 1, \dots, n$, is
    the classic ill-conditioned matrix. Solve $Hx = b$ with
    $b = H \cdot (1, \dots, 1)^T$ for $n = 2, \dots, 14$ and compare the
    relative error with the relative residual
    $\|b - H\tilde x\|_\infty / (\|H\|_\infty \|\tilde x\|_\infty)$
    ($\operatorname{cond}$ in the $\infty$-norm).
    """),
            viz.experiment(
                [],
                _fig,
                mo.md(rf"""
    From $n = 13$ on, `lu_partial_pivot` with its default tolerance refuses:
    *"{_msg}"*. The data above was computed with `tol=0.0` to look past
    that refusal. The residual stays at machine precision or below for
    every $n$ (largest {hilbert_res.max():.1e}), the solver is backward
    stable and does everything right: at $n = 12$ the computed $\tilde x$
    is the exact solution of a system whose matrix is changed by a
    relative {hilbert_res[_n12]:.0e} (in the $\infty$-norm).{_zero_text}
    The error grows with $\operatorname{{cond}}(H)$ anyway and stays
    between {_rel.min():.3f} and {_rel.max():.2f} times
    $\operatorname{{cond}}(H) \cdot \text{{eps}}$. (The plotted cond is
    exact, from the closed-form integer inverse of $H$. Beyond 1/eps the
    floating-point `np.linalg.cond` is itself inaccurate: at
    $n = {hilbert_ns[-1]}$ it gives {_np_cond:.2e} instead of
    {hilbert_cond[-1]:.2e}.) cond passes 1/eps at
    $n = {hilbert_ns[np.argmax(hilbert_cond > 1 / eps)]}$, and from
    $n = {hilbert_ns[np.argmax(hilbert_err >= 1)]}$ on the error exceeds
    100 %. "The test passes" in the sense of a small residual says nothing
    about the answer unless the condition number is small. Check both.
    """),
                readout=(
                    "n = 12: residual / error",
                    f"{hilbert_res[_n12]:.0e} / {hilbert_err[_n12]:.0e}",
                ),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.6 Scaling the rows

    A system whose first equation is written in other units (say
    millimetres instead of metres) has the first row of $A$ multiplied by
    $10^s$. The solution does not change, but $\kappa_\infty(A)$ does.
    Row equilibration divides every row by its absolute row sum,
    $D = \operatorname{diag}(1 / \sum_j |a_{ij}|)$, and solves
    $(DA)x = Db$.
    """)
    return


@app.cell
def _(mo):
    scale_s = mo.ui.slider(
        0, 12, value=6, label="row 1 scaled by 10^s, s", show_value=True
    )
    return (scale_s,)


@app.cell(hide_code=True)
def _(cd, mo, np, plt, scale_s, viz):
    _B = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])

    def _scaled(s):
        _M = _B.copy()
        _M[0] *= 10.0**s
        return _M

    _ss = np.arange(0, 13)
    _before = [cd.condition_number(_scaled(_s), np.inf) for _s in _ss]
    _after = [
        cd.condition_number(
            cd.row_equilibration(_scaled(_s))[:, None] * _scaled(_s), np.inf
        )
        for _s in _ss
    ]
    _fig, _ax = plt.subplots(figsize=(7, 3.6))
    _ax.semilogy(
        _ss,
        _before,
        "o-",
        markersize=4,
        color=viz.COLORS["nopivot"],
        label=r"$\kappa_\infty(A)$",
    )
    _ax.semilogy(
        _ss,
        _after,
        "o-",
        markersize=4,
        color=viz.COLORS["pivot"],
        label=r"$\kappa_\infty(DA)$, rows equilibrated",
    )
    _ax.axvline(scale_s.value, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax.set(xlabel="s", ylabel="condition number", title="One row in other units")
    _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()
    _k = scale_s.value
    viz.experiment(
        [scale_s],
        _fig,
        mo.md(rf"""
    At $s = {_k}$: $\kappa_\infty(A) = {_before[_k]:.3g}$, after the
    scaling $\kappa_\infty(DA) = {_after[_k]:.3g}$, the same for every
    $s$: the large condition number was an artefact of the units, not a
    property of the physics. In the $\infty$-norm row equilibration is
    even optimal among all row scalings. It cannot repair a matrix that
    is ill-conditioned for real (try it on the Hilbert matrix: its rows
    are already balanced). Multiplying by such an $M$ is the simplest
    *preconditioner*; Chapter 6 uses much stronger ones to speed up
    conjugate gradients.
    """),
        readout=("κ∞ before / after", f"{_before[_k]:.2g} / {_after[_k]:.2g}"),
    )
    return


@app.cell(hide_code=True)
def _(fast, ld, mo, np, plt, time, viz):
    _n = 200
    _rng = np.random.default_rng(12)
    _A = _rng.standard_normal((_n, _n))
    _ks = np.array([1, 2, 5, 10, 20, 50])
    _Bs = [_rng.standard_normal((_n, _k)) for _k in _ks]

    def _again(B):
        for _j in range(B.shape[1]):
            ld.gauss_solve(_A, B[:, _j])

    def _once(B):
        ld.lu_solve(*ld.lu_partial_pivot(_A), B)

    # rounds over all k, best of the rounds: a busy moment spoils one
    # round of one point, not the whole curve
    _t_refactor = np.full(_ks.size, np.inf)
    _t_once = np.full(_ks.size, np.inf)
    for _round in range(1 if fast else 3):
        for _i, _B in enumerate(_Bs):
            for _fn, _t in ((_again, _t_refactor), (_once, _t_once)):
                _start = time.perf_counter()
                _fn(_B)
                _t[_i] = min(_t[_i], time.perf_counter() - _start)

    _flops_lu = 2 / 3 * _n**3
    _model_once = _t_once[0] * (_flops_lu + 2 * _ks * _n**2) / (_flops_lu + 2 * _n**2)
    _measured = (
        "Each time is measured once."
        if fast
        else "Each time is the best of 3 rounds over all $k$."
    )
    _grow = _t_once[-1] / _t_once[0]
    _grow_model = _model_once[-1] / _model_once[0]
    if _grow < _grow_model:
        _flat = (
            f"The measured factor-once time grows by a factor {_grow:.2f} "
            f"from $k = 1$ to {_ks[-1]}, less than the {_grow_model:.2f} of "
            "the flop model: `lu_solve` treats all $k$ right-hand sides "
            "together, one vector-matrix product per row, so its $2kn^2$ "
            "flops cost less per flop than those of the elimination."
        )
    else:
        _flat = (
            f"The measured factor-once time grows by a factor {_grow:.2f} "
            f"from $k = 1$ to {_ks[-1]}, the flop model predicts "
            f"{_grow_model:.2f}."
        )
    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.loglog(
        _ks,
        _t_refactor,
        "o-",
        markersize=5,
        color=viz.COLORS["refactor"],
        label="eliminate again for every b",
    )
    _ax.loglog(
        _ks,
        _t_once,
        "o-",
        markersize=5,
        color=viz.COLORS["factor_once"],
        label="factor once, then lu_solve",
    )
    _ax.loglog(
        _ks,
        _t_refactor[0] * _ks,
        "--",
        color=viz.GRAY,
        linewidth=1.2,
        label=r"model $k \cdot \frac{2}{3}n^3$",
    )
    _ax.loglog(
        _ks,
        _model_once,
        ":",
        color=viz.GRAY,
        linewidth=1.5,
        label=r"model $\frac{2}{3}n^3 + 2kn^2$",
    )
    _ax.set(
        xlabel="number of right-hand sides k",
        ylabel="time [s]",
        title=f"k systems with the same matrix, n = {_n}",
    )
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.7 Factor once, solve often
    """),
            viz.experiment(
                [],
                _fig,
                mo.md(rf"""
    For $k = {_ks[-1]}$ right-hand sides: {_t_refactor[-1] * 1e3:.0f} ms when
    eliminating again each time, {_t_once[-1] * 1e3:.0f} ms when factoring
    once. The expensive $O(n^3)$ part does not depend on $b$. After one
    factorisation a new right-hand side costs only two triangular solves.
    That is why inverse iteration (Chapter 7) and implicit ODE solvers
    (Chapter 5) factor once and reuse $L$ and $R$. Computing $A^{{-1}}$
    instead buys nothing: it costs $2n^3$ flops, three times the
    factorisation, a product $A^{{-1}}b$ costs the same $2n^2$ as the two
    triangular solves, and its residual need not be near eps.

    {_flat} {_measured}
    """),
                readout=(
                    f"k = {_ks[-1]}: again / once",
                    f"{_t_refactor[-1] * 1e3:.0f} ms / {_t_once[-1] * 1e3:.0f} ms",
                ),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fast, ld, mo, np, plt, time, viz):
    def _best(fn, repeats=3):
        _t = np.inf
        for _ in range(repeats):
            _s = time.perf_counter()
            fn()
            _t = min(_t, time.perf_counter() - _s)
        return _t

    def _lu_flops(n):
        # step with m = n - k rows below the pivot: m divisions, m^2 mult + sub
        return sum(_m + 2 * _m**2 for _m in range(1, n))

    def _chol_flops(n):
        # column j: a dot product of length j, a subtraction and a root for
        # g_jj, and the same plus a division for each of the n - j - 1 below
        return sum((2 * _j + 1) * (n - _j) for _j in range(n))

    _ns = np.array([5, 10, 20, 50, 100, 200, 500, 1000])
    _lu = np.array([_lu_flops(int(_n)) for _n in _ns], dtype=float)
    _ch = np.array([_chol_flops(int(_n)) for _n in _ns], dtype=float)
    _fig, _axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    _ax = _axes[0]
    _ax.loglog(
        _ns, _lu, "o-", markersize=4, color=viz.COLORS["series_1"], label="LU, counted"
    )
    _ax.loglog(
        _ns,
        _ch,
        "o-",
        markersize=4,
        color=viz.COLORS["series_2"],
        label="Cholesky, counted",
    )
    _ax.loglog(
        _ns,
        2 / 3 * _ns**3.0,
        ":",
        color=viz.COLORS["guide"],
        label=r"$\frac{2}{3}n^3$ and $\frac{1}{3}n^3$",
    )
    _ax.loglog(_ns, 1 / 3 * _ns**3.0, ":", color=viz.COLORS["guide"])
    _ax.set(xlabel="n", ylabel="flops", title="operation counts")
    _ax.legend(fontsize=8, loc="upper left")
    _ax = _axes[1]
    _ax.semilogx(_ns, _ch / _lu, "o-", markersize=4, color=viz.COLORS["series_2"])
    _ax.axhline(0.5, color=viz.COLORS["guide"], linestyle="--", linewidth=1)
    _ax.set(
        xlabel="n", ylabel="Cholesky / LU", ylim=(0.3, 1.0), title="ratio of the counts"
    )
    _fig.tight_layout()

    _tn = 200 if fast else 400
    _B = np.random.default_rng(3).standard_normal((_tn, _tn))
    _S = _B @ _B.T + _tn * np.eye(_tn)
    _t_ratio = _best(lambda: ld.cholesky(_S)) / _best(lambda: ld.lu_partial_pivot(_S))

    _sym = np.array([[1.0, 3.0], [3.0, 2.0]])
    try:
        ld.cholesky(_sym)
        _chol_msg = "no error"
    except ValueError as _exc:
        _chol_msg = str(_exc)
    _L, _d = ld.ldlt(_sym)
    mo.vstack(
        [
            mo.md(r"""
    ### 4.8 Symmetric positive definite: half the work

    Counted flops of `lu_partial_pivot` (without the comparisons of the
    pivot search) and of `cholesky`, step by step as the two loops do
    them.
    """),
            viz.experiment(
                [],
                _fig,
                mo.md(rf"""
    Both counts grow like $n^3$, and their ratio falls from
    {_ch[0] / _lu[0]:.2f} at $n = {_ns[0]}$ to {_ch[-1] / _lu[-1]:.3f} at
    $n = {_ns[-1]}$, towards $\tfrac{{1}}{{2}}$: Cholesky exploits the
    symmetry and computes only one triangle. Neither needs pivoting on an
    SPD matrix. Measured times say less here: at $n = {_tn}$ our Cholesky
    takes {_t_ratio:.2f} of the time of our LU, because the two codes use
    NumPy differently (matrix-vector products against one rank-1 update
    per step); Chapter 8 explains why equal flops can take very
    different times. On the symmetric but indefinite
    $\begin{{pmatrix}} 1 & 3 \\ 3 & 2 \end{{pmatrix}}$ Cholesky stops:
    *"{_chol_msg}"*, while `ldlt` returns $d = ({_d[0]:.3g}, {_d[1]:.3g})$
    with $\ell_{{21}} = {_L[1, 0]:.3g}$: one negative pivot reveals the
    indefiniteness.
    """),
                readout=(
                    f"flops Cholesky / LU at n = {_ns[-1]}",
                    f"{_ch[-1] / _lu[-1]:.3f}",
                ),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fast, ld, np, time):
    # timings for the structure experiment: tridiagonal systems of growing n
    def _best_time(fn, repeats=3):
        _t = np.inf
        for _ in range(repeats):
            _s = time.perf_counter()
            fn()
            _t = min(_t, time.perf_counter() - _s)
        return _t

    struct_ns = [100, 200, 400] if fast else [100, 200, 400, 800]
    struct_times = {"thomas": [], "band": [], "dense": []}
    for _n in struct_ns:
        _lo, _di, _up = np.ones(_n - 1), 4 * np.ones(_n), -np.ones(_n - 1)
        _T = np.diag(_di) + np.diag(_lo, -1) + np.diag(_up, 1)
        _b = np.ones(_n)
        struct_times["thomas"].append(
            _best_time(lambda lo=_lo, di=_di, up=_up, b=_b: ld.thomas(lo, di, up, b))
        )
        struct_times["band"].append(
            _best_time(lambda T=_T, b=_b: ld.band_solve(T, b, 1, 1))
        )
        struct_times["dense"].append(
            _best_time(lambda T=_T, b=_b: ld.gauss_solve(T, b), 1)
        )
    return struct_ns, struct_times


@app.cell(hide_code=True)
def _(mo, struct_n):
    mo.md(rf"""
    ### 4.9 Structure and fill-in

    Five sparsity patterns of size ${struct_n} \times {struct_n}$, all diagonally
    dominant (so no pivoting is needed), and the pattern of $L + R$
    after elimination without pivoting: dark dots are nonzeros of $A$,
    orange ones the fill-in, entries that are zero in $A$ but not in
    $L + R$.
    """)
    return


@app.cell
def _(mo):
    struct_pattern = mo.ui.dropdown(
        [
            "tridiagonal",
            "band p = 2, q = 3",
            "block diagonal",
            "arrow, dense first row and column",
            "arrow, dense last row and column",
        ],
        value="arrow, dense first row and column",
        label="pattern",
    )
    struct_n = 30  # size of the patterns
    return struct_n, struct_pattern


@app.cell(hide_code=True)
def _(
    ld,
    mo,
    np,
    plt,
    struct_n,
    struct_ns,
    struct_pattern,
    struct_times,
    viz,
):
    from matplotlib.ticker import NullFormatter as _NullFormatter

    _n = struct_n
    _i, _j = np.indices((_n, _n))
    _name = struct_pattern.value
    if _name == "tridiagonal":
        _mask = np.abs(_i - _j) <= 1
    elif _name.startswith("band"):
        _mask = (_i - _j <= 2) & (_j - _i <= 3)
    elif _name == "block diagonal":
        _mask = (_i // 6) == (_j // 6)
    elif "first" in _name:
        _mask = (_i == _j) | (_i == 0) | (_j == 0)
    else:
        _mask = (_i == _j) | (_i == _n - 1) | (_j == _n - 1)
    _A = np.where(_mask, -1.0, 0.0)
    np.fill_diagonal(_A, 0.0)
    np.fill_diagonal(_A, np.sum(np.abs(_A), axis=1) + 1.0)
    _L, _R = ld.lu_nopivot(_A)
    _F = np.abs(np.tril(_L, -1) + _R) > 1e-14
    _fill = int(np.count_nonzero(_F & ~_mask))
    _p, _q = ld.bandwidth(_A)

    _fig, _axes = plt.subplots(
        1, 3, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1, 1, 1.3]}
    )
    for _ax, _M, _title in (
        (_axes[0], _mask, f"A: {int(np.count_nonzero(_mask))} nonzeros"),
        (_axes[1], _F, f"L + R: {int(np.count_nonzero(_F))} nonzeros"),
    ):
        _r, _c = np.nonzero(_M)
        _ax.scatter(_c, _r, s=6, color=viz.COLORS["mesh"])
        if _M is _F:
            _rf, _cf = np.nonzero(_F & ~_mask)
            _ax.scatter(_cf, _rf, s=6, color=viz.COLORS["series_1"])
        _ax.set(xlim=(-1, _n), ylim=(_n, -1), aspect="equal", title=_title)
        _ax.set_xticks([])
        _ax.set_yticks([])
    _ax = _axes[2]
    # series_1 (orange) is the fill-in on the left, so the timings use others
    for _key, _role, _label in (
        ("thomas", "series_3", "thomas"),
        ("band", "series_2", "band_solve, p = q = 1"),
        ("dense", "series_4", "gauss_solve (dense)"),
    ):
        _ax.loglog(
            struct_ns,
            struct_times[_key],
            "o-",
            markersize=4,
            color=viz.COLORS[_role],
            label=_label,
        )
    _ax.set(xlabel="n", ylabel="time [s]", title="tridiagonal systems")
    _ax.set_xticks(struct_ns, [str(_v) for _v in struct_ns])
    _ax.xaxis.set_minor_formatter(_NullFormatter())
    _ax.legend(fontsize=7, loc="upper left")
    _fig.tight_layout()

    _slope = {
        _k: np.polyfit(np.log(struct_ns), np.log(struct_times[_k]), 1)[0]
        for _k in struct_times
    }
    viz.experiment(
        [struct_pattern],
        _fig,
        mo.md(rf"""
    This pattern has bandwidth $(p, q) = ({_p}, {_q})$, and elimination
    creates {_fill} new nonzeros (orange, fill-in). Band and block
    patterns keep their shape: $L$ and $R$ never leave the band. The
    arrow with the dense row and column *first* fills the whole matrix in
    the first step, the same arrow with them *last* creates no fill-in at
    all: only the order of the unknowns differs. Sparse direct solvers
    therefore reorder the unknowns before they factor. On the right, the
    measured slopes for tridiagonal systems: Thomas {_slope["thomas"]:.1f},
    the band solver {_slope["band"]:.1f} (its arithmetic is linear in
    $n$, but it keeps the matrix in a dense array and scans all $n^2$
    entries once to find the band), dense elimination
    {_slope["dense"]:.1f} (its $n^3$ is not fully visible yet at these
    sizes, the overhead per step still counts).
    """),
        readout=("fill-in entries", str(_fill)),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **Without pivoting, Gaussian elimination is unstable even for
       harmless matrices.** One tiny pivot ruins a well-conditioned
       $2 \times 2$ system, in double precision and in a few decimal
       digits alike; partial pivoting fixes it in practice.
    2. **The condition number decides what any solver can achieve.**
       Relative perturbations $\varepsilon$ of $A$ and $b$ move $x$ by up
       to $2\varepsilon\kappa(A)/(1 - \varepsilon\kappa(A))$. A stable
       solver delivers relative residuals near eps, but the error can be
       $\kappa(A)$ times larger: check both.
    3. **Factor once, solve often, and use the structure.** The
       $\tfrac{2}{3}n^3$ of the factorisation is paid once, every further
       right-hand side costs $O(n^2)$; SPD matrices need half of it
       (Cholesky), band matrices only $O(npq)$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _n = 1000
    _costs = [
        ("LU with partial pivoting", 2 / 3 * _n**3),
        ("Cholesky (SPD only)", 1 / 3 * _n**3),
        ("QR, Householder", 4 / 3 * _n**3),
        ("QR, Givens", 2 * _n**3),
        ("inverse $A^{-1}$", 2 * _n**3),
    ]
    _table = "| factorisation | flops at $n = 1000$ | relative to LU |\n|---|---|---|\n"
    _table += "".join(
        f"| {_name} | {_c:.2g} | {_c / _costs[0][1]:.1f} |\n" for _name, _c in _costs
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 6. Connections to other chapters

    - **Chapter 1, stability vs. condition.** Experiments 4.1 and 4.2 are
      an unstable algorithm on a well-conditioned problem, 4.5 a stable
      algorithm on an ill-conditioned one; 4.2 also redoes the
      $t$-digit arithmetic of Chapter 1 by hand.
    - **Chapter 2, interpolation and least squares.** The spline system is
      tridiagonal (a Thomas solver does it in $O(n)$), the normal equations
      are symmetric positive definite for a matrix of full column rank
      (Cholesky), and the QR least squares
      solver ends in the `back_substitution` of this chapter.
    - **Chapter 6, iterative methods.** For large sparse systems the
      $O(n^3)$ of elimination and the fill-in of $L$ and $R$ are too
      expensive; iterative methods only need matrix-vector products, and
      preconditioners (Experiment 4.6 is the simplest one) speed them up.
    - **Chapter 7, eigenvalues.** Inverse iteration solves one system per
      step with the same matrix: factor once, as in 4.7. Givens rotations
      and the singular values behind $\|A\|_2$ come from there too.
    - **Chapter 8, hardware.** The same flops can run at very different
      speeds (Experiment 4.8); Chapter 8 explains the cache side of it.
    - **[Bonus: Speed of Elimination](../04_bonus_direct_solvers/).** It
      times the same LU live as Python loops, as a vectorised update and
      through LAPACK: one $O(n^3)$ algorithm, runtimes orders of magnitude
      apart.
    """),
            mo.accordion(
                {
                    "LU or QR for many square systems?": mo.md(
                        rf"""
    $A = QR$ with $Q$ orthogonal also solves $Ax = b$: $Rx = Q^T b$.
    Leading-order flop counts for a dense $n \times n$ matrix:

    {_table}
    QR needs no pivoting, and since $\|Q\|_2 = \|Q^{{-1}}\|_2 = 1$ the
    orthogonal factor never amplifies errors: $\kappa_2(R) =
    \kappa_2(A)$, and there is no growth factor to worry about. LU with
    partial pivoting is about twice as cheap and in practice just as
    accurate, so for many systems where runtime counts it is the method
    of choice; QR is the safe choice for least squares (Chapter 2) and
    where pivoting is unwelcome. Givens rotations skip the zeros a matrix
    already has below its diagonal: an upper Hessenberg matrix needs only
    $n - 1$ of them instead of $n(n-1)/2$.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(4),
        value=exercises.names(4)[0],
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
    typical mistake (a forgotten pivot, row and column sums swapped, a
    missing division by the diagonal, ...) gets a hint instead of just a
    cross.
    "Printable worksheet" downloads a PDF with six exercises and a
    separate solution page, ready to print.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([4], count=6, seed=practice_new.value),
        filename="worksheet_chapter_4.pdf",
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
