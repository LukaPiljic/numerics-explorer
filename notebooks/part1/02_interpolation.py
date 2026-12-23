import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 2 - Interpolation",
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
    from numprog.part1.ch02_interpolation import least_squares as ls

    return ft, ip, ls, mo, viz


@app.cell
def _(mo, viz):
    import inspect
    from fractions import Fraction

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    eps = np.finfo(float).eps

    def runge(x):
        """The classic troublemaker: smooth, but with poles at x = +-0.2i."""
        return 1.0 / (1.0 + 25.0 * np.asarray(x) ** 2)

    def triangle(labels, columns, mark=(), new=()):
        """A triangle scheme (divided differences, Neville) as a table.

        labels[i] names data row i; columns[k][i] is the entry of order k
        built from rows i, ..., i + k. It stands in row i, column k, so the
        table fills the upper left and the last column holds one entry at
        the top right. Each entry comes from its left neighbour (arrow ->)
        and the entry below that (arrow up-right). Entries (k, i) in mark
        are drawn in orange (the result), those in new in blue (added by a
        new node).
        """
        cell = "padding:0.15rem 0.45rem; white-space:nowrap; text-align:center"
        muted = f"color:{viz.TEXT_SECONDARY}"
        html = [
            f"<div style='grid-row:1; grid-column:1; {cell}; {muted};"
            f" border-bottom:1px solid {viz.COLORS['guide']}'>node</div>"
        ]
        html += [
            f"<div style='grid-row:1; grid-column:{2 * k + 2} / span 2; {cell};"
            f" {muted}; font-size:0.78rem; text-align:left;"
            f" border-bottom:1px solid {viz.COLORS['guide']}'>k = {k}</div>"
            for k in range(len(columns))
        ]
        for i, label in enumerate(labels):
            color = viz.COLORS["added_node"] if (0, i) in new else viz.TEXT_SECONDARY
            html.append(
                f"<div style='grid-row:{2 * i + 2}; grid-column:1; {cell};"
                f" color:{color}; border-right:1px solid {viz.COLORS['guide']}'>"
                f"{label}</div>"
            )
            html.append(
                f"<div style='grid-row:{2 * i + 3}; grid-column:1;"
                f" border-right:1px solid {viz.COLORS['guide']}'></div>"
            )
        for k, column in enumerate(columns):
            for i, entry in enumerate(column):
                color, weight = viz.TEXT, 400
                if (k, i) in mark:
                    color, weight = viz.COLORS["result"], 700
                elif (k, i) in new:
                    color, weight = viz.COLORS["added_node"], 600
                html.append(
                    f"<div style='grid-row:{2 * i + 2}; grid-column:{2 * k + 2};"
                    f" {cell}; color:{color}; font-weight:{weight}'>{entry}</div>"
                )
                if k + 1 < len(columns) and i < len(columns[k + 1]):
                    arrow = (
                        viz.COLORS["added_node"]
                        if (k + 1, i) in new
                        else viz.TEXT_SECONDARY
                    )
                    html.append(
                        f"<div style='grid-row:{2 * i + 2};"
                        f" grid-column:{2 * k + 3}; color:{arrow};"
                        " font-size:1.15rem; line-height:1'>→</div>"
                        f"<div style='grid-row:{2 * i + 3};"
                        f" grid-column:{2 * k + 3}; color:{arrow};"
                        " font-size:1.15rem; line-height:1'>↗</div>"
                    )
        return mo.Html(
            "<div style='display:inline-grid; justify-content:start;"
            " align-items:center; justify-items:center;"
            f" grid-template-columns:repeat({len(columns)}, auto auto);"
            " grid-template-rows:auto;"
            f" grid-auto-rows:minmax(0.9rem, auto);"
            " font-family:var(--nx-font-mono, monospace); font-size:0.9rem;"
            " margin:0.4rem 0'>" + "".join(html) + "</div>"
        )

    return Fraction, eps, inspect, np, plt, runge, triangle


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2 · Interpolation, Least Squares, FFT

    Measurements, tables and expensive simulations give us a function only at
    a few points. Interpolation fills the gaps: find a simple function that
    passes *exactly* through the data. Least squares drops the "exactly" and
    fits a simple model to many noisy points. The FFT rewrites data in a
    basis of frequencies, which makes it cheap to analyse and to compress.

    **In this chapter**

    - one polynomial, many ways to write it: monomial, Lagrange, Newton and
      the triangle schemes of Newton and Neville;
    - why more nodes can make it worse (Runge), and what helps: Chebyshev
      nodes and cubic splines;
    - least squares with the normal equations and with QR;
    - trigonometric interpolation, the FFT, convolution and compression.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    Given $n + 1$ points $(x_0, y_0), \dots, (x_n, y_n)$ with distinct
    $x_i$, there is **exactly one** polynomial $p$ of degree $\le n$ with
    $p(x_i) = y_i$ for all $i$. Two different ones would differ by a polynomial
    of degree $\le n$ with $n + 1$ roots, which must be zero.

    So "Lagrange interpolation" and "Newton interpolation" are not two different
    answers. They are two ways to *write down* the same polynomial, in
    different bases. Below, five points are interpolated in three bases. The
    three coefficient vectors look completely different, yet the curves
    coincide. (Only the last entries of the monomial and the Newton form
    agree: both are the coefficient of $x^n$.)
    """)
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, viz):
    _xn = np.array([-2.0, -1.0, 0.5, 1.5, 3.0])
    _yn = np.array([1.0, 3.0, 2.0, -1.0, 2.5])
    _t = np.linspace(-2.3, 3.3, 400)
    _mono = ip.vandermonde_interp(_xn, _yn)
    _newt = ip.divided_differences(_xn, _yn)

    _fig, _ax = plt.subplots(figsize=(7.5, 3.6))
    _ax.plot(
        _t,
        ip.monomial_eval(_mono, _t),
        color=viz.COLORS["monomial"],
        linewidth=5,
        alpha=0.35,
        label="monomial basis",
    )
    _ax.plot(
        _t,
        ip.lagrange_eval(_xn, _yn, _t),
        color=viz.COLORS["lagrange"],
        linewidth=2.5,
        label="Lagrange basis",
    )
    _ax.plot(
        _t,
        ip.newton_eval(_xn, _newt, _t),
        color=viz.COLORS["newton"],
        linewidth=1.5,
        linestyle="--",
        label="Newton basis",
    )
    _ax.plot(_xn, _yn, "o", color=viz.TEXT, zorder=5, label="data")
    _ax.set(xlabel="x", ylabel="p(x)", title="One polynomial, three bases")
    _ax.legend(loc="upper left", ncols=2)
    _fig.tight_layout()

    def _vec(v):
        return ", ".join(f"{c:.3g}" for c in v)

    mo.vstack(
        [
            _fig,
            mo.md(f"""
    | basis | basis functions | coefficients |
    |---|---|---|
    | monomial | $1, x, x^2, \\dots$ | {_vec(_mono)} |
    | Lagrange | $L_0(x), \\dots, L_4(x)$ | {_vec(_yn)} (just the $y_i$) |
    | Newton | $1, (x - x_0), (x - x_0)(x - x_1), \\dots$ | {_vec(_newt)} |

    **What to notice:** the three curves lie exactly on top of each other.
    The basis decides what you have to compute and how rounding errors
    behave, not which polynomial you get.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, viz):
    # Lagrange basis on four nodes: L_j is 1 at x_j and 0 at the other nodes
    _xn = np.array([-1.0, 0.0, 1.5, 3.0])
    _t = np.linspace(-1.2, 3.2, 300)
    _fig, _ax = plt.subplots(figsize=(6.5, 2.6))
    for _j, _c in enumerate(
        [
            viz.COLORS["series_1"],
            viz.COLORS["series_2"],
            viz.COLORS["series_3"],
            viz.COLORS["series_4"],
        ]
    ):
        _e = np.eye(4)[_j]
        _ax.plot(_t, ip.lagrange_eval(_xn, _e, _t), color=_c, label=f"$L_{_j}$")
        _ax.plot(_xn[_j], 1.0, "o", color=_c, zorder=5)
    _ax.plot(_xn, np.zeros(4), "o", color=viz.TEXT, markersize=4, zorder=4)
    _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax.set(xlabel="x", title="Lagrange basis: 1 at its own node, 0 at the others")
    _ax.legend(ncols=4, loc="upper center")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ## 2. Mechanism

    ### 2.1 Three bases, three linear systems

    Every basis turns $p(x_i) = y_i$ into a linear system for the
    coefficients. The basis decides how hard that system is.

    **Monomial basis** $1, x, x^2, \dots$: a full system with the
    *Vandermonde matrix*.

    $$\begin{pmatrix}
    1 & x_0 & x_0^2 & \cdots & x_0^n \\
    1 & x_1 & x_1^2 & \cdots & x_1^n \\
    \vdots & \vdots & \vdots & & \vdots \\
    1 & x_n & x_n^2 & \cdots & x_n^n
    \end{pmatrix}
    \begin{pmatrix} c_0 \\ c_1 \\ \vdots \\ c_n \end{pmatrix}
    =
    \begin{pmatrix} y_0 \\ y_1 \\ \vdots \\ y_n \end{pmatrix}$$
    """),
            mo.md(r"""
    **Lagrange basis**: one polynomial per node,

    $$L_j(x) = \prod_{m \ne j} \frac{x - x_m}{x_j - x_m}
      = \frac{(x - x_0) \cdots (x - x_{j-1})\,(x - x_{j+1}) \cdots (x - x_n)}
             {(x_j - x_0) \cdots (x_j - x_{j-1})\,(x_j - x_{j+1}) \cdots
              (x_j - x_n)} .$$

    It is 1 at its own node and 0 at all others,

    $$L_j(x_i) = \delta_{ij} = \begin{cases} 1, & i = j, \\ 0, & i \ne j, \end{cases}$$

    so the matrix is the identity and the coefficients are the $y_j$
    themselves: $p(x) = \sum_j y_j L_j(x)$.
    """),
            _fig,
            mo.md(r"""
    **Newton basis** $1,\ (x - x_0),\ (x - x_0)(x - x_1), \dots$: the
    $k$-th basis function vanishes at $x_0, \dots, x_{k-1}$, so the matrix is
    *lower triangular*.

    $$\begin{pmatrix}
    1 & 0 & 0 & \cdots & 0 \\
    1 & x_1 - x_0 & 0 & \cdots & 0 \\
    1 & x_2 - x_0 & (x_2 - x_0)(x_2 - x_1) & \cdots & 0 \\
    \vdots & \vdots & \vdots & \ddots & \vdots \\
    1 & x_n - x_0 & (x_n - x_0)(x_n - x_1) & \cdots &
      (x_n - x_0) \cdots (x_n - x_{n-1})
    \end{pmatrix}
    \begin{pmatrix} c_0 \\ c_1 \\ c_2 \\ \vdots \\ c_n \end{pmatrix}
    =
    \begin{pmatrix} y_0 \\ y_1 \\ y_2 \\ \vdots \\ y_n \end{pmatrix}$$

    Forward substitution solves it in $O(n^2)$, organised as the triangle of
    divided differences below.

    | basis | matrix | setup | one evaluation | one more node |
    |---|---|---|---|---|
    | monomial | full | $O(n^3)$ | $O(n)$ (Horner) | solve again |
    | Lagrange | identity | none | $O(n^2)$ | every $L_j$ changes |
    | Newton | lower triangular | $O(n^2)$ | $O(n)$ | one more term |
    """),
            mo.callout(
                mo.md(
                    "**Key idea.** All bases give the same polynomial; they "
                    "differ in cost, in how a new node is added and in how "
                    "rounding errors behave."
                ),
                kind="info",
            ),
        ],
        gap=1.5,
    )
    return


@app.cell
def _(mo):
    dd_add = mo.ui.switch(value=False, label="add the node x₄ = 3")
    mo.md(r"""
    ### 2.2 The triangle scheme of divided differences

    The Newton coefficients are *divided differences*:

    $$f[x_i] = y_i, \qquad
      f[x_i, \dots, x_{i+k}] =
      \frac{f[x_{i+1}, \dots, x_{i+k}] - f[x_i, \dots, x_{i+k-1}]}{x_{i+k} - x_i}.$$

    In the scheme, column $k$ holds the differences of order $k$. Each entry
    is built from its left neighbour ($\rightarrow$) and the entry below
    that ($\nearrow$), and the top row holds the Newton coefficients
    $c_k = f[x_0, \dots, x_k]$.
    """)
    return (dd_add,)


@app.cell(hide_code=True)
def _(Fraction, dd_add, ip, mo, np, plt, triangle, viz):
    _x = [Fraction(v) for v in (-2, -1, 1, 2)]
    _y = [Fraction(v) for v in (4, 1, -1, 2)]
    if dd_add.value:
        _x.append(Fraction(3))
        _y.append(Fraction(-2))
    _cols = [list(_y)]
    for _k in range(1, len(_x)):
        _prev = _cols[-1]
        _cols.append(
            [
                (_prev[_i + 1] - _prev[_i]) / (_x[_i + _k] - _x[_i])
                for _i in range(len(_prev) - 1)
            ]
        )
    _coef = [_c[0] for _c in _cols]
    _subs = "₀₁₂₃₄"
    _tri = triangle(
        [f"x{_subs[_i]} = {_v}" for _i, _v in enumerate(_x)],
        [[str(_e) for _e in _c] for _c in _cols],
        mark={(_k, 0) for _k in range(len(_x))},
        new={(_k, len(_x) - 1 - _k) for _k in range(len(_x))} if dd_add.value else (),
    )

    _t = np.linspace(-2.3, 3.3, 300)
    _xf = np.array([float(v) for v in _x])
    _yf = np.array([float(v) for v in _y])
    _fig, _ax = plt.subplots(figsize=(4.2, 3.0))
    _base = ip.divided_differences(_xf[:4], _yf[:4])
    _ax.plot(
        _t,
        ip.newton_eval(_xf[:4], _base, _t),
        color=viz.COLORS["previous_fit"],
        label="4 nodes",
    )
    if dd_add.value:
        _ax.plot(
            _t,
            ip.newton_eval(_xf, ip.divided_differences(_xf, _yf), _t),
            color=viz.COLORS["added_node"],
            label="5 nodes",
        )
        _ax.plot(_xf[4], _yf[4], "o", color=viz.COLORS["added_node"], zorder=5)
    _ax.plot(_xf[:4], _yf[:4], "o", color=viz.TEXT, zorder=5)
    _ax.set(xlabel="x", ylim=(-6, 8))
    _ax.legend(loc="upper center")
    _fig.tight_layout()

    def _tex(c):
        if c.denominator == 1:
            return str(abs(c.numerator))
        return rf"\frac{{{abs(c.numerator)}}}{{{c.denominator}}}"

    # p(x) one Newton term per line
    _lines = []
    for _k, _c in enumerate(_coef):
        _sign = ("+ " if _c >= 0 else "- ") if _k else ("" if _c >= 0 else "-")
        _fac = "".join(f"(x {'-' if _v >= 0 else '+'} {abs(_v)})" for _v in _x[:_k])
        _head = "p(x) = {} " if _k == 0 else ""
        _lines.append(_head + "& " + _sign + _tex(_c) + r"\," + _fac)
    _pform = r"\begin{aligned}" + r" \\ ".join(_lines) + r"\end{aligned}"
    viz.experiment(
        [dd_add],
        mo.hstack([_tri, _fig], widths=[1.2, 1], align="center"),
        mo.md(f"""
    - **Rule:** each entry is (entry below-left − entry to the left),
      divided by the distance of the outermost nodes it spans,
      $x_{{i+k}} - x_i$.
    - **A new node** adds one row at the bottom and one entry per column
      (blue); the old coefficients stay. That is why the Newton form is
      *incremental*.

    **Result:** the orange top row are the Newton coefficients,

    $${_pform}$$
    """),
        readout=("Newton coefficients", ", ".join(str(_c) for _c in _coef)),
    )
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, viz):
    _n = 9
    _t = np.linspace(-1.0, 1.0, 1001)
    _equi = np.abs(ip.node_polynomial(np.linspace(-1, 1, _n), _t))
    _cheb = np.abs(ip.node_polynomial(ip.chebyshev_nodes(_n), _t))
    _fig, _ax = plt.subplots(figsize=(6.5, 2.6))
    _ax.plot(_t, _equi, color=viz.COLORS["equidistant"], label="equidistant")
    _ax.plot(_t, _cheb, color=viz.COLORS["chebyshev"], label="Chebyshev")
    _ax.set(
        xlabel="x", ylabel="|ω(x)|", title=f"Node polynomial for {_n} nodes on [-1, 1]"
    )
    _ax.legend()
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 2.3 How large is the error?

    For a smooth $f$ and some $\xi$ between the nodes and $x$,

    $$f(x) - p(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\,
      \underbrace{(x - x_0)(x - x_1)\cdots(x - x_n)}_{\omega(x)}.$$

    The function decides the first factor, the nodes only the second, the
    *node polynomial* $\omega$:
    """),
            _fig,
            mo.md(f"""
    - **Equidistant nodes:** $|\\omega|$ is largest in the outer gaps, here
      {_equi.max() / _equi[np.abs(_t) < 0.15].max():.0f} times larger than
      in the middle. If $f^{{(n+1)}}/(n+1)!$ grows fast with $n$, as for
      $1/(1 + 25x^2)$, the error near the ends grows without bound (the
      *Runge effect*, section 4.1).
    - **Chebyshev nodes** cluster towards the ends. The Chebyshev roots
      $x_k = \\cos\\frac{{(2k+1)\\pi}}{{2(n+1)}}$ make $\\max |\\omega|$ as
      small as possible ({_cheb.max():.1e} against {_equi.max():.1e}). The
      Chebyshev extrema $x_k = \\cos\\frac{{k\\pi}}{{n}}$, which include
      $\\pm 1$, are almost as good: $\\max |\\omega|$ is twice as large.
    - **Lebesgue constant:** an error $\\delta$ in the data changes $p(x)$ by
      at most $\\lambda(x)\\,\\delta$, $\\lambda(x) = \\sum_j |L_j(x)|$. Its
      maximum $\\Lambda_n$ depends only on the nodes (section 4.1b).
    """),
            mo.callout(
                mo.md(
                    "**Key idea.** More nodes help only if they are placed "
                    "well: Chebyshev nodes keep $\\omega$ small everywhere."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, viz):
    _t = np.linspace(0, 1, 200)
    _H = ip.cubic_hermite_basis(_t)
    _fig, _ax = plt.subplots(figsize=(6.5, 2.4))
    for _k, (_c, _lab) in enumerate(
        [
            (viz.COLORS["series_1"], "$H_0$: value at 0"),
            (viz.COLORS["series_2"], "$H_1$: slope at 0"),
            (viz.COLORS["series_3"], "$H_2$: value at 1"),
            (viz.COLORS["series_4"], "$H_3$: slope at 1"),
        ]
    ):
        _ax.plot(_t, _H[_k], color=_c, label=_lab)
    _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax.set(xlabel="t", title="Cubic Hermite basis on [0, 1]")
    # outside the axes: the four curves fill the whole box
    _ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 2.4 Splines: low degree, many pieces

    A cubic spline is a separate cubic on each interval, glued so that $s$,
    $s'$ and $s''$ are continuous. Write each piece with its end values and
    end **slopes** $s_i = s'(x_i)$ in the cubic Hermite basis:
    """),
            _fig,
            mo.md(r"""
    $$s(x) = y_i H_0(t) + h\, s_i H_1(t) + y_{i+1} H_2(t) + h\, s_{i+1} H_3(t),
    \qquad t = \frac{x - x_i}{h}.$$

    Values and slopes match automatically. Asking $s''$ to be continuous at
    every interior node gives one equation per node; on equidistant nodes
    with given end slopes $s_0, s_n$ (*clamped*):

    $$\begin{pmatrix}
    4 & 1 & & & \\
    1 & 4 & 1 & & \\
    & \ddots & \ddots & \ddots & \\
    & & 1 & 4 & 1 \\
    & & & 1 & 4
    \end{pmatrix}
    \begin{pmatrix} s_1 \\ s_2 \\ \vdots \\ s_{n-2} \\ s_{n-1} \end{pmatrix}
    =
    \frac{3}{h}
    \begin{pmatrix} y_2 - y_0 \\ y_3 - y_1 \\ \vdots \\
    y_{n-1} - y_{n-3} \\ y_n - y_{n-2} \end{pmatrix}
    -
    \begin{pmatrix} s_0 \\ 0 \\ \vdots \\ 0 \\ s_n \end{pmatrix}$$

    Other boundary conditions change only the first and last rows:

    - *natural* $s''(x_0) = s''(x_n) = 0$: two more rows
      $2 s_0 + s_1 = \frac{3}{h}(y_1 - y_0)$ and
      $s_{n-1} + 2 s_n = \frac{3}{h}(y_n - y_{n-1})$;
    - *periodic* ($y_n = y_0$, $s_n = s_0$): the first row wraps around to
      the last interval, and the matrix gets two corner entries:

    $$\begin{pmatrix}
    4 & 1 & & & 1 \\
    1 & 4 & 1 & & \\
    & \ddots & \ddots & \ddots & \\
    & & 1 & 4 & 1 \\
    1 & & & 1 & 4
    \end{pmatrix}
    \begin{pmatrix} s_0 \\ s_1 \\ \vdots \\ s_{n-2} \\ s_{n-1} \end{pmatrix}
    =
    \frac{3}{h}
    \begin{pmatrix} y_1 - y_{n-1} \\ y_2 - y_0 \\ \vdots \\
    y_{n-1} - y_{n-3} \\ y_n - y_{n-2} \end{pmatrix}$$

    - *not-a-knot*: $s'''$ is continuous at $x_1$ and $x_{n-1}$.

    The band matrix is solved in $O(n)$ by the Thomas algorithm of chapter 4
    (the cyclic one with one rank-one correction).
    """),
            mo.accordion(
                {
                    "The same spline with second derivatives (moments)": mo.md(r"""
    Instead of the slopes one can use the moments $M_i = s''(x_i)$ as
    unknowns. Continuity of $s'$ then gives, on equidistant nodes,

    $$M_{i-1} + 4 M_i + M_{i+1} = \frac{6}{h^2}\,(y_{i+1} - 2 y_i + y_{i-1}),$$

    the same (1 4 1) band with a different right-hand side. On unequal
    spacing, with $h_i = x_{i+1} - x_i$, the row is written multiplied out,

    $$h_{i-1} M_{i-1} + 2 (h_{i-1} + h_i) M_i + h_i M_{i+1}
    = 6 \left(\frac{y_{i+1} - y_i}{h_i} - \frac{y_i - y_{i-1}}{h_{i-1}}\right),$$

    which for $h_i = h$ is the row above multiplied by $h$. Clamped end
    slopes $s_0$, $s_n$ add the rows
    $2 h_0 M_0 + h_0 M_1 = 6 \bigl(\frac{y_1 - y_0}{h_0} - s_0\bigr)$ and
    $h_{n-1} M_{n-1} + 2 h_{n-1} M_n
    = 6 \bigl(s_n - \frac{y_n - y_{n-1}}{h_{n-1}}\bigr)$.
    Both systems describe the same spline; `cubic_spline` uses the moments
    in this general form, `spline_slopes` the slopes, and the tests check
    that they agree.
    """)
                }
            ),
            mo.callout(
                mo.md(
                    "**Key idea.** Splines keep the degree at 3: more nodes "
                    "only shrink $h$, the error falls like $h^4$ (with "
                    "suitable end conditions, section 4.2) and the system "
                    "stays tridiagonal."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ls, mo, np, plt, viz):
    _rng = np.random.default_rng(4)
    _x = np.linspace(0, 4, 9)
    _y = 0.8 * _x - 0.5 + _rng.normal(scale=0.6, size=_x.size)
    _A = np.column_stack([np.ones_like(_x), _x])
    _c = ls.lstsq_qr(_A, _y)
    _fit = _A @ _c
    _fig, _ax = plt.subplots(figsize=(6.0, 2.6))
    _ax.vlines(
        _x, _fit, _y, color=viz.COLORS["lsq_residual"], linewidth=1.2, label="residuals"
    )
    _ax.plot(_x, _y, "o", color=viz.TEXT, zorder=5, label="data")
    _ax.plot(_x, _fit, color=viz.COLORS["lsq_fit"], label="least-squares line")
    _ax.set(xlabel="x", ylabel="y")
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 2.5 Least squares

    With more data than parameters ($A \in \mathbb{R}^{m \times n}$,
    $m > n$) the system $A c = b$ has in general no solution. Instead
    minimise the residual $\lVert A c - b \rVert_2$, the vertical distances
    in the plot:
    """),
            _fig,
            mo.md(r"""
    At the minimum the residual is perpendicular to every column of $A$
    ($A c$ is the orthogonal projection of $b$):

    $$A^\top (b - A c) = 0 \quad\Longleftrightarrow\quad
      \underbrace{A^\top A}_{n \times n}\, c = A^\top b .$$

    These *normal equations* are small, but
    $\operatorname{cond}(A^\top A) = \operatorname{cond}(A)^2$. With
    $A = QR$ it is enough to solve $R c = Q^\top b$, and
    $\operatorname{cond}(R) = \operatorname{cond}(A)$ (section 4.5).
    """),
            mo.accordion(
                {
                    "How QR is computed: Gram–Schmidt and Householder": mo.md(r"""
    - **Gram–Schmidt** builds $Q$ column by column by subtracting
      projections. *Classical* GS takes all coefficients from the original
      column, *modified* GS removes each new direction from the remaining
      columns at once (section 4.5c).
    - **Householder** multiplies $A$ by reflections
      $H = I - 2 v v^\top$ with a unit vector $v$, each mirroring the
      current column $x$ onto the first axis:
      $v = (x - \alpha e_1) / \lVert x - \alpha e_1 \rVert$,
      $\alpha = -\operatorname{sign}(x_1) \lVert x \rVert$. A product of
      reflections is orthogonal to working precision, however
      ill-conditioned $A$ is (section 4.5b).
    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ft, mo, np, plt, viz):
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Rectangle

    _sum, _diff = viz.COLORS["butterfly_sum"], viz.COLORS["butterfly_diff"]

    # one butterfly as a signal-flow graph
    _fb, _ax = plt.subplots(figsize=(6.5, 2.3))
    _ax.plot([0, 1.0], [1, 1], color=viz.TEXT, lw=1.4)
    _ax.plot([0, 0.55], [0, 0], color=viz.TEXT, lw=1.4)
    _ax.add_patch(
        FancyBboxPatch((0.55, -0.17), 0.45, 0.34, boxstyle="round,pad=0.02",
                       fc=viz.SURFACE, ec=viz.TEXT, lw=1.2)
    )  # fmt: skip
    _ax.text(0.775, 0, r"$\cdot\,\omega^j$", ha="center", va="center", fontsize=12)
    _ax.plot([1.0, 2.4], [1, 1], color=_sum, lw=2)
    _ax.plot([1.0, 2.4], [0, 1], color=_sum, lw=2)
    _ax.plot([1.0, 2.4], [1, 0], color=_diff, lw=2)
    _ax.plot([1.0, 2.4], [0, 0], color=_diff, lw=2)
    _ax.text(2.0, 0.07, "−", color=_diff, fontsize=16, ha="center", va="bottom")
    _ax.plot([1.0, 1.0, 2.4, 2.4], [1, 0, 1, 0], "o", color=viz.TEXT, ms=6)
    _ax.text(-0.05, 1, "$a$", ha="right", va="center", fontsize=13)
    _ax.text(-0.05, 0, "$b$", ha="right", va="center", fontsize=13)
    _ax.text(2.5, 1, r"$a + \omega^j b$", color=_sum, va="center", fontsize=13)
    _ax.text(2.5, 0, r"$a - \omega^j b$", color=_diff, va="center", fontsize=13)
    _ax.set(xlim=(-0.35, 3.4), ylim=(-0.45, 1.4))
    _ax.axis("off")
    _ax.set_title("One butterfly: 1 multiplication, 2 additions", fontsize=11)
    _fb.tight_layout()

    # the network for n = 8: sorting phase, then log2(n) combining stages
    _n = 8
    _stages = int(np.log2(_n))
    _order = ft.bit_reversal_permutation(_n)
    _xs, _dx = 1.3, 1.25  # x of the sorted column, width of one stage
    _xe = _xs + _stages * _dx
    _fn, _ax = plt.subplots(figsize=(8.5, 4.4))
    _ax.add_patch(Rectangle((-0.25, -0.8), _xs + 0.15, _n + 0.6,
                            fc=viz.COLORS["shade"], ec="none", zorder=0))  # fmt: skip
    _ax.add_patch(Rectangle((_xs - 0.1, -0.8), _xe - _xs + 0.35, _n + 0.6,
                            fc=viz.COLORS["highlight"], ec="none",
                            zorder=0))  # fmt: skip
    _ax.text(0.55, -0.55, "sorting phase\n(bit reversal)", ha="center",
             va="center", fontsize=9, color=viz.TEXT_SECONDARY)  # fmt: skip
    _ax.text((_xs + _xe) / 2, -0.55, "combining phase (butterflies)",
             ha="center", va="center", fontsize=9,
             color=viz.TEXT_SECONDARY)  # fmt: skip
    for _j in range(_n):  # sample j moves to position rev(j)
        _ax.plot(
            [0, _xs], [_j, _order[_j]], color=viz.COLORS["bit_reversal"], lw=1, zorder=1
        )
    for _s in range(_stages):
        _h, _x0 = 2**_s, _xs + _s * _dx
        _x1 = _x0 + _dx
        for _i in range(_n):
            if _i % (2 * _h) >= _h:
                continue
            _lo, _p = _i + _h, (_i % _h) * (_n // (2 * _h))
            _ax.plot([_x0, _x1], [_i, _i], color=_sum, lw=1.3, zorder=2)
            _ax.plot([_x0, _x1], [_lo, _i], color=_sum, lw=1.3, zorder=2)
            _ax.plot([_x0, _x1], [_i, _lo], color=_diff, lw=1.3, zorder=2)
            _ax.plot([_x0, _x1], [_lo, _lo], color=_diff, lw=1.3, zorder=2)
            _ax.text(_x0 + 0.08, _lo + 0.3, rf"$\omega^{{{_p}}}$", fontsize=8,
                     color=viz.TEXT_SECONDARY, va="center")  # fmt: skip
        _ax.text(_x0 + _dx / 2, _n - 0.15, f"stage {_s + 1}\nlength {2 * _h}",
                 ha="center", va="top", fontsize=9,
                 color=viz.TEXT_SECONDARY)  # fmt: skip
    _cols = [0, _xs] + [_xs + (_s + 1) * _dx for _s in range(_stages)]
    for _x in _cols:
        _ax.plot([_x] * _n, range(_n), "s", ms=7, mfc=viz.SURFACE, mec=viz.TEXT,
                 mew=1.2, zorder=3)  # fmt: skip
    for _j in range(_n):
        _ax.text(-0.12, _j, f"$y_{_j}$", ha="right", va="center", fontsize=10)
        _ax.text(_xs, _j - 0.3, f"$y_{_order[_j]}$", ha="center", va="center",
                 fontsize=8, color=viz.TEXT_SECONDARY)  # fmt: skip
        _ax.text(_xe + 0.12, _j, f"$Y_{_j}$", ha="left", va="center", fontsize=10)
    _ax.legend(
        [Line2D([], [], color=_sum, lw=2), Line2D([], [], color=_diff, lw=2)],
        [r"into $a + \omega^j b$", r"into $a - \omega^j b$"],
        loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, fontsize=9,
        frameon=False,
    )  # fmt: skip
    _ax.set(xlim=(-0.6, _xe + 0.6), ylim=(_n + 0.6, -0.9))
    _ax.axis("off")
    _fn.tight_layout()

    _bin = [
        f"{_j} = {_j:03b} → {_order[_j]:03b} = {_order[_j]}"
        for _j in range(_n)
        if _order[_j] != _j
    ]
    _mults = _n // 2 * _stages
    mo.vstack(
        [
            mo.md(r"""
    ### 2.6 DFT and FFT

    For $n$ samples $y_j$ and $\omega = e^{-2\pi i/n}$ the DFT is a
    matrix-vector product, $Y = F_n y$ with $(F_n)_{jk} = \omega^{jk}$. For
    $n = 4$, $\omega = -i$:

    $$F_4 = \begin{pmatrix}
    1 & 1 & 1 & 1 \\
    1 & \omega & \omega^2 & \omega^3 \\
    1 & \omega^2 & \omega^4 & \omega^6 \\
    1 & \omega^3 & \omega^6 & \omega^9
    \end{pmatrix}
    = \begin{pmatrix}
    1 & 1 & 1 & 1 \\
    1 & -i & -1 & i \\
    1 & -1 & 1 & -1 \\
    1 & i & -1 & -i
    \end{pmatrix}$$

    $Y_k$ measures how much of the frequency $k$ is in the data. As a
    matrix-vector product it costs $O(n^2)$.

    **The FFT** splits the sum into even and odd $j$: two DFTs of length
    $n/2$, $E$ and $O$. Because $\omega^{n/2} = -1$, both halves of $Y$
    come from the same two numbers:

    $$Y_k = E_k + \omega^k O_k, \qquad Y_{k+n/2} = E_k - \omega^k O_k ,
      \qquad k = 0, \dots, n/2 - 1 .$$

    This pair is the **butterfly**, the only operation the FFT needs:
    """),
            _fb,
            mo.md(rf"""
    Splitting again and again until the pieces have length 1 gives the
    whole algorithm in two phases:

    1. **Sorting.** Sample $j$ moves to position $\mathrm{{rev}}(j)$, its
       {_stages} binary digits read backwards: {"; ".join(_bin[:2])}.
    2. **Combining.** Stage $s$ merges DFTs of length $2^{{s-1}}$ into DFTs
       of length $2^s$ with $n/2$ butterflies.
    """),
            _fn,
            mo.md(rf"""
    $\log_2 n$ stages of $n/2$ butterflies: $\frac{{n}}{{2}} \log_2 n$
    multiplications, for $n = {_n}$ that is {_mults} instead of
    $n^2 = {_n**2}$, for $n = 2^{{20}}$ about
    {2**19 * 20:.1e} instead of {2.0**40:.1e}. Every stage needs only the
    output of the previous one, so a classical FFT can overwrite its input
    stage by stage; `fft_iterative` builds a new array per stage instead,
    so that each stage is one vectorised NumPy operation.

    **Trigonometric interpolation.** The inverse DFT is interpolation: the
    trigonometric polynomial $p(t) = \sum_k c_k e^{{2\pi i k t}}$ through the
    samples $y_j$ at $t_j = j/n$ has $c = \frac{{1}}{{n}} F_n y$, no system to
    solve (section 4.10).
    """),
            mo.accordion(
                {
                    "Normalisation: where does the 1/n go?": mo.md(r"""
    Conventions differ by a factor $1/n$. Here, as in NumPy, the forward
    transform carries no factor and the inverse carries $1/n$, so the
    interpolation coefficients are `fft(y) / n`. Texts that put the $1/n$
    on the forward transform get the $c_k$ from it directly and compute
    sample values with the inverse transform; the numbers are the same.
    """)
                }
            ),
        ],
        gap=1.25,
    )
    return


@app.cell(hide_code=True)
def _(ft, inspect, ip, ls, mo):
    _funcs = [
        ("interpolation", ip.divided_differences),
        ("interpolation", ip.newton_eval),
        ("interpolation", ip.aitken_neville),
        ("interpolation", ip.spline_slopes),
        ("interpolation", ip.cubic_spline),
        ("interpolation", ip.lebesgue_function),
        ("least_squares", ls.lstsq_qr),
        ("least_squares", ls.qr_householder),
        ("least_squares", ls.ridge),
        ("fourier", ft.fft),
        ("fourier", ft.trig_interpolant),
        ("fourier", ft.convolve),
        ("fourier", ft.compress),
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch02_interpolation/`) and tested in
    `tests/part1/ch02_interpolation/`.
    """),
            mo.accordion(
                {
                    f"`{_mod}.{_f.__name__}`": mo.md(
                        f"```python\n{inspect.getsource(_f)}```"
                    )
                    for _mod, _f in _funcs
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    neville_x = mo.ui.slider(
        -0.5, 4.5, step=0.05, value=2.0, label="evaluate at x", show_value=True
    )
    mo.md(r"""
    ### 3.1 The Neville scheme, live

    Four data points, one evaluation point $x$. Column $k$ holds the values
    of the interpolants through $k + 1$ neighbouring nodes at $x$:

    $$P_{i,k}(x) = \frac{(x - x_i)\, P_{i+1,k-1}(x) - (x - x_{i+k})\, P_{i,k-1}(x)}
                        {x_{i+k} - x_i} .$$

    $P_{i,k}$ interpolates at $x_i, \dots, x_{i+k}$ and stands in row $x_i$,
    column $k$ of the table, like $f[x_i, \dots, x_{i+k}]$ in 2.2; the result
    is $p(x) = P_{0,n}(x)$. (The code stores the same scheme by the *last*
    node, see `aitken_neville`.)
    """)
    return (neville_x,)


@app.cell(hide_code=True)
def _(ip, mo, neville_x, np, plt, triangle, viz):
    _xn = np.array([0.0, 1.0, 3.0, 4.0])
    _yn = np.array([2.0, 1.0, 3.0, 0.5])
    _x = neville_x.value
    _table = ip.aitken_neville(_xn, _yn, _x)
    _subs = "₀₁₂₃"
    _tri = triangle(
        [f"x{_subs[_i]} = {_v:g}" for _i, _v in enumerate(_xn)],
        [[f"{_table[_i, _k]:.4f}" for _i in range(_k, 4)] for _k in range(4)],
        mark={(3, 0)},
    )

    _t = np.linspace(-0.5, 4.5, 300)
    _fig, _ax = plt.subplots(figsize=(4.6, 3.0))
    _ax.plot(_t, ip.lagrange_eval(_xn, _yn, _t), color=viz.COLORS["lagrange"])
    _ax.plot(_xn, _yn, "o", color=viz.TEXT, zorder=5)
    _ax.plot(
        [_x],
        [_table[3, 3]],
        "o",
        color=viz.COLORS["result"],
        markersize=9,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=6,
    )
    _ax.axvline(_x, color=viz.COLORS["selection"], linestyle=":", linewidth=1)
    _ax.set(xlabel="x", ylabel="p(x)", title=f"p({_x:.2f}) = {_table[3, 3]:.4f}")
    _fig.tight_layout()

    viz.experiment(
        [neville_x],
        mo.hstack([_tri, _fig], widths=[1.2, 1], align="center"),
        mo.md("""
    - Column 1 holds straight lines through two neighbours, column 2
      parabolas through three; the orange entry in the top-right corner is
      $p(x)$.
    - Each entry needs only its left neighbour ($\\rightarrow$) and the
      entry below that ($\\nearrow$).
    - Put $x$ on a node, e.g. $x = 1$: every entry whose node set contains
      $x_1$ equals $y_1 = 1$.
    """),
        readout=("p(x)", f"{_table[3, 3]:.4f}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Experiments

    ### 4.1 The Runge effect: more nodes can make it worse

    Interpolate $f(x) = 1/(1 + 25x^2)$ on $[-1, 1]$. The function is smooth
    and harmless-looking. Increase $n$ for each node type and watch the
    interval ends.
    """)
    return


@app.cell
def _(mo):
    runge_n = mo.ui.slider(3, 41, value=11, label="number of nodes n", show_value=True)
    runge_nodes = mo.ui.dropdown(
        ["equidistant", "Chebyshev", "spline"], value="equidistant", label="nodes"
    )
    return runge_n, runge_nodes


@app.cell(hide_code=True)
def _(ip, np, runge):
    # max error over n for all three methods; computed once, independent of sliders
    _t = np.linspace(-1, 1, 1001)
    runge_ns = np.arange(3, 51)

    def runge_interpolant(kind, n):
        """Nodes and interpolant (as a callable) for the Runge experiment."""
        if kind == "Chebyshev":
            xn = ip.chebyshev_nodes(n)
        else:
            xn = np.linspace(-1, 1, n)
        if kind == "spline":
            return xn, ip.natural_cubic_spline(xn, runge(xn))
        # Lagrange form: stable for large n, unlike Newton in sorted order (4.3)
        return xn, lambda t: ip.lagrange_eval(xn, runge(xn), t)

    runge_errors = {
        _kind: np.array(
            [
                np.max(np.abs(runge_interpolant(_kind, _n)[1](_t) - runge(_t)))
                for _n in runge_ns
            ]
        )
        for _kind in ["equidistant", "Chebyshev", "spline"]
    }
    return runge_errors, runge_interpolant, runge_ns


@app.cell(hide_code=True)
def _(
    mo,
    np,
    plt,
    runge,
    runge_errors,
    runge_interpolant,
    runge_n,
    runge_nodes,
    runge_ns,
    viz,
):
    _kind = runge_nodes.value
    _n = runge_n.value
    _role = {"equidistant": "equidistant", "Chebyshev": "chebyshev", "spline": "spline"}
    _t = np.linspace(-1, 1, 1001)
    _xn, _p = runge_interpolant(_kind, _n)
    _err = runge_errors[_kind][_n - runge_ns[0]]

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _ax1.plot(_t, runge(_t), color=viz.COLORS["reference"], linewidth=3, label="f")
    _ax1.plot(_t, _p(_t), color=viz.COLORS[_role[_kind]], label=f"{_kind}, n = {_n}")
    _ax1.plot(_xn, runge(_xn), "o", color=viz.TEXT, markersize=4, zorder=5)
    _ax1.set(
        xlabel="x",
        ylim=(-0.6, 1.6),
        title=f"max error = {_err:.2g}",
    )
    # framed: the oscillating interpolant moves under it with the sliders
    _ax1.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.9,
        facecolor=viz.SURFACE,
        edgecolor="none",
    )

    for _k, _errs in runge_errors.items():
        _ax2.semilogy(runge_ns, _errs, color=viz.COLORS[_role[_k]], label=_k)
    _ax2.plot(
        [_n],
        [_err],
        "o",
        color=viz.COLORS[_role[_kind]],
        markersize=9,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _ax2.set(xlabel="number of nodes n", ylabel="max |f - p|", title="Error over n")
    _ax2.legend(loc="upper left")
    _fig.tight_layout()

    _eq, _ch = runge_errors["equidistant"], runge_errors["Chebyshev"]
    _two = (_eq[-2] / _eq[8]) ** (2 / (runge_ns[-2] - runge_ns[8]))
    _rate = np.sqrt(_ch[-1] / _ch[-3])
    _at = [f"{_e[-2]:.1e}" for _e in (_eq, _ch, runge_errors["spline"])]
    viz.experiment(
        [runge_n, runge_nodes],
        _fig,
        mo.md(f"""
    | nodes | error trend | at $n = {runge_ns[-2]}$ | why |
    |---|---|---|---|
    | equidistant | ×{_two:.1f} per 2 nodes | {_at[0]} | large $\\omega$ at the ends |
    | Chebyshev | ×{_rate:.2f} per node | {_at[1]} | nodes cluster at the ends |
    | cubic spline | falls, with a zigzag | {_at[2]} | degree stays 3 |

    - **Equidistant:** the polynomial oscillates near $\\pm 1$ (the left plot
      is clipped). The error zigzags between odd and even $n$.
    - **Chebyshev:** also a zigzag, but along a straight line on the log
      scale: geometric convergence.
    - **Spline:** a zigzag around a falling trend, because for even $n$ no
      node sits on the peak at $x = 0$.
    - Both polynomials are evaluated in Lagrange form; 4.3 shows why that
      matters.
    """),
        readout=("max error", f"{_err:.3g}"),
    )
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, runge_errors, viz):
    # 1/(1 + 25 x^2) = Im(1 / (x - i/5)) / 5, hence
    # f^(k)(x) / k! = (-1)^k Im((x - i/5)^(-k-1)) / 5
    _t = np.linspace(-1, 1, 2001)
    _ns = np.arange(3, 42)

    def _taylor(k):
        return np.max(np.abs(np.imag((_t - 0.2j) ** (-k - 1.0)))) / 5

    _g = np.array([_taylor(_n) for _n in _ns])
    _we = np.array(
        [np.max(np.abs(ip.node_polynomial(np.linspace(-1, 1, _n), _t))) for _n in _ns]
    )
    _wc = np.array(
        [np.max(np.abs(ip.node_polynomial(ip.chebyshev_nodes(_n), _t))) for _n in _ns]
    )

    # complex plane: potential of the uniform node density on [-1, 1]
    _X, _Y = np.meshgrid(np.linspace(-1.6, 1.6, 400), np.linspace(-0.9, 0.9, 240))
    _Z = _X + 1j * _Y

    def _phi(z):
        z = np.asarray(z, dtype=complex)
        return 0.5 * np.real((z + 1) * np.log(z + 1) - (z - 1) * np.log(z - 1)) - 1

    _level = np.log(2) - 1  # phi(+-1)
    _iy = np.linspace(0.01, 1, 20001)
    _cross = _iy[np.argmin(np.abs(_phi(1j * _iy) - _level))]
    _rho = 0.2 + np.sqrt(1.04)  # Bernstein ellipse through the poles +-i/5
    _th = np.linspace(0, 2 * np.pi, 400)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.semilogy(
        _ns, _g, color=viz.COLORS["derivative_bound"], lw=2.5, label="max |f⁽ⁿ⁾| / n!"
    )
    _ax1.semilogy(_ns, _we, color=viz.COLORS["equidistant"],
                  label="max |ω|, equidistant")  # fmt: skip
    _ax1.semilogy(_ns, _wc, color=viz.COLORS["chebyshev"], label="max |ω|, Chebyshev")
    _ax1.set(xlabel="number of nodes n", title="The two factors of the error formula")
    _ax1.legend(loc="upper left", fontsize=9)

    _ax2.contour(_X, _Y, _phi(_Z), levels=[_level],
                 colors=[viz.COLORS["equidistant"]], linewidths=2)  # fmt: skip
    _ax2.plot((_rho + 1 / _rho) / 2 * np.cos(_th), (_rho - 1 / _rho) / 2 * np.sin(_th),
              color=viz.COLORS["chebyshev"], linestyle="--")  # fmt: skip
    _ax2.plot([-1, 1], [0, 0], color=viz.TEXT, lw=3)
    _ax2.plot([0, 0], [0.2, -0.2], "X", color=viz.TEXT, ms=10)
    _ax2.text(0.08, 0.32, "pole i/5", va="center", fontsize=9)
    _ax2.text(0.0, _cross + 0.06, "equidistant: converges only without\n"
              "singularities inside this curve", ha="center", fontsize=8,
              color=viz.COLORS["equidistant"])  # fmt: skip
    _ax2.text(1.05, -0.32, "Chebyshev:\nellipse through\nthe poles", fontsize=8,
              color=viz.COLORS["chebyshev"])  # fmt: skip
    _ax2.set(xlabel="Re z", ylabel="Im z", aspect="equal", xlim=(-1.6, 1.6),
             ylim=(-0.85, 0.85), title="f in the complex plane")  # fmt: skip
    _fig.tight_layout()

    _i10, _i20 = 10 - _ns[0], 20 - _ns[0]
    _re = np.exp(np.mean(np.log(_we[1:] / _we[:-1])[-15:]))
    _mid = np.abs(ip.node_polynomial(np.linspace(-1, 1, 21), _t))
    _ends = _mid.max() / _mid[np.abs(_t) < 0.1].max()
    _ch = runge_errors["Chebyshev"]
    _meas = np.sqrt(_ch[-1] / _ch[-3])
    mo.vstack(
        [
            mo.md("#### Why does the Runge effect happen?"),
            _fig,
            mo.md(rf"""
    The error formula $f(x) - p(x) = \frac{{f^{{(n)}}(\xi)}}{{n!}}\,\omega(x)$
    for $n$ nodes has two factors (left plot).

    1. **The derivatives of $f$ explode.** On the real axis $f$ looks
       harmless, but it has poles at $z = \pm i/5$, only 0.2 away from the
       interval. Hence $\max |f^{{(n)}}| / n!$ grows like $5^n$:
       {_g[_i10]:.1e} for $n = 10$, {_g[_i20]:.1e} for $n = 20$ (gray).
    2. **Equidistant nodes leave the ends unprotected.** $\max |\omega|$
       shrinks only by about ×{_re:.2f} per node, far too slowly against
       ×5, and with 21 nodes $|\omega|$ is {_ends:.0f} times larger near
       $\pm 1$ than in the middle. So the error grows exactly at the ends.
       Chebyshev nodes halve $\max |\omega|$ with every node and spread it
       evenly.
    3. **The exact criterion lives in the complex plane** (right plot).
       Even for Chebyshev nodes the product of the two factors grows: the
       formula is only an upper bound. The sharp statement: equidistant
       interpolation converges on all of $[-1, 1]$ only if $f$ has no
       singularity inside the orange curve, which reaches
       $\pm {_cross:.3f}\,i$. The poles $\pm 0.2\,i$ lie inside, so it
       diverges. With Chebyshev nodes the error shrinks like $\rho^{{-n}}$
       for the ellipse through the poles, $\rho = {_rho:.3f}$: predicted
       ×{1 / _rho:.3f} per node, measured in 4.1 ×{_meas:.3f}.
    4. **It is not rounding.** The same happens in exact arithmetic;
       rounding errors come on top, amplified by the Lebesgue constant
       (4.1b).
    """),
        ],
        gap=1.0,
    )
    return


@app.cell
def _(mo):
    leb_n = mo.ui.slider(3, 41, value=11, label="number of nodes n", show_value=True)
    mo.md(r"""
    ### 4.1b Why equidistant nodes fail: the Lebesgue function

    The Runge effect is not a property of the function alone. The Lebesgue
    function $\lambda(x) = \sum_j |L_j(x)|$ of section 2 depends only on the
    nodes and says how strongly the interpolant can amplify a perturbation
    of the data at $x$. It equals 1 at every node and is large between
    them.
    """)
    return (leb_n,)


@app.cell(hide_code=True)
def _(ip, np):
    # Lebesgue constants for all n, computed once, independent of the slider
    leb_ns = np.arange(3, 42)
    leb_nodes = {
        "equidistant": lambda n: np.linspace(-1, 1, n),
        "Chebyshev": lambda n: ip.chebyshev_nodes(n),
    }
    leb_const = {
        _k: np.array([ip.lebesgue_constant(_f(_n), (-1, 1)) for _n in leb_ns])
        for _k, _f in leb_nodes.items()
    }
    return leb_const, leb_nodes, leb_ns


@app.cell(hide_code=True)
def _(ip, leb_const, leb_n, leb_nodes, leb_ns, mo, np, plt, viz):
    _n = leb_n.value
    _role = {"equidistant": "equidistant", "Chebyshev": "chebyshev"}
    _t = np.linspace(-1, 1, 2001)
    _i = _n - leb_ns[0]

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for _k, _f in leb_nodes.items():
        _xn = _f(_n)
        _ax1.semilogy(
            _t,
            ip.lebesgue_function(_xn, _t),
            color=viz.COLORS[_role[_k]],
            label=f"{_k}, Λ = {leb_const[_k][_i]:.3g}",
        )
        _ax1.plot(_xn, np.ones_like(_xn), "o", color=viz.COLORS[_role[_k]], ms=3)
    _ax1.set(xlabel="x", ylabel="λ(x)", title=f"Lebesgue function, n = {_n} nodes")
    _ax1.legend(loc="upper center")

    _d = leb_ns - 1.0  # polynomial degree
    for _k in leb_nodes:
        _ax2.semilogy(leb_ns, leb_const[_k], "o-", color=viz.COLORS[_role[_k]],
                      markersize=3, label=_k)  # fmt: skip
        _ax2.plot([_n], [leb_const[_k][_i]], "o", color=viz.COLORS[_role[_k]],
                  markersize=9, markeredgecolor=viz.SURFACE, markeredgewidth=2,
                  zorder=5)  # fmt: skip
    _ax2.semilogy(
        leb_ns[1:],
        2 ** (_d[1:] + 1) / (np.e * _d[1:] * np.log(_d[1:])),
        linestyle="--",
        color=viz.COLORS["guide"],
        label="2ⁿ / (e (n−1) ln(n−1))",
    )
    _ax2.semilogy(
        leb_ns,
        2 / np.pi * np.log(leb_ns) + 0.9625,
        linestyle=":",
        color=viz.COLORS["guide"],
        label="(2/π) ln n + 0.9625 (n nodes)",
    )
    _ax2.set(xlabel="number of nodes n", ylabel="Λ", title="Lebesgue constant over n")
    _ax2.legend(loc="upper left", fontsize=9)
    _fig.tight_layout()

    _eq, _ch = leb_const["equidistant"], leb_const["Chebyshev"]
    _ratio = np.exp(np.mean(np.log(_eq[-10:] / _eq[-11:-1])))
    viz.experiment(
        [leb_n],
        _fig,
        mo.md(f"""
    - **Where:** for equidistant nodes λ is modest in the middle and shoots
      up in the outer gaps, exactly where the Runge oscillations of 4.1
      appear. Chebyshev nodes give nearly equal bumps everywhere.
    - **How much, now:** with {_n} nodes Λ = {_eq[_i]:.3g} (equidistant)
      against {_ch[_i]:.3g} (Chebyshev).
    - **Growth:** the equidistant Λ grows by about ×{_ratio:.2f} per node, to
      {_eq[-1]:.1e} at $n = {leb_ns[-1]}$; the Chebyshev Λ only like
      $\\ln n$, to {_ch[-1]:.2f}.
    - **What it means:** rounding errors of $10^{{-16}}$ in the data can move
      the equidistant interpolant by about {_eq[-1] * 1e-16:.0e}. And since
      $\\lVert f - p \\rVert \\le (1 + \\Lambda)\\, \\lVert f - p^* \\rVert$,
      the Chebyshev interpolant is at most ×{1 + _ch[-1]:.1f} worse than the
      best polynomial of the same degree.
    """),
        readout=("Λ equidistant / Chebyshev", f"{_eq[_i]:.3g} / {_ch[_i]:.3g}"),
    )
    return


@app.cell
def _(mo):
    spline_bc = mo.ui.dropdown(
        ["natural", "clamped", "not-a-knot"],
        value="natural",
        label="boundary condition",
    )
    mo.md(r"""
    ### 4.2 How fast does the spline converge?

    A cubic spline is often said to converge like $h^4$. Let us check for
    the Runge function, with many more intervals than in the slider above,
    and with all three boundary conditions. The clamped spline gets the
    exact end slopes $f'(\pm 1)$.
    """)
    return (spline_bc,)


@app.cell(hide_code=True)
def _(ip, np, runge):
    def _runge_slope(x):
        return -50.0 * x / (1.0 + 25.0 * x**2) ** 2

    spline_ns = 2 ** np.arange(3, 11)  # 8 ... 1024 intervals
    spline_h = 2.0 / spline_ns
    spline_err = {}  # bc -> (max on [-1, 1], max on [-0.5, 0.5])
    for _bc in ("natural", "clamped", "not-a-knot"):
        _all, _inner = [], []
        for _n in spline_ns:
            _xn = np.linspace(-1, 1, _n + 1)
            _s = ip.cubic_spline(
                _xn,
                runge(_xn),
                bc=_bc,
                dydx=(_runge_slope(-1.0), _runge_slope(1.0))
                if _bc == "clamped"
                else None,
            )
            _t = np.linspace(-1, 1, 20 * _n + 1)
            _e = np.abs(_s(_t) - runge(_t))
            _all.append(_e.max())
            _inner.append(_e[np.abs(_t) <= 0.5].max())
        spline_err[_bc] = (np.array(_all), np.array(_inner))
    return spline_err, spline_h


@app.cell(hide_code=True)
def _(mo, plt, spline_bc, spline_err, spline_h, viz):
    _bc = spline_bc.value
    _h = spline_h
    _err_all, _err_inner = spline_err[_bc]
    _p_early = viz.empirical_order(_h[2:5], _err_all[2:5])  # n = 32 ... 128
    _p_late = viz.empirical_order(_h[-3:], _err_all[-3:])
    _p_inner = viz.empirical_order(_h[-3:], _err_inner[-3:])
    _late = {
        _k: viz.empirical_order(_h[-3:], _v[0][-3:]) for _k, _v in spline_err.items()
    }

    _fig, _ax = plt.subplots()
    for _k, (_v, _) in spline_err.items():
        if _k != _bc:
            _ax.loglog(_h, _v, "-", color=viz.COLORS["faint"], linewidth=1.2)
    _ax.loglog(_h, _err_all, "o-", color=viz.COLORS["spline"], label="max on [-1, 1]")
    _ax.loglog(
        _h,
        _err_inner,
        "s--",
        color=viz.COLORS["spline"],
        alpha=0.6,
        label="max on [-0.5, 0.5]",
    )
    viz.loglog_reference(_ax, _h, 4, (_h[2], _err_all[2] * 3), label="∝ h⁴")
    _ref2 = viz.loglog_reference(_ax, _h, 2, (_h[-1], _err_all[-1] / 3), label="∝ h²")
    _ref2.set_linestyle(":")
    _ax.invert_xaxis()
    _ax.set(
        xlabel="spacing h (smaller to the right)",
        ylabel="max |f - s|",
        title=f"{_bc.capitalize()} cubic spline for the Runge function",
    )
    _ax.legend(loc="lower left")
    _fig.tight_layout()

    if _bc == "natural":
        _note = f"""
    From $n = 32$ to $128$ intervals the error falls like $h^4$ (measured
    order {_p_early:.1f}). At first the largest error sits in the interior,
    where $f$ has its sharp peak. From $n = 128$ on it sits in the first and
    the last interval, right next to $x = \\pm 1$, and the order drops to
    {_p_late:.1f}. The
    *natural* boundary condition $s''(\\pm 1) = 0$ is simply wrong here,
    since $f''(\\pm 1) \\approx 0.21$, and that costs two orders near the
    ends. Away from the ends the spline keeps order {_p_inner:.1f}. Switch
    to clamped or not-a-knot: the kink disappears.
    """
    else:
        _how = (
            "prescribes the correct end slopes"
            if _bc == "clamped"
            else "needs no information at the ends at all (it only removes "
            "the knots at $x_1$ and $x_{n-1}$)"
        )
        _note = f"""
    The {_bc} spline {_how}, and the order stays at {_p_late:.1f} down to
    the finest grid, where its error is {_err_all[-1]:.1e}: about
    {spline_err["natural"][0][-1] / _err_all[-1]:.0f} times smaller than the
    natural spline (grey, order {_late["natural"]:.1f}) with the same 1024
    intervals. The interior order is {_p_inner:.1f}. For coarse grids all
    three curves coincide: there the peak in the middle dominates and the
    boundary condition does not matter. Not-a-knot is the usual default
    (also in SciPy) when the end slopes are unknown.
    """
    viz.experiment(
        [spline_bc],
        _fig,
        mo.md(_note),
        readout=("order on the finest grids", f"{_p_late:.2f}"),
    )
    return


@app.cell(hide_code=True)
def _(eps, ip, mo, np, plt, viz):
    def _smooth(x):
        return np.exp(np.sin(3 * x))

    _t = np.linspace(-1, 1, 801)
    _ns = np.arange(4, 61, 2)
    _cond = {"equidistant": [], "chebyshev": []}
    _err = {"monomial": [], "newton": [], "lagrange": []}
    for _n in _ns:
        _cond["equidistant"].append(
            np.linalg.cond(ip.vandermonde_matrix(np.linspace(-1, 1, _n)))
        )
        _xc = ip.chebyshev_nodes(_n)
        _cond["chebyshev"].append(np.linalg.cond(ip.vandermonde_matrix(_xc)))
        _yc = _smooth(_xc)
        _ft = _smooth(_t)
        _err["monomial"].append(
            np.max(np.abs(ip.monomial_eval(ip.vandermonde_interp(_xc, _yc), _t) - _ft))
        )
        _err["newton"].append(
            np.max(
                np.abs(ip.newton_eval(_xc, ip.divided_differences(_xc, _yc), _t) - _ft)
            )
        )
        _err["lagrange"].append(np.max(np.abs(ip.lagrange_eval(_xc, _yc, _t) - _ft)))

    # Beyond about 1e17 the smallest singular value drowns in the rounding
    # errors of the largest, so the computed cond(V) is noise (checked against
    # exact rational inverses): each curve stops before its first such value.
    _cut = 1e17
    _names = {"equidistant": "equidistant nodes", "chebyshev": "Chebyshev nodes"}
    _rate = {}
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for _k, _v in _cond.items():
        _v = np.array(_v)
        _stop = int(np.argmax(_v > _cut)) if (_v > _cut).any() else len(_v)
        # growth per node over the last 10 nodes below 1/eps (accurate there)
        _j = int(np.flatnonzero(_v < 1 / eps)[-1])
        _rate[_k] = (_v[_j] / _v[_j - 5]) ** (1 / (_ns[_j] - _ns[_j - 5]))
        _ax1.semilogy(_ns[:_stop], _v[:_stop], color=viz.COLORS[_k], label=_names[_k])
    _ax1.axhline(1 / eps, color=viz.COLORS["level"], linestyle="--", linewidth=1.2)
    _ax1.text(_ns[0], 1 / eps * 3, "1 / eps", color=viz.TEXT_SECONDARY)
    _ax1.set(
        xlabel="number of nodes n",
        ylabel="cond(V)",
        xlim=(_ns[0] - 2, _ns[-1] + 2),
        ylim=(1, 1e19),
        title="Condition of the Vandermonde matrix",
    )
    _ax1.legend(loc="lower right")

    _labels = {
        "monomial": "monomial (solve V c = y)",
        "newton": "Newton (nodes in sorted order)",
        "lagrange": "Lagrange",
    }
    for _k, _v in _err.items():
        _ax2.semilogy(_ns, _v, color=viz.COLORS[_k], label=_labels[_k])
    _ax2.axhline(eps, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax2.text(_ns[-1], eps * 2, "eps", ha="right", color=viz.TEXT_SECONDARY)
    _ax2.set(
        xlabel="number of nodes n",
        ylabel="max |f - p|",
        ylim=(1e-16, 1e2),
        title="Same polynomial, three bases (Chebyshev nodes)",
    )
    _ax2.legend(loc="upper right")
    _fig.tight_layout()

    _n20 = list(_ns).index(20)
    _n_eq = _ns[np.argmax(np.array(_cond["equidistant"]) > 1 / eps)]
    mo.vstack(
        [
            mo.md(r"""
    ### 4.3 The basis matters: condition of the Vandermonde matrix

    Mathematically all bases give the same polynomial. Numerically they do
    not. Left: how sensitive the monomial coefficients are to rounding.
    Right: interpolation of the smooth function $e^{\sin 3x}$ at Chebyshev
    nodes, where the exact interpolant converges to $f$ very fast: all three
    curves fall together until rounding stops them. Wherever a curve leaves
    the Lagrange curve, the difference is caused by rounding alone.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** at $n = 20$ the condition number is already
    {_cond["equidistant"][_n20]:.0e} (equidistant), and from $n = {_n_eq}$ on
    it exceeds $1/\\varepsilon$: the coefficients $c_k$ no longer carry a
    single correct digit. The curves stop near $10^{{17}}$, where the
    computed condition number is itself rounding noise; the true one keeps
    growing by a factor of about {_rate["equidistant"]:.1f} (equidistant)
    and {_rate["chebyshev"]:.1f} (Chebyshev) per node. The polynomial
    *values* survive this surprisingly
    well, but the monomial curve stalls around
    {min(_err["monomial"]):.0e} instead of reaching eps. The Lagrange form
    reaches {min(_err["lagrange"]):.0e}. Newton's form is excellent for
    moderate $n$ but blows up beyond $n \\approx 40$ when the nodes are used
    in sorted order: the products $(x - x_0)\\cdots(x - x_{{k-1}})$ become
    huge. Reordering the nodes (e.g. Leja ordering) fixes this; stability
    depends on details that do not change the mathematics at all.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Polynomial fit on noisy data: under- vs. overfitting

    Twenty noisy measurements of a smooth function, fitted by least squares
    with polynomials of growing degree. A second, independent set of 200
    noisy measurements serves as *test data* that the fit never sees.
    """)
    return


@app.cell
def _(mo):
    fit_degree = mo.ui.slider(0, 15, value=3, label="degree", show_value=True)
    return (fit_degree,)


@app.cell(hide_code=True)
def _(ip, ls, np):
    def _truth(x):
        return np.sin(2.5 * x) + 0.5 * x

    _rng = np.random.default_rng(2)
    _x = np.sort(_rng.uniform(-1, 1, 20))
    _xt = _rng.uniform(-1, 1, 200)
    fit_data = {
        "truth": _truth,
        "x": _x,
        "y": _truth(_x) + 0.1 * _rng.standard_normal(20),
        "x_test": _xt,
        "y_test": _truth(_xt) + 0.1 * _rng.standard_normal(200),
    }

    def _rmse(c, x, y):
        return np.sqrt(np.mean((ip.monomial_eval(c, x) - y) ** 2))

    fit_degrees = np.arange(16)
    fit_coeffs = [ls.polyfit(fit_data["x"], fit_data["y"], _d) for _d in fit_degrees]
    fit_rmse = {
        "train": np.array([_rmse(_c, _x, fit_data["y"]) for _c in fit_coeffs]),
        "test": np.array([_rmse(_c, _xt, fit_data["y_test"]) for _c in fit_coeffs]),
    }
    return fit_coeffs, fit_data, fit_degrees, fit_rmse


@app.cell(hide_code=True)
def _(
    fit_coeffs,
    fit_data,
    fit_degree,
    fit_degrees,
    fit_rmse,
    ip,
    mo,
    np,
    plt,
    viz,
):
    _d = fit_degree.value
    _t = np.linspace(-1, 1, 600)
    _best = int(np.argmin(fit_rmse["test"]))

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _ax1.plot(
        _t,
        fit_data["truth"](_t),
        color=viz.COLORS["reference"],
        linewidth=3,
        label="true function",
    )
    _ax1.plot(
        fit_data["x_test"],
        fit_data["y_test"],
        ".",
        color=viz.COLORS["test"],
        alpha=0.35,
        label="test data",
    )
    _ax1.plot(
        fit_data["x"], fit_data["y"], "o", color=viz.TEXT, zorder=5, label="training"
    )
    _ax1.plot(
        _t,
        ip.monomial_eval(fit_coeffs[_d], _t),
        color=viz.COLORS["train"],
        label=f"fit, degree {_d}",
    )
    _ax1.set(xlabel="x", ylim=(-2.2, 2.2), title=f"Least squares fit of degree {_d}")
    _ax1.legend(loc="upper left", fontsize=9)

    for _k in ("train", "test"):
        _ax2.semilogy(
            fit_degrees,
            fit_rmse[_k],
            "o-",
            color=viz.COLORS[_k],
            markersize=4,
            label=f"{_k} RMSE",
        )
    _ax2.axhline(0.1, color=viz.COLORS["level"], linestyle=":", linewidth=1,
                 label="noise level σ")  # fmt: skip
    _ax2.axvline(_d, color=viz.COLORS["selection"], linestyle="--", linewidth=1)
    _ax2.set(xlabel="degree", ylabel="RMSE", title="Error over the degree")
    _ax2.legend(loc="upper center")
    _fig.tight_layout()

    viz.experiment(
        [fit_degree],
        _fig,
        mo.md(f"""
    The training error can only go down as the degree
    grows, because a higher degree contains all lower ones; at degree 15 it is
    {fit_rmse["train"][15]:.2g}, below the noise level σ = 0.1. The test error
    is smallest at degree {_best} ({fit_rmse["test"][_best]:.2g}, about the
    noise level), stays there for a few degrees and then grows by orders of
    magnitude: the polynomial starts to follow
    the noise instead of the function, especially between and beyond the
    training points. Low degrees *underfit*, high degrees *overfit*. This is
    the bias–variance trade-off of machine learning, here with nothing but a
    tall Vandermonde system.
    """),
        readout=("test RMSE", f"{fit_rmse['test'][_d]:.3g}"),
    )
    return


@app.cell(hide_code=True)
def _(eps, ls, mo, np, plt, viz):
    _rng = np.random.default_rng(23)
    _U, _ = np.linalg.qr(_rng.standard_normal((50, 6)))
    _V, _ = np.linalg.qr(_rng.standard_normal((6, 6)))
    _x_true = np.ones(6)
    _kappas = np.logspace(0, 12, 25)
    _err = {"normal": [], "qr": []}
    _solvers = {"normal": ls.lstsq_normal, "qr": ls.lstsq_qr}
    for _kappa in _kappas:
        # prescribed singular values 1 ... 1/kappa, so cond(A) = kappa
        _A = _U @ np.diag(np.logspace(0, -np.log10(_kappa), 6)) @ _V.T
        _b = _A @ _x_true  # zero residual
        for _name, _solve in _solvers.items():
            try:
                _x = _solve(_A, _b)
                _e = np.linalg.norm(_x - _x_true) / np.linalg.norm(_x_true)
            except (np.linalg.LinAlgError, ValueError):
                _e = np.nan  # solver gave up: drawn as a gap
            _err[_name].append(max(_e, eps / 4))

    _u = eps / 2
    _fig, _ax = plt.subplots()
    _labels = {"normal": "normal equations", "qr": "QR (modified Gram–Schmidt)"}
    for _name, _e in _err.items():
        _ax.loglog(_kappas, _e, "o-", color=viz.COLORS[_name], label=_labels[_name])
    viz.loglog_reference(_ax, _kappas, 1, (1.0, _u), label="κ · u")
    _ref2 = viz.loglog_reference(_ax, _kappas, 2, (1.0, _u), label="κ² · u")
    _ref2.set_linestyle(":")
    _ax.set(
        xlabel="condition number κ = cond(A)",
        ylabel="relative error of x",
        ylim=(1e-17, 1e3),
        title="Normal equations vs. QR",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    _i8 = int(np.argmin(np.abs(_kappas - 1e8)))
    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 Normal equations vs. QR

    Matrices $A \in \mathbb{R}^{50 \times 6}$ with a prescribed condition
    number κ, and a right-hand side with an exact solution $x = (1, \dots, 1)$.
    Both methods solve the same least squares problem.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** the QR error follows κ · u, the best one can expect
    here, where $b$ lies in the column space (zero residual) and the problem
    has condition κ. The normal equations follow κ² · u,
    because forming $A^\\top A$ squares the condition number. At κ = 10⁸ QR
    still has about {-np.log10(_err["qr"][_i8]):.0f} correct digits, the
    normal equations have {max(0, -np.log10(_err["normal"][_i8])):.0f}.
    Squaring the condition costs half the digits, before a single
    equation is solved. Beyond κ ≈ 10⁸ the computed $A^\\top A$ is no
    longer reliably positive definite: its Cholesky factorisation
    (Chapter 4) either gives up (the gaps) or returns a solution without a
    single correct digit.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    hh_angle = mo.ui.slider(
        -180, 180, step=5, value=30, label="direction of x [degrees]", show_value=True
    )
    mo.md(r"""
    ### 4.5b Householder reflections in the plane

    One step of Householder QR in two dimensions: a vector $x$ is mirrored
    onto the first axis. The mirror is the line perpendicular to the unit
    vector $v = (x - \alpha e_1) / \lVert x - \alpha e_1 \rVert$, so the
    reflection $H = I - 2 v v^\top$ keeps the length and lands on
    $\alpha e_1$. Two mirrors would do
    ($\alpha = \pm\lVert x \rVert$); the code takes the one with
    $\alpha = -\operatorname{sign}(x_1) \lVert x \rVert$, i.e. the target
    on the far side from $x$. The other choice is drawn faintly.
    """)
    return (hh_angle,)


@app.cell(hide_code=True)
def _(hh_angle, ls, mo, np, plt, viz):
    _th = np.deg2rad(hh_angle.value)
    _r = 2.0
    _x = _r * np.array([np.cos(_th), np.sin(_th)])
    _V, _R = ls.qr_householder(_x[:, None])
    _v, _alpha = _V[:, 0], _R[0, 0]
    _hx = ls.apply_qt(_V, _x)
    _e1 = np.array([1.0, 0.0])
    # length of x - alpha e1 before normalising: the chosen and the other sign
    _len_good = np.linalg.norm(_x - _alpha * _e1)
    _len_bad = np.linalg.norm(_x + _alpha * _e1)

    def _arrow(ax, tip, role, lw=2.2, ls="-"):
        ax.annotate(
            "",
            xy=tip,
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": viz.COLORS[role], "lw": lw,
                        "linestyle": ls, "shrinkA": 0, "shrinkB": 0},
        )  # fmt: skip

    def _mirror(ax, v, role, ls):
        d = np.array([-v[1], v[0]]) * 3.2  # perpendicular to v
        ax.plot([-d[0], d[0]], [-d[1], d[1]], color=viz.COLORS[role], ls=ls, lw=1.3)

    _fig, _ax = plt.subplots(figsize=(5.6, 5.0))
    _ax.add_patch(plt.Circle((0, 0), _r, fill=False, color=viz.COLORS["faint"], lw=1))
    if _len_bad > 1e-12:  # the other mirror (undefined when x is on that axis)
        _mirror(_ax, (_x + _alpha * _e1) / _len_bad, "faint", "--")
        _ax.plot([-_alpha], [0], "o", color=viz.COLORS["faint"], ms=7)
    _mirror(_ax, _v, "guide", "-")
    _ax.plot([_x[0], _hx[0]], [_x[1], _hx[1]], ":", color=viz.COLORS["guide"])
    _arrow(_ax, _v, "series_4", lw=1.8)
    _arrow(_ax, _x, "series_2")
    _arrow(_ax, _hx, "series_1")
    _ax.text(*(1.08 * _x), "x", color=viz.COLORS["series_2"], fontsize=12)
    _ax.text(_hx[0], 0.15, "Hx = αe₁", color=viz.COLORS["series_1"], fontsize=11,
             ha="center")  # fmt: skip
    _ax.text(*(1.15 * _v), "v", color=viz.COLORS["series_4"], fontsize=12)
    _ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xlabel="x₁", ylabel="x₂",
            title=f"x = ({_x[0]:.2f}, {_x[1]:.2f}),  α = {_alpha:.2f}")  # fmt: skip
    _fig.tight_layout()

    if _len_bad > 1e-12:
        _cmp = f"here it is {_len_good / _len_bad:.3g} times longer than the other"
    else:
        _cmp = "here the other one is zero and its mirror is not even defined"
    viz.experiment(
        [hh_angle],
        _fig,
        mo.md(f"""
    The dotted segment from $x$ to $Hx$ is parallel to $v$ and cut in half
    by the mirror: a reflection, not a rotation, so $\\det H = -1$ and
    $H^{{-1}} = H^\\top = H$. Here $Hx = ({_hx[0]:.3f}, {_hx[1]:.1e})$: the
    second entry is zero up to rounding, which is all QR needs from this
    step. Before normalising, the chosen $x - \\alpha e_1$ has length
    {_len_good:.3f} and the other one {_len_bad:.3f}. Turn $x$ towards the
    positive $x_1$-axis (0°): the other choice subtracts two almost equal
    numbers, its $x - \\alpha e_1$ shrinks to nothing and its direction is
    decided by rounding errors. The sign rule always adds, so the chosen
    $x - \\alpha e_1$ has length at least $\\sqrt{{2}}\\,\\lVert x \\rVert$;
    {_cmp}.
    """),
        readout=("Hx", f"({_hx[0]:.3f}, {_hx[1]:.0e})"),
    )
    return


@app.cell(hide_code=True)
def _(eps, ls, mo, np, plt, viz):
    _rng = np.random.default_rng(11)
    _m, _n = 50, 8
    _U, _ = np.linalg.qr(_rng.standard_normal((_m, _n)))
    _W, _ = np.linalg.qr(_rng.standard_normal((_n, _n)))
    _kappas = np.logspace(0, 14, 29)
    _eye = np.eye(_n)

    def _householder_q(A):
        V, _ = ls.qr_householder(A)
        return ls.apply_q(V, np.eye(A.shape[0])[:, : A.shape[1]])

    _methods = {
        "cgs": ("classical Gram–Schmidt", lambda A: ls.qr_cgs(A)[0], "series_1"),
        "mgs": ("modified Gram–Schmidt", lambda A: ls.qr_mgs(A)[0], "series_2"),
        "householder": ("Householder", _householder_q, "series_3"),
    }
    _loss = {_k: [] for _k in _methods}
    for _kappa in _kappas:
        # singular values 1 ... 1/kappa, so cond(A) = kappa
        _A = _U @ np.diag(np.logspace(0, -np.log10(_kappa), _n)) @ _W.T
        for _k, (_, _qr, _) in _methods.items():
            _Q = _qr(_A)
            _loss[_k].append(np.linalg.norm(_Q.T @ _Q - _eye))
    _loss = {_k: np.array(_v) for _k, _v in _loss.items()}

    def _slope(mask, k):
        return np.polyfit(np.log10(_kappas[mask]), np.log10(_loss[k][mask]), 1)[0]

    _p_cgs = _slope(_kappas <= 1e6, "cgs")
    _p_mgs = _slope(_kappas <= 1e10, "mgs")
    _hh_max = _loss["householder"].max()
    _k_cgs = _kappas[np.argmax(_loss["cgs"] > 0.1)]

    _u = eps / 2
    _fig, _ax = plt.subplots()
    for _k, (_label, _, _role) in _methods.items():
        _ax.loglog(_kappas, _loss[_k], "o-", color=viz.COLORS[_role], markersize=4,
                   label=_label)  # fmt: skip
    viz.loglog_reference(_ax, _kappas, 1, (1.0, _u), label="κ · u")
    _ref2 = viz.loglog_reference(_ax, _kappas, 2, (1.0, _u), label="κ² · u")
    _ref2.set_linestyle(":")
    _ax.set(
        xlabel="condition number κ = cond(A)",
        ylabel="‖QᵀQ − I‖",
        ylim=(1e-17, 1e2),
        title="Loss of orthogonality",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.5c How orthogonal is the computed $Q$?

    Test matrices of the same kind as in 4.5 (prescribed singular values),
    here $50 \times 8$ and with κ up to $10^{14}$. Each method
    returns a $Q$ that should satisfy
    $Q^\top Q = I$; the plot shows how far it is from that in floating
    point.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** the three methods are identical in exact
    arithmetic, but classical Gram–Schmidt loses orthogonality like
    κ² · u (fitted slope {_p_cgs:.2f} up to κ = 10⁶) and has no orthogonality
    left from κ ≈ {_k_cgs:.0e} on. Modified Gram–Schmidt follows κ · u
    (slope {_p_mgs:.2f}), Householder stays below {_hh_max:.1e} for every κ:
    a product of exact reflections is orthogonal whatever $A$ is, so only
    the rounding in each reflection counts. The least squares solution of
    4.5 survives MGS's loss surprisingly well; but whenever $Q$ itself is
    used as an orthonormal basis, of the three methods here only Householder
    delivers one (Givens rotations, chapter 7, do too). The price is that
    $Q$ is stored as reflection vectors and applied with `apply_q` /
    `apply_qt` rather than formed.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ft, mo, np, plt, viz):
    import time

    def _best_time(f, x, repeat=3, min_total=2e-3):
        """Seconds per call, best of `repeat`. Fast calls are looped until
        the loop takes min_total, because the browser's clock only ticks
        about every 0.1 ms."""
        _number = 1
        while True:
            _t0 = time.perf_counter()
            for _ in range(_number):
                f(x)
            if time.perf_counter() - _t0 >= min_total:
                break
            _number *= 4
        _best = np.inf
        for _ in range(repeat):
            _t0 = time.perf_counter()
            for _ in range(_number):
                f(x)
            _best = min(_best, (time.perf_counter() - _t0) / _number)
        return _best

    _rng = np.random.default_rng(5)
    _n_dft = 2 ** np.arange(4, 11)
    _n_fft = 2 ** np.arange(4, 15)
    _signals = {_n: _rng.standard_normal(_n) for _n in _n_fft}
    _times = {
        "dft": [_best_time(ft.dft, _signals[_n]) for _n in _n_dft],
        "fft": [_best_time(ft.fft, _signals[_n]) for _n in _n_fft],
        "fft_iterative": [_best_time(ft.fft_iterative, _signals[_n]) for _n in _n_fft],
        "numpy": [_best_time(np.fft.fft, _signals[_n]) for _n in _n_fft],
    }

    _fig, _ax = plt.subplots()
    _labels = {
        "dft": "dft (matrix, O(n²))",
        "fft": "own fft (recursive)",
        "fft_iterative": "own fft_iterative (bit reversal)",
        "numpy": "np.fft.fft (C)",
    }
    for _k, _ns in (
        ("dft", _n_dft),
        ("fft", _n_fft),
        ("fft_iterative", _n_fft),
        ("numpy", _n_fft),
    ):
        _ax.loglog(
            _ns,
            _times[_k],
            "s--" if _k == "fft_iterative" else "o-",
            color=viz.COLORS[_k],
            label=_labels[_k],
        )
    viz.loglog_reference(
        _ax, _n_dft, 2, (_n_dft[-1], _times["dft"][-1] * 2), label="∝ n²"
    )
    _nlogn = _n_fft * np.log2(_n_fft)
    _ax.plot(
        _n_fft,
        _nlogn / _nlogn[-1] * _times["fft"][-1] * 2,
        linestyle=":",
        linewidth=1.2,
        color=viz.COLORS["reference"],
        label="∝ n log n",
    )
    _ax.set(xlabel="n", ylabel="time [s] (best of 3)", title="DFT vs. FFT runtime")
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    _i1024 = list(_n_fft).index(1024)
    mo.vstack(
        [
            mo.md(r"""
    ### 4.6 DFT vs. FFT runtime

    Measured live in your browser or Python session, so the exact numbers
    depend on your machine (in the browser everything runs on Pyodide,
    which is slower than native Python).
    """),
            _fig,
            mo.md(f"""
    **What to notice:** the matrix DFT follows the $n^2$ line. For $n = 1024$
    the own FFT is about {_times["dft"][-1] / _times["fft"][_i1024]:.0f} times
    faster, and the gap grows with every doubling of $n$. For small $n$ the
    FFT is slower: the Python overhead of the recursion dominates. `np.fft`
    has the same $n \\log n$ slope but is another factor of about
    {_times["fft"][-1] / _times["numpy"][-1]:.0f} faster at $n = 2^{{14}}$:
    compiled code, no recursion overhead, smarter radices. Complexity decides
    the slope, implementation the constant.

    The dashed line is the same algorithm without recursion
    (`ft.fft_iterative`): put the samples in **bit-reversed order**
    (sample $j$ goes to the position whose binary digits are those of $j$
    reversed, for $n = 8$: 0 4 2 6 1 5 3 7), then merge blocks of length
    1, 2, 4, … in $\\log_2 n$ vectorised stages. It does exactly the same
    butterflies, yet is
    {_times["fft"][_i1024] / _times["fft_iterative"][_i1024]:.1f}× faster
    than the recursion at $n = 1024$, because Python now runs
    $\\log_2 n = 10$ array operations instead of about $2n$ function
    calls. The 2D turbulence solver of
    the follow-up project,
    [Numerics Simulator](https://lukapiljic.github.io/numerics-simulator/), runs on it.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, plt, viz):
    from numprog.part1.ch08_hardware import hardware as _hw

    _tab = _hw.load_results("fft")
    _fig, _ax = plt.subplots(figsize=(7.5, 4))
    _style = {"recursive": ("fft", "o-"), "iterative": ("fft_iterative", "s--"),
              "numpy": ("numpy", "o-")}  # fmt: skip
    _t = {}
    for _v, (_role, _ls) in _style.items():
        _rs = sorted((r for r in _tab.records if r.variant == _v), key=lambda r: r.n)
        _n = np.array([r.n for r in _rs])
        _t[_v] = np.array([r.median_s for r in _rs])
        _ax.loglog(_n, _t[_v], _ls, color=viz.COLORS[_role], label=_v)
    _ax.set(xlabel="n", ylabel="median time [s]",
            title="stored: one transform, pinned core, n up to 2²⁰")  # fmt: skip
    _ax.legend()
    _fig.tight_layout()
    _big = _n[-1]
    mo.vstack(
        [
            mo.md(r"""
    ### 4.6b The same race, measured up to $n = 2^{20}$

    `benchmarks/bench_fft.py` timed the three transforms on one pinned core
    up to a million samples, far beyond what the browser can run
    interactively. The protocol and the machine are in
    `benchmarks/README.md` and the header of `numprog/data/fft.csv`.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** at $n = 2^{{{int(np.log2(_big))}}}$ the iterative
    version is {_t["recursive"][-1] / _t["iterative"][-1]:.0f}× faster than the
    recursion, and `np.fft` another
    {_t["iterative"][-1] / _t["numpy"][-1]:.0f}× faster than that. All three
    follow $n \\log n$; the constants differ by Python overhead (recursion:
    about $2n$ function calls, iterative: $\\log_2 n$ array operations,
    each streaming the whole array) and by compiled code. Measured on
    {_tab.meta["cpu"]}, {_tab.meta["date"]}.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.7 ★ Image compression: FFT vs. DCT

    Transform a 256 × 256 image with the 2D FFT or the 2D cosine transform
    (DCT, here the orthonormal DCT-II), keep only the largest coefficients,
    set all others to zero, transform back. Move the slider to choose how
    many coefficients survive, and switch the transform.

    The DCT is computed with the same FFT: reorder the samples as
    $(x_0, x_2, x_4, \dots, x_5, x_3, x_1)$, take one FFT of length $n$,
    multiply by $e^{-i\pi k / (2n)}$ and keep the real part, then scale it
    to the orthonormal form (Makhoul 1980). It is the Fourier transform of
    the *mirrored* image, which has no jump at the border.

    Quality is measured by the PSNR $= 10 \log_{10}(1/\text{MSE})$ in dB,
    for pixel values in $[0, 1]$: 10 dB more means a 10 times smaller mean
    squared error.
    """)
    return


@app.cell
def _(mo):
    _percent = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20]
    keep = mo.ui.slider(
        steps=_percent, value=2, label="keep largest coefficients [%]", show_value=True
    )
    comp_transform = mo.ui.radio(
        options={"FFT": "fft", "DCT": "dct"},
        value="FFT",
        label="transform",
        inline=True,
    )
    return comp_transform, keep


@app.cell(hide_code=True)
def _(ft, np):
    comp_image = ft.sample_image(256)
    comp_spectrum = {
        "fft": np.abs(ft.fft2(comp_image)),
        "dct": np.abs(ft.dct2(comp_image)),
    }
    comp_keeps = np.logspace(-3, np.log10(0.2), 20)
    comp_psnr = {
        _t: np.array(
            [
                ft.psnr(comp_image, ft.compress(comp_image, _k, transform=_t))
                for _k in comp_keeps
            ]
        )
        for _t in ("fft", "dct")
    }
    return comp_image, comp_keeps, comp_psnr, comp_spectrum


@app.cell(hide_code=True)
def _(
    comp_image,
    comp_keeps,
    comp_psnr,
    comp_spectrum,
    comp_transform,
    ft,
    keep,
    mo,
    np,
    plt,
    viz,
):
    _t = comp_transform.value
    _name = _t.upper()
    _frac = keep.value / 100
    _rec = ft.compress(comp_image, _frac, transform=_t)
    _p = ft.psnr(comp_image, _rec)
    _p_other = ft.psnr(
        comp_image,
        ft.compress(comp_image, _frac, transform="dct" if _t == "fft" else "fft"),
    )
    _n = comp_image.shape[0]
    _k = max(1, round(_frac * comp_image.size))
    _spec = comp_spectrum[_t]
    _thr = np.partition(_spec.ravel(), comp_image.size - _k)[-_k]
    _mask = _spec >= _thr
    if _t == "fft":
        # shift the zero frequency to the centre (same as np.fft.fftshift);
        # the DCT has its zero frequency in the top-left corner already
        _mask = np.roll(_mask, (_n // 2, _n // 2), axis=(0, 1))

    _fig, _axes = plt.subplots(1, 4, figsize=(13, 3.6))
    _panels = [
        (comp_image, "original", "gray", (0, 1)),
        (_rec, f"{_name}, {keep.value:g} % kept: {_p:.1f} dB", "gray", (0, 1)),
        (np.abs(_rec - comp_image), "absolute error", "magma", (0, 0.3)),
        (_mask, f"kept coefficients ({_k})", "Blues", (0, 1)),
    ]
    for _ax, (_img, _title, _cmap, _lim) in zip(_axes, _panels, strict=True):
        _ax.imshow(_img, cmap=_cmap, vmin=_lim[0], vmax=_lim[1])
        _ax.set_title(_title, fontsize=10)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.grid(False)
    _fig.tight_layout()

    _fig2, _ax2 = plt.subplots(figsize=(7.5, 3.2))
    for _tt in ("fft", "dct"):
        _ax2.semilogx(
            100 * comp_keeps,
            comp_psnr[_tt],
            color=viz.COLORS[_tt],
            label=_tt.upper(),
        )
    _ax2.legend()
    _ax2.plot(
        [keep.value],
        [_p],
        "o",
        color=viz.COLORS[_t],
        markersize=9,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _ax2.set(
        xlabel="coefficients kept [%]",
        ylabel="PSNR [dB]",
        title="Quality over compression rate",
    )
    _fig2.tight_layout()

    _gain = comp_psnr["dct"] - comp_psnr["fft"]
    viz.experiment(
        [keep, comp_transform],
        [_fig, _fig2],
        mo.md(f"""
    With the {_name}, {keep.value:g} % of the
    coefficients give {_p:.1f} dB (the {"DCT" if _t == "fft" else "FFT"}
    gives {_p_other:.1f} dB). From about 2 % on, the gradient, the blob and
    even the fine stripes look right. The stripes are essentially one
    frequency, so they need only a few small clusters in the right panel.
    What costs is *sharp edges*: the error concentrates along the disk, the
    rectangle and the border of the stripe patch, because a jump needs
    contributions from all frequencies.

    The FFT treats the image as periodic, so the gradient creates an extra
    jump where the image wraps around, and that jump costs coefficients too.
    The DCT mirrors the image instead, so that jump is gone: its curve lies
    {_gain.min():.1f} to {_gain.max():.1f} dB above the FFT curve at every
    rate. The gain is moderate
    here because most of the error sits at the edges inside the image, which
    both transforms pay for. JPEG uses the DCT for the same reason, applied
    to 8 × 8 blocks.
    """),
        readout=("PSNR", f"{_p:.1f} dB"),
    )
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, viz):
    # Hermite vs. Lagrange with the same three nodes for sin(3x) on [0, 2]
    _f, _df = (lambda s: np.sin(3 * s)), (lambda s: 3 * np.cos(3 * s))
    _xn = np.array([0.0, 1.0, 2.0])
    _xx = np.linspace(0, 2, 400)
    _z, _c = ip.hermite_interp(_xn, [[_f(_s), _df(_s)] for _s in _xn])

    _fig, _ax = plt.subplots(figsize=(6, 3.9))
    _ax.plot(_xx, _f(_xx), color=viz.COLORS["reference"], lw=3, label="sin(3x)")
    _ax.plot(
        _xx,
        ip.lagrange_eval(_xn, _f(_xn), _xx),
        color=viz.COLORS["values_only"],
        label="values only (degree 2)",
    )
    _ax.plot(
        _xx,
        ip.hermite_eval(_z, _c, _xx),
        color=viz.COLORS["hermite"],
        label="values + slopes (degree 5)",
    )
    for _s in _xn:
        _ax.plot(
            [_s - 0.15, _s + 0.15],
            [_f(_s) - 0.15 * _df(_s), _f(_s) + 0.15 * _df(_s)],
            color=viz.TEXT,
            lw=1.5,
        )
    _ax.plot(_xn, _f(_xn), "o", color=viz.TEXT, markersize=5)
    _ax.set(xlabel="x", ylim=(-1.6, 1.6), title="Hermite: same nodes, more data")
    _ax.legend(fontsize=7, loc="lower left")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.8 Hermite interpolation: values and slopes

    **Hermite interpolation** also prescribes derivatives. Repeat node
    $x_i$ once per condition; on $k + 1$ equal nodes the divided difference
    becomes $f^{(k)}(x_i)/k!$, the limit of the difference quotient.
    """),
            _fig,
            mo.md(r"""
    **What to notice:** Hermite with the same three nodes uses six
    conditions instead of three and follows the sine much better between
    the nodes; the short black lines are the prescribed slopes. Splines
    (4.2) are built from the same idea: matching values *and* derivatives
    piece by piece.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    ridge_log_lam = mo.ui.slider(
        -12, 1, step=0.5, value=-2, label="log₁₀ λ", show_value=True
    )
    mo.md(r"""
    ### 4.9 Ridge regression: taming the overfit of 4.4

    Back to the degree-15 fit of 4.4, which goes wild between and beyond the
    20 training points. Instead of lowering the degree, keep it and punish
    large coefficients:
    $$\min_c \; \|V c - y\|^2 + \lambda \|c\|^2 .$$
    The penalty is just more rows of the residual, so `ridge` solves the
    augmented least squares problem $\begin{bmatrix} V \\ \sqrt{\lambda} I
    \end{bmatrix} c \approx \begin{bmatrix} y \\ 0 \end{bmatrix}$ with
    the QR solver of 4.5, without ever forming $V^\top V$. In a neural
    network the same penalty is called *weight decay*.
    """)
    return (ridge_log_lam,)


@app.cell(hide_code=True)
def _(fit_data, ip, ls, mo, np, plt, ridge_log_lam, viz):
    _deg = 15
    _x, _y = fit_data["x"], fit_data["y"]
    _xt, _yt = fit_data["x_test"], fit_data["y_test"]
    _V = ip.vandermonde_matrix(_x, _deg)
    _lams = np.logspace(-12, 1, 53)

    def _rmse(c, x, y):
        return np.sqrt(np.mean((ip.monomial_eval(c, x) - y) ** 2))

    _coeffs = [ls.ridge(_V, _y, _l) for _l in _lams]
    _train = np.array([_rmse(_c, _x, _y) for _c in _coeffs])
    _test = np.array([_rmse(_c, _xt, _yt) for _c in _coeffs])
    _plain = ls.polyfit(_x, _y, _deg)
    _lam = 10.0**ridge_log_lam.value
    _c = ls.ridge(_V, _y, _lam)
    _t = np.linspace(-1, 1, 600)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    _ax1.plot(
        _t,
        fit_data["truth"](_t),
        color=viz.COLORS["reference"],
        linewidth=3,
        label="true function",
    )
    _ax1.plot(_x, _y, "o", color=viz.TEXT, zorder=5, label="training")
    _ax1.plot(
        _t,
        ip.monomial_eval(_plain, _t),
        color=viz.COLORS["unregularized"],
        linewidth=1,
        alpha=0.6,
        label="degree 15, λ = 0",
    )
    _ax1.plot(
        _t,
        ip.monomial_eval(_c, _t),
        color=viz.COLORS["ridge"],
        label=f"degree 15, λ = 1e{ridge_log_lam.value:g}",
    )
    _ax1.set(xlabel="x", ylim=(-2.2, 2.2), title="Ridge fit")
    # framed: the unregularised fit runs through the upper left corner
    _ax1.legend(
        loc="upper left",
        fontsize=8,
        frameon=True,
        framealpha=0.9,
        facecolor=viz.SURFACE,
        edgecolor="none",
    )

    _ax2.loglog(_lams, _train, "-", color=viz.COLORS["train"], label="train RMSE")
    _ax2.loglog(_lams, _test, "-", color=viz.COLORS["test"], label="test RMSE")
    _ax2.axvline(_lam, color=viz.COLORS["selection"], linestyle="--", linewidth=1)
    _ax2.axhline(0.1, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax2.set(xlabel="λ", ylabel="RMSE", title="Error over λ", ylim=(0.05, 300))
    # framed: the slider line can pass under it
    _ax2.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9,
                facecolor=viz.SURFACE, edgecolor="none")  # fmt: skip
    _fig.tight_layout()

    _best = int(np.argmin(_test))
    viz.experiment(
        [ridge_log_lam],
        [
            _fig,
            mo.md(rf"""
    Test RMSE: λ = 0 {_rmse(_plain, _xt, _yt):.3g}; best λ on the test data
    ({_lams[_best]:.1e}) {_test[_best]:.3g}; slider {_rmse(_c, _xt, _yt):.3g}.
    The noise level is σ = 0.1.
    """),
        ],
        mo.md(r"""
    The train error only grows with λ, the test error
    first falls by more than three orders of
    magnitude, then grows again when λ
    flattens the fit towards zero: the same U-shape as over the degree in
    4.4, but with a continuous knob. With test data to spare,
    cross-validation picks λ directly. Also notice that the test
    error is not a clean U: the penalty acts on monomial coefficients,
    which are a poor measure of how wiggly the polynomial is.
    """),
        readout=("test RMSE", f"{_rmse(_c, _xt, _yt):.3g}"),
    )
    return


@app.cell
def _(mo):
    trig_n = mo.ui.slider(4, 24, value=8, label="samples n", show_value=True)
    trig_freq = mo.ui.slider(
        1, 25, value=3, label="signal frequency k", show_value=True
    )
    mo.md(r"""
    ### 4.10 Trigonometric interpolation and aliasing

    Sample $\cos(2\pi k t)$ at $n$ equidistant points of $[0, 1)$ and
    interpolate with `trig_interpolant`, i.e. with the coefficients
    $c = \mathrm{fft}(y)/n$. The interpolant only knows the frequencies
    $-n/2, \dots, n/2$.
    """)
    return trig_freq, trig_n


@app.cell(hide_code=True)
def _(ft, mo, np, plt, trig_freq, trig_n, viz):
    _n, _k = trig_n.value, trig_freq.value
    _tj = np.arange(_n) / _n
    _p = ft.trig_interpolant(np.cos(2 * np.pi * _k * _tj))
    _t = np.linspace(0, 1, 1200)
    _alias = abs((_k + _n // 2) % _n - _n // 2)
    _ok = 2 * _k <= _n
    if 2 * _k < _n:
        _now = f"below the limit, the interpolant has frequency {_alias} (correct)"
    elif 2 * _k == _n:
        _now = (
            "exactly $n/2$; a cosine survives (the samples are $\\pm 1$), a "
            "sine would sample to zero"
        )
    else:
        _now = (
            f"above the limit, the interpolant has frequency {_alias}, an "
            "*alias*: on the grid the two waves agree"
        )

    _fig, (_ax1, _ax2) = plt.subplots(
        1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2, 1]}
    )
    _ax1.plot(
        _t,
        np.cos(2 * np.pi * _k * _t),
        color=viz.COLORS["reference"],
        label=f"cos(2π·{_k}t)",
    )
    _ax1.plot(
        _t,
        _p(_t).real,
        color=viz.COLORS["resolved"] if _ok else viz.COLORS["aliased"],
        label="interpolant",
    )
    _ax1.plot(_tj, np.cos(2 * np.pi * _k * _tj), "o", color=viz.TEXT, zorder=5)
    _ax1.set(xlabel="t", ylim=(-1.4, 1.6))
    _ax1.legend(loc="upper right", ncols=2)
    _freq = _p.frequencies
    _order = np.argsort(_freq)
    _ax2.stem(
        _freq[_order],
        np.abs(_p.coeffs[_order]),
        linefmt=viz.COLORS["spectrum"],
        markerfmt="o",
        basefmt=viz.COLORS["guide"],
    )
    _ax2.set(xlabel="frequency", ylabel="|c_k|", title="coefficients", ylim=(0, 1.1))
    _fig.tight_layout()

    viz.experiment(
        [trig_n, trig_freq],
        _fig,
        mo.md(f"""
    - **Rule:** with {_n} samples the interpolant reproduces every frequency
      $|k| < n/2 = {_n / 2:g}$ exactly.
    - **Now:** $k = {_k}$: {_now}.
    - **Aliasing:** frequencies $k$ and $k + n$ take the same values at every
      sample, so the FFT cannot tell them apart. Try $k = {_n + 1}$.
    """),
        readout=("interpolant frequency", f"{_alias}"),
    )
    return


@app.cell
def _(mo):
    pspline_n = mo.ui.slider(4, 24, value=6, label="intervals n", show_value=True)
    mo.md(r"""
    ### 4.11 Periodic data: periodic vs. natural spline

    A closed curve, here one period of $f(t) = e^{\sin 2\pi t}$, needs a
    spline whose slope and curvature also match where the period starts
    again. The periodic spline solves the cyclic system of 2.4; the natural
    spline forces $s'' = 0$ at both ends instead.
    """)
    return (pspline_n,)


@app.cell(hide_code=True)
def _(ip, mo, np, plt, pspline_n, viz):
    def _f(t):
        return np.exp(np.sin(2 * np.pi * t))

    def _df(t):
        return 2 * np.pi * np.cos(2 * np.pi * t) * _f(t)

    _n = pspline_n.value
    _x = np.linspace(0, 1, _n + 1)
    _per = ip.cubic_spline(_x, _f(_x), bc="periodic")
    _nat = ip.cubic_spline(_x, _f(_x), bc="natural")
    _t = np.linspace(0, 1, 801)
    _tt = np.concatenate([_t - 1, _t[1:]])

    def _wrap(s):
        return np.concatenate([s(_t), s(_t[1:])])

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    _ax1.plot(_tt, _f(_tt), color=viz.COLORS["reference"], linewidth=3, label="f")
    _ax1.plot(_tt, _wrap(_per), color=viz.COLORS["spline"], label="periodic")
    _ax1.plot(
        _tt,
        _wrap(_nat),
        color=viz.COLORS["natural_spline"],
        linestyle="--",
        label="natural",
    )
    _ax1.axvline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax1.plot(np.concatenate([_x - 1, _x[1:]]), _f(np.concatenate([_x, _x[1:]])),
              "o", color=viz.TEXT, markersize=4, zorder=5)  # fmt: skip
    _ax1.set(xlabel="t (two periods, joint at t = 0)", title="spline over two periods")
    _ax1.legend(loc="upper right")

    _ns = np.arange(4, 41)
    _errs = {}
    for _bc in ("periodic", "natural"):
        _errs[_bc] = []
        for _m in _ns:
            _xm = np.linspace(0, 1, _m + 1)
            _s = ip.cubic_spline(_xm, _f(_xm), bc=_bc)
            _errs[_bc].append(np.max(np.abs(_s(_t) - _f(_t))))
        _errs[_bc] = np.array(_errs[_bc])
    _ax2.loglog(_ns, _errs["periodic"], color=viz.COLORS["spline"], label="periodic")
    _ax2.loglog(_ns, _errs["natural"], color=viz.COLORS["natural_spline"],
                linestyle="--", label="natural")  # fmt: skip
    _ax2.loglog(_ns, _errs["periodic"][0] * (_ns / _ns[0]) ** -4.0,
                color=viz.COLORS["guide"], linestyle=":", label="h⁴")  # fmt: skip
    _ax2.plot([_n], [_errs["periodic"][_n - 4]], "o", color=viz.COLORS["spline"],
              markersize=9, markeredgecolor=viz.SURFACE, markeredgewidth=2,
              zorder=5)  # fmt: skip
    _ax2.set(xlabel="intervals n", ylabel="max error", title="error over n")
    # plain labels: the log axis would print 3×10¹ and 4×10¹ into each other
    _ax2.set_xticks([4, 10, 20, 40], labels=["4", "10", "20", "40"])
    _ax2.set_xticks([], minor=True)
    _ax2.legend(loc="lower left")
    _fig.tight_layout()

    _jump = abs(_nat(np.array([1.0]), derivative=1)[0] - _nat(
        np.array([0.0]), derivative=1)[0])  # fmt: skip
    _ratio = _errs["natural"][-1] / _errs["periodic"][-1]
    viz.experiment(
        [pspline_n],
        _fig,
        mo.md(f"""
    - **At the joint** the natural spline has a kink: its slope jumps by
      {_jump:.2f} from the end of one period to the start of the next. The
      periodic spline is smooth there by construction.
    - **Convergence:** the periodic spline keeps the full $h^4$ rate; the
      natural one is held back by its wrong end condition and is
      {_ratio:.0f} times worse at $n = {_ns[-1]}$.
    - **Exact slope** at $t = 0$: {_df(0.0):.3f}; periodic spline
      {_per(np.array([0.0]), derivative=1)[0]:.3f}.
    """),
        readout=("max error periodic / natural",
                 f"{_errs['periodic'][_n - 4]:.1e} / {_errs['natural'][_n - 4]:.1e}"),
    )  # fmt: skip
    return


@app.cell
def _(mo):
    echo_delay = mo.ui.slider(1, 30, value=12, label="echo delay (samples)",
                              show_value=True)  # fmt: skip
    echo_gain = mo.ui.slider(0.0, 0.9, step=0.05, value=0.5, label="echo gain",
                             show_value=True)  # fmt: skip
    mo.md(r"""
    ### 4.12 Convolution with the FFT: adding an echo

    An echo filter is a short *impulse response* $h$: a 1 at delay 0 and the
    gain at the echo delay. Filtering the signal $x$ is the convolution
    $(x * h)_j = \sum_m x_m h_{j-m}$. By the **convolution theorem** the DFT
    turns it into a product:

    $$\widehat{x * h} = \hat{x} \cdot \hat{h} ,$$

    so `convolve` pads both to a power of two (enough zeros that nothing
    wraps around), multiplies the FFTs and transforms back: $O(n \log n)$
    instead of
    $O(n m)$ for the direct sum.
    """)
    return echo_delay, echo_gain


@app.cell(hide_code=True)
def _(echo_delay, echo_gain, ft, mo, np, plt, viz):
    _j = np.arange(60)
    # the bump touches the end of the window, so every echo runs past it
    _x = np.where(_j >= 35, np.sin(np.pi * (_j - 35) / 25) ** 2, 0.0)
    _h = np.zeros(echo_delay.value + 1)
    _h[0], _h[-1] = 1.0, echo_gain.value
    _y = ft.convolve(_x, _h).real
    _direct = np.convolve(_x, _h)
    _circ = ft.convolve_circular(_x, np.pad(_h, (0, _x.size - _h.size))).real

    _fig, (_ax1, _ax2) = plt.subplots(
        1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 3]}
    )
    _ax1.stem(np.arange(_h.size), _h, linefmt=viz.COLORS["impulse_response"],
              markerfmt="o", basefmt=viz.COLORS["guide"])  # fmt: skip
    _ax1.set(xlabel="j", title="impulse response h", ylim=(0, 1.1))
    _ax2.plot(_j, _x, color=viz.COLORS["signal"], linewidth=3, label="signal x")
    _ax2.plot(
        np.arange(_y.size), _y, color=viz.COLORS["filtered"], label="x * h (via FFT)"
    )
    _ax2.plot(_j, _circ, color=viz.COLORS["circular"], linestyle=":",
              label="circular, length 60")  # fmt: skip
    _ax2.set(xlabel="j", title="filtered signal")
    _ax2.legend(loc="upper right")
    _fig.tight_layout()

    _m = _x.size + _h.size - 1
    viz.experiment(
        [echo_delay, echo_gain],
        _fig,
        mo.md(f"""
    - **Echo:** the output is the signal plus a copy, scaled by
      {echo_gain.value:g} and shifted by {echo_delay.value} samples.
    - **Length:** the linear convolution has {_x.size} + {_h.size} − 1 =
      {_m} entries; `convolve` pads to {2 ** int(np.ceil(np.log2(_m)))}.
      It agrees with the direct sum to {np.max(np.abs(_y - _direct)):.0e}.
    - **Without padding** the FFT computes the *circular* convolution
      (dotted): the part of the echo that is pushed past sample
      {_x.size - 1} wraps around to the start. Push the delay up and watch
      it move in from the left.
    """),
        readout=("output length", f"{_m}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **The basis changes cost and stability, not the polynomial.**
       Monomial, Lagrange and Newton describe the same interpolant. The
       monomial coefficients become meaningless already for moderate $n$,
       even when the values look fine.
    2. **More nodes only help with good nodes.** Equidistant high-degree
       interpolation diverges for a perfectly smooth function. Chebyshev nodes
       or piecewise polynomials (splines) converge.
    3. **The right basis makes problems cheap and stable.** An orthonormal
       $Q$ keeps the condition of least squares at cond(A) instead of
       cond(A)², and the Fourier basis concentrates a typical signal in a
       few coefficients, which is what makes compression work, and computes
       them in $O(n \log n)$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Ch. 1 Floating point:** the Vandermonde matrix is a textbook example
      of an ill-conditioned problem, and Newton vs. Lagrange is a stability
      question in the sense of chapter 1. Normal equations vs. QR is the same
      story: same problem, the algorithm decides how many digits survive.
    - **Ch. 3 Quadrature:** Newton–Cotes rules integrate an interpolation
      polynomial instead of $f$, and Gauss quadrature picks the nodes
      optimally, like Chebyshev does here.
    - **Ch. 4 Direct solvers:** the spline system is tridiagonal, so the
      Thomas algorithm from Chapter 4 solves it in $O(n)$ instead of a dense
      $O(n^3)$ elimination; QR and `back_substitution` reappear there next
      to LU.
    - **Ch. 5 ODEs:** Adams–Bashforth methods integrate a polynomial that
      interpolates previous slopes.
    - **Machine learning:** linear regression *is* least squares, and
      experiment 4.4 is under- and overfitting in its simplest form, and
      ridge regression (4.9) is weight decay. Keeping
      the largest coefficients in a good basis (4.7) is the idea behind JPEG
      and, with a learned basis, behind PCA (ch. 7).
    - **[Bonus: Curves and the Ridge Parameter](../02_bonus_interpolation/).**
      It writes the interpolant in barycentric form, draws Bézier curves
      with de Casteljau's construction, and chooses λ in the ridge fit of
      4.9 with the L-curve.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(2),
        value=exercises.names(2)[0],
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
    typical mistake (the wrong distance in a divided difference, a missing
    factor 6 in the spline system, a factor 1/n in the forward DFT, ...)
    gets a hint instead of just a cross.
    "Printable worksheet" downloads a PDF with six exercises and a
    separate solution page, ready to print.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([2], count=6, seed=practice_new.value),
        filename="worksheet_chapter_2.pdf",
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
