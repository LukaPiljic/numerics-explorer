import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 3 - Quadrature",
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
    from numprog.part1.ch02_interpolation import interpolation as ip
    from numprog.part1.ch03_quadrature import quadrature as qd

    return ip, mo, qd, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    eps = np.finfo(float).eps

    def F(x):
        """Smooth test integrand used by every 'smooth f' experiment."""
        x = np.asarray(x)
        return np.exp(x) * np.cos(x)

    # antiderivative e^x (cos x + sin x) / 2, evaluated on [0, pi/2]
    F_A, F_B = 0.0, np.pi / 2
    F_EXACT = (np.exp(np.pi / 2) - 1) / 2
    return F, F_A, F_B, F_EXACT, eps, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3 · Quadrature

    Most integrals have no closed form, and many integrands are only known
    through a program that evaluates them. Quadrature replaces
    $\int_a^b f(x)\,dx$ by a weighted sum $\sum_i w_i f(x_i)$. The whole
    chapter is about one trade-off: how few evaluations of $f$ buy how many
    correct digits.

    **In this chapter**

    - rules from interpolation: midpoint, trapezoid and Simpson, their
      weights $\int L_i,$ remainders, and why positive weights matter;
    - composite rules, Romberg extrapolation and Archimedes' hierarchical
      sum;
    - Gauss: free nodes, degree $2n - 1$, nodes from an eigenvalue problem;
    - what goes wrong for rough integrands, and Monte Carlo in many
      dimensions.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    We want $I(f) = \int_a^b f(x)\,dx$ and may only *sample* $f$. Every rule in
    this chapter has the form

    $$Q(f) = \sum_{i=0}^{n} w_i\, f(x_i),$$

    so a rule is nothing but a choice of nodes $x_i$ and weights $w_i$. Two
    numbers describe its quality:

    - the **degree of exactness**: the largest $d$ with $Q(p) = I(p)$ for all
      polynomials of degree $\le d$,
    - the **order**: how fast the error falls when the step $h$ shrinks,
      $|Q - I| \approx C h^p$. On a log-log plot this is a straight line with
      slope $p$. For a composite rule $h$ is the width of one piece; for a
      single (simple) rule on $[a, b]$ one also speaks of the *local* order
      in $H = b - a$, which is one higher (section 2).

    The honest cost measure is the **number of evaluations of $f$**, because
    in practice $f$ is the expensive part (a simulation, a model, a sensor).
    Before any rule: integrate exactly what has a closed form, and split
    $[a, b]$ at kinks and jumps of $f$. Every error formula below needs
    smoothness only on each piece.
    """)
    return


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, ip, mo, np, plt, qd, viz):
    _m = (F_A + F_B) / 2
    _t = np.linspace(F_A, F_B, 300)
    _simple = [
        ("M", "midpoint", qd.midpoint, np.array([_m])),
        ("T", "trapezoid", qd.trapezoid, np.array([F_A, F_B])),
        ("S", "simpson", qd.simpson, np.array([F_A, _m, F_B])),
    ]
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for _ax, (_name, _role, _rule, _nodes) in zip(_axes, _simple, strict=True):
        _q = _rule(F, F_A, F_B)
        # the polynomial the rule integrates: constant, chord, parabola
        _p = ip.lagrange_eval(_nodes, F(_nodes), _t)
        _ax.fill_between(_t, 0, _p, color=viz.COLORS[_role], alpha=0.25, linewidth=0)
        _ax.plot(_t, _p, color=viz.COLORS[_role], linewidth=1.5)
        _ax.plot(_t, F(_t), color=viz.TEXT, linewidth=2)
        _ax.plot(_nodes, F(_nodes), "o", color=viz.TEXT, markersize=5, zorder=5)
        _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
        _err = F_EXACT - _q
        _ax.set(xlabel="x", title=f"{_name} = {_q:.3f},  I − {_name} = {_err:+.3f}")
    _axes[0].set_ylabel("f(x)")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ## 2. Mechanism

    **Interpolatory rules: integrate the interpolant.** Take the
    interpolation polynomial of Chapter 2 through the points $(x_i, f(x_i))$
    in Lagrange form, $p = \sum_i f(x_i)\,L_i$, and integrate it exactly:

    $$\int_a^b p(x)\,dx = \sum_i g_i\, f(x_i), \qquad
      g_i = \int_a^b L_i(x)\,dx.$$

    The weights depend only on the nodes, never on $f$, so they are
    computed once. Because the rule reproduces every polynomial of degree
    $\le n$ through $n + 1$ nodes, the weights also solve the *moment
    equations* $\sum_i g_i\, x_i^k = \int_a^b x^k\,dx$, $k = 0, \dots, n$
    (the method of undetermined coefficients). The equation for $k = 0$
    says that the weights add up to $b - a$.

    **The simple rules.** With $H = b - a$ and the midpoint $m$:

    $$M = H\,f(m), \qquad T = \tfrac{H}{2}\,\bigl(f(a) + f(b)\bigr), \qquad
      S = \tfrac{H}{6}\,\bigl(f(a) + 4 f(m) + f(b)\bigr).$$

    The midpoint (rectangle) rule integrates a constant, the trapezoid rule
    the chord, and Simpson's rule (also called Kepler's barrel rule) the
    parabola through the ends and the midpoint. With equidistant nodes
    these are *Newton–Cotes* rules; `newton_cotes(n)` gives the weights for
    any $n$. Two of them gain a degree for free. For a line, the midpoint
    rule's error left of $m$ cancels its error right of $m$. For a cubic,
    Simpson's error is odd about $m$ and cancels too.

    One step on $[0, \pi/2]$ for $f(x) = e^x \cos x$; the shaded area is
    what each rule computes, the black curve is $f$:
    """),
            _fig,
            mo.md(rf"""
    Exact: $I = {F_EXACT:.3f}$. The rectangle overshoots, the chord misses
    the whole bump, the parabola through three values is off by only
    {abs(F_EXACT - qd.simpson(F, F_A, F_B)):.3f}.
    """),
            mo.md(r"""

    | rule | nodes | error $I - Q$, one step | degree | local order | composite order |
    |---|---|---|---|---|---|
    | midpoint | $m$ | $+\frac{H^3}{24}\,f''(\xi)$ | 1 | 3 | 2 |
    | trapezoid | $a, b$ | $-\frac{H^3}{12}\,f''(\xi)$ | 1 | 3 | 2 |
    | Simpson | $a, m, b$ | $-\frac{H^5}{2880}\,f^{(4)}(\xi)$ | 3 | 5 | 4 |

    "Degree" is the degree of exactness, the local order counts powers of
    $H$ for one step, the composite order powers of $h$.

    This chapter writes errors as $I - Q$. Many texts define the remainder
    the other way round, $R = Q - I$: then every entry flips its sign
    ($R_T = +\frac{H^3}{12} f''(\xi)$) and nothing else changes. Simpson's
    remainder is also written with the half width $h = H/2$ as
    $-\frac{h^5}{90} f^{(4)}(\xi)$, and the degree of exactness is
    sometimes called the *accuracy* of a rule.

    **Local and global order.** A composite rule applies a simple rule on
    $n = (b-a)/h$ pieces of width $h$. Each piece contributes an error
    $O(h^3)$ (trapezoid) or $O(h^5)$ (Simpson), and $(b-a)/h$ such terms
    add up to $O(h^2)$ or $O(h^4)$: summing costs one order. "Simpson has
    order 5" (one step, in $H$) and "Simpson has order 4" (composite, in
    $h$) describe the same rule.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, qd, viz):
    _Hs = 0.5 ** np.arange(2, 8)
    _local = {
        _name: viz.empirical_order(
            _Hs, [abs(_rule(np.exp, 0.0, _H) - np.expm1(_H)) for _H in _Hs]
        )
        for _name, _rule in [
            ("midpoint", qd.midpoint),
            ("trapezoid", qd.trapezoid),
            ("Simpson", qd.simpson),
        ]
    }
    _ns = 2 ** np.arange(3, 8)
    _global = {
        _name: viz.empirical_order(
            1 / _ns,
            [abs(_rule(np.exp, 0.0, 1.0, int(_n)) - np.expm1(1.0)) for _n in _ns],
        )
        for _name, _rule in [
            ("midpoint", qd.composite_midpoint),
            ("trapezoid", qd.composite_trapezoid),
            ("Simpson", qd.composite_simpson),
        ]
    }
    _rows = "\n".join(
        f"    | {_k} | {_local[_k]:.2f} | {_global[_k]:.2f} |" for _k in _local
    )
    mo.accordion(
        {
            "Measuring the local and the global order": mo.md(
                f"""
    $f = e^x$. One step on $[0, H]$ for $H = 1/4, \\dots, 1/128$ (local
    order), and the composite rule on $[0, 1]$ with $n = 8, \\dots, 128$
    pieces (global order). Fitted slopes of the error:

    | rule | local order | global order |
    |---|---|---|
{_rows}

    Each composite order is one below the local one.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, ip, mo, np, plt, qd, viz):
    # composite rules: pieces and weights (read off the rules applied to e_i)
    _n = 4
    _x = np.linspace(F_A, F_B, _n + 1)
    _h = (F_B - F_A) / _n
    _t = np.linspace(F_A, F_B, 300)
    _composite = [
        ("trapezoid", "trapezoid", qd.trapezoid_data, 1, 2),
        ("Simpson", "simpson", qd.simpson_data, 2, 3),
    ]
    _fig_c, _axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for _ax, (_name, _role, _rule, _step, _unit) in zip(_axes, _composite, strict=True):
        _w = np.array([_rule(_x, _e) for _e in np.eye(_n + 1)])
        for _i in range(0, _n, _step):
            _nodes = _x[_i : _i + _step + 1]
            _tt = np.linspace(_nodes[0], _nodes[-1], 80)
            _p = ip.lagrange_eval(_nodes, F(_nodes), _tt)
            _ax.fill_between(
                _tt, 0, _p, color=viz.COLORS[_role], alpha=0.25, linewidth=0
            )
            _ax.plot(_tt, _p, color=viz.COLORS[_role], linewidth=1.5)
            _ax.axvline(_nodes[0], color=viz.SURFACE, linewidth=2)
        _ax.plot(_t, F(_t), color=viz.TEXT, linewidth=2)
        _ax.plot(_x, F(_x), "o", color=viz.TEXT, markersize=5, zorder=5)
        for _xi, _wi in zip(_x, _w, strict=True):
            _ax.text(
                _xi,
                0.08,
                f"{_wi * _unit / _h:.0f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color=viz.TEXT,
            )
        _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
        _ax.set(
            xlabel="x",
            title=f"{_name}, n = {_n}: weights × h/{_unit}",
        )
    _axes[0].set_ylabel("f(x)")
    _fig_c.tight_layout()

    # Romberg: which nodes each row samples, and the extrapolation to h = 0
    _rows = 4
    _R = qd.romberg(F, F_A, F_B, _rows)
    _T = _R[:, 0]
    _h2 = ((F_B - F_A) / 2.0 ** np.arange(_rows)) ** 2
    _fig_r, (_ax1, _ax2, _ax3) = plt.subplots(
        1, 3, figsize=(10.5, 3.4), width_ratios=[1.15, 1, 1]
    )
    for _k in range(_rows):
        _nodes = np.linspace(F_A, F_B, 2**_k + 1)
        _new = np.ones(_nodes.size, dtype=bool)
        if _k > 0:
            _new[::2] = False
        _ax1.plot(
            _nodes[~_new],
            np.full((~_new).sum(), _k),
            "o",
            color=viz.COLORS["faint"],
            markersize=8,
            label="reused" if _k == 1 else None,
        )
        _ax1.plot(
            _nodes[_new],
            np.full(_new.sum(), _k),
            "o",
            color=viz.COLORS["romberg"],
            markersize=8,
            label="new" if _k == 1 else None,
        )
        _ax1.text(F_B + 0.12, _k, f"T = {_T[_k]:.4f}", va="center", fontsize=9)
    _ax1.set(
        xlim=(F_A - 0.1, F_B + 0.85),
        ylim=(_rows - 0.4, -1.3),
        yticks=range(_rows),
        yticklabels=[f"n = {2**_k}" for _k in range(_rows)],
        xlabel="x",
        title="each row samples only the new midpoints",
    )
    # one row above the n = 1 nodes, so the legend dots are not read as nodes
    _ax1.legend(fontsize=8, loc="upper center", ncol=2)
    # the same picture twice: all four sums, and zoomed in near h^2 = 0
    for _ax, _right in [(_ax2, _h2[0]), (_ax3, 1.15 * _h2[2])]:
        _s = np.linspace(0, _right, 200)
        _ax.plot(
            _s,
            ip.lagrange_eval(_h2[:2], _T[:2], _s),
            color=viz.COLORS["simpson"],
            label="line, 2 sums",
        )
        _ax.plot(
            _s,
            ip.lagrange_eval(_h2[:3], _T[:3], _s),
            color=viz.COLORS["romberg"],
            label="parabola, 3 sums",
        )
        _ax.plot(
            _h2,
            _T,
            "o",
            color=viz.COLORS["trapezoid"],
            markersize=7,
            zorder=5,
            label="$T_h$",
        )
        _ax.axhline(
            F_EXACT,
            color=viz.COLORS["guide"],
            linestyle="--",
            linewidth=1,
            label="exact I",
        )
        _ax.set(xlabel="h²")
    for _j, _role in [(1, "simpson"), (2, "romberg")]:
        _ax3.plot([0], [_R[_j, _j]], "o", color=viz.COLORS[_role], zorder=6)
    _ax2.set(ylabel="value", title="extrapolate to h² = 0")
    _ax2.legend(fontsize=8, loc="lower left")
    _ax3.set(
        xlim=(-0.01, 1.15 * _h2[2]),
        ylim=(_T[2] - 0.02, F_EXACT + 0.012),
        title="zoomed in near h² = 0",
    )
    _fig_r.tight_layout()

    # the Romberg tableau as a triangle scheme
    def _romberg_scheme(R, h_labels):
        """R[k, j] in row k, column j; each entry is built from its left
        neighbour (arrow ->) and the entry above that (arrow down-right)."""
        n = R.shape[0]
        cell = "padding:0.15rem 0.5rem; white-space:nowrap; text-align:center"
        # label and header cells fill their grid area, so the rules are unbroken
        fill = (
            "justify-self:stretch; align-self:stretch; display:flex;"
            " align-items:center; justify-content:center"
        )
        muted = f"color:{viz.TEXT_SECONDARY}"
        rule = f"1px solid {viz.COLORS['guide']}"
        arrow = f"color:{viz.TEXT_SECONDARY}; font-size:1.15rem; line-height:1"
        label = f"{cell}; {fill}; {muted}"
        names = {0: "trapezoid", 1: "Simpson", 2: "Boole"}
        html = [
            f"<div style='grid-row:1; grid-column:1; {cell}; {fill}; {muted};"
            f" border-bottom:{rule}'>h</div>",
            f"<div style='grid-row:1; grid-column:2; {cell}; {fill}; {muted};"
            f" border-bottom:{rule}; border-right:{rule}'>k</div>",
        ]
        for j in range(n):
            span = 2 if j + 1 < n else 1
            note = f" · {names[j]}" if j in names else ""
            html.append(
                f"<div style='grid-row:1; grid-column:{2 * j + 3} / span {span};"
                f" {cell}; {fill}; justify-content:flex-start; {muted};"
                f" font-size:0.78rem; border-bottom:{rule}'>j = {j}{note}</div>"
            )
        for k in range(n):
            for row, (h, kk) in [(2 * k + 2, (h_labels[k], k)), (2 * k + 3, ("", ""))]:
                html.append(
                    f"<div style='grid-row:{row}; grid-column:1; {label}'>{h}</div>"
                    f"<div style='grid-row:{row}; grid-column:2; {label};"
                    f" border-right:{rule}'>{kk}</div>"
                )
            for j in range(k + 1):
                last = (k, j) == (n - 1, n - 1)
                color = viz.ORANGE if last else viz.TEXT
                html.append(
                    f"<div style='grid-row:{2 * k + 2}; grid-column:{2 * j + 3};"
                    f" {cell}; color:{color}; font-weight:{700 if last else 400}'>"
                    f"{R[k, j]:.8f}</div>"
                )
                if j >= 1:
                    html.append(
                        f"<div style='grid-row:{2 * k + 2}; grid-column:{2 * j + 2};"
                        f" {arrow}'>→</div>"
                        f"<div style='grid-row:{2 * k + 1}; grid-column:{2 * j + 2};"
                        f" {arrow}'>↘</div>"
                    )
        return mo.Html(
            "<div style='display:inline-grid; align-items:center;"
            " justify-items:center;"
            f" grid-template-columns:auto auto repeat({n}, auto auto);"
            " grid-auto-rows:minmax(0.9rem, auto);"
            " font-family:var(--nx-font-mono, monospace); font-size:0.9rem;"
            " margin:0.4rem 0'>" + "".join(html) + "</div>"
        )

    _levels_s = 5
    _Rs = qd.romberg(F, F_A, F_B, _levels_s)
    _scheme = _romberg_scheme(_Rs, ["H"] + [f"H/{2**_k}" for _k in range(1, _levels_s)])

    # Archimedes on a parabola: triangle areas 1, 1/4, 1/16, ...
    def _para(x):
        return 1.0 - np.asarray(x) ** 2

    _levels = 3
    _c = qd.archimedes(_para, -1.0, 1.0, _levels).contributions
    _fig_a, _axes = plt.subplots(1, _levels, figsize=(10, 2.8), sharey=True)
    _tt = np.linspace(-1.0, 1.0, 300)
    for _L, _ax in enumerate(_axes, start=1):
        for _level in range(1, _L + 1):
            _hl = 2.0 / 2**_level
            for _m in -1.0 + _hl * (2 * np.arange(2 ** (_level - 1)) + 1):
                _xs = np.array([_m - _hl, _m, _m + _hl])
                _ax.fill(
                    _xs,
                    _para(_xs),
                    facecolor=viz.COLORS["romberg"],
                    alpha=0.85 if _level == _L else 0.3,
                    edgecolor=viz.SURFACE,
                    linewidth=0.8,
                )
        _ax.plot(_tt, _para(_tt), color=viz.TEXT, linewidth=2)
        _ax.set(
            xlabel="x",
            title=f"level {_L}: +{_c[_L]:g}, sum {_c[: _L + 1].sum():g}",
        )
    _axes[0].set_ylabel("f(x)")
    _fig_a.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    **Composite rules: shrink h, not raise the degree.** Two things rule
    out Newton–Cotes rules of high degree. The interpolant itself can
    diverge on equidistant nodes (Runge, Chapter 2). And the weights turn
    negative: for $n = 8$ and for every $n \ge 10$ subintervals some
    $g_i < 0$ (section 3.2).
    If every value $f(x_i)$ carries an error of at most $\varepsilon$
    (measurement, rounding), the rule's value moves by up to
    $\varepsilon \sum_i |g_i|$. With positive weights this is
    $\varepsilon\,(b - a)$, no worse than the data. With negative weights
    $\sum_i |g_i|$ grows quickly with $n$.

    So instead we cut $[a, b]$ into $n$ pieces of width $h = (b-a)/n$ and
    apply the trapezoid rule on each piece, or Simpson's rule on each pair
    of neighbouring pieces ($n$ even). Their weights
    $h\,(\frac12, 1, \dots, 1, \frac12)$ and
    $\frac{h}{3}\,(1, 4, 2, \dots, 2, 4, 1)$ are all positive. The errors
    become

    $$I - T_h = -\frac{(b-a)\,h^2}{12} f''(\xi), \qquad
      I - S_h = -\frac{(b-a)\,h^4}{180} f^{(4)}(\xi),$$

    i.e. order 2 and order 4, each for some $\xi \in [a, b]$ (a different
    one per rule), provided $f''$ (trapezoid) or $f^{(4)}$ (Simpson) is
    continuous.
    (With $R = Q - I$ both signs flip.) Simpson needs an even number of
    subintervals, since it works on pairs.

    The same $f$ with $n = 4$ pieces; the bold numbers are the weights in
    units of $h/2$ (trapezoid) and $h/3$ (Simpson). A node where two pieces
    meet collects the end weight 1 from each side, hence the 2s; Simpson's
    midpoint of a pair gets 4:
    """),
            _fig_c,
            mo.callout(
                mo.md(
                    "**Key idea.** Positive weights make quadrature as "
                    "well-conditioned as adding up the data; negative weights "
                    "amplify data errors by $\\sum_i |g_i| / (b - a)$."
                ),
                kind="info",
            ),
            mo.md(r"""
    **Romberg: extrapolate to h → 0.** The trapezoid error is not only
    $O(h^2)$, it is a whole series in even powers (Euler–Maclaurin):
    $T_h = I + c_1 h^2 + c_2 h^4 + \dots$ Combining $T_h$ and $T_{h/2}$ as
    $(4 T_{h/2} - T_h)/3$ kills the $h^2$ term (this is exactly Simpson);
    repeating it with $4^j$ kills one more term per column of the tableau.
    Halving $h$ reuses all old points, so each new row only samples the
    midpoints. The diagonal entry $R_{kk}$ combines $k + 1$ trapezoid sums
    and is exact up to degree $2k + 1$: column 1 is Simpson (degree 3),
    column 2 Boole's rule (degree 5). Written out, with $H = b - a$ and
    $h_k = H/2^k$:

    $$R_{k,0} = T_{h_k}, \qquad
      R_{k,j} = R_{k,j-1} + \frac{R_{k,j-1} - R_{k-1,j-1}}{4^j - 1},
      \quad j = 1, \dots, k.$$

    Each entry comes from its left neighbour ($\rightarrow$) and the entry
    above that ($\searrow$). For $f(x) = e^x \cos x$ on $[0, \pi/2]$:
    """),
            _scheme,
            mo.md(rf"""
    Only column 0 evaluates $f$: row $k$ adds the {
                ", ".join(str(2 ** (_k - 1)) for _k in range(1, _levels_s))
            } new midpoints, {2 ** (_levels_s - 1) + 1} values in all. With
    exactly these values the last trapezoid sum $R_{{{_levels_s - 1},0}}$
    is off by {abs(_Rs[-1, 0] - F_EXACT):.1e}, the corner
    $R_{{{_levels_s - 1},{_levels_s - 1}}}$ by
    {abs(_Rs[-1, -1] - F_EXACT):.1e}.
    """),
            mo.md(r"""
    The tableau is Neville's scheme from Chapter 2 in disguise: each entry
    is the value at $h^2 = 0$ of the polynomial in $h^2$ through some of the
    points $(h_i^2, T_{h_i})$ (section 4.5). Seen this way, any decreasing
    step sequence works, for example $n = 1, 2, 3, 4, 6, 8, 12, \dots$
    subintervals; the divisor $4^j - 1$ becomes
    $(h_{k-j}/h_k)^2 - 1$ (`romberg(..., ns=...)`).

    Both ideas for $e^x \cos x$ on $[0, \pi/2]$: on the left the points
    each trapezoid sum needs, on the right the sums over $h^2$ and the
    polynomials through them, read off at $h^2 = 0$:
    """),
            _fig_r,
            mo.md(f"""
    The trapezoid sums lie almost on a line in $h^2$. The line through the
    first two, read at $h^2 = 0$, gives {_R[1, 1]:.4f} (Simpson's rule); the
    parabola through three gives {_R[2, 2]:.4f}, against $I = {F_EXACT:.4f}$.
    The finest trapezoid sum alone, with {2 ** (_rows - 1)} pieces, gives only
    {_T[-1]:.4f}.
    """),
            mo.md(r"""
    **Archimedes: refine without discarding.** Start with the trapezoid
    under the chord of $[a, b]$. Each level halves all intervals and adds,
    at every new midpoint, a triangle whose height is the *hierarchical
    surplus* $s = f(\text{mid}) - \frac{1}{2}\bigl(f(\text{left}) +
    f(\text{right})\bigr)$, the height of $f$ above the chord. After $L$
    levels the sum equals the trapezoid sum with $2^L$ pieces, but it was
    built incrementally: stopping, continuing, or refining only where the
    surpluses are large (adaptivity) never discards a value. For a
    parabola each level adds exactly a quarter of the previous one,
    Archimedes' series $1 + \frac14 + \frac1{16} + \dots = \frac43$ for the
    area of a parabolic segment (below; section 3.4 does the same for
    $e^x \cos x$). In $d$ dimensions the same hierarchy leads to sparse
    grids.
    """),
            _fig_a,
            mo.md(rf"""
    $f(x) = 1 - x^2$ on $[-1, 1]$: the chord is 0, so level 0 adds nothing.
    The levels add {", ".join(f"{_v:g}" for _v in _c[1:])}, each
    {_c[2] / _c[1]:g} of the one before; the sum {_c.sum():.4f} approaches
    $\frac{{4}}{{3}}$ (paler: the earlier levels).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ip, mo, np, plt, qd, viz):
    _n = 6
    _x, _w = qd.gauss_legendre(_n)
    _g = qd.interpolatory_weights(_x, -1.0, 1.0)
    _diff = float(np.max(np.abs(_g - _w)))

    # two nodes each: at the ends (trapezoid) or at the Gauss points
    _cubic = np.polynomial.Polynomial([2.2, 0.3, -1.0, 0.6])
    _exact = _cubic.integ()(1.0) - _cubic.integ()(-1.0)
    _t = np.linspace(-1.0, 1.0, 300)
    _two = [
        ("trapezoid", "trapezoid", np.array([-1.0, 1.0]), np.array([1.0, 1.0])),
        ("Gauss", "gauss", *qd.gauss_legendre(2)),
    ]
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
    for _ax, (_name, _role, _nodes, _weights) in zip(_axes, _two, strict=True):
        _q = float(_weights @ _cubic(_nodes))
        _deg = qd.degree_of_exactness(_nodes, _weights, -1.0, 1.0)
        # both rules integrate the line through their two values
        _line = ip.lagrange_eval(_nodes, _cubic(_nodes), _t)
        _ax.fill_between(_t, 0, _line, color=viz.COLORS[_role], alpha=0.25, linewidth=0)
        _ax.plot(_t, _line, color=viz.COLORS[_role], linewidth=1.5)
        _ax.plot(_t, _cubic(_t), color=viz.TEXT, linewidth=2)
        _ax.plot(_nodes, _cubic(_nodes), "o", color=viz.TEXT, markersize=6, zorder=5)
        _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
        _ax.set(
            xlabel="x",
            title=f"{_name}: degree {_deg},  I − Q = {_exact - _q:+.1e}",
            xticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
        )
    _axes[0].set_ylabel("f(x)")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(rf"""
    **Gauss: choose the nodes too.** With $n$ free nodes *and* $n$ free
    weights there are $2n$ parameters, enough to be exact up to degree
    $2n - 1$. Newton–Cotes with $n$ nodes reaches only degree $n - 1$ (or
    $n$ for odd $n$), so Gauss roughly doubles it. More is impossible: the
    polynomial $(x - x_1)^2 \cdots (x - x_n)^2$ of degree $2n$ has a
    positive integral, but every rule with the nodes $x_i$ gives it 0. The
    optimal nodes on $[-1, 1]$ are the zeros of the Legendre polynomial
    $P_n$.

    Two values of a cubic ($I = {_exact:.4f}$), two ways. Both rules
    integrate the line through their two points. Through the ends it misses
    the cubic badly; through $\pm 1/\sqrt{{3}}$ the areas where the line
    lies above and below the cubic cancel exactly:
    """),
            _fig,
            mo.callout(
                mo.md(
                    "**Key idea.** Free nodes double the degree: $n$ Gauss "
                    "nodes integrate every polynomial of degree $2n - 1$ "
                    "exactly, and no $n$-point rule reaches $2n$."
                ),
                kind="info",
            ),
            mo.accordion(
                {
                    "Deriving the two-point rule by undetermined coefficients": mo.md(
                        r"""
    Unknowns $w_1, w_2, x_1, x_2$ on $[-1, 1]$; the rule must integrate
    $1, x, x^2, x^3$ exactly:

    $$w_1 + w_2 = 2, \quad w_1 x_1 + w_2 x_2 = 0, \quad
      w_1 x_1^2 + w_2 x_2^2 = \tfrac23, \quad w_1 x_1^3 + w_2 x_2^3 = 0.$$

    Multiply the second equation by $x_2^2$ and subtract the fourth:
    $w_1 x_1 (x_2^2 - x_1^2) = 0$. The factor $w_1 x_1$ cannot be 0: the
    second equation would then give $w_2 x_2 = 0$, so
    $w_1 x_1^2 + w_2 x_2^2 = 0$, against the third equation. The nodes are
    distinct, so $x_2 = -x_1 \ne 0$; then the second equation gives
    $w_1 = w_2$, the first $w_1 = w_2 = 1$, and the third
    $x_1^2 = \frac13$. The rule is $f(-1/\sqrt3) + f(1/\sqrt3)$. If one
    weight is prescribed instead, only three equations remain and the
    degree drops to 2.
    """
                    ),
                    "Why the Gauss weights are positive": mo.md(
                        rf"""
    Gauss is an interpolatory rule, so its weights are again
    $g_i = \int_{{-1}}^{{1}} L_i(x)\,dx$. Check for $n = {_n}$:
    `interpolatory_weights` on the Gauss nodes reproduces the Golub–Welsch
    weights to {_diff:.1e}.

    $L_i^2$ has degree $2n - 2 \le 2n - 1$, so the rule integrates it
    exactly. Since $L_i(x_j) = \delta_{{ij}}$,

    $$0 < \int_{{-1}}^{{1}} L_i^2\,dx = \sum_j g_j\, L_i(x_j)^2 = g_i.$$

    The Legendre polynomial appears in several normalisations: $P_n$ with
    $P_n(1) = 1$, the monic $\frac{{n!}}{{(2n)!}}
    \frac{{d^n}}{{dx^n}}(x^2 - 1)^n$, and the orthonormal $p_n$ used by
    Golub–Welsch below. They differ by constant factors only and have the
    same zeros.
    """
                    ),
                }
            ),
            mo.md(r"""
    **Golub–Welsch: nodes as eigenvalues.** Orthonormal polynomials satisfy
    a three-term recurrence. For the Legendre polynomials, normalised to
    $\int_{-1}^{1} p_k^2\,dx = 1$, it reads
    $x\,p_k = \beta_k p_{k-1} + \beta_{k+1} p_{k+1}$ with
    $\beta_k = k/\sqrt{4k^2 - 1}$ (a general weight function adds a term
    $\alpha_k p_k$). Written as a matrix, that recurrence is a symmetric
    tridiagonal *Jacobi matrix* $J$, and the eigenvalues of its leading
    $n \times n$ block are exactly the zeros of $p_n$. The weights come for
    free from the first component of each normalised eigenvector:
    $w_i = 2\,v_{0,i}^2$, where $2 = \int_{-1}^{1} 1\,dx$. A quadrature
    problem has turned into an
    eigenvalue problem (G. H. Golub, J. H. Welsch, *Calculation of Gauss
    Quadrature Rules*, Math. Comp. 23, 1969).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(inspect, mo, qd):
    _funcs = [
        qd.composite_simpson,
        qd.interpolatory_weights,
        qd.romberg,
        qd.archimedes,
        qd.gauss_legendre,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch03_quadrature/`) and tested in
    `tests/part1/ch03_quadrature/`.
    """),
            mo.accordion(
                {
                    f"`quadrature.{_f.__name__}`": mo.md(
                        f"```python\n{inspect.getsource(_f)}```"
                    )
                    for _f in _funcs
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    shade_n = mo.ui.slider(
        2, 20, step=2, value=4, label="subintervals n", show_value=True
    )
    shade_rule = mo.ui.dropdown(
        ["midpoint", "trapezoid", "Simpson"], value="trapezoid", label="rule"
    )
    mo.md(r"""
    ### 3.1 What the rules actually integrate

    $f(x) = e^x \cos x$ on $[0, \pi/2]$. The shaded area is what the rule
    computes: one rectangle at the height of the midpoint value per
    subinterval (midpoint), straight lines between neighbouring nodes
    (trapezoid), or one parabola per pair of subintervals (Simpson).
    """)
    return shade_n, shade_rule


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, ip, mo, np, plt, qd, shade_n, shade_rule, viz):
    _n = shade_n.value
    _rule_name = shade_rule.value
    _rules = {
        "midpoint": qd.composite_midpoint,
        "trapezoid": qd.composite_trapezoid,
        "Simpson": qd.composite_simpson,
    }
    _role = {"midpoint": "midpoint", "trapezoid": "trapezoid", "Simpson": "simpson"}[
        _rule_name
    ]
    _f = qd.CountedFunction(F)
    _q = _rules[_rule_name](_f, F_A, F_B, _n)
    _q2 = _rules[_rule_name](F, F_A, F_B, 2 * _n)
    _ratio = abs(_q - F_EXACT) / abs(_q2 - F_EXACT)
    _xn = np.linspace(F_A, F_B, _n + 1)

    _fig, _ax = plt.subplots(figsize=(6, 3.6))
    _t = np.linspace(F_A, F_B, 400)
    if _rule_name == "midpoint":
        _mids = (_xn[:-1] + _xn[1:]) / 2
        for _lo, _hi, _m in zip(_xn[:-1], _xn[1:], _mids, strict=True):
            _ax.fill_between(
                [_lo, _hi],
                0,
                F(_m),
                color=viz.COLORS[_role],
                alpha=0.25,
                linewidth=0,
            )
            _ax.plot([_lo, _hi], [F(_m)] * 2, color=viz.COLORS[_role], linewidth=1.2)
            _ax.axvline(_lo, color=viz.SURFACE, linewidth=2)
        _samples = _mids
    else:
        _step = 2 if _rule_name == "Simpson" else 1
        for _i in range(0, _n, _step):
            _nodes = _xn[_i : _i + _step + 1]
            _tt = np.linspace(_nodes[0], _nodes[-1], 60)
            _piece = ip.lagrange_eval(_nodes, F(_nodes), _tt)
            _ax.fill_between(
                _tt, 0, _piece, color=viz.COLORS[_role], alpha=0.25, linewidth=0
            )
            _ax.plot(_tt, _piece, color=viz.COLORS[_role], linewidth=1.2)
            _ax.axvline(_nodes[0], color=viz.SURFACE, linewidth=2)
        _samples = _xn
    _ax.plot(_t, F(_t), color=viz.TEXT, linewidth=2, label="f")
    _ax.plot(_samples, F(_samples), "o", color=viz.TEXT, markersize=5, zorder=5)
    _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax.set(xlabel="x", ylabel="f(x)", title=f"{_rule_name}, n = {_n}")
    _fig.tight_layout()

    _err_m = F_EXACT - qd.composite_midpoint(F, F_A, F_B, _n)
    _err_t = F_EXACT - qd.composite_trapezoid(F, F_A, F_B, _n)
    viz.experiment(
        [shade_n, shade_rule],
        [
            _fig,
            mo.md(
                f"""
    | | |
    |---|---|
    | rule value | {_q:.12f} |
    | exact | {F_EXACT:.12f} |
    | abs. error | {abs(_q - F_EXACT):.2e} |
    | evaluations of f | {_f.evaluations} |
    """
            ),
        ],
        mo.md(f"""
    Doubling $n$ from {_n} to {2 * _n} divides the {_rule_name} error by
    {_ratio:.1f}: about 4 for the second-order midpoint and trapezoid rules,
    about 16 for Simpson. At $n = {_n}$ the errors $I - Q$ of the midpoint
    and the trapezoid rule are {_err_m:.2e} and {_err_t:.2e}: opposite
    signs, ratio {_err_m / _err_t:.2f} (the theory says $-1/2$), and the
    midpoint rule needs one evaluation fewer. That is why the combination
    $(2M + T)/3$ of both on the same $n$ pieces is Simpson's rule on $2n$
    pieces.
    """),
        readout=("abs. error", f"{abs(_q - F_EXACT):.2e}"),
    )
    return


@app.cell
def _(mo):
    nc_n = mo.ui.slider(1, 16, value=8, label="subintervals n", show_value=True)
    mo.md(r"""
    ### 3.2 Weights and conditioning

    The weights $g_i = \int L_i$ of the Newton–Cotes rule with $n$
    equidistant subintervals of $[0, 1]$, computed by
    `interpolatory_weights` from the moment equations. On the right the
    amplification $\sum_i |g_i| / (b - a)$ (`weight_condition`) for
    Newton–Cotes, for Clenshaw–Curtis (the same construction on the
    Chebyshev extrema of Chapter 2, dense near the ends) and for Gauss
    with $n + 1$ nodes.
    """)
    return (nc_n,)


@app.cell(hide_code=True)
def _(mo, nc_n, np, plt, qd, viz):
    _n = nc_n.value
    _x, _g = qd.newton_cotes(_n)
    _ns = np.arange(1, 17)
    _kappa = {
        "Newton–Cotes": [qd.weight_condition(qd.newton_cotes(int(k))[1]) for k in _ns],
        "Clenshaw–Curtis": [
            qd.weight_condition(qd.clenshaw_curtis(int(k))[1]) for k in _ns
        ],
        "Gauss": [qd.weight_condition(qd.gauss_legendre(int(k) + 1)[1]) for k in _ns],
    }
    _roles = {
        "Newton–Cotes": "equidistant",
        "Clenshaw–Curtis": "chebyshev",
        "Gauss": "gauss",
    }
    _neg = [int(k) for k in _ns if qd.newton_cotes(int(k))[1].min() < 0]
    _from = next(k for k in _neg if all(j in _neg for j in range(k, 17)))
    _cc_dev = max(abs(v - 1) for v in _kappa["Clenshaw–Curtis"] + _kappa["Gauss"])

    # a data error of size eps in every value, with the worst signs
    _eps = 1e-3
    _shift = abs(float(np.dot(_g, _eps * np.sign(_g))))

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    _pos = _g >= 0
    _ax1.vlines(_x[_pos], 0, _g[_pos], color=viz.COLORS["stable"], linewidth=2)
    _ax1.plot(_x[_pos], _g[_pos], "o", color=viz.COLORS["stable"], label="g ≥ 0")
    _ax1.vlines(_x[~_pos], 0, _g[~_pos], color=viz.COLORS["error"], linewidth=2)
    _ax1.plot(_x[~_pos], _g[~_pos], "o", color=viz.COLORS["error"], label="g < 0")
    _ax1.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax1.set(xlabel="node x", ylabel="weight", title=f"Newton–Cotes, n = {_n}")
    _ax1.legend(fontsize=8)
    for _name, _vals in _kappa.items():
        # Gauss lies exactly on Clenshaw-Curtis (both 1): dashed, hollow markers
        _gauss = _name == "Gauss"
        _ax2.semilogy(
            _ns,
            _vals,
            "o--" if _gauss else "o-",
            markersize=6 if _gauss else 4,
            markerfacecolor="none" if _gauss else viz.COLORS[_roles[_name]],
            color=viz.COLORS[_roles[_name]],
            label=_name,
        )
    _ax2.plot(
        [_n],
        [_kappa["Newton–Cotes"][_n - 1]],
        "o",
        markersize=10,
        markerfacecolor="none",
        color=viz.COLORS["equidistant"],
    )
    _ax2.set(
        xlabel="subintervals n (n + 1 nodes)",
        ylabel="Σ|g| / (b − a)",
        title="amplification of data errors",
    )
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    _k = _kappa["Newton–Cotes"][_n - 1]
    viz.experiment(
        [nc_n],
        _fig,
        mo.md(f"""
    The weights add up to {_g.sum():.15f} $= b - a$ for every $n$. The first
    negative weight appears at $n = {_neg[0]}$, and from $n = {_from}$ on
    every rule has one. At $n = {_n}$, $\\sum_i |g_i| = {_k:.3g}$: an error
    of {_eps:.0e} in each value, with unlucky signs, moves the result by
    {_shift:.2e}, {_shift / _eps:.3g} times the data error. Clenshaw–Curtis
    and Gauss keep all weights positive, so their amplification stays 1 and
    their two lines coincide (the largest deviation from 1 here is
    {_cc_dev:.1e}).
    """),
        readout=("Σ|g| / (b − a)", f"{_k:.3g}"),
    )
    return


@app.cell
def _(mo):
    gw_n = mo.ui.slider(1, 12, value=5, label="nodes n", show_value=True)
    mo.md(r"""
    ### 3.3 Golub–Welsch, live

    The Jacobi matrix of the Legendre polynomials for $n$ nodes, and what its
    eigen-decomposition gives: the nodes (eigenvalues) are the zeros of $P_n$,
    the weights are $2 v_0^2$.
    """)
    return (gw_n,)


@app.cell(hide_code=True)
def _(gw_n, mo, np, plt, qd, viz):
    _n = gw_n.value
    _J = qd.legendre_jacobi_matrix(_n)
    _x, _w = qd.gauss_legendre(_n)

    _header = "| | " + " | ".join(str(_j) for _j in range(_n)) + " |\n"
    _header += "|---" * (_n + 1) + "|\n"
    _rows = "".join(
        f"| **{_i}** | "
        + " | ".join(
            "·" if _J[_i, _j] == 0 else f"{_J[_i, _j]:.3f}" for _j in range(_n)
        )
        + " |\n"
        for _i in range(_n)
    )

    _t = np.linspace(-1, 1, 400)
    _fig, (_ax1, _ax2) = plt.subplots(
        2, 1, figsize=(6, 4.2), sharex=True, height_ratios=[1.3, 1]
    )
    _P = np.polynomial.legendre.Legendre.basis(_n)
    _ax1.plot(_t, _P(_t), color=viz.COLORS["reference"], linewidth=1.5)
    _ax1.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax1.plot(_x, np.zeros_like(_x), "o", color=viz.COLORS["gauss"], zorder=5)
    _ax1.set(ylabel=f"$P_{{{_n}}}(x)$", title="nodes = eigenvalues of J")
    _ax2.vlines(_x, 0, _w, color=viz.COLORS["gauss"], linewidth=2)
    _ax2.plot(_x, _w, "o", color=viz.COLORS["gauss"])
    _ax2.set(xlabel="x", ylabel="weight", ylim=(0, max(1.05 * _w.max(), 0.1)))
    _fig.tight_layout()

    viz.experiment(
        [gw_n],
        [
            mo.md(f"**Jacobi matrix J ({_n}×{_n})**\n\n" + _header + _rows),
            _fig,
        ],
        mo.md(
            f"""
    Sum of the weights: {_w.sum():.15f} (= length of $[-1, 1]$).

    $J$ is tiny and symmetric tridiagonal. For $n \\ge 3$ the nodes cluster
    towards $\\pm 1$ like Chebyshev nodes (Chapter 2), and the weights are
    largest in the middle. The eigenvalues come from Chapter 7's
    own QR iteration (`qr_iteration`), not from `np.linalg.eigh`.
    """
        ),
        readout=("sum of weights", f"{_w.sum():.15f}"),
    )
    return


@app.cell
def _(mo):
    arch_levels = mo.ui.slider(0, 6, value=3, label="levels L", show_value=True)
    mo.md(r"""
    ### 3.4 Archimedes: refine without throwing anything away

    $f(x) = e^x \cos x$ on $[0, \pi/2]$ again. Level 0 is the trapezoid
    under the chord; every further level adds one triangle per new
    midpoint, with the surplus over the chord as its height (finer levels
    are drawn paler). On the right
    the size of each level's contribution.
    """)
    return (arch_levels,)


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, arch_levels, mo, np, plt, qd, viz):
    _L = arch_levels.value
    _counted = qd.CountedFunction(F)
    _res = qd.archimedes(_counted, F_A, F_B, _L)
    _trap = qd.composite_trapezoid(F, F_A, F_B, 2**_L)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    _t = np.linspace(F_A, F_B, 400)
    _ax1.fill_between(
        [F_A, F_B], 0, [F(F_A), F(F_B)], color=viz.COLORS["shade"], linewidth=0
    )
    for _level in range(1, _L + 1):
        _h = (F_B - F_A) / 2**_level
        _mid = F_A + _h * (2 * np.arange(2 ** (_level - 1)) + 1)
        # one colour for all levels, paler for every finer level
        _alpha = 0.85 - 0.12 * (_level - 1)
        for _m in _mid:
            _xs = [_m - _h, _m, _m + _h]
            _ax1.fill(
                _xs,
                F(np.array(_xs)),
                facecolor=viz.COLORS["romberg"],
                alpha=_alpha,
                linewidth=0.5,
                edgecolor=viz.SURFACE,
            )
    _ax1.plot(_t, F(_t), color=viz.TEXT, linewidth=2)
    _ax1.plot(_res.nodes, F(_res.nodes), "o", color=viz.TEXT, markersize=4)
    _ax1.set(xlabel="x", ylabel="f(x)", title=f"start trapezoid + {_L} levels")

    _levels = np.arange(0, 7)
    _full = qd.archimedes(F, F_A, F_B, 6).contributions
    _ax2.semilogy(
        _levels[1:],
        np.abs(_full[1:]),
        "o-",
        color=viz.COLORS["faint"],
        label="all 6 levels",
    )
    if _L >= 1:
        _ax2.semilogy(
            _levels[1 : _L + 1],
            np.abs(_res.contributions[1:]),
            "o",
            markersize=8,
            color=viz.COLORS["romberg"],
            label="levels shown",
        )
    _ax2.semilogy(
        _levels[1:],
        abs(_full[1]) * 4.0 ** -(_levels[1:] - 1),
        "--",
        color=viz.COLORS["guide"],
        label="ratio 1/4",
    )
    _ax2.set(xlabel="level", ylabel="|contribution|", title="what each level adds")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    _ratios = _full[2:] / _full[1:-1]
    viz.experiment(
        [arch_levels],
        _fig,
        mo.md(f"""
    With {_L} levels the hierarchical sum is {_res.value:.12f}; the
    trapezoid sum with $2^{{{_L}}} = {2**_L}$
    {"subinterval" if _L == 0 else "subintervals"} gives
    {_trap:.12f} (difference {abs(_res.value - _trap):.1e}). It cost
    {_counted.evaluations} evaluations, each value computed once. The
    contributions shrink by the factors
    {", ".join(f"{_r:.3f}" for _r in _ratios)} from level to level: close
    to $1/4$. The surplus of a smooth $f$ over an interval of width $2h$ is
    about $-\\frac{{h^2}}{{2}} f''$, so one triangle has the area
    $s\\,h \\approx -\\frac{{h^3}}{{2}} f''$: halving $h$ divides it by 8 and
    doubles the number of triangles. Large surpluses show where refining
    pays, which is the idea of adaptive quadrature (see the bonus notebook).
    """),
        readout=("error", f"{abs(_res.value - F_EXACT):.2e}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Experiments

    Experiments 4.1 and 4.2 plot the error against the **number of
    evaluations of f**, read from a `CountedFunction` (a wrapper around $f$
    that counts its calls), never computed from $n$; experiment 4.7 counts
    the $N = m^d$ grid points or the $N$ sample points. Trapezoid and
    Simpson use $n = 2, 4, \dots, 2^{10}$ subintervals, Romberg the diagonal
    entry $R_{L-1, L-1}$ for $L = 1, \dots, 11$ levels, Gauss $n = 1, \dots, 30$
    nodes. Errors below $10^{-17}$ (exact hits) are drawn at $10^{-17}$.
    """)
    return


@app.cell(hide_code=True)
def _(np, qd, viz):
    FLOOR = 1e-17

    def error_vs_cost(f, a, b, exact):
        """(evaluations, abs. errors) of all four methods for one integrand."""

        def measure(rule, sizes):
            costs, errors = [], []
            for size in sizes:
                counted = qd.CountedFunction(f)
                value = rule(counted, size)
                costs.append(counted.evaluations)
                errors.append(max(abs(value - exact), FLOOR))
            return np.array(costs), np.array(errors)

        ns = 2 ** np.arange(1, 11)
        return {
            "trapezoid": measure(lambda g, n: qd.composite_trapezoid(g, a, b, n), ns),
            "simpson": measure(lambda g, n: qd.composite_simpson(g, a, b, n), ns),
            "romberg": measure(
                lambda g, L: qd.romberg(g, a, b, L)[-1, -1], range(1, 12)
            ),
            "gauss": measure(lambda g, n: qd.gauss_quad(g, a, b, n), range(1, 31)),
        }

    def fitted_order(costs, errors, skip=2, above=1e-11):
        """Measured order in h ~ 1/cost: skips the first, pre-asymptotic
        points and stops before the rounding floor. For the composite rules
        pass costs - 1 = n, since h = (b-a)/n."""
        costs, errors = costs[skip:], errors[skip:]
        keep = errors > above
        return -viz.empirical_order(costs[keep], errors[keep])

    def plot_error_vs_cost(ax, data, title, slopes=(-2, -4)):
        labels = {
            "trapezoid": "trapezoid",
            "simpson": "Simpson",
            "romberg": "Romberg",
            "gauss": "Gauss",
        }
        for key, (costs, errors) in data.items():
            label = labels[key]
            if key in ("trapezoid", "simpson"):
                label += f" (order {fitted_order(costs - 1, errors):.2f})"
            ax.loglog(
                costs, errors, "o-", markersize=4, color=viz.COLORS[key], label=label
            )
        c0, e0 = data["trapezoid"][0][0], data["trapezoid"][1][0]
        x_ref = np.array([3, 1100])
        for i, slope in enumerate(slopes):
            line = viz.loglog_reference(
                ax, x_ref, slope, (c0, 3 * e0), label=f"slope {slope}"
            )
            if i > 0:  # tell the reference lines apart in the legend
                line.set_linestyle(":")
        ax.set(
            xlabel="evaluations of f",
            ylabel="abs. error",
            title=title,
            ylim=(FLOOR / 3, 3),
        )
        ax.legend(fontsize=8, loc="lower left")

    return FLOOR, error_vs_cost, fitted_order, plot_error_vs_cost


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, error_vs_cost, fitted_order, mo, plot_error_vs_cost, plt):
    smooth_data = error_vs_cost(F, F_A, F_B, F_EXACT)

    _fig, _ax = plt.subplots(figsize=(7, 4.5))
    plot_error_vs_cost(_ax, smooth_data, r"smooth: $e^x \cos x$ on $[0, \pi/2]$")
    _fig.tight_layout()

    def _first_below(key, tol=1e-12):
        costs, errors = smooth_data[key]
        hit = costs[errors < tol]
        return f"{hit[0]}" if len(hit) else "more than " + str(costs[-1])

    def _n(key):
        return smooth_data[key][0] - 1

    mo.vstack(
        [
            mo.md(r"""
    ### 4.1 ★ Error vs. cost for a smooth integrand
    """),
            _fig,
            mo.md(f"""
    Evaluations needed for an error below $10^{{-12}}$: trapezoid
    {_first_below("trapezoid")}, Simpson {_first_below("simpson")}, Romberg
    {_first_below("romberg")}, Gauss {_first_below("gauss")}.

    **What to notice:** the order is the slope. Trapezoid and Simpson follow
    their lines with measured orders
    {fitted_order(_n("trapezoid"), smooth_data["trapezoid"][1]):.2f} and
    {fitted_order(_n("simpson"), smooth_data["simpson"][1]):.2f} (fitted
    against the number of subintervals $n$, since $h = (b-a)/n$). Romberg
    and Gauss do not have a fixed slope at all: their curves bend down ever
    faster (convergence faster than any fixed order) and hit machine
    precision with a few dozen
    evaluations, where the trapezoid rule would need millions.
    """),
        ]
    )
    return (smooth_data,)


@app.cell(hide_code=True)
def _(error_vs_cost, fitted_order, mo, np, plot_error_vs_cost, plt):
    rough_data = error_vs_cost(np.sqrt, 0.0, 1.0, 2.0 / 3.0)

    _fig, _ax = plt.subplots(figsize=(7, 4.5))
    plot_error_vs_cost(
        _ax, rough_data, r"non-smooth: $\sqrt{x}$ on $[0, 1]$", slopes=(-1.5,)
    )
    _fig.tight_layout()

    _gauss = fitted_order(*rough_data["gauss"], skip=5)
    _rom = rough_data["romberg"][1]
    _trap = rough_data["trapezoid"][1]
    _p_trap = fitted_order(rough_data["trapezoid"][0] - 1, _trap)
    _p_simp = fitted_order(rough_data["simpson"][0] - 1, rough_data["simpson"][1])
    mo.vstack(
        [
            mo.md(r"""
    ### 4.2 The same plot for a non-smooth integrand

    $\sqrt{x}$ is continuous, but its derivative is unbounded at $x = 0$, so
    none of the error formulas from section 2 apply.
    """),
            _fig,
            mo.md(rf"""
    Measured orders: trapezoid {_p_trap:.2f}, Simpson {_p_simp:.2f},
    Gauss {_gauss:.2f}.
    At {rough_data["romberg"][0][-1]} evaluations the Romberg diagonal has
    error {_rom[-1]:.1e}, the plain trapezoid sum with the same points
    {_trap[-1]:.1e}.

    **What to notice:** trapezoid and Simpson both collapse to the order
    1.5 that the smoothness of $\sqrt{{x}}$ allows (measured
    {_p_trap:.2f} and {_p_simp:.2f}), so Simpson only wins a constant factor
    of about
    {_trap[-1] / rough_data["simpson"][1][-1]:.1f} over the trapezoid rule
    instead of two orders. Romberg's
    extrapolation removes the terms $c_1 h^2 + c_2 h^4 + \dots$, but here
    the error starts with an $h^{{1.5}}$ term that none of its columns
    removes, so it buys almost nothing (its curve hides the Simpson curve,
    they nearly coincide). Gauss is still the best rule, but
    instead of exponential convergence it now only reaches a fixed algebraic
    order. The fix is not a higher order but more points near the
    singularity (adaptive quadrature) or a substitution such as $x = t^2$.
    """),
            mo.callout(
                mo.md(
                    "**Key idea.** Order is a promise that needs smoothness: "
                    "without bounded derivatives every rule falls back to the "
                    "slope the integrand allows."
                ),
                kind="info",
            ),
            mo.accordion(
                {
                    "When f cannot be evaluated at an end point": mo.md(r"""
    Closed rules (trapezoid, Simpson, Romberg) need $f(a)$ and $f(b)$.
    Three cases differ:

    - **Removable singularity.** A formula like $\frac{e^x - 1}{x}$ is
      $0/0$ at $x = 0$, but the function has a limit there (here 1). Use the
      limit as the value; the integrand is smooth and every rule works.
    - **Integrable singularity.** $1/\sqrt{x}$ is infinite at 0, but its
      integral over $[0, 1]$ is 2. Open rules (midpoint, Gauss) never
      evaluate the end points and still converge, slowly; a substitution
      ($x = t^2$ turns it into $\int_0^1 2\,dt$) or adaptive refinement
      restores the speed.
    - **Non-integrable singularity.** $\frac{1}{x^2}$ on $[0, 1]$ has
      no finite integral. Replacing the bad end value, or moving a node away
      from it, still produces a finite number, but it approximates nothing.
    """)
                }
            ),
        ]
    )
    return (rough_data,)


@app.cell(hide_code=True)
def _(FLOOR, mo, np, plt, qd, viz):
    def _g(x):
        return np.exp(np.cos(x))

    _exact = 2 * np.pi * np.i0(1.0)
    _ns = np.arange(2, 33, 2)
    _err = {
        _key: np.array(
            [max(abs(_rule(_g, 0, 2 * np.pi, int(_n)) - _exact), FLOOR) for _n in _ns]
        )
        for _key, _rule in [
            ("trapezoid", qd.composite_trapezoid),
            ("simpson", qd.composite_simpson),
        ]
    }

    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.semilogy(
        _ns,
        _err["trapezoid"],
        "o-",
        markersize=4,
        color=viz.COLORS["trapezoid"],
        label="trapezoid",
    )
    _ax.semilogy(
        _ns,
        _err["simpson"],
        "o-",
        markersize=4,
        color=viz.COLORS["simpson"],
        label="Simpson",
    )
    _ax.set(
        xlabel="subintervals n",
        ylabel="abs. error",
        title=r"periodic: $e^{\cos x}$ over one period $[0, 2\pi]$",
    )
    _ax.legend()
    _fig.tight_layout()

    _hit = _ns[_err["trapezoid"] < 1e-14][0]
    mo.vstack(
        [
            mo.md(r"""
    ### 4.3 A periodic integrand: the trapezoid rule wins

    Integrate $e^{\cos x}$ over one full period. The exact value is
    $2\pi I_0(1)$ with the modified Bessel function $I_0$.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** on a linear $n$-axis the trapezoid error falls at
    least as fast as a straight line, i.e. at least **exponentially** (here
    the curve even bends down, because $e^{{\cos x}}$ is analytic in the
    whole complex plane), and reaches machine precision at $n = {_hit}$.
    Simpson, the "better" rule, is several orders of magnitude *worse* at
    the same $n$.

    For a smooth periodic $f$ every Euler–Maclaurin term
    $f^{{(2k-1)}}(b) - f^{{(2k-1)}}(a)$ vanishes, so the trapezoid rule has
    no $h^p$ error at all: the error falls faster than any power of $h$, and
    exponentially when $f$ is analytic in a strip around the real axis, as
    $e^{{\cos x}}$ is. Simpson is $(4T_n - T_{{n/2}})/3$, so it inherits
    the error of the trapezoid sum with only half the points: it converges
    just as fast, but needs twice as many points for the same accuracy.
    The link to Chapter 2: the trapezoid sum on a
    period is $2\pi / n$ times the 0-th DFT coefficient, and its error is
    the aliasing of the high Fourier modes of $f$.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    tableau_f = mo.ui.dropdown(
        ["smooth e^x cos x", "sqrt(x)"], value="smooth e^x cos x", label="integrand"
    )
    mo.md(r"""
    ### 4.4 Inside the Romberg tableau

    Each cell shows $\log_{10}$ of the error of $R_{k,j}$ for 8 levels.
    Column 0 is the trapezoid rule with $2^k$ subintervals, column 1 equals
    Simpson, every further column removes one more term $h^{2j}$.
    """)
    return (tableau_f,)


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, FLOOR, mo, np, plt, qd, tableau_f, viz):
    if tableau_f.value == "sqrt(x)":
        _R = qd.romberg(np.sqrt, 0.0, 1.0, 8)
        _exact = 2.0 / 3.0
    else:
        _R = qd.romberg(F, F_A, F_B, 8)
        _exact = F_EXACT
    _log_err = np.log10(np.maximum(np.abs(_R - _exact), FLOOR))
    # the h^2-product law needs a smooth f, so it is always measured on e^x cos x
    _abs_err = np.abs(qd.romberg(F, F_A, F_B, 8) - F_EXACT)
    _col_ratios = ", ".join(
        f"column {_j}: {_abs_err[3, _j] / _abs_err[4, _j]:.1f} (theory {4 ** (_j + 1)})"
        for _j in range(3)
    )
    # the last row for sqrt(x), always, so the note can quote it
    _sq_err = np.abs(qd.romberg(np.sqrt, 0.0, 1.0, 8)[7] - 2.0 / 3.0)
    _masked = np.ma.masked_invalid(np.where(np.isnan(_R), np.nan, _log_err))

    _fig, _ax = plt.subplots(figsize=(6.5, 4.8))
    _im = _ax.imshow(_masked, cmap="viridis_r", vmin=-17, vmax=0)
    for _k in range(8):
        for _j in range(_k + 1):
            _v = _log_err[_k, _j]
            _ax.text(
                _j,
                _k,
                f"{_v:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if _v < -8 else "white",
            )
    _ax.set(
        xlabel="column j (extrapolation steps)",
        ylabel="row k (h = (b-a)/2^k)",
        xticks=range(8),
        yticks=range(8),
        title=tableau_f.value,
    )
    _ax.grid(False)
    _fig.colorbar(_im, ax=_ax, label="log10 |R - I|")
    _fig.tight_layout()

    viz.experiment(
        [tableau_f],
        _fig,
        mo.md(f"""
    For the smooth integrand every step to the right gains accuracy (most
    in the first columns) until rounding stops it near $10^{{-16}}$, and the
    bottom-right corner sits at machine precision after only
    {2 ** (_R.shape[0] - 1) + 1} evaluations. For $\\sqrt{{x}}$ the columns
    from 1 on are almost identical (row 7: column 0 {_sq_err[0]:.2e},
    column 1 {_sq_err[1]:.2e}, column 7 {_sq_err[7]:.2e}). The first step
    removes the $h^2$ term, which is there (it comes from the smooth end
    $x = 1$), but the error of $\\sqrt{{x}}$ starts with an $h^{{1.5}}$ term
    from the singularity at $x = 0$ that no column removes. The error only
    improves by going *down* (smaller $h$), at the slow rate $h^{{1.5}}$ of
    experiment 4.2.

    Entry $R_{{k,j}}$ uses the steps $h_{{k-j}}, \\dots, h_k$, and for a
    smooth $f$ its error behaves like $C_j\\,h_{{k-j}}^2 h_{{k-j+1}}^2 \\cdots
    h_k^2$, the product of the squared steps. One row down halves all
    $j + 1$ of them, so the error of column $j$ should fall by $4^{{j+1}}$.
    Measured for $e^x \\cos x$ from row 3 to row 4: {_col_ratios}. The
    error for $\\sqrt{{x}}$ has no expansion in powers of $h^2$, so the law
    does not apply to it.
    """),
        readout=("error of R(7, 7)", f"{abs(_R[7, 7] - _exact):.1e}"),
    )
    return


@app.cell
def _(mo):
    nev_steps = mo.ui.dropdown(
        ["halving: n = 1, 2, 4, 8", "slow: n = 1, 2, 3, 4"],
        value="halving: n = 1, 2, 4, 8",
        label="step sequence",
    )
    mo.md(r"""
    ### 4.5 Romberg is extrapolation to $h^2 = 0$

    The trapezoid sums $T(h_i)$ of $e^x \cos x$ on $[0, \pi/2]$, plotted
    against $h_i^2$. Romberg's column $j$ is the polynomial in $h^2$
    through $j + 1$ neighbouring points, evaluated at $h^2 = 0$, where the
    exact integral sits. Neville's scheme of Chapter 2 does exactly this.
    """)
    return (nev_steps,)


@app.cell(hide_code=True)
def _(F, F_A, F_B, F_EXACT, ip, mo, nev_steps, np, plt, qd, viz):
    _ns = [1, 2, 4, 8] if nev_steps.value.startswith("halving") else [1, 2, 3, 4]
    _R = qd.romberg(F, F_A, F_B, len(_ns), ns=_ns)
    _h2 = ((F_B - F_A) / np.array(_ns, dtype=float)) ** 2
    _T = _R[:, 0]
    _table = ip.aitken_neville(_h2, _T, 0.0)
    _agree = float(np.nanmax(np.abs(_table - _R)))

    _fig, _ax = plt.subplots(figsize=(7, 4.0))
    _xx = np.linspace(0, _h2[0], 200)
    # column 1 is Simpson, columns 2 and 3 are Romberg's own (no role of
    # their own: degree 3 is drawn dashed on top of degree 2)
    _styles = {1: ("simpson", "-"), 2: ("romberg", "-"), 3: ("romberg", "--")}
    for _deg in (1, 2, 3):
        _role, _ls = _styles[_deg]
        _nodes = slice(len(_ns) - 1 - _deg, len(_ns))
        _curve = ip.lagrange_eval(_h2[_nodes], _T[_nodes], _xx)
        _ax.plot(
            _xx,
            _curve,
            color=viz.COLORS[_role],
            linestyle=_ls,
            linewidth=1.5,
            label=f"degree {_deg} in h², value at 0: {_curve[0]:.10f}",
        )
        _ax.plot(
            [0],
            [_curve[0]],
            "o",
            color=viz.COLORS[_role],
            markerfacecolor="none" if _deg == 3 else viz.COLORS[_role],
        )
    _ax.plot(
        _h2,
        _T,
        "s",
        color=viz.COLORS["trapezoid"],
        markersize=6,
        label="T(h)",
        zorder=5,
    )
    _ax.axhline(
        F_EXACT,
        color=viz.COLORS["guide"],
        linewidth=0.8,
        linestyle="--",
        label="exact I",
    )
    _ax.set(xlabel="h²", ylabel="trapezoid sum", title=f"n = {_ns}")
    _ax.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    _errs = [abs(_R[len(_ns) - 1, _j] - F_EXACT) for _j in range(len(_ns))]
    _compare = {}
    for _label, _seq in [("halving", [1, 2, 4, 8]), ("slow", [1, 2, 3, 4])]:
        _cf = qd.CountedFunction(F)
        _val = qd.romberg(_cf, F_A, F_B, 4, ns=_seq)[-1, -1]
        _compare[_label] = (abs(_val - F_EXACT), _cf.evaluations)
    viz.experiment(
        [nev_steps],
        _fig,
        mo.md(f"""
    The straight line through the last two points meets the axis at
    Romberg's column 1, the parabola through three at column 2, the cubic
    through four at column 3. Their errors in the last row:
    {", ".join(f"{_e:.1e}" for _e in _errs[1:])}, against
    {_errs[0]:.1e} for the plain trapezoid sum in column 0. `romberg(..., ns={_ns})` and
    Chapter 2's `aitken_neville` at $h^2 = 0$ give the same tableau (largest
    difference {_agree:.1e}). With four rows, halving reaches the error
    {_compare["halving"][0]:.1e} from {_compare["halving"][1]} evaluations,
    the slow sequence {_compare["slow"][0]:.1e} from
    {_compare["slow"][1]} (shared points are evaluated once): the slow
    sequence grows the work more gently, halving lets the steps shrink
    faster.
    """),
        readout=("error of the last diagonal entry", f"{_errs[-1]:.1e}"),
    )
    return


@app.cell
def _(mo):
    poly_degree = mo.ui.slider(2, 12, value=6, label="degree d of f", show_value=True)
    mo.md(r"""
    ### 4.6 Recognising a rule by its error curve

    $f(x) = (1 + x)^d$ on $[0, 1]$: trapezoid and Simpson sums with $n$
    subintervals and Gauss with $n$ nodes. On a polynomial the trapezoid and
    Simpson errors soon fall like a fixed power of $n$, and a rule's error
    drops to rounding level once its degree of exactness reaches $d$.
    """)
    return (poly_degree,)


@app.cell(hide_code=True)
def _(FLOOR, mo, np, plt, poly_degree, qd, viz):
    _d = poly_degree.value

    def _p(x):
        return (1.0 + np.asarray(x)) ** _d

    _exact = (2.0 ** (_d + 1) - 1) / (_d + 1)
    _ns = np.arange(1, 17)
    _even = _ns[_ns % 2 == 0]
    _trap = np.array(
        [abs(qd.composite_trapezoid(_p, 0, 1, int(_n)) - _exact) for _n in _ns]
    )
    _simp = np.array(
        [abs(qd.composite_simpson(_p, 0, 1, int(_n)) - _exact) for _n in _even]
    )
    _gauss = np.array([abs(qd.gauss_quad(_p, 0, 1, int(_n)) - _exact) for _n in _ns])
    _tol = 1e-13 * _exact
    _g_exact = int(_ns[_gauss < _tol][0])
    _s_exact = bool(np.all(_simp < _tol))

    _fig, _ax = plt.subplots(figsize=(7, 4.0))
    for _xs, _err, _role, _label in [
        (_ns, _trap, "trapezoid", "trapezoid sum"),
        (_even, _simp, "simpson", "Simpson sum"),
        (_ns, _gauss, "gauss", "Gauss"),
    ]:
        _ax.semilogy(
            _xs,
            np.maximum(_err, FLOOR),
            "o-",
            markersize=4,
            color=viz.COLORS[_role],
            label=_label,
        )
    _ax.axvline(_g_exact, color=viz.COLORS["guide"], linewidth=0.8, linestyle="--")
    _ax.set(
        xlabel="n (subintervals, or Gauss nodes)",
        ylabel="abs. error",
        title=f"f = (1 + x)^{_d}",
        ylim=(FLOOR / 3, None),
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    _r_trap = _trap[7] / _trap[15]
    _simp_text = (
        "The Simpson sum is exact for every $n$ (degree at most 3)."
        if _s_exact
        else f"Simpson's error falls by {_simp[3] / _simp[7]:.1f} from $n = 8$ "
        "to 16 (order 4: 16)."
    )
    viz.experiment(
        [poly_degree],
        _fig,
        mo.md(f"""
    Gauss with $n$ nodes is exact up to degree $2n - 1$, so its error drops
    to rounding level at $n = {_g_exact}$, the first $n$ with
    $2n - 1 \\geq {_d}$. The trapezoid error falls by {_r_trap:.1f} from
    $n = 8$ to 16 (order 2: 4). {_simp_text} Ratios per doubling identify
    the order; a sudden drop to the floor identifies exactness.
    """),
        readout=("Gauss exact from n =", f"{_g_exact}"),
    )
    return


@app.cell
def _(mo):
    mc_dim = mo.ui.slider(1, 8, step=1, value=4, label="dimension d", show_value=True)
    mo.md(r"""
    ### 4.7 Many dimensions: the curse and the Monte Carlo cure

    A tensor-product rule with $m$ points per axis costs $N = m^d$
    evaluations. For the trapezoid rule the error is
    $h^2 \sim m^{-2} = N^{-2/d}$: the more dimensions, the flatter the
    slope. **Monte Carlo** averages $f$ at $N$ random points; by the central
    limit theorem its error is about $\sigma(f)/\sqrt{N}$, order $1/2$ in
    *every* dimension. **Quasi-Monte Carlo** keeps the average but replaces
    the random points by the *Halton sequence*: coordinate $j$ mirrors the
    digits of $k$ in the $j$-th prime base ($k = 6 = 110_2 \mapsto
    0.011_2 = 3/8$), so every new point fills the largest gap. Its error is
    $O((\log N)^d / N)$, almost order 1.

    Integrand: $f(x) = e^{-\lVert x \rVert^2}$ on $[0, 1]^d$, exact value
    $\left(\tfrac{\sqrt\pi}{2}\,\mathrm{erf}(1)\right)^d$. The Monte Carlo
    error is averaged over 5 seeds; the Halton points are deterministic.
    """)
    return (mc_dim,)


@app.cell(hide_code=True)
def _(np, qd, viz):
    import math as _math

    # the evaluation budget of 4.7 (smaller in fast mode) and its sample sizes
    mc_budget = 20_000 if viz.fast_mode() else 200_000
    mc_ns = np.unique(np.logspace(1, np.log10(mc_budget), 10).astype(int))

    def _halton_errors(d):
        exact = (_math.sqrt(_math.pi) / 2 * _math.erf(1.0)) ** d
        return np.array(
            [
                abs(
                    qd.quasi_monte_carlo(
                        lambda X: np.exp(-np.sum(X**2, axis=1)),
                        np.zeros(d),
                        np.ones(d),
                        int(N),
                    )
                    - exact
                )
                for N in mc_ns
            ]
        )

    # the Halton errors and slopes in every dimension of the slider, once
    halton_errors = {d: _halton_errors(d) for d in range(1, 9)}
    halton_slopes = np.array(
        [np.polyfit(np.log(mc_ns), np.log(halton_errors[d]), 1)[0] for d in range(1, 9)]
    )
    return halton_errors, halton_slopes, mc_budget, mc_ns


@app.cell(hide_code=True)
def _(halton_errors, halton_slopes, mc_budget, mc_dim, mc_ns, mo, np, plt, qd, viz):
    import math as _math

    _d = mc_dim.value

    def _f(X):
        return np.exp(-np.sum(X**2, axis=1))

    _exact = (_math.sqrt(_math.pi) / 2 * _math.erf(1.0)) ** _d
    _a, _b = np.zeros(_d), np.ones(_d)
    _tp = []
    _m = 2
    while _m**_d <= mc_budget:
        _tp.append((_m**_d, abs(qd.tensor_trapezoid(_f, _a, _b, _m) - _exact), _m))
        _m += 1 if _d > 3 else max(1, _m // 2)
    _tp = np.array(_tp)
    _Ns = mc_ns
    _mc = np.array(
        [
            np.mean(
                [
                    abs(qd.monte_carlo(_f, _a, _b, int(_N), seed=_s).value - _exact)
                    for _s in range(5)
                ]
            )
            for _N in _Ns
        ]
    )

    _qmc = halton_errors[_d]

    _slope_tp = np.polyfit(np.log(_tp[1:, 0]), np.log(_tp[1:, 1]), 1)[0]
    _order_h = -np.polyfit(np.log(_tp[1:, 2] - 1), np.log(_tp[1:, 1]), 1)[0]
    _steeper = (
        f"The measured trapezoid slope is steeper than the asymptotic "
        f"${-2 / _d:.2f}$, because $N = m^d$ but $h = 1/(m-1)$, and for the "
        f"small $m$ that fit into the budget (here at most {int(_tp[-1, 2])}) "
        f"the two differ noticeably; "
        f"fitted against $h$ the order is {_order_h:.2f}."
        if _d >= 3
        else ""
    )
    _slope_mc = np.polyfit(np.log(_Ns), np.log(_mc), 1)[0]
    _slope_qmc = halton_slopes[_d - 1]

    _fig, _ax = plt.subplots(figsize=(7.5, 4.0))
    _ax.loglog(
        _tp[:, 0],
        _tp[:, 1],
        "o-",
        color=viz.COLORS["trapezoid"],
        label=f"tensor trapezoid (asymptotic slope {-2 / _d:.2f})",
    )
    _ax.loglog(
        _Ns,
        _mc,
        "o-",
        color=viz.COLORS["monte_carlo"],
        label="Monte Carlo (slope −0.5 expected)",
    )
    _ax.loglog(
        _Ns,
        _qmc,
        "s-",
        color=viz.COLORS["halton"],
        label="quasi-Monte Carlo, Halton (slope ≈ −1 for large N)",
    )
    viz.loglog_reference(_ax, _Ns, -0.5, (_Ns[0], _mc[0]), label="slope −1/2")
    _ax.set(
        xlabel="evaluations N",
        ylabel="error",
        title=f"d = {_d}: trapezoid vs. Monte Carlo vs. Halton",
    )
    _ax.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    viz.experiment(
        [mc_dim],
        _fig,
        mo.md(rf"""
    Measured slopes for $d = {_d}$: trapezoid {_slope_tp:.2f}, Monte Carlo
    {_slope_mc:.2f}, quasi-Monte Carlo {_slope_qmc:.2f}. {_steeper}

    In $d = 1$ or $2$ the trapezoid rule is far ahead
    (slope $-2$ or $-1$). At $d = 4$ both asymptotic slopes are $-1/2$;
    from $d = 5$ on the asymptotic trapezoid slope $-2/d$ is flatter, and
    for large $N$ random sampling wins, although every single sample is
    "worse" placed. The Monte Carlo slope
    does not change with $d$ at all. This is why high-dimensional
    integrals, from statistical physics to Bayesian machine learning and
    rendering, are computed by sampling.

    The Halton error falls with slopes between {halton_slopes.min():.2f}
    and {halton_slopes.max():.2f} for $d = 1, \dots, 8$ (here
    {_slope_qmc:.2f}), so for large $N$ it beats random points in every
    dimension shown. For small
    $N$ in high $d$ the $(\log N)^d$ factor makes it no better than Monte
    Carlo, and the deterministic points come with no error estimate.
    Randomised QMC, Sobol points and sparse grids take it from here, in
    the follow-up project,
    [Numerics-Further](https://github.com/LukaPiljic/Numerics-Further).
    """),
        readout=(
            "slopes TP / MC / QMC",
            f"{_slope_tp:.2f} / {_slope_mc:.2f} / {_slope_qmc:.2f}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo, np, qd):
    import math as _math

    _N = np.array([100, 1_000, 10_000, 100_000])
    _seeds = range(20)
    # the region x^3 + y^3 <= 1 in the unit square; its area in closed form
    _area = _math.gamma(4 / 3) ** 2 / _math.gamma(5 / 3)

    def _blob(X):
        # indicator of the region: 1 inside, 0 outside, a jump on the curve
        return (np.sum(X**3, axis=1) <= 1.0).astype(float)

    _err = np.array(
        [
            np.mean(
                [
                    abs(
                        qd.monte_carlo(_blob, [0, 0], [1, 1], int(_n), seed=_s).value
                        - _area
                    )
                    for _s in _seeds
                ]
            )
            for _n in _N
        ]
    )
    _slope = np.polyfit(np.log(_N), np.log(_err), 1)[0]
    _sigma = np.sqrt(_area * (1 - _area))
    _one = [
        abs(qd.monte_carlo(_blob, [0, 0], [1, 1], 100_000, seed=_s).value - _area)
        for _s in _seeds
    ]
    mo.accordion(
        {
            "An area by random points, and what 'converges' means here": mo.md(rf"""
    Monte Carlo does not mind a discontinuous integrand. The indicator of
    the region $x^3 + y^3 \le 1$ inside $[0, 1]^2$ jumps from 1 to 0 on
    the curve, and its integral is the area of the region,
    $\Gamma(4/3)^2 / \Gamma(5/3) = {_area:.6f}$. The estimate is simply the
    share of random points that fall inside. Averaged over {len(_seeds)}
    seeds the error for $N = 10^2, \dots, 10^5$ is
    {", ".join(f"{_e:.1e}" for _e in _err)}, slope {_slope:.2f} (theory
    $-1/2$, with $\sigma = \sqrt{{A(1-A)}} = {_sigma:.2f}$ for the area $A$).

    What is guaranteed? With probability 1 the estimates converge to $A$
    as $N \to \infty$ (strong law of large numbers), but no bound on the
    miss shrinks with $N$: at every $N$ all points may land inside (miss
    $1 - A = {1 - _area:.2f}$) or all outside (miss $A = {_area:.2f}$),
    unlikely as that is. At $N = 10^5$ the {len(_seeds)} runs miss by between
    {min(_one):.1e} and {max(_one):.1e}; the standard error
    $\sigma/\sqrt{{N}} = {_sigma / np.sqrt(1e5):.1e}$ is the typical size
    of the miss, not a limit on it.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _(fitted_order, mo, rough_data, smooth_data):
    _costs, _errors = smooth_data["gauss"]
    _gauss_n = int(_costs[_errors < 1e-14][0])
    _p_trap = fitted_order(rough_data["trapezoid"][0] - 1, rough_data["trapezoid"][1])
    _p_simp = fitted_order(rough_data["simpson"][0] - 1, rough_data["simpson"][1])
    mo.md(rf"""
    ## 5. Three takeaways

    1. **A rule's order is a slope, and it only holds if f is smooth
       enough.** Trapezoid and Simpson follow $h^2$ and $h^4$ for
       $e^x \cos x$, and both collapse to about $h^{{1.5}}$ for $\sqrt{{x}}$
       (measured {_p_trap:.2f} and {_p_simp:.2f}).
    2. **Count evaluations, not intervals.** Measured by what actually costs
       time, Romberg and Gauss beat the composite rules by orders of
       magnitude on smooth integrands; Gauss reaches an error below
       $10^{{-14}}$ with {_gauss_n} points. Positive weights keep any rule
       as well-conditioned as the data.
    3. **The best rule depends on f.** Smooth and periodic over a full
       period → plain trapezoid sum (faster than any power of $h$ for free,
       exponentially fast when $f$ is analytic, as $e^{{\cos x}}$ is),
       smooth → Gauss or Romberg, rough →
       put the points where the trouble is (adaptive quadrature, a
       substitution) instead of raising the order.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Chapter 2, interpolation and FFT.** Newton–Cotes rules integrate the
      interpolation polynomial, and the Runge effect is why we use composite
      rules instead of high degrees. Clenshaw–Curtis uses the Chebyshev
      extrema as nodes, and Romberg's tableau is Neville's scheme evaluated
      at $h^2 = 0$. The periodic experiment is Fourier analysis in
      disguise: the trapezoid sum over a period is $2\pi/n$ times the 0-th
      DFT coefficient of the samples.
    - **Chapter 5, ODEs.** For $y' = f(t)$ an ODE step *is* a quadrature:
      explicit Euler is the left rectangle rule, the explicit midpoint
      method the midpoint rule, Heun the trapezoid rule and
      classical Runge–Kutta reduces to Simpson. Orders carry over.
    - **Chapter 7, eigenvalues.** Golub–Welsch turns Gauss quadrature into a
      symmetric tridiagonal eigenvalue problem. `gauss_legendre` solves it
      with Chapter 7's own QR iteration (Wilkinson shift, Givens rotations),
      so our own nodes come from our own eigenvalues.
    - **[Bonus: Adaptive Quadrature](../03_bonus_quadrature/).** Adaptive
      Simpson lets a local error estimate place the nodes and so recovers
      fast convergence for the non-smooth $\sqrt{x}$ of 4.2, much like
      refining Archimedes' levels only where the surpluses are large.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(3),
        value=exercises.names(3)[0],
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
    typical mistake (a forgotten factor $h/3$, $H$ instead of $h$ in a
    remainder, the divisor 3 instead of 15 in Romberg's second column, a
    missing $(b-a)/2$ in the Gauss map, ...) gets a hint instead of just a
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
        data=exercises.worksheet_pdf([3], count=6, seed=practice_new.value),
        filename="worksheet_chapter_3.pdf",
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
