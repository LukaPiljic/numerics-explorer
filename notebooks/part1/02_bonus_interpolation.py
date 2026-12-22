import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 2 - Bonus: Curves and the Ridge Parameter",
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
    from numprog.part1.ch02_interpolation import least_squares as ls

    return ip, ls, mo, viz


@app.cell
def _(viz):
    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    eps = np.finfo(float).eps

    def runge(x):
        """The classic troublemaker: smooth, but with poles at x = +-0.2i."""
        return 1.0 / (1.0 + 25.0 * np.asarray(x) ** 2)

    return eps, np, plt, runge


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2 · Bonus: Curves and the Ridge Parameter

    This notebook goes beyond the course core of
    [Chapter 2](../02_interpolation/). The first two sections write curves
    in two more ways: the barycentric form, a rearranged Lagrange formula
    that stays stable on Chebyshev nodes, and Bézier curves, which are
    pulled towards their control points instead of passing through them.
    The last section returns to the ridge fit of the chapter and picks the
    penalty λ with the L-curve, without looking at test data.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(ip, np, runge):
    # max error over n: Newton in sorted order vs. barycentric, Chebyshev nodes
    bary_ns = np.arange(5, 161, 5)
    _xx = np.linspace(-1, 1, 2001)
    bary_err = {"newton": [], "barycentric": []}
    for _n in bary_ns:
        _xn = np.sort(ip.chebyshev_nodes(int(_n) + 1))
        _yn = runge(_xn)
        _p_newton = ip.newton_eval(_xn, ip.divided_differences(_xn, _yn), _xx)
        bary_err["newton"].append(np.max(np.abs(_p_newton - runge(_xx))))
        bary_err["barycentric"].append(
            np.max(np.abs(ip.barycentric_eval(_xn, _yn, _xx) - runge(_xx)))
        )
    return bary_err, bary_ns


@app.cell(hide_code=True)
def _(bary_err, bary_ns, eps, mo, np, plt, viz):
    _fig, _ax = plt.subplots(figsize=(6, 3.9))
    # Newton dashed and on top: for moderate n the two curves coincide
    _ax.semilogy(
        bary_ns,
        np.maximum(bary_err["newton"], eps),
        "s--",
        color=viz.COLORS["newton"],
        markersize=5,
        markerfacecolor="none",
        zorder=3,
        label="Newton form (sorted nodes)",
    )
    _ax.semilogy(
        bary_ns,
        np.maximum(bary_err["barycentric"], eps),
        "o-",
        color=viz.COLORS["lagrange"],
        markersize=3,
        label="barycentric form",
    )
    _ax.set(
        xlabel="degree n",
        ylabel="max error",
        ylim=(1e-17, 1e10),
        title="Runge function, Chebyshev nodes",
    )
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    _worse = np.array(bary_err["newton"]) > 10 * np.array(bary_err["barycentric"])
    _n_break = bary_ns[np.argmax(_worse)]
    mo.vstack(
        [
            mo.md(r"""
    ## 1. The barycentric form

    Divide the Lagrange form by the interpolant of the constant 1 (which
    is 1) and the product $\prod (x - x_m)$ cancels:

    $$p(x) = \frac{\sum_j \frac{w_j}{x - x_j}\, y_j}{\sum_j \frac{w_j}{x - x_j}},
    \qquad w_j = \frac{1}{\prod_{m \ne j} (x_j - x_m)}.$$

    The weights depend only on the nodes ($O(n^2)$ once), every evaluation
    costs $O(n)$, and on Chebyshev nodes it stays accurate for thousands of
    nodes, where the Newton form in sorted order breaks down.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** on the same Chebyshev nodes both forms describe
    the same polynomial, but the Newton form in sorted order loses
    accuracy from about $n = {_n_break}$ on and then explodes (its
    coefficients grow huge and cancel), while the barycentric form keeps
    converging down to machine precision. The basis decides stability,
    again.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    bez_t = mo.ui.slider(0.0, 1.0, step=0.05, value=0.4, label="t", show_value=True)
    mo.md(r"""
    ## 2. Bézier curves and de Casteljau's algorithm

    **Bézier curves** do not interpolate: they pass through the first and
    last control point and are *pulled* towards the others. De Casteljau's
    algorithm evaluates them by repeated linear interpolation; move $t$ to
    see the construction.
    """)
    return (bez_t,)


@app.cell(hide_code=True)
def _(bez_t, ip, mo, np, plt, viz):
    # Bezier curve with the de Casteljau construction at the chosen t
    _P = np.array([[0.0, 0.0], [0.6, 2.0], [2.6, 2.4], [3.4, 0.4], [4.4, 1.6]])
    _curve = ip.bezier_curve(_P, np.linspace(0, 1, 200))
    _levels = ip.de_casteljau(_P, bez_t.value)

    _fig, _ax = plt.subplots(figsize=(6, 3.9))
    _ax.plot(_curve[:, 0], _curve[:, 1], color=viz.COLORS["bezier"], lw=2.5)
    _shades = [
        viz.COLORS["control_polygon"],
        viz.COLORS["casteljau_1"],
        viz.COLORS["casteljau_2"],
        viz.COLORS["casteljau_3"],
    ]
    for _lv, _col in zip(_levels[:-1], _shades, strict=True):
        _ax.plot(_lv[:, 0], _lv[:, 1], "o-", color=_col, lw=1, markersize=4)
    _pt = _levels[-1][0]
    _ax.plot(*_pt, "o", color=viz.TEXT, markersize=8, zorder=5)
    _ax.set(
        aspect="equal",
        xlabel="x",
        ylabel="y",
        title=f"de Casteljau at t = {bez_t.value:.2f}",
    )
    _fig.tight_layout()

    viz.experiment(
        [bez_t],
        _fig,
        mo.md(r"""
    The Bézier curve touches only its two end points and stays inside the
    convex hull of the control polygon. Every level of de Casteljau's
    construction is a convex combination, so the evaluation is stable. Fonts
    (TrueType, PostScript) and vector graphics store curves this way.
    """),
        readout=("B(t)", f"({_pt[0]:.2f}, {_pt[1]:.2f})"),
    )
    return


@app.cell(hide_code=True)
def _(np):
    # the training and test data of experiment 4.4 in Chapter 2 (same seed,
    # same order of random draws, so the numbers agree with the chapter)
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
    return (fit_data,)


@app.cell
def _(mo):
    lc_log_lam = mo.ui.slider(
        -12, 1, step=0.5, value=-2, label="log₁₀ λ", show_value=True
    )
    mo.md(r"""
    ## 3. The L-curve: choosing λ without test data

    Experiment 4.9 of [Chapter 2](../02_interpolation/) keeps the overfit
    degree-15 polynomial and punishes large coefficients,
    $\min_c \|V c - y\|^2 + \lambda \|c\|^2$, and reads the best λ off the
    test data.

    How to pick λ without peeking at test data? The **L-curve** plots the
    residual $\|Vc_\lambda - y\|$ against the size $\|c_\lambda\|$ for
    many λ. Too small a λ buys a tiny residual with huge coefficients, too
    large a λ the other way round; `l_curve_corner` picks the point of
    maximum curvature in between.
    """)
    return (lc_log_lam,)


@app.cell(hide_code=True)
def _(fit_data, ip, lc_log_lam, ls, mo, np, plt, viz):
    _deg = 15
    _x, _y = fit_data["x"], fit_data["y"]
    _xt, _yt = fit_data["x_test"], fit_data["y_test"]
    _V = ip.vandermonde_matrix(_x, _deg)
    _lams = np.logspace(-12, 1, 53)
    _res, _sol = ls.l_curve(_V, _y, _lams)
    _k = ls.l_curve_corner(_lams, _res, _sol)

    def _rmse(c, x, y):
        return np.sqrt(np.mean((ip.monomial_eval(c, x) - y) ** 2))

    _coeffs = [ls.ridge(_V, _y, _l) for _l in _lams]
    _train = np.array([_rmse(_c, _x, _y) for _c in _coeffs])
    _test = np.array([_rmse(_c, _xt, _yt) for _c in _coeffs])
    _plain = ls.polyfit(_x, _y, _deg)
    _lam = 10.0**lc_log_lam.value
    _c = ls.ridge(_V, _y, _lam)

    _fig, (_ax2, _ax3) = plt.subplots(1, 2, figsize=(10, 3.9))
    _ax2.loglog(_lams, _train, "-", color=viz.COLORS["train"], label="train RMSE")
    _ax2.loglog(_lams, _test, "-", color=viz.COLORS["test"], label="test RMSE")
    # slider λ and corner keep one colour each in both panels
    _ax2.axvline(_lam, color=viz.COLORS["slider_lambda"], linestyle="--", linewidth=1.2,
                 label="slider λ")  # fmt: skip
    _ax2.axvline(
        _lams[_k],
        color=viz.COLORS["l_curve_corner"],
        linestyle=":",
        linewidth=1.5,
        label="L-curve corner",
    )
    _ax2.axhline(0.1, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax2.set(xlabel="λ", ylabel="RMSE", title="Error over λ", ylim=(0.05, 300))
    # framed: the slider line can pass under it
    _ax2.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9,
                facecolor=viz.SURFACE, edgecolor="none")  # fmt: skip

    _ax3.loglog(_res, _sol, "-", color=viz.COLORS["l_curve"])
    _ax3.loglog(
        _res[_k],
        _sol[_k],
        "o",
        color=viz.COLORS["l_curve_corner"],
        markersize=8,
        label="corner",
    )
    _ax3.loglog(
        np.linalg.norm(_V @ _c - _y),
        np.linalg.norm(_c),
        "o",
        color=viz.COLORS["slider_lambda"],
        label="slider λ",
    )
    _ax3.annotate(
        "λ small",
        (_res[0], _sol[0]),
        textcoords="offset points",
        xytext=(8, -4),
        fontsize=8,
        color=viz.TEXT_SECONDARY,
    )
    _ax3.annotate(
        "λ large",
        (_res[-1], _sol[-1]),
        textcoords="offset points",
        xytext=(-45, -14),
        fontsize=8,
        color=viz.TEXT_SECONDARY,
    )
    # room below the right end of the curve for the "λ large" label
    _ax3.set(xlabel="residual ‖Vc − y‖", ylabel="coefficients ‖c‖", title="L-curve",
             ylim=(_sol.min() / 6, None))  # fmt: skip
    _ax3.legend(loc="upper right", fontsize=8)
    _fig.tight_layout()

    _best = int(np.argmin(_test))
    viz.experiment(
        [lc_log_lam],
        [
            _fig,
            mo.md(rf"""
    Test RMSE: λ = 0 {_rmse(_plain, _xt, _yt):.3g}; L-curve corner
    (λ = {_lams[_k]:.1e}) {_test[_k]:.3g}; best λ on the test data
    ({_lams[_best]:.1e}) {_test[_best]:.3g}; slider {_rmse(_c, _xt, _yt):.3g}.
    The noise level is σ = 0.1.
    """),
        ],
        mo.md(rf"""
    Small λ is the upper-left arm of the L, where the coefficients explode
    (‖c‖ = {_sol[0]:,.0f} at λ = {_lams[0]:.0e}) and the residual hardly
    drops; large λ is the lower-right arm. The corner, found without any
    test data, removes almost all of the overfitting, but it does not hit
    the test optimum: it is a heuristic. With test data to spare,
    cross-validation picks λ directly.
    """),
        readout=("test RMSE", f"{_rmse(_c, _xt, _yt):.3g}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Takeaways

    - **The form decides stability, not only cost.** On Chebyshev nodes the
      barycentric form converges to machine precision where the Newton form
      in sorted order breaks down, although both describe the same
      polynomial.
    - **Bézier curves follow control points, not data points.** They touch
      only the end points, stay in the convex hull of the control polygon,
      and de Casteljau's convex combinations evaluate them stably.
    - **The L-curve picks λ without test data.** Its corner removes most of
      the overfitting of the degree-15 fit, but as a heuristic it does not
      land on the test optimum.
    """)
    return


if __name__ == "__main__":
    app.run()
