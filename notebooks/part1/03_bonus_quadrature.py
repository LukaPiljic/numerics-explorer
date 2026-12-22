import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 3 - Bonus: Adaptive Quadrature",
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
    from numprog.part1.ch03_quadrature import quadrature as qd

    return mo, qd, viz


@app.cell
def _(viz):
    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    return np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3 · Bonus: Adaptive Quadrature

    This notebook goes beyond the course core of [Chapter 3](../03_quadrature/).
    The composite rules there use one step size everywhere, and the
    non-smooth experiment showed how badly that fits an integrand with a
    single rough spot. Adaptive Simpson builds on the same Simpson rule and
    on one Romberg extrapolation step, but lets an error estimate decide
    where to place the points.

    *Move the slider, the plots update live.*
    """)
    return


@app.cell
def _(mo):
    adapt_tol = mo.ui.slider(
        steps=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8],
        value=1e-4,
        label="tolerance",
        show_value=True,
    )
    mo.md(r"""
    ## 1. Adaptive Simpson: put the points where they are needed

    The composite rules spend the same $h$ everywhere. **Adaptive
    Simpson** compares one Simpson step $S_1$ on an interval with two half
    steps $S_2$. One Simpson step on an interval of width $h$ has the error
    $-\frac{h^5}{2880} f^{(4)}(\xi)$ (local order 5; the composite rule
    sums many of them and has order 4). Two half steps have together
    $2 \cdot 2^{-5} = 1/16$ of that error, so
    $S_2 - S_1 \approx 15\,(\text{error of } S_2)$. If
    $|S_2 - S_1| \le 15\,\text{tol}$ the interval is done (with the
    extrapolated value $S_2 + (S_2 - S_1)/15$, one Romberg step); otherwise
    both halves are refined with $\text{tol}/2$. Testing an interval costs
    only its two new quarter points, so each subdivision costs four new
    evaluations (two in each half); every old value is reused.

    The factor 15 assumes that $f^{(4)}$ is continuous on the interval. On an
    interval that touches the singularity of $\sqrt{x}$ it is not: there the
    error only falls by $2^{1.5}$ per halving, so
    $S_2 - S_1 \approx (2^{1.5} - 1)\,(\text{error of } S_2)$ and the
    estimate is $15/(2^{1.5} - 1)$ times too optimistic. For coarse
    tolerances the true error can therefore exceed the tolerance.

    Integrand: $\sqrt{x}$ on $[0, 1]$, whose derivative is infinite at 0
    (experiment 4.2 of [Chapter 3](../03_quadrature/) showed how that ruins
    every fixed rule).
    """)
    return (adapt_tol,)


@app.cell(hide_code=True)
def _(adapt_tol, mo, np, plt, qd, viz):
    _exact = 2 / 3
    _res = qd.adaptive_simpson(np.sqrt, 0.0, 1.0, tol=adapt_tol.value)

    # work-precision: adaptive over tol vs. composite Simpson over n
    _pts_a = []
    for _tol in np.logspace(-2, -10, 9):
        _r = qd.adaptive_simpson(np.sqrt, 0.0, 1.0, tol=_tol)
        _pts_a.append((_r.evaluations, abs(_r.value - _exact)))
    _pts_a = np.array(_pts_a)
    _ns = 2 ** np.arange(1, 17)
    _pts_c = np.array(
        [
            (_n + 1, abs(qd.composite_simpson(np.sqrt, 0.0, 1.0, int(_n)) - _exact))
            for _n in _ns
        ]
    )

    # viz.COLORS has no role for adaptive quadrature; every accepted value is
    # a Romberg step S2 + (S2 - S1) / 15, so the adaptive rule is drawn in
    # the Romberg colour, composite Simpson in the Simpson colour
    _adaptive = viz.COLORS["adaptive"]
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    _xx = np.linspace(0, 1, 400)
    _ax1.plot(_xx, np.sqrt(_xx), color=viz.COLORS["reference"], lw=2.5)
    _ax1.plot(
        _res.nodes,
        np.zeros_like(_res.nodes),
        "|",
        color=_adaptive,
        markersize=14,
    )
    _ax1.plot(_res.nodes, np.sqrt(_res.nodes), ".", color=_adaptive)
    _ax1.set(
        xlabel="x",
        ylabel="√x",
        title=f"{_res.evaluations} nodes chosen by the error estimate",
    )
    _ax2.loglog(
        _pts_c[:, 0],
        _pts_c[:, 1],
        "o-",
        color=viz.COLORS["simpson"],
        markersize=4,
        label="composite Simpson",
    )
    _ax2.loglog(
        _pts_a[:, 0],
        _pts_a[:, 1],
        "o-",
        color=_adaptive,
        markersize=4,
        label="adaptive Simpson, tol = 1e-2 ... 1e-10",
    )
    _ax2.plot(
        [_res.evaluations],
        [abs(_res.value - _exact)],
        "o",
        color=_adaptive,
        markersize=10,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
        label=f"tol = {adapt_tol.value:.0e} (slider)",
    )
    _ax2.set(xlabel="evaluations of f", ylabel="error", title="Error vs. cost for √x")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    _left = np.mean(_res.nodes < 0.01)
    _gaps = np.diff(_res.nodes)
    _err = abs(_res.value - _exact)
    if np.allclose(_gaps, _gaps[0]):
        _where = (
            "At this coarse tolerance the estimate is misled by the "
            "singularity: it stops with an equidistant mesh"
            + (
                f", and the error {_err:.1e} is larger than the tolerance."
                if _err > adapt_tol.value
                else "."
            )
            + " With a smaller tolerance the nodes pile up at $x = 0$."
        )
    else:
        _where = (
            "The nodes pile up at $x = 0$, where $\\sqrt{x}$ is not smooth, "
            "and stay sparse where it is."
        )
    viz.experiment(
        [adapt_tol],
        _fig,
        mo.md(rf"""
    Tolerance {adapt_tol.value:.0e}: error
    {abs(_res.value - _exact):.1e} with {_res.evaluations} evaluations;
    {100 * _left:.0f} % of the nodes lie in $[0, 0.01]$.

    {_where} The fixed rule converges only
    like $h^{{1.5}}$ here (experiment 4.2 of Chapter 3); the adaptive rule
    restores a steep slope because it effectively uses a graded mesh. The
    error estimate can still be fooled: a feature that falls between the
    first five sample points is never seen (the same trap as for adaptive
    ODE solvers).
    """),
        readout=(
            "error / evaluations",
            f"{abs(_res.value - _exact):.1e} / {_res.evaluations}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Takeaways

    - **Let the error estimate place the points.** Comparing one Simpson
      step with two half steps estimates the local error for free, and the
      nodes gather at the rough spot of $\sqrt{x}$ by themselves.
    - **A graded mesh restores the slope a fixed rule loses.** For the same
      number of evaluations, adaptive Simpson reaches far smaller errors
      than composite Simpson on a non-smooth integrand.
    - **The estimate only sees what it samples.** A feature hidden between
      the first sample points is missed entirely.
    """)
    return


if __name__ == "__main__":
    app.run()
