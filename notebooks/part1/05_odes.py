import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 5 - ODEs",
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
    from numprog.part1.ch05_odes import ode

    return mo, ode, viz


@app.cell
def _(ode, viz):
    import inspect
    from fractions import Fraction

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()

    # the three explicit Runge-Kutta methods, each one only a tableau
    TABLEAUS = {"Euler": ode.EULER, "Heun": ode.HEUN, "RK4": ode.RK4}
    STEPS = {_name: ode.explicit_rk(_tab) for _name, _tab in TABLEAUS.items()}
    ROLE = {"Euler": "euler", "Heun": "heun", "RK4": "rk4"}
    FLOOR = 1e-16

    def field_rhs(t, y):
        """Forced bistable equation used for the direction field."""
        return y - y**3 + 0.8 * np.cos(1.5 * t)

    return FLOOR, Fraction, ROLE, STEPS, TABLEAUS, field_rhs, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 5 · Ordinary Differential Equations

    An ODE $y' = f(t, y)$ tells you the slope of the solution at every point,
    not the solution itself. A numerical method walks along those slopes in
    small steps $\delta t$. The chapter is about two questions: how fast the
    error falls when $\delta t$ shrinks (order), and when the steps blow up no
    matter how accurate each one is (stability).

    **In this chapter**

    - explicit and implicit Euler, local and global error, and what the
      order of a method means;
    - more accurate steps: Runge–Kutta methods as Butcher tableaus,
      Adams multistep methods and predictor-corrector pairs;
    - stiffness: stability regions, and why implicit methods take steps
      that explicit ones cannot;
    - the problem itself: separable equations by hand, the condition of
      the initial value, and a pendulum that drifts in energy.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    Given $f$ and a start value, find $y(t)$ with

    $$y'(t) = f\bigl(t, y(t)\bigr), \qquad y(t_0) = y_0 .$$

    The state $y$ is usually a vector: a pendulum has angle and angular
    velocity, a chemical reaction one concentration per species. A
    higher-order equation such as $\theta'' = -\sin\theta$ becomes a
    first-order system by taking $(\theta, \theta')$ as the state.
    """)
    return


@app.cell(hide_code=True)
def _(STEPS, mo, np, ode):
    # y' = 2 sqrt|y|, y(0) = 0: not Lipschitz at y = 0, two solutions 0 and t^2
    def _root_rhs(t, y):
        return 2 * np.sqrt(np.abs(y))

    _lip = {
        _y0: ode.integrate(STEPS["Euler"], _root_rhs, (0, 2), _y0, 0.01)[1][-1, 0]
        for _y0 in (0.0, 1e-10)
    }
    mo.accordion(
        {
            "Where ODEs come from, and what this chapter leaves out": mo.md(r"""
    *Ordinary* means one independent variable, here time. When the unknown
    depends on several variables (temperature $u(x, t)$ in a rod) the
    equation has partial derivatives, a **PDE**. Discretising $x$ turns a
    PDE into a large ODE system, so the methods of this chapter come back
    there.

    An initial value problem (**IVP**) fixes everything at one time $t_0$
    and marches forward. A **boundary value problem** fixes values at both
    ends: $y'' = -y$ with $y(0) = 0$, $y(\pi) = 0$ has the solutions
    $c \sin t$ for every $c$, and with $y(\pi) = 1$ it has none. Boundary
    value problems lead to linear systems instead of time stepping; the
    Poisson problem of [Chapter 6](../06_iterative_methods/) is one.
    Time-dependent PDEs such as the heat equation combine both ideas, a
    boundary value problem in space and time stepping in $t$; they are not
    covered here.

    Wherever a model states how fast something changes, an IVP follows:
    concentrations in a chemical reaction, the infected and the immune in
    an epidemic, a satellite under gravity, the bodies in a game's physics
    engine. The model supplies $f$, and the methods of this chapter work
    for all of them unchanged.
    """),
            "Existence and uniqueness: the Lipschitz condition": mo.md(rf"""
    If $f$ is continuous and satisfies a **Lipschitz condition**
    $\lvert f(t, y) - f(t, z)\rvert \le L\,\lvert y - z\rvert$ for all $y, z$,
    the IVP has exactly one solution (Picard–Lindelöf). The same constant
    bounds how fast two solutions can separate: their distance grows at most
    like $e^{{L (t - t_0)}}$. This is why the local errors of section 1
    can only be amplified by a bounded factor on a fixed interval, and it is
    the worst case of the condition in 1.2.

    Without the condition uniqueness can fail. $y' = 2\sqrt{{|y|}}$,
    $y(0) = 0$ is solved by $y = 0$ and by $y = t^2$ (and by every
    solution that waits at 0 and then leaves as $(t - s)^2$). The slope
    $1/\sqrt{{|y|}}$ of $f$ is unbounded at $y = 0$. Explicit Euler with
    $\delta t = 0.01$ picks one of them: from $y_0 = 0$ it stays at
    {_lip[0.0]:.1f} forever, from $y_0 = 10^{{-10}}$ it reaches
    {_lip[1e-10]:.2f} at $t = 2$, close to the other solution $t^2 = 4$.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
    The simplest idea is **explicit Euler**: replace the derivative by the
    forward difference quotient $\bigl(y(t + \delta t) - y(t)\bigr)/\delta t$
    (its error is measured in [Chapter 1](../01_floating_point/)) and follow
    the tangent for one step,

    $$y_{k+1} = y_k + \delta t\, f(t_k, y_k).$$

    The backward quotient gives implicit Euler and the central quotient
    $\bigl(y(t + \delta t) - y(t - \delta t)\bigr)/(2\,\delta t)$ the
    midpoint rule, both in section 2.

    **Local error.** Let $u_k$ be the exact solution through the computed
    point $(t_k, y_k)$. One step misses it by the local error
    $l_k = \lvert u_k(t_{k+1}) - y_{k+1}\rvert$. A method is **consistent**
    if $l_k / \delta t \to 0$ as $\delta t \to 0$; it has **order $p$** if
    $l_k = O(\delta t^{p+1})$.

    **Global error.** $e(\delta t) = \max_k \lvert y_k - y(t_k)\rvert$
    compares with the solution from the original start value. The method
    **converges** if $e(\delta t) \to 0$. Each local error is carried
    along by the differential equation, which changes it by at most a fixed
    factor on a fixed interval, so the $N = T/\delta t$ local errors of
    size $O(\delta t^{p+1})$ add up to $O(\delta t^{p})$. On a log-log
    plot of the error over $\delta t$ that is a straight line with slope
    $p$; experiment 4.3 draws both errors.
    """),
            mo.callout(
                mo.md(
                    r"**Key idea.** Local error $O(\delta t^{p+1})$ per step, "
                    r"global error $O(\delta t^{p})$ at the end: consistency plus "
                    r"stability gives convergence, and convergence implies "
                    r"consistency (not conversely)."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(STEPS, mo, np, ode):
    # a dose that the body clears: explicit Euler for y' = -k y over _hours,
    # with m steps per hour
    _k, _dose, _hours = 0.25, 100.0, 8.0

    def _clear(t, y):
        return -_k * y

    _cont = _dose * np.exp(-_k * _hours)
    _rows = []
    for _m in (1, 2, 4, 10, 60):
        _left = ode.integrate(STEPS["Euler"], _clear, (0.0, _hours), _dose, 1 / _m)[1]
        _left = _left[-1, 0]
        _rows.append(
            f"| {_m} | {_left:.3f} | {_cont - _left:.4f} | {(_cont - _left) * _m:.3f} |"
        )
    # table rows keep the indentation of the Markdown around them
    _rows = "\n    ".join(_rows)

    # difference quotients of y = sqrt(1 + t) at t = 1, against the exact
    # y' = 1 / (2 sqrt 2) and y'' = -1 / (4 * 2^(3/2))
    def _sq(t):
        return np.sqrt(1 + t)

    _d1, _d2 = 1 / (2 * np.sqrt(2)), -1 / (4 * 2**1.5)
    _quot = []
    for _h in (0.1, 0.05, 0.025):
        _quot.append(
            (
                _h,
                abs((_sq(1 + _h) - _sq(1)) / _h - _d1),
                abs((_sq(1 + _h) - _sq(1 - _h)) / (2 * _h) - _d1),
                abs((_sq(1 + _h) - 2 * _sq(1) + _sq(1 - _h)) / _h**2 - _d2),
            )
        )
    _qrows = "\n    ".join(
        f"| {_h:g} | {_ef:.2e} | {_ec:.2e} | {_e2:.2e} |" for _h, _ef, _ec, _e2 in _quot
    )
    _ratio = [_quot[-2][_i] / _quot[-1][_i] for _i in (1, 2, 3)]
    mo.accordion(
        {
            "Difference quotients and their orders": mo.md(rf"""
    Taylor's theorem gives

    $$y(t \pm h) = y \pm h\,y' + \tfrac{{h^2}}{{2}}\,y''
      \pm \tfrac{{h^3}}{{6}}\,y''' + O(h^4).$$

    Solved for $y'$, the forward quotient
    $\bigl(y(t + h) - y(t)\bigr)/h$ is off by about $\tfrac{{h}}{{2}}\,y''$ and
    the backward one by $-\tfrac{{h}}{{2}}\,y''$: order 1.

    In the central quotient $\bigl(y(t + h) - y(t - h)\bigr)/(2h)$ the even
    powers cancel and $\tfrac{{h^2}}{{6}}\,y'''$ is left: order 2. The
    midpoint rule is this quotient set equal to $f(t_k, y_k)$, so it is
    consistent of order 2. Adding the two expansions instead gives
    $\bigl(y(t + h) - 2y(t) + y(t - h)\bigr)/h^2 = y'' + O(h^2)$, the usual
    replacement for $y''$ when a second-order equation is discretised
    directly.

    For $y = \sqrt{{1 + t}}$ at $t = 1$ (errors against the exact
    derivatives):

    | $h$ | forward, $y'$ | central, $y'$ | second difference, $y''$ |
    |---|---|---|---|
    {_qrows}

    From the middle row to the last, halving $h$ divides the three errors by
    {_ratio[0]:.2f}, {_ratio[1]:.2f} and {_ratio[2]:.2f}: orders 1, 2 and 2.
    """),
            "Two conventions for the local and the global error": mo.md(r"""
    Some texts call the *defect* $l_k / \delta t$ the local error: the
    amount by which the exact solution fails the difference equation
    $(y_{k+1} - y_k)/\delta t = \Phi(t_k, y_k)$. It is of order
    $\delta t^{p}$, one power less than the one-step error $l_k$ used here,
    and with it "consistent of order $p$" means the same thing. Halving
    $\delta t$ divides the one-step error by $2^{p+1}$ and the defect by
    $2^{p}$.

    The global error is also often measured only at the end point,
    $\lvert y_N - y(T)\rvert$, as in experiment 4.1. That is weaker
    (errors can cancel by the end) but has the same order for every method
    here; `ode.global_error(t, Y, exact, kind="max" | "end")` computes
    both.
    """),
            "Euler's error, counted on a dose of medicine": mo.md(rf"""
    The body removes many drugs at a rate proportional to the amount left:
    $y' = -k\,y$, so a dose $y_0$ shrinks to $y_0 e^{{-kt}}$. Explicit Euler
    with $m$ steps per hour removes the fraction $k/m$ of the current amount
    in each step and leaves $y_0 (1 - k/m)^{{mt}}$. For $k = {_k}$ per hour,
    $y_0 = {_dose:.0f}$ mg and $t = {_hours:.0f}$ hours (exact amount
    {_cont:.4f} mg):

    | steps per hour $m$ | Euler, mg | gap to exact | gap × $m$ |
    |---|---|---|---|
    {_rows}

    The gap times $m$ settles to a constant: the error is proportional to
    $\delta t = 1/m$, order 1. Since $1 - x < e^{{-x}}$, Euler removes too
    much in every step and always stays below the exact amount.
    """),
        }
    )
    return


@app.cell
def _(mo):
    sep_eq = mo.ui.dropdown(
        ["y' = (1 − t) y", "y' = −2t y", "y' = −y²", "y' = y² (blows up)"],
        value="y' = (1 − t) y",
        label="equation",
    )
    sep_y0 = mo.ui.slider(
        steps=[0.25, 0.5, 1.0, 1.5, 2.0], value=1.0, label="y₀", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 1.1 Solving by hand: separating the variables

    When the right-hand side splits as $y' = g(t)\, h(y)$, divide by $h(y)$
    and integrate both sides:

    $$\int \frac{dy}{h(y)} = \int g(t)\, dt + K .$$

    Solve for $y$ and fix the one constant $K$ with $y(t_0) = y_0$. For
    $y' = (1 - t)\, y$: $\ln\lvert y\rvert = t - t^2/2 + K$, so
    $y = y_0\, e^{t - t^2/2}$. For $y' = -y^2$: $-1/y$ is an antiderivative
    of $y^{-2}$, so $1/y = t + K$ and $y = 1/(t + 1/y_0)$. Closed forms
    like these are the references every experiment below is measured
    against.
    """),
            mo.accordion(
                {
                    "Three things the recipe hides": mo.md(r"""
    - **The zero solution.** Dividing by $h(y)$ is only allowed where
      $h(y) \ne 0$. A root $h(c) = 0$ is a constant solution $y \equiv c$,
      and the recipe loses it.
    - **The sign.** $\ln\lvert y\rvert = G(t) + K$ gives
      $y = \pm e^{K} e^{G(t)}$; write $C = \pm e^K$ and let the initial
      value choose its sign. A solution cannot cross the zero solution
      (uniqueness), so the sign never changes.
    - **The interval.** The formula may stop making sense. $y' = y^2$,
      $y(0) = y_0 > 0$ gives $y = 1/(1/y_0 - t)$, which blows up at
      $t = 1/y_0$: the solution exists only before that time, however smooth
      $f$ looks.
    """)
                }
            ),
        ]
    )
    return sep_eq, sep_y0


@app.cell(hide_code=True)
def _(STEPS, mo, np, ode, plt, sep_eq, sep_y0, viz):
    _y0 = float(sep_y0.value)
    _cases = {
        "y' = (1 − t) y": (
            lambda t, y: (1 - t) * y,
            lambda t: _y0 * np.exp(t - t**2 / 2),
            4.0,
            r"y_0\,e^{t - t^2/2}",
        ),
        "y' = −2t y": (
            lambda t, y: -2 * t * y,
            lambda t: _y0 * np.exp(-(t**2)),
            3.0,
            r"y_0\,e^{-t^2}",
        ),
        "y' = −y²": (
            lambda t, y: -(y**2),
            lambda t: 1 / (t + 1 / _y0),
            4.0,
            r"1/(t + 1/y_0)",
        ),
        "y' = y² (blows up)": (
            lambda t, y: y**2,
            lambda t: 1 / (1 / _y0 - t),
            0.9 / _y0,
            r"1/(1/y_0 - t)",
        ),
    }
    _f, _exact, _T, _formula = _cases[sep_eq.value]
    _n = 16
    _t, _Yr = ode.integrate(STEPS["RK4"], _f, (0, _T), _y0, _T / _n)
    _, _Ye = ode.integrate(STEPS["Euler"], _f, (0, _T), _y0, _T / _n)
    _tt = np.linspace(0, _T, 400)
    _err_rk = float(np.abs(_Yr[:, 0] - _exact(_t)).max())
    _err_eu = float(np.abs(_Ye[:, 0] - _exact(_t)).max())

    _fig, _ax = plt.subplots(figsize=(7, 3.6))
    _ax.plot(
        _tt,
        _exact(_tt),
        color=viz.COLORS["reference"],
        linewidth=3,
        label="closed form",
    )
    _ax.plot(_t, _Ye[:, 0], "o", color=viz.COLORS["euler"], markersize=4, label="Euler")
    _ax.plot(_t, _Yr[:, 0], "D", color=viz.COLORS["rk4"], markersize=4, label="RK4")
    _ax.set(xlabel="t", ylabel="y", title=f"{sep_eq.value}, y(0) = {_y0:g}")
    _ax.legend(fontsize=8, loc="best")
    _fig.tight_layout()

    _blow = (
        f" The closed form only lives on $t < 1/y_0 = {1 / _y0:.2f}$, so the run"
        f" stops at $t = {_T:.2f}$; the steps there are too coarse for the"
        " steep rise, and Euler falls far behind."
        if "blows" in sep_eq.value
        else ""
    )
    viz.experiment(
        [sep_eq, sep_y0],
        _fig,
        mo.md(rf"""
    The curve is the separated solution $y = {_formula}$; the markers are 16
    steps of Euler and RK4. RK4 agrees with the formula to {_err_rk:.1e},
    Euler only to {_err_eu:.1e}.{_blow} Where a closed form exists, it is the
    exact reference that measures every method; for most right-hand sides
    (the direction field in 3.1, the pendulum) none does.
    """),
        readout=("max error, 16 steps", f"RK4 {_err_rk:.1e} · Euler {_err_eu:.1e}"),
    )
    return


@app.cell
def _(mo):
    cond_problem = mo.ui.dropdown(
        ["y' = a y", "y' = y − t on the line y = 1 + t", "stiff y' = −50 (y − cos t)"],
        value="y' = a y",
        label="problem",
    )
    cond_a = mo.ui.slider(
        -3.0, 3.0, step=0.5, value=1.0, label="a (for y' = a y)", show_value=True
    )
    mo.md(r"""
    ### 1.2 Condition: does a small change of $y_0$ stay small?

    Before asking how accurate a method is, ask how sensitive the *problem*
    is. Start at $y_0 + \varepsilon$ instead of $y_0$ and follow the
    difference $\delta(t)$ of the two exact solutions. For $y' = a\, y$ it
    is $\delta(t) = \varepsilon\, e^{a t}$: for $a > 0$ every perturbation
    of the data, including rounding, grows exponentially, and no method can
    deliver more digits than the problem keeps. `ode.perturbation_growth`
    measures $\delta(t)$ with two accurate RK4 runs.
    """)
    return cond_a, cond_problem


@app.cell(hide_code=True)
def _(STEPS, cond_a, cond_problem, mo, np, ode, plt, viz):
    _a, _T, _dt, _eps = float(cond_a.value), 5.0, 0.01, 1e-3
    _choice = cond_problem.value
    if _choice == "y' = a y":

        def _f(t, y):
            return _a * y

    elif _choice.startswith("y' = y − t"):

        def _f(t, y):
            return y - t

        # y = 1 + t exactly; any change of y(0) adds a multiple of e^t
    else:

        def _f(t, y):
            return -50.0 * (y - np.cos(t))

    _y0 = np.array([1.0])
    _t, _delta = ode.perturbation_growth(STEPS["RK4"], _f, (0, _T), _y0, _dt, eps=_eps)
    _, _Y = ode.integrate(STEPS["RK4"], _f, (0, _T), _y0, _dt)
    _, _Yp = ode.integrate(STEPS["RK4"], _f, (0, _T), _y0 + _eps, _dt)
    _amp = _delta / _eps
    # below this the two runs agree to the last bit: delta is rounding noise
    _round = 1e-16 / _eps

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    _ax1.plot(_t, _Y[:, 0], color=viz.COLORS["reference"], linewidth=3, label="y(t)")
    _ax1.plot(
        _t,
        _Yp[:, 0],
        color=viz.COLORS["condition"],
        linewidth=1.5,
        linestyle="--",
        label="perturbed start",
    )
    _ax1.set(xlabel="t", ylabel="y", title=f"ε = {_eps:g}")
    _ax1.legend(fontsize=8, loc="best")
    _ax2.semilogy(
        _t, np.maximum(_amp, _round), color=viz.COLORS["condition"], linewidth=2
    )
    _ax2.axhline(1, color=viz.COLORS["guide"], linewidth=0.8)
    _below = bool(_amp.min() < _round)
    if _below:
        _ax2.axhline(_round, color=viz.COLORS["guide"], linewidth=0.8, linestyle=":")
        _ax2.annotate(
            "rounding level",
            (_T, _round),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=viz.COLORS["guide"],
        )
    _ax2.set(xlabel="t", ylabel="δ(t) / ε", title="amplification of the perturbation")
    _fig.tight_layout()

    if _choice == "y' = a y":
        _what = (
            f"For $a = {_a:g}$ the amplification at $T = {_T:g}$ is "
            f"{_amp[-1]:.2e}, exactly $e^{{a T}}$."
            + (
                " The problem is ill-conditioned for long times: a"
                " rounding error of $10^{-16}$ in $y_0$ becomes"
                f" {1e-16 * _amp[-1]:.0e}."
                if _a > 0
                else (
                    " Perturbations die out: the problem is well-conditioned."
                    if _a < 0
                    else " A perturbation keeps its size,"
                    r" $\delta(t) = \varepsilon$: it is neither amplified nor"
                    " damped."
                )
            )
        )
    elif _choice.startswith("y' = y − t"):
        _what = (
            "The exact solution is the straight line $y = 1 + t$, as harmless"
            " as a solution gets. But every other solution is"
            " $1 + t + c\\,e^{t}$, and any error in the start value switches"
            f" that mode on: the perturbation is amplified by {_amp[-1]:.0f} at"
            f" $t = {_T:g}$. A tame solution of an ill-conditioned problem."
        )
    else:
        # delta' = -50 delta exactly, so the factor at T is e^(-50 T)
        _fall = (
            f"falls below rounding level: from $t \\approx"
            f" {_t[np.argmax(_amp < _round)]:.2f}$ on, the difference of the"
            " two runs is rounding noise, and the curve is drawn at the dotted"
            " line. The exact factor is"
            f" $e^{{-50 T}} \\approx {np.exp(-50 * _T):.1e}$ at $T = {_T:g}$"
            if _below
            else f"falls to {_amp[-1]:.1e}"
        )
        _what = (
            f"The amplification {_fall}: the stiff problem is"
            " very *well*-conditioned, every perturbation is pulled back at"
            " rate 50. Its difficulty (experiment 4.5) is a property of"
            " explicit methods, not of the problem."
        )
    viz.experiment(
        [cond_problem, cond_a],
        _fig,
        mo.md(_what),
        readout=(
            f"δ({_T:g}) / ε",
            f"{_amp[-1]:.2e}"
            if _amp[-1] >= _round
            else f"below rounding (exact {np.exp(-50 * _T):.1e})",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(
            r"**Key idea.** Three different troubles: an *ill-conditioned "
            r"problem* amplifies perturbations of its data, and no method can "
            r"help; a *stiff* problem can be perfectly well-conditioned but "
            r"forces tiny steps on explicit methods; a *weakly unstable method* "
            r"(the midpoint rule in 4.4) amplifies its own errors on a "
            r"harmless problem."
        ),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Mechanism

    **Runge–Kutta: several slopes per step.** Instead of one slope, sample
    $f$ at a few intermediate points (stages) and average them:

    $$T_i = f\Bigl(t_k + c_i\,\delta t,\; y_k + \delta t \sum_{j<i} a_{ij} T_j\Bigr),
      \qquad y_{k+1} = y_k + \delta t \sum_i b_i T_i .$$

    The numbers $a_{ij}, b_i, c_i$ form the **Butcher tableau**, and they are
    all a method is. Euler has one stage, Heun two (a predictor step, then
    the average of both slopes), classical RK4 four. Written out, RK4 nests
    its four slopes:

    $$\begin{aligned}
    T_1 &= f(t_k, y_k), &
    T_2 &= f\bigl(t_k + \tfrac{\delta t}{2},\; y_k + \tfrac{\delta t}{2} T_1\bigr), \\
    T_3 &= f\bigl(t_k + \tfrac{\delta t}{2},\; y_k + \tfrac{\delta t}{2} T_2\bigr), &
    T_4 &= f\bigl(t_k + \delta t,\; y_k + \delta t\, T_3\bigr),
    \end{aligned}$$

    $$y_{k+1} = y_k + \tfrac{\delta t}{6}\,(T_1 + 2T_2 + 2T_3 + T_4).$$

    Each tableau has to satisfy order conditions; for $y' = f(t)$ they
    reduce to quadrature rules (Chapter 3): Heun is the trapezoid rule and
    RK4 is Simpson's rule, also called Kepler's barrel rule (J. C. Butcher,
    *Numerical Methods for Ordinary Differential Equations*, 3rd ed.,
    Wiley 2016).

    **Multistep: reuse old slopes.** Adams–Bashforth 2 puts a line through
    the last two slopes and integrates it,
    $y_{k+1} = y_k + \tfrac{\delta t}{2}(3 f_k - f_{k-1})$: order 2 for one
    new evaluation of $f$ per step. Through $q$ old slopes goes a polynomial
    of degree $q - 1$, and integrating it gives the $q$-step method of order
    $q$ (`ode.adams_bashforth(f, ..., k=q)`, weights from
    `ode.adams_bashforth_coefficients`).

    The two-step **midpoint rule**
    $y_{k+1} = y_{k-1} + 2\,\delta t\, f_k$ is also order 2 and, on a fixed
    interval, converges like $\delta t^2$. But it is only **weakly stable**:
    for a decaying problem $y' = \lambda y$, $\lambda < 0$, its characteristic
    polynomial $\mu^2 - 2\lambda\delta t\,\mu - 1$ has a second, parasitic
    root of modulus larger than 1 for every $\delta t > 0$. That root
    amplifies every error like $e^{|\lambda| t}$, so at any fixed step the
    error eventually swamps the decaying solution. Two kinds of stability
    have to be kept apart:

    $$\text{consistency} + \text{zero-stability}
      \;\Longrightarrow\; \text{convergence for } \delta t \to 0 ,$$

    which every method of this chapter satisfies, and stability *at the step
    size in use* (errors are not amplified from step to step), which the
    midpoint rule lacks for decaying problems and explicit methods lack for
    stiff ones.

    A $q$-step method needs the start values $y_1, \dots, y_{q-1}$; they
    come from a one-step method (the `starter`).

    **Stiffness: stability, not accuracy, limits the step.** Apply a method
    to the test equation $y' = \lambda y$ with $\operatorname{Re}\lambda < 0$.
    One step multiplies $y$ by the **stability function** $R(z)$ with
    $z = \lambda\,\delta t$. For Euler $R(z) = 1 + z$, and the error does
    not grow only if $|1 + \lambda\,\delta t| \le 1$, i.e. $\delta t \le 2/|\lambda|$
    for real $\lambda$. A problem with one fast decaying component
    ($\lambda = -1000$) and a slow interesting one forces tiny steps on every
    explicit method, although the fast part is long gone.

    **Implicit Euler** evaluates the slope at the *new* point,
    $y_{k+1} = y_k + \delta t\, f(t_{k+1}, y_{k+1})$. For a linear system
    $y' = A y + g(t)$ every step solves
    $(I - \delta t A)\, y_{k+1} = y_k + \delta t\, g(t_{k+1})$. Its stability
    function $R(z) = 1/(1 - z)$ has $|R| < 1$ on the whole left half plane:
    any step size is stable. On $y' = -\gamma (y - c)$ with a decay rate
    $\gamma > 0$ (the eigenvalue is $\lambda = -\gamma$) both Euler
    variants can be solved by induction:
    $y_k - c = (1 - \gamma\,\delta t)^k (y_0 - c)$ explicitly and
    $y_k - c = (1 + \gamma\,\delta t)^{-k} (y_0 - c)$ implicitly. For a
    nonlinear $f$ every implicit step is a nonlinear equation, solved by
    Newton's method (experiment 4.7).

    **Predictor-corrector.** Instead of solving the implicit equation, one
    can predict $y_{k+1}$ explicitly and insert the prediction into the
    right-hand side a fixed number of times
    (`ode.predictor_corrector`). The trapezoid rule
    $y_{k+1} = y_k + \tfrac{\delta t}{2}\bigl(f_k + f(t_{k+1}, y_{k+1})\bigr)$
    with an Euler predictor and one correction is exactly Heun's method.
    The result is cheap and explicit, and therefore keeps a bounded
    stability region: it is no cure for stiffness (bonus notebook).
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, ode):
    # the midpoint rule on y' = -1.5 y + 0.5, y(0) = 1: converges on [0, 10],
    # blows up for a fixed step on a long interval
    def _decay(t, y):
        return -1.5 * y + 0.5

    def _exact(t):
        return 1 / 3 + (2 / 3) * np.exp(-1.5 * t)

    _bridge = {
        _h: ode.global_error(*ode.midpoint_rule(_decay, (0, 10), 1.0, _h), _exact)
        for _h in (1e-2, 2e-3, 4e-4)
    }
    _long = ode.midpoint_rule(_decay, (0, 40), 1.0, 1e-2)[1][-1, 0]

    # the parasitic amplitude is fixed by the start: y_1 against mu_1 y_0, both
    # measured from the rest point 1/3 (Heun starter, the default)
    def _seed(h):
        _z = -1.5 * h
        _mu1, _mu2 = _z + np.sqrt(1 + _z**2), _z - np.sqrt(1 + _z**2)
        _v0 = 1.0 - 1 / 3
        _v1 = ode.midpoint_rule(_decay, (0, h), 1.0, h)[1][1, 0] - 1 / 3
        return abs(_v1 - _mu1 * _v0) / abs(_mu2 - _mu1)

    _tab = "\n    ".join(
        f"| {_h:g} | {_e:.1e} | {_seed(_h):.1e} |" for _h, _e in _bridge.items()
    )
    mo.accordion(
        {
            "From quadrature to time stepping": mo.md(r"""
    Integrate the equation over one step:

    $$y(t_{k+1}) = y(t_k) + \int_{t_k}^{t_{k+1}} f\bigl(t, y(t)\bigr)\, dt .$$

    Every rule of Chapter 3 for the integral gives a method:

    - the **left rectangle** rule $\delta t\, f(t_k, y_k)$ gives explicit
      Euler, the **right rectangle** rule $\delta t\, f(t_{k+1}, y_{k+1})$
      implicit Euler;
    - the **trapezoid** rule
      $\tfrac{\delta t}{2}\bigl(f(t_k, y_k) + f(t_{k+1}, y_{k+1})\bigr)$
      gives the implicit trapezoid rule; replacing the unknown
      $y_{k+1}$ inside $f$ by the Euler prediction
      $y_k + \delta t\, f(t_k, y_k)$ makes it explicit, and that is Heun's
      method;
    - **Simpson's** rule needs $f$ at the midpoint; RK4 estimates it twice
      ($T_2$, $T_3$) and, for $y' = f(t)$, reduces to Simpson exactly.
    """),
            "What “stable” means here, and in other texts": mo.md(rf"""
    The midpoint rule is *zero-stable* (at $\delta t = 0$ its polynomial
    $\mu^2 - 1$ has the simple roots $\pm 1$) and therefore *convergent* in
    the standard sense of Dahlquist's theory: on a fixed interval $[0, T]$
    its error goes to 0 as $\delta t \to 0$. What fails is the other limit,
    a fixed $\delta t$ and more and more steps: for $\lambda < 0$ the
    parasitic root has modulus above 1 at every $\delta t > 0$. The usual
    name for this is **weak instability**; some lecture notes call it
    non-convergence instead. Both statements are true, about different
    limits. On $y' = -1.5\,y + 0.5$, $y(0) = 1$, the maximum error on
    $[0, 10]$ falls with $\delta t$:

    | $\delta t$ | $\max_k \lvert y_k - y(t_k)\rvert$ | parasitic amplitude |
    |---|---|---|
    {_tab}

    yet the parasitic part of the error carries a factor of the size
    $e^{{1.5 \cdot 10}}$, about {np.exp(15):.1e}. Its amplitude is fixed by
    the start: by how far $y_1$ lies from the value $\mu_1 y_0$ that the
    decaying root $\mu_1$ alone would give (both measured from the rest
    point $1/3$), divided by $\lvert \mu_2 - \mu_1\rvert$. With the Heun
    starter that gap shrinks like $\delta t^4$ (last column) while the
    factor stays near $e^{{15}}$, so the table still falls; with
    $\delta t = 0.01$ on $[0, 40]$ the iterate has reached {_long:.1e}. The
    same split explains why explicit Euler can be called
    "stable" (zero-stable, convergent) on a stiff problem right before it
    blows up at the step size in use (experiment 4.5): stability at a
    fixed step is the question the stability function $R(z)$ answers.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _(inspect, mo, ode):
    _funcs = [
        ode.explicit_rk,
        ode.integrate,
        ode.adams_bashforth2,
        ode.adams_bashforth_coefficients,
        ode.implicit_euler,
        ode.predictor_corrector,
        ode.stability_function,
        ode.local_errors,
        ode.global_error,
        ode.perturbation_growth,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch05_odes/`) and tested in `tests/part1/ch05_odes/`.
    An explicit Runge–Kutta method is a `ButcherTableau`, and `explicit_rk`
    turns any tableau into a step function, so Euler, Heun and RK4 share
    one tested loop.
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


@app.cell
def _(mo):
    field_method = mo.ui.dropdown(
        ["Euler", "Heun", "RK4"], value="Euler", label="method"
    )
    field_dt = mo.ui.slider(
        steps=[0.05, 0.1, 0.2, 0.25, 0.4, 0.5],
        value=0.25,
        label="step δt",
        show_value=True,
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 3.1 Direction field: pick a start value

    $y' = y - y^3 + 0.8 \cos(1.5\,t)$. Each short segment shows the slope
    $f(t, y)$ at its point. **Drag a small box in the left plot**; its
    centre becomes the start value $(t_0, y_0)$. The right plot follows the
    slopes from there with the chosen method (dots) and compares with a very
    accurate reference (gray). With Euler every segment of the dotted polygon
    is a piece of tangent: its slope is the field's slope at the dot where it
    starts, which is how Euler steps are drawn by hand on a slope picture.
    """),
            mo.hstack([field_method, field_dt], justify="start", gap=2),
        ]
    )
    return field_dt, field_method


@app.cell(hide_code=True)
def _(field_rhs, mo, np, plt, viz):
    def draw_field(ax):
        """Normalised slope segments of field_rhs on [0, 10] x [-2, 2]."""
        tt, yy = np.meshgrid(np.linspace(0, 10, 31), np.linspace(-2, 2, 17))
        slope = field_rhs(tt, yy)
        norm = np.hypot(1.0, slope)
        ax.quiver(
            tt,
            yy,
            1 / norm,
            slope / norm,
            angles="xy",
            pivot="mid",
            color=viz.GRAY,
            width=0.0025,
            scale=38,
            headwidth=0,
            headlength=0,
            headaxislength=0,
        )
        ax.set(xlim=(0, 10), ylim=(-2.2, 2.2), xlabel="t", ylabel="y")

    _fig, _ax = plt.subplots(figsize=(5, 3.6))
    draw_field(_ax)
    _ax.set_title("drag a box here")
    _fig.tight_layout()
    field_picker = mo.ui.matplotlib(_ax)
    return draw_field, field_picker


@app.cell(hide_code=True)
def _(
    Fraction,
    ROLE,
    STEPS,
    TABLEAUS,
    draw_field,
    field_dt,
    field_method,
    field_picker,
    field_rhs,
    mo,
    np,
    ode,
    plt,
    viz,
):
    _sel = field_picker.value
    if hasattr(_sel, "x_min"):
        _t0 = (_sel.x_min + _sel.x_max) / 2
        _y0 = (_sel.y_min + _sel.y_max) / 2
    elif hasattr(_sel, "vertices"):
        _t0, _y0 = np.mean(np.asarray(_sel.vertices), axis=0)
    else:
        _t0, _y0 = 0.0, 1.9
    _t0 = float(np.clip(_t0, 0, 9.5))
    _y0 = float(np.clip(_y0, -2.2, 2.2))

    # a whole number of steps from t0 to (just past) t = 10
    _name, _dt = field_method.value, field_dt.value
    _n = int(np.ceil((10 - _t0) / _dt - 1e-9))
    _span = (_t0, _t0 + _n * _dt)
    _t, _Y = ode.integrate(STEPS[_name], field_rhs, _span, _y0, _dt)
    _tr, _Yr = ode.integrate(STEPS["RK4"], field_rhs, _span, _y0, _dt / 20)

    _fig, _ax = plt.subplots(figsize=(5, 3.6))
    draw_field(_ax)
    _ax.plot(
        _tr,
        _Yr[:, 0],
        color=viz.COLORS["reference"],
        linewidth=2.5,
        label="reference",
    )
    _ax.plot(
        _t,
        np.clip(_Y[:, 0], -5, 5),
        "o-",
        color=viz.COLORS[ROLE[_name]],
        markersize=4,
        linewidth=1.5,
        label=f"{_name}, δt = {_dt}",
    )
    _ax.plot([_t0], [_y0], "o", color=viz.TEXT, markersize=7, zorder=5)
    _ax.legend(loc="lower right", fontsize=8)
    _ax.set_title(f"start ({_t0:.2f}, {_y0:.2f})")
    _fig.tight_layout()

    _tab = TABLEAUS[_name]
    _s = _tab.stages

    def _tex(v):
        # the coefficients are floats; show the fraction they stand for
        _q = Fraction(float(v)).limit_denominator(100)
        if _q.denominator == 1:
            return str(_q.numerator)
        return rf"\tfrac{{{_q.numerator}}}{{{_q.denominator}}}"

    # the usual layout: c on the left, A on the right, b below the line
    _rows = [
        " & ".join(_tex(_v) for _v in (_tab.c[_i], *_tab.A[_i])) for _i in range(_s)
    ]
    _table = (
        rf"$\def\arraystretch{{1.4}}\begin{{array}}{{c|{'c' * _s}}}"
        + r" \\ ".join(_rows)
        + r" \\ \hline & "
        + " & ".join(_tex(_v) for _v in _tab.b)
        + r"\end{array}$"
        + "\n\nLeft: $c_i$. Right: $a_{ij}$. Below the line: $b_i$."
    )
    _err = abs(_Y[-1, 0] - _Yr[-1, 0])
    # delta t * |df/dy| along the computed points: Euler over-corrects above 2
    with np.errstate(all="ignore"):
        _zloc = _dt * np.abs(1 - 3 * _Y[:, 0] ** 2)
    if np.isfinite(_err):
        _result = f"Error at the end: {_err:.1e}, using {_s * _n} evaluations of $f$."
    else:
        # left end of the method's real stability interval, from its tableau
        _zs = np.linspace(-4.0, 0.0, 4001)
        _unstable = np.abs(ode.stability_function(_tab, _zs)) > 1 + 1e-12
        _left = _zs[np.flatnonzero(_unstable)[-1] + 1]
        _dfdy = "z = \\delta t\\,\\partial f / \\partial y"
        _z0 = _dt * (1 - 3 * _y0**2)
        _where = (
            f"at the start ${_dfdy} = {_z0:.2f}$ lies outside"
            if _z0 < _left
            else f"along the way ${_dfdy}$ leaves"
        )
        _result = (
            f"The run blows up before $t = 10$ (overflow): {_where} the real"
            f" stability interval $[{_left:.2f}, 0]$ of {_name}, so the step is"
            " too large for the steep field there."
        )
    _overshoot = ""
    if _name == "Euler" and _zloc[0] > 2:
        _overshoot = (
            f" From this start $\\delta t\\,|\\partial f / \\partial y|"
            f" = {_zloc[0]:.2f} > 2$, so the first Euler step over-corrects"
            " and lands far beyond the reference curve."
        )
        _later = _zloc[1:]
        if np.all(np.isfinite(_later)) and _later.max() < 2:
            _overshoot += (
                " After it the product is at most"
                f" {_later.max():.2f}, the field is gentle and Euler is"
                " stable again."
            )
        elif np.all(np.isfinite(_later)):
            _overshoot += (
                f" Later steps reach a product of {_later.max():.2f} again,"
                " so Euler can over-correct there too."
            )
        else:
            _overshoot += " Later steps over-correct ever more and Euler blows up."

    mo.vstack(
        [
            mo.hstack([field_picker, _fig], widths=[1, 1]),
            mo.hstack(
                [
                    mo.md(f"**Butcher tableau of {_tab.name}**\n\n" + _table),
                    mo.md(f"""
    {_result}

    **What to notice:** near $y = \\pm 2$ the field is steep,
    $\\partial f / \\partial y = 1 - 3y^2 \\approx -11$, and explicit
    Euler is only stable there for $\\delta t < 2/11$.{_overshoot} Start close
    to $y = 0$ and the solution has to choose one of the two attracting
    orbits; a crude method can choose the wrong one. Changing the method
    only swaps the tableau.
    """),
                ],
                widths=[1, 1.3],
                align="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Experiments

    All step sizes divide the time interval exactly, so every grid ends at
    $T$. Errors below $10^{-16}$ are drawn at $10^{-16}$.
    """)
    return


@app.cell(hide_code=True)
def _(FLOOR, STEPS, mo, np, ode, plt, viz):
    # y' = -y + cos t, y(0) = 0: linear, so implicit Euler applies too
    def _f(t, y):
        return -y + np.cos(t)

    _T = 2.0
    _exact = (np.cos(_T) + np.sin(_T)) / 2 - 0.5 * np.exp(-_T)
    _dts = _T / 2.0 ** np.arange(3, 11)
    _span = (0.0, _T)

    _solvers = {
        "euler": lambda dt: ode.integrate(STEPS["Euler"], _f, _span, 0.0, dt),
        "heun": lambda dt: ode.integrate(STEPS["Heun"], _f, _span, 0.0, dt),
        "rk4": lambda dt: ode.integrate(STEPS["RK4"], _f, _span, 0.0, dt),
        "implicit_euler": lambda dt: ode.implicit_euler(-1.0, _span, 0.0, dt, np.cos),
        "ab2": lambda dt: ode.adams_bashforth2(_f, _span, 0.0, dt),
        "ab3": lambda dt: ode.adams_bashforth(_f, _span, 0.0, dt, k=3),
        "ab4": lambda dt: ode.adams_bashforth(_f, _span, 0.0, dt, k=4),
        "midpoint": lambda dt: ode.midpoint_rule(_f, _span, 0.0, dt),
    }
    _labels = {
        "euler": "explicit Euler",
        "heun": "Heun",
        "rk4": "RK4",
        "implicit_euler": "implicit Euler",
        "ab2": "Adams–Bashforth 2",
        "ab3": "Adams–Bashforth 3",
        "ab4": "Adams–Bashforth 4",
        "midpoint": "midpoint rule",
    }
    _markers = {
        "euler": "o",
        "heun": "s",
        "rk4": "D",
        "implicit_euler": "v",
        "ab2": "s",
        "ab3": "^",
        "ab4": "D",
        "midpoint": "o",
    }
    _colors = {_k: viz.COLORS[_k] for _k in _markers}
    _errors = {
        _k: np.maximum([abs(_s(_dt)[1][-1, 0] - _exact) for _dt in _dts], FLOOR)
        for _k, _s in _solvers.items()
    }
    orders = {}
    for _k, _e in _errors.items():
        # skip the largest, pre-asymptotic step and stop before the rounding floor
        _keep = (_e > 1e-12) & (np.arange(len(_dts)) > 0)
        orders[_k] = viz.empirical_order(_dts[_keep], _e[_keep])

    # panel title, methods, reference slopes anchored at one method each
    _groups = [
        (
            "one-step methods",
            ["euler", "heun", "rk4", "implicit_euler"],
            {1: "euler", 2: "heun", 4: "rk4"},
        ),
        ("multistep methods", ["ab2", "ab3", "ab4", "midpoint"], {2: "ab2", 4: "ab4"}),
    ]
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for _ax, (_title, _keys, _refs) in zip(_axes, _groups, strict=True):
        for _k in _keys:
            _ax.loglog(
                _dts,
                _errors[_k],
                "-",
                marker=_markers[_k],
                markersize=6 if _k == "implicit_euler" else 5,
                # open markers: implicit Euler lies on top of explicit Euler
                markerfacecolor="none" if _k == "implicit_euler" else None,
                linewidth=1.2 if _k == "implicit_euler" else 2,
                color=_colors[_k],
                label=f"{_labels[_k]} (order {orders[_k]:.2f})",
            )
        for _p, _k in _refs.items():
            viz.loglog_reference(_ax, _dts, _p, (_dts[0], 2.5 * _errors[_k][0]))
        _ax.set(xlabel="step δt", title=_title)
        _ax.legend(fontsize=8, loc="lower right")
    _axes[0].set(ylabel="error at T = 2", ylim=(FLOOR / 3, 1))
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.1 Global error vs. step size: the slope is the order

    $y' = -y + \cos t$, $y(0) = 0$ on $[0, 2]$, exact solution
    $y = \tfrac12(\cos t + \sin t) - \tfrac12 e^{-t}$. Dashed lines: slopes
    1, 2 and 4.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** each method follows its line. Explicit and implicit
    Euler have measured order {orders["euler"]:.2f} and
    {orders["implicit_euler"]:.2f} and lie almost on top of each other (their
    leading errors have equal size and opposite sign), Heun
    {orders["heun"]:.2f}, RK4
    {orders["rk4"]:.2f}, Adams–Bashforth 2, 3 and 4 {orders["ab2"]:.2f},
    {orders["ab3"]:.2f} and {orders["ab4"]:.2f} (one new evaluation of $f$
    per step each, the weights come from interpolation). Halving
    $\delta t$ divides the RK4 error by 16, which is why RK4 reaches
    $10^{{-12}}$ with steps where Euler still has only three digits. The
    midpoint rule roughly follows slope 2 as well (fitted
    {orders["midpoint"]:.2f}), with a kink where its sign-flipping parasitic
    error happens to cancel the regular one. On a short interval that
    parasitic part has no time to grow; experiment 4.4 gives it time.
    """),
        ]
    )
    return (orders,)


@app.cell
def _(mo):
    cost_budget = mo.ui.slider(
        steps=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        value=8,
        label="evaluations of f",
        show_value=True,
    )
    mo.md(r"""
    ### 4.2 Equal cost: error per evaluation of $f$

    Experiment 4.1 compares errors at equal step size, which flatters the
    expensive methods: an RK4 step costs four evaluations of $f$, a Heun
    step two, an Euler step one. A fair comparison gives every method the
    same number of evaluations on the same problem
    ($y' = -y + \cos t$ on $[0, 2]$) and compares the errors.
    """)
    return (cost_budget,)


@app.cell(hide_code=True)
def _(ROLE, STEPS, cost_budget, mo, np, ode, plt, viz):
    def _f(t, y):
        return -y + np.cos(t)

    _exact = (np.cos(2.0) + np.sin(2.0)) / 2 - 0.5 * np.exp(-2.0)
    _evals = 2 ** np.arange(1, 11)
    _stages = {"Euler": 1, "Heun": 2, "RK4": 4}
    _cost = {}
    for _name, _s in _stages.items():
        _ok = _evals[_evals % _s == 0]
        _err = [
            abs(
                ode.integrate(STEPS[_name], _f, (0, 2), 0.0, 2 * _s / _e)[1][-1, 0]
                - _exact
            )
            for _e in _ok
        ]
        _cost[_name] = (_ok, np.maximum(_err, 1e-16))

    _b = int(cost_budget.value)
    _fig, _ax = plt.subplots(figsize=(7, 3.8))
    for _name, (_ok, _err) in _cost.items():
        _ax.loglog(
            _ok,
            _err,
            "o-",
            color=viz.COLORS[ROLE[_name]],
            markersize=4,
            label=_name,
        )
    _ax.axvline(_b, color=viz.COLORS["guide"], linewidth=1, linestyle="--")
    _ax.set(
        xlabel="evaluations of f",
        ylabel="error at T = 2",
        title="work-precision: error against cost",
    )
    _ax.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    _at = {
        _name: float(_err[list(_ok).index(_b)]) if _b in _ok else None
        for _name, (_ok, _err) in _cost.items()
    }
    _best = min((_v, _n) for _n, _v in _at.items() if _v is not None)[1]
    _rk_first = next(
        int(_e)
        for _e in _cost["RK4"][0]
        if all(
            float(_cost["RK4"][1][list(_cost["RK4"][0]).index(_e)])
            < float(_cost[_m][1][list(_cost[_m][0]).index(_e)])
            for _m in ("Euler", "Heun")
        )
    )
    _e2, _h1 = float(_cost["Euler"][1][0]), float(_cost["Heun"][1][0])
    _readout = " · ".join(
        f"{_n} {_v:.1e}" if _v is not None else f"{_n} —" for _n, _v in _at.items()
    )
    viz.experiment(
        [cost_budget],
        _fig,
        mo.md(rf"""
    With {_b} evaluations the smallest error belongs to **{_best}**. At the
    lowest budget the cheap method wins: two Euler steps miss by {_e2:.2f},
    one Heun step with the same two evaluations by {_h1:.2f}, because a
    step as large as the whole interval is outside the range where the
    order says anything. From {_rk_first} evaluations on, RK4 is the most
    accurate, and its lead grows: the curves have slopes $-1$, $-2$ and
    $-4$ in the cost, so doubling the work divides the errors by
    2, 4 and 16. A higher order is more expensive per step and cheaper per digit,
    once the accuracy asked for is high enough.
    """),
        readout=(f"error with {_b} evaluations", _readout),
    )
    return


@app.cell
def _(mo):
    loc_method = mo.ui.dropdown(["Euler", "Heun", "RK4"], value="Euler", label="method")
    loc_dt = mo.ui.slider(
        steps=[0.8, 0.5, 0.4, 0.25, 0.2], value=0.5, label="step δt", show_value=True
    )
    mo.md(r"""
    ### 4.3 Local and global error

    $y' = -y + \cos t$, $y(0) = 2$ on $[0, 4]$. Through every computed point
    $(t_k, y_k)$ runs an exact solution $u_k$ of the same equation (the thin
    curves on the left). The local error is the jump between where $u_k$
    arrives and where the method lands; the global error is the distance to
    the one solution from the true start value (thick gray). On the right,
    both are measured for a range of steps (`ode.local_errors`,
    `ode.global_error`).
    """)
    return loc_dt, loc_method


@app.cell(hide_code=True)
def _(ROLE, STEPS, loc_dt, loc_method, mo, np, ode, plt, viz):
    def _f(t, y):
        return -y + np.cos(t)

    def _flow(t, y, h):
        # exact solution through (t, y): (cos s + sin s)/2 + C e^{-s}
        c = (y - (np.cos(t) + np.sin(t)) / 2) * np.exp(t)
        s = t + h
        return (np.cos(s) + np.sin(s)) / 2 + c * np.exp(-s)

    def _exact(t):
        return _flow(0.0, 2.0, t)

    _name, _dt, _T = loc_method.value, float(loc_dt.value), 4.0
    _step, _color = STEPS[_name], viz.COLORS[ROLE[_name]]
    _t, _Y = ode.integrate(_step, _f, (0, _T), 2.0, _dt)
    _loc = ode.local_errors(_step, _f, (0, _T), 2.0, _dt, _flow)
    _glob = ode.global_error(_t, _Y, _exact)

    _dts = _T / 2.0 ** np.arange(3, 9)
    _ls = [ode.local_errors(_step, _f, (0, _T), 2.0, _h, _flow).max() for _h in _dts]
    _gs = [
        ode.global_error(*ode.integrate(_step, _f, (0, _T), 2.0, _h), _exact)
        for _h in _dts
    ]
    _p_loc = viz.empirical_order(_dts, _ls)
    _p_glob = viz.empirical_order(_dts, _gs)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4))
    _tt = np.linspace(0, _T, 400)
    _ax1.plot(
        _tt, _exact(_tt), color=viz.COLORS["reference"], linewidth=3, label="exact"
    )
    for _k in range(len(_t) - 1):
        _s = np.linspace(_t[_k], _t[_k + 1], 30)
        _ax1.plot(
            _s,
            _flow(_t[_k], _Y[_k, 0], _s - _t[_k]),
            color=viz.COLORS["guide"],
            linewidth=1,
            label="local solutions $u_k$" if _k == 0 else None,
        )
        _ax1.plot(
            [_t[_k + 1], _t[_k + 1]],
            [_flow(_t[_k], _Y[_k, 0], _t[_k + 1] - _t[_k]), _Y[_k + 1, 0]],
            color=_color,
            linewidth=2.5,
            label="local error" if _k == 0 else None,
        )
    _ax1.plot(_t, _Y[:, 0], "o-", color=_color, linewidth=1, markersize=4, label=_name)
    _ax1.set(xlabel="t", ylabel="y", title=f"{_name}, δt = {_dt}")
    _ax1.legend(fontsize=8, loc="upper right")
    _ax2.loglog(
        _dts, _ls, "o-", color=_color, label=f"max local error (slope {_p_loc:.2f})"
    )
    _ax2.loglog(
        _dts,
        _gs,
        "s--",
        color=_color,
        markerfacecolor="none",
        label=f"global error (slope {_p_glob:.2f})",
    )
    _ax2.set(xlabel="step δt", ylabel="error", title="local vs. global")
    _ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _card = viz.experiment(
        [loc_method, loc_dt],
        _fig,
        mo.md(rf"""
    The local errors have slope {_p_loc:.2f} $\approx p + 1$, the global
    error slope {_p_glob:.2f} $\approx p$, with $p = {STEPS[_name].tableau.order}$
    for {_name}. The global error is not simply the sum of the local ones:
    at $\delta t = {_dt}$ the {len(_loc)} local errors add up to
    {_loc.sum():.1e}, the global error is {_glob:.1e}. This equation damps
    old errors (the local curves converge), so early jumps are partly
    forgotten; an equation with growing solutions would amplify them
    instead, which is the condition of section 1.2.
    """),
        readout=("max local · global", f"{_loc.max():.1e} · {_glob:.1e}"),
    )

    from fractions import Fraction as _Fraction

    # an inconsistent scheme: Heun with a wrong second weight
    _b1, _b2 = 1 / 2, 1 / 4
    _sum = _Fraction(_b1 + _b2)
    _gap = 1 - _sum
    _sum_tex, _gap_tex = (
        rf"\tfrac{{{_v.numerator}}}{{{_v.denominator}}}" for _v in (_sum, _gap)
    )

    def _wrong(f, t, y, h):
        _k1 = np.asarray(f(t, y))
        _k2 = np.asarray(f(t + h, y + h * _k1))
        return y + h * (_b1 * _k1 + _b2 * _k2)

    def _limit(t):
        # exact solution of y' = c (-y + cos t), y(0) = 2, c = sum of weights
        _c = float(_sum)
        _w = _c / (1 + _c**2)
        _part = _w * (_c * np.cos(t) + np.sin(t))
        return _part + (2 - _w * _c) * np.exp(-_c * t)

    _bad = []
    for _h in (0.1, 0.05, 0.025, 0.0125):
        _tb, _Yb = ode.integrate(_wrong, _f, (0, _T), 2.0, _h)
        _first = abs(_Yb[1, 0] - _flow(0.0, 2.0, _h)) / _h
        _bad.append(
            (
                _h,
                _first,
                ode.global_error(_tb, _Yb, _exact),
                ode.global_error(_tb, _Yb, _limit),
            )
        )
    _bad_tab = "\n    ".join(
        f"| {_h:g} | {_l:.3f} | {_e:.3f} | {_d:.4f} |" for _h, _l, _e, _d in _bad
    )
    mo.vstack(
        [
            _card,
            mo.accordion(
                {
                    "An inconsistent scheme does not get better": mo.md(rf"""
    Suppose a typing error turns Heun's second weight into $\tfrac14$:
    $y_{{k+1}} = y_k + \delta t\,(\tfrac12 T_1 + \tfrac14 T_2)$. The code runs
    and the curves look plausible. But for $\delta t \to 0$ both slopes tend
    to $f(t_k, y_k)$, and the weights add up to ${_sum_tex}$ instead of 1. The
    local error divided by $\delta t$ therefore tends to
    ${_gap_tex}\,\lvert f\rvert$ and not to 0, so the scheme is inconsistent. It
    does converge, but to the solution $z$ of the wrong equation
    $z' = {_sum_tex}\, f(t, z)$, $z(0) = y(0)$:

    | $\delta t$ | first local error$/\delta t$ | error against $y$ | against $z$ |
    |---|---|---|---|
    {_bad_tab}

    At the start $\lvert f(0, y_0)\rvert = {abs(_f(0.0, 2.0)):g}$, so the
    second column tends to {float(_gap) * abs(_f(0.0, 2.0)):g}. The error
    against $y$ levels off, while the error against $z$ goes to 0. This is
    why the weights of every Runge–Kutta method have to add up to 1.
    """)
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mid_lam = -3.0  # y' = mid_lam y + 2, used in 4.4 and in the takeaways
    mid_dt = mo.ui.slider(
        steps=[0.2, 0.1, 0.05, 0.02, 0.01],
        value=0.05,
        label="step δt",
        show_value=True,
    )
    mid_starter = mo.ui.dropdown(
        ["Heun", "explicit Euler", "exact"], value="Heun", label="starter for y₁"
    )
    mo.vstack(
        [
            mo.md(rf"""
    ### 4.4 The midpoint rule: consistent, order 2, and still useless here

    $y' = {mid_lam:g}y + 2$, $y(0) = 0$ on $[0, 6]$, exact solution
    $y = \tfrac23 (1 - e^{{{mid_lam:g}t}})$. Both two-step methods get $y_1$
    from the chosen one-step starter; "exact" uses the true $y(\delta t)$.
    """),
            mo.hstack([mid_dt, mid_starter], justify="start", gap=2),
        ]
    )
    return mid_dt, mid_lam, mid_starter


@app.cell(hide_code=True)
def _(FLOOR, STEPS, mid_dt, mid_lam, mid_starter, mo, np, ode, plt, viz):
    from fractions import Fraction as _Fraction

    def _f(t, y):
        return mid_lam * y + 2

    _rest = -2 / mid_lam  # the constant solution, approached by all others

    def _exact_step(f, t, y, h):
        # the exact flow of the equation over one step
        return (y - _rest) * np.exp(mid_lam * h) + _rest

    _starters = {
        "Heun": STEPS["Heun"],
        "explicit Euler": STEPS["Euler"],
        "exact": _exact_step,
    }
    _starter = _starters[mid_starter.value]
    _dt = mid_dt.value
    _t, _Ym = ode.midpoint_rule(_f, (0, 6), 0.0, _dt, starter=_starter)
    _, _Ya = ode.adams_bashforth2(_f, (0, 6), 0.0, _dt, starter=_starter)
    _exact = _rest * (1 - np.exp(mid_lam * _t))
    _em = np.maximum(np.abs(_Ym[:, 0] - _exact), FLOOR)
    _ea = np.maximum(np.abs(_Ya[:, 0] - _exact), FLOOR)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    _ax1.plot(_t, _exact, color=viz.COLORS["reference"], linewidth=3, label="exact")
    _ax1.plot(
        _t,
        _Ya[:, 0],
        color=viz.COLORS["ab2"],
        linewidth=1.5,
        label="Adams–Bashforth 2",
    )
    _ax1.plot(
        _t,
        _Ym[:, 0],
        color=viz.COLORS["midpoint"],
        linewidth=1.2,
        label="midpoint rule",
    )
    _ax1.set(xlabel="t", ylabel="y", ylim=(-0.4, 1.8), title=f"solution, δt = {_dt}")
    _ax1.legend(fontsize=8, loc="upper left")

    _ax2.semilogy(
        _t, _em, color=viz.COLORS["midpoint"], linewidth=1.2, label="midpoint rule"
    )
    _ax2.semilogy(
        _t, _ea, color=viz.COLORS["ab2"], linewidth=1.5, label="Adams–Bashforth 2"
    )
    _i = int(np.searchsorted(_t, 4.5))
    _ax2.semilogy(
        _t,
        _em[_i] * np.exp(-mid_lam * (_t - _t[_i])),
        "--",
        color=viz.COLORS["reference"],
        linewidth=1.2,
        label=rf"$\propto e^{{{-mid_lam:g}t}}$",
    )
    _ax2.set(xlabel="t", ylabel="abs. error", ylim=(1e-13, 1e7), title="error")
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _z = mid_lam * _dt
    _mu = _z - np.sqrt(1 + _z**2)
    _mu1 = _z + np.sqrt(1 + _z**2)
    _late = _t >= 3  # the parasitic mode dominates by then
    _growth = np.polyfit(_t[_late], np.log(_em[_late]), 1)[0]

    # amplitude of the parasitic mode, fixed by the start: y_1 against
    # mu_1 y_0, both measured from the rest point
    def _amplitude(Y):
        return abs((Y[1, 0] - _rest) - _mu1 * (Y[0, 0] - _rest)) / abs(_mu - _mu1)

    _end = {}
    for _name, _st in _starters.items():
        _Yn = ode.midpoint_rule(_f, (0, 6), 0.0, _dt, starter=_st)[1]
        _end[_name] = abs(_Yn[-1, 0] - _exact[-1])
    _rest_tex = str(_Fraction(_rest).limit_denominator(1000))
    _exact_worse = (
        " The exact start is worse than Heun's." if _end["exact"] > _end["Heun"] else ""
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Parasitic root for $\delta t = {_dt}$:
    $\mu_2 = \lambda\delta t - \sqrt{{1 + (\lambda\delta t)^2}} = {_mu:.4f}$,
    so this error mode is multiplied by ${abs(_mu):.4f}$ per step and flips
    sign each time. That is a growth rate of
    $\ln\lvert\mu_2\rvert / \delta t = {np.log(abs(_mu)) / _dt:.3f}$ per unit of
    time; the slope of the measured error for $t \ge 3$ is {_growth:.3f}.
    The starter ({mid_starter.value}) errs by
    {abs(_Ym[1, 0] - _exact[1]):.1e} in $y_1$ and gives the parasitic mode
    the amplitude {_amplitude(_Ym):.1e}.

    **What to notice:** the midpoint error grows like
    $e^{{{-mid_lam:g}t}}$ (a little slower for the largest steps) for **every**
    step size and every starter, even the exact one. The amplitude of the
    parasitic mode is fixed by how far $y_1$ lies from $\mu_1 y_0$, the value
    the decaying root $\mu_1 = z + \sqrt{{1 + z^2}}$, $z = \lambda\,\delta t$,
    alone would give (both measured from the rest point $y = {_rest_tex}$),
    not by its distance to the exact $y(\delta t)$. Heun's factor
    $1 + z + \tfrac12 z^2$ matches $\mu_1$
    up to $O(z^4)$, the exact $e^{{z}}$ only up to $O(z^3)$ and Euler's
    $1 + z$ up to $O(z^2)$. At this step the error at $t = 6$ is
    {_end["Heun"]:.1e} with the Heun starter, {_end["exact"]:.1e} with the
    exact $y_1$ and {_end["explicit Euler"]:.1e} with explicit
    Euler.{_exact_worse} A smaller $\delta t$ shrinks the amplitude, so the
    oscillation shows up later, but it always comes. Adams–Bashforth 2 has the same
    order and the same cost per step, and its error stays at the
    $O(\delta t^2)$ level and dies out with the transient. The order
    measures consistency; it says nothing about whether errors are damped
    or amplified at a fixed step.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    stiff_lam = mo.ui.slider(
        steps=[50, 100, 200, 500, 1000],
        value=1000,
        label="decay rate γ",
        show_value=True,
    )
    stiff_q = mo.ui.slider(0.2, 3.0, step=0.1, value=2.1, label="γ·δt", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 A stiff problem: explicit vs. implicit Euler

    $y' = -\gamma\,(y - \cos t)$, $y(0) = 1$ on $[0, 2]$, with a decay rate
    $\gamma > 0$ (the eigenvalue of the test equation is $\lambda = -\gamma$).
    The solution starts on the slow curve and stays there: it is almost
    exactly $\cos t$, a harmless function that a few dozen steps would
    resolve. But every deviation from it is pulled back at rate $\gamma$,
    and that fast component is what explicit methods have to keep stable.
    Choose $\gamma$ and the step via the product $\gamma\,\delta t$;
    explicit Euler's limit is $\gamma\,\delta t = 2$.
    """),
            mo.hstack([stiff_lam, stiff_q], justify="start", gap=2),
        ]
    )
    return stiff_lam, stiff_q


@app.cell(hide_code=True)
def _(STEPS, mo, np, ode, plt, stiff_lam, stiff_q, viz):
    _lam, _T = float(stiff_lam.value), 2.0
    _n = max(1, round(_lam * _T / stiff_q.value))
    _dt = _T / _n
    stiff_z = -_lam * _dt  # z = lambda dt = -gamma dt of this setting, used in 4.6

    def _f(t, y):
        return -_lam * (y - np.cos(t))

    def _g(t):
        return _lam * np.cos(t)

    def _exact(t):
        a = _lam**2 / (1 + _lam**2)
        return a * np.cos(t) + a / _lam * np.sin(t) + (1 - a) * np.exp(-_lam * t)

    _t, _Ye = ode.integrate(STEPS["Euler"], _f, (0, _T), 1.0, _dt)
    _, _Yi = ode.implicit_euler(-_lam, (0, _T), 1.0, _dt, g=_g)
    _tt = np.linspace(0, _T, 800)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    _ax1.plot(_tt, _exact(_tt), color=viz.COLORS["reference"], linewidth=3)
    _ax1.plot(_t, np.clip(_Ye[:, 0], -10, 10), color=viz.COLORS["euler"], linewidth=1.2)
    _ax1.plot(_t, _Yi[:, 0], color=viz.COLORS["implicit_euler"], linewidth=1.8)
    _ax1.set(xlabel="t", ylabel="y", ylim=(-1.5, 1.5), title="solution")

    _ax2.semilogy(
        _t,
        np.maximum(np.abs(_Ye[:, 0] - _exact(_t)), 1e-16),
        color=viz.COLORS["euler"],
        linewidth=1.2,
        label="explicit Euler",
    )
    _ax2.semilogy(
        _t,
        np.maximum(np.abs(_Yi[:, 0] - _exact(_t)), 1e-16),
        color=viz.COLORS["implicit_euler"],
        linewidth=1.8,
        label="implicit Euler",
    )
    _ax2.plot([], [], color=viz.COLORS["reference"], linewidth=3, label="exact")
    _ax2.set(xlabel="t", ylabel="abs. error", ylim=(1e-12, 1e2), title="error")
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.suptitle(
        f"γ = {_lam:g}, δt = {_dt:.2e}, γ·δt = {-stiff_z:.2f}, {_n} steps",
        fontsize=11,
    )
    _fig.tight_layout()

    _peak = np.abs(_Ye).max()
    _err_end = abs(_Ye[-1, 0] - _exact(_T))
    _verdict = (
        f"Explicit Euler is **unstable**: its error has grown to {_err_end:.1e} "
        f"at $t = {_T:g}$ (largest $|y|$: {_peak:.1e})."
        if abs(1 + stiff_z) > 1 + 1e-12
        else f"Explicit Euler is stable (max $|y|$ = {_peak:.2f})."
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    {_verdict} The amplification per step is
    $|1 - \gamma\delta t| = {abs(1 + stiff_z):.2f}$ for explicit Euler and
    $1/(1 + \gamma\delta t) = {1 / (1 - stiff_z):.2f}$ for implicit Euler.

    **What to notice:** above $\gamma\,\delta t = 2$ explicit Euler looks
    perfect at first. Its tiny local errors (and even rounding errors) are
    multiplied by $-(\gamma\,\delta t - 1)$ in every step, so the error
    grows exponentially with alternating sign (a straight line on the right);
    with enough steps the solution leaves the plot. Below the limit the same errors are
    damped. The interesting curve $\cos t$ would be resolved well with a few
    dozen steps, yet explicit Euler needs more than
    $\gamma T / 2 = {_lam * _T / 2:.0f}$ of them just to stay stable.
    Implicit Euler follows the curve for every slider setting (and would at
    $\gamma\,\delta t = 1000$ too), at the price of solving one linear
    system per step.
    """),
        ]
    )
    return (stiff_z,)


@app.cell(hide_code=True)
def _(TABLEAUS, mo, np, ode, plt, stiff_z, viz):
    _x = np.linspace(-5, 2.5, 450)
    _y = np.linspace(-3.5, 3.5, 420)
    _Z = _x[None, :] + 1j * _y[:, None]

    _fig, _ax = plt.subplots(figsize=(7, 5))
    for _name, _key in (("RK4", "rk4"), ("Heun", "heun"), ("Euler", "euler")):
        _absR = np.abs(ode.stability_function(TABLEAUS[_name], _Z))
        viz.stability_region(_ax, _x, _y, _absR, viz.COLORS[_key], _name)
    viz.stability_region(
        _ax,
        _x,
        _y,
        np.abs(ode.stability_function(ode.IMPLICIT_EULER, _Z)),
        viz.COLORS["implicit_euler"],
        "implicit Euler (stable outside)",
        fill=False,
        linestyle="--",
    )
    _ax.axhline(0, color=viz.GRAY, linewidth=0.8)
    _ax.axvline(0, color=viz.GRAY, linewidth=0.8)
    _zx = max(stiff_z, -4.9)
    _ax.plot([_zx], [0], "X", color=viz.TEXT, markersize=10, zorder=6)
    _ax.annotate(
        f"z = λδt = −γδt = {stiff_z:.2f}"
        + (" (off the plot)" if stiff_z < -4.9 else ""),
        (_zx, 0),
        xytext=(-4.9, -3.2),
        fontsize=9,
        color=viz.TEXT,
        arrowprops={"arrowstyle": "->", "color": viz.TEXT, "linewidth": 1},
    )
    _ax.set(
        xlabel="Re z",
        ylabel="Im z",
        aspect="equal",
        title="stability regions |R(z)| ≤ 1",
    )
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.6 Stability regions

    Where in the complex plane $|R(z)| \le 1$, computed directly from each
    tableau with `ode.stability_function`. A method is stable for
    $y' = \lambda y$ exactly when $z = \lambda\,\delta t$ lies inside its
    region. The cross is $z = \lambda\,\delta t = -\gamma\,\delta t$ of the
    stiff experiment above (decay rate $\gamma$, eigenvalue
    $\lambda = -\gamma$); move its sliders and watch it leave Euler's disc.
    """),
            mo.hstack(
                [
                    _fig,
                    mo.md(r"""
    **What to notice:** every explicit method has a **bounded** region:
    its $R$ is a polynomial, and polynomials grow. More stages buy a larger
    region (Euler and Heun reach $-2$ on the real axis, RK4 about $-2.79$),
    but only by a constant factor, never enough for a decay rate
    $\gamma = 10^6$ (eigenvalue $\lambda = -10^6$) at a step that
    resolves only the slow part.

    Implicit Euler's region is everything outside the dashed circle,
    including the whole left half plane (A-stable). RK4's region also
    covers a piece of the imaginary axis, which is why it handles
    oscillations (experiment 4.8) far better than Euler, whose disc
    touches the axis only at 0.
    """),
                ],
                widths=[1.3, 1],
                align="center",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(TABLEAUS, mo, np, ode):
    # one step's factor far out on the negative real axis, against e^z
    _zf = -10.0
    _far = {
        _name: float(ode.stability_function(TABLEAUS[_name], _zf).real)
        for _name in ("Euler", "Heun", "RK4")
    }
    _far_imp = float(ode.stability_function(ode.IMPLICIT_EULER, _zf).real)
    mo.accordion(
        {
            "Polynomials against rational functions": mo.md(rf"""
    The exact solution of $y' = \lambda y$ is multiplied by $e^{{z}}$ per
    step, and $e^{{z}} \to 0$ as $z \to -\infty$. An explicit Runge–Kutta
    method only adds and multiplies, so its $R(z)$ is a polynomial, and no
    polynomial except a constant stays bounded there. Implicit Euler
    divides: $R(z) = 1/(1 - z)$ is a rational function and falls to 0 just
    like $e^{{z}}$.

    At $z = {_zf:g}$ the exact factor is {np.exp(_zf):.1e}. Euler gives
    {_far["Euler"]:g}, Heun {_far["Heun"]:g}, RK4 {_far["RK4"]:g}, and implicit
    Euler {_far_imp:.3f}. A larger polynomial region only moves the edge;
    an unbounded region needs a rational $R$, so every method that stays
    stable for all stiff steps is implicit.
    """)
        }
    )
    return


@app.cell
def _(mo):
    nl_dt = mo.ui.slider(
        steps=[0.05, 0.1, 0.2, 0.25, 0.4, 0.5],
        value=0.25,
        label="step δt",
        show_value=True,
    )
    nl_y0 = mo.ui.slider(
        steps=[1.0, 2.0, 3.0, 4.0], value=3.0, label="y₀", show_value=True
    )
    mo.md(r"""
    ### 4.7 Implicit Euler on a nonlinear problem

    $y' = -y^3$ on $[0, 2]$, exact solution $y = y_0 / \sqrt{1 + 2 y_0^2 t}$
    (separate the variables). The equation is stiff at the start, where
    $\partial f / \partial y = -3y^2$ is large, and gentle later. Implicit
    Euler has to solve $z + \delta t\, z^3 = y_k$ for $z = y_{k+1}$ in every
    step; `ode.implicit_euler_newton` does it with Newton's method from
    Chapter 6, started at $y_k$.
    """)
    return nl_dt, nl_y0


@app.cell(hide_code=True)
def _(STEPS, mo, nl_dt, nl_y0, np, ode, plt, viz):
    from numprog.part1.ch06_iterative_methods.roots import (
        newton_system as _newton_system,
    )

    def _f(t, y):
        return -(y**3)

    def _jac(t, y):
        return np.array([[-3 * y[0] ** 2]])

    _dt, _y0, _T = float(nl_dt.value), float(nl_y0.value), 2.0

    def _exact(t):
        return _y0 / np.sqrt(1 + 2 * _y0**2 * t)

    _t, _Yi = ode.implicit_euler_newton(_f, (0, _T), _y0, _dt, jac=_jac)
    with np.errstate(all="ignore"):
        _, _Ye = ode.integrate(STEPS["Euler"], _f, (0, _T), _y0, _dt)

    # the first and the last implicit step once more, to count Newton iterations
    def _newton_count(y_old, t_new):
        _res = _newton_system(
            lambda z: z - y_old - _dt * _f(t_new, z),
            lambda z: np.eye(1) - _dt * _jac(t_new, z),
            np.array([y_old]),
            tol=1e-10,
        )
        return len(_res.iterates) - 1

    _iters = _newton_count(_y0, _t[1])
    _iters_last = _newton_count(float(_Yi[-2, 0]), _t[-1])
    _last_note = " (fewer)" if _iters_last < _iters else " (no fewer here)"
    _z0 = _dt * 3 * _y0**2  # dt |df/dy| at the start
    if _z0 < 2:
        _bound = "Here both conditions hold."
    elif _z0 <= 3:
        _bound = (
            "Here only the linearised bound is broken: a warning, not yet a sign flip."
        )
    else:
        _bound = "Here both are broken."

    _fig, _ax = plt.subplots(figsize=(7, 3.8))
    _tt = np.linspace(0, _T, 400)
    _ax.plot(
        _tt, _exact(_tt), color=viz.COLORS["reference"], linewidth=3, label="exact"
    )
    # the line stops at the first value beyond the frame, drawn far outside
    # it (never on its edge), so the line visibly leaves the plot
    _ye = _Ye[:, 0]
    _inside = np.isfinite(_ye) & (np.abs(_ye) <= 5)
    _shown = np.clip(_ye, -100, 100)
    if not _inside.all():
        _shown[int(np.argmin(_inside)) + 1 :] = np.nan
    _ax.plot(
        _t,
        _shown,
        "o-",
        color=viz.COLORS["euler"],
        markersize=4,
        linewidth=1.2,
        label="explicit Euler",
    )
    if not _inside.all():
        _j = int(np.argmin(_inside))  # first value outside the frame
        _then = (
            ", then overflow"
            if not np.all(np.isfinite(_ye))
            else f", |y| up to {np.abs(_ye).max():.0e}"
        )
        _ax.annotate(
            f"Euler leaves the plot: next value {_ye[_j]:.3g}{_then}",
            (_t[_j - 1], _ye[_j - 1]),
            xytext=(12, -14 if _ye[_j] > 0 else 14),
            textcoords="offset points",
            fontsize=8,
            color=viz.COLORS["euler"],
            va="center",
        )
    _ax.plot(
        _t,
        _Yi[:, 0],
        "v-",
        color=viz.COLORS["implicit_euler"],
        markersize=5,
        linewidth=1.8,
        label="implicit Euler (Newton)",
    )
    _ax.set(xlabel="t", ylabel="y", ylim=(-5.2, 5.2), title=f"y' = −y³, δt = {_dt}")
    _ax.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    _e_imp = float(np.abs(_Yi[:, 0] - _exact(_t)).max())
    with np.errstate(all="ignore"):
        _flips = int(np.sum(_ye[:-1] * _ye[1:] < 0))  # sign changes
        _e_expl = float(np.abs(_ye - _exact(_t)).max())
    if not _inside.all():
        _expl = (
            f"Explicit Euler overshoots: its first step lands at {_ye[1]:.2f},"
            " on the wrong side of 0, and the run blows up."
        )
    elif _flips == 0:
        _expl = f"Explicit Euler stays bounded here (max error {_e_expl:.1e})."
    elif _flips == len(_ye) - 1:
        _expl = (
            f"Explicit Euler overshoots to {_ye[1]:.2f} in its first step and"
            " then flips sign in every step, between"
            f" {_ye.min():.2f} and {_ye.max():.2f}: it never settles"
            f" (max error {_e_expl:.1e})."
        )
    else:
        _expl = (
            f"Explicit Euler overshoots to {_ye[1]:.2f} in its first step, on the"
            f" wrong side of 0; after {_flips} sign"
            f" change{'s' if _flips > 1 else ''} it decays towards 0"
            f"{' from below' if _ye[-1] < 0 else ''} (max error {_e_expl:.1e})."
        )
    viz.experiment(
        [nl_dt, nl_y0],
        _fig,
        mo.md(rf"""
    At the start $\delta t\,\lvert\partial f/\partial y\rvert = {_z0:.2f}$;
    the linearised bound asks for less than 2, and the first Euler step
    $y_0(1 - \delta t\, y_0^2)$ on the cubic itself changes sign once this
    number exceeds 3. {_bound} {_expl}
    Implicit Euler decays monotonically for every step, with a maximum
    error of {_e_imp:.1e}
    (first order). Its price is the nonlinear equation per step: Newton
    needed {_iters} iterations in the first step, each one evaluation of
    $f$ and of the Jacobian plus a linear solve. The last step starts
    closer to its solution and needed {_iters_last}{_last_note}.
    """),
        readout=("Newton iterations, step 1", str(_iters)),
    )
    return


@app.cell
def _(mo, np):
    pend_dt = mo.ui.slider(
        steps=[0.01, 0.02, 0.05, 0.1, 0.2],
        value=0.05,
        label="step δt",
        show_value=True,
    )
    # exact period at amplitude 2: 2 pi / AGM(1, cos 1)
    _a, _b = 1.0, np.cos(1.0)
    for _ in range(8):
        _a, _b = (_a + _b) / 2, np.sqrt(_a * _b)
    _period = 2 * np.pi / _a
    mo.vstack(
        [
            mo.md(rf"""
    ### 4.8 Pendulum: energy drift in the phase plane

    $\theta'' = -\sin\theta$ as the system
    $(\theta, \omega)' = (\omega, -\sin\theta)$ with $\theta(0) = 2$ (about
    115°), $\omega(0) = 0$, over $t \in [0, 30]$ (about {30 / _period:.1f}
    swings of period {_period:.2f}). The
    exact motion conserves the energy $E = \tfrac12\omega^2 - \cos\theta$,
    so it runs along one closed curve forever.
    """),
            pend_dt,
        ]
    )
    return (pend_dt,)


@app.cell(hide_code=True)
def _(FLOOR, ROLE, STEPS, mo, np, ode, pend_dt, plt, viz):
    def _pendulum(t, y):
        return np.array([y[1], -np.sin(y[0])])

    def _energy(Y):
        return 0.5 * Y[:, 1] ** 2 - np.cos(Y[:, 0])

    _y0 = np.array([2.0, 0.0])
    _E0 = -np.cos(2.0)
    _dt = pend_dt.value
    _runs = {
        _name: ode.integrate(STEPS[_name], _pendulum, (0, 30), _y0, _dt)
        for _name in ("Euler", "Heun", "RK4")
    }

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    _th = np.linspace(-2, 2, 400)
    _om = np.sqrt(np.maximum(2 * (_E0 + np.cos(_th)), 0))
    _ax1.plot(
        np.r_[_th, _th[::-1]],
        np.r_[_om, -_om[::-1]],
        color=viz.COLORS["reference"],
        linewidth=3,
        label="exact orbit",
    )
    _drift = {}
    # Heun lies almost on the RK4 orbit: draw it dashed on top
    _style = {
        "Euler": {"linewidth": 1, "zorder": 2},
        "Heun": {"linewidth": 1.2, "linestyle": "--", "zorder": 4},
        "RK4": {"linewidth": 1.8, "zorder": 3},
    }
    for _name, (_t, _Y) in _runs.items():
        _c = viz.COLORS[ROLE[_name]]
        _ax1.plot(_Y[:, 0], _Y[:, 1], color=_c, label=_name, **_style[_name])
        _err = np.maximum(np.abs(_energy(_Y) - _E0) / abs(_E0), FLOOR)
        _ax2.semilogy(_t, _err, color=_c, linewidth=1.5, label=_name)
        _drift[_name] = _err[-1]
    _ax1.set(
        xlabel="angle θ",
        ylabel="angular velocity ω",
        xlim=(-6, 6),
        ylim=(-4, 4),
        title=f"phase plane, δt = {_dt}",
    )
    _ax1.legend(fontsize=8, loc="upper right")
    _ax2.set(
        xlabel="t",
        ylabel="relative energy error",
        ylim=(1e-14, 1e2),
        title="energy drift",
    )
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    # explicit Euler: energy E = 1 is the pendulum standing upside down
    _te, _Yeu = _runs["Euler"]
    _Eeu = _energy(_Yeu)
    if np.any(_Eeu > 1):
        _top = (
            f"at this step it has enough to go over the top by"
            f" $t \\approx {_te[np.argmax(_Eeu > 1)]:.1f}$ ($E > 1$) and then"
            " rotates, which the real pendulum never does"
        )
    else:
        _top = (
            f"at this step it stays below the top within $t = 30$ (largest"
            f" $E = {_Eeu.max():.2f}$, the top is $E = 1$), but it keeps"
            " gaining: a smaller step only delays the moment it goes over the"
            " top and rotates, which the real pendulum never does"
        )

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Relative energy error at $t = 30$: Euler {_drift["Euler"]:.1e}, Heun
    {_drift["Heun"]:.1e}, RK4 {_drift["RK4"]:.1e}.

    **What to notice:** explicit Euler spirals **outwards**: it gains energy
    in every swing, and {_top}. Its stability function satisfies
    $|R(z)| = |1 + z| > 1$ at every point $z \ne 0$ of the imaginary axis,
    so every oscillation is amplified a little in each step. RK4 stays on
    the exact orbit to plotting accuracy, with a
    tiny, slow energy loss. None of these methods keeps the energy error
    bounded: it drifts further in every swing. Methods that do belong to a
    different family, symplectic methods such as Störmer–Verlet, whose
    energy error oscillates but does not grow (see the bonus notebook
    below).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mid_lam, mo):
    mo.md(rf"""
    ## 5. Three takeaways

    1. **The order is a slope, and a tableau is all a Runge–Kutta method
       is.** Euler, Heun and RK4 follow $\delta t^1$, $\delta t^2$ and
       $\delta t^4$ from one shared, tested loop; a new method is a new
       tableau.
    2. **Convergence is not enough.** The two-step midpoint rule has order 2
       and converges for $\delta t \to 0$, yet on $y' = {mid_lam:g}y + 2$ its error
       grows like $e^{{{-mid_lam:g}t}}$ at every fixed step size, because a
       parasitic root amplifies all errors. A method must also be stable at
       the step size you actually use; the midpoint rule is convergent but
       only weakly stable, and the failure is called *weak instability*.
    3. **For stiff problems stability, not accuracy, sets the step.**
       Explicit methods have bounded stability regions and need
       $\delta t \lesssim 2/|\lambda|$; implicit Euler is stable for every
       step and pays with one linear solve per step.
    """)
    return


@app.cell(hide_code=True)
def _(TABLEAUS, mo, np, ode, orders):
    # left end of the stability interval on the negative real axis, read off
    # a grid: the smallest z with every factor |mu| <= 1 on [z, 0]
    _zs = np.linspace(-6.0, 0.0, 1201)

    def _left_end(largest):
        _ok = np.array([largest(_z) <= 1 + 1e-9 for _z in _zs])
        _bad = np.flatnonzero(~_ok)
        return _zs[_bad[-1] + 1] if len(_bad) else -np.inf

    def _rk(name):
        return lambda z: abs(ode.stability_function(TABLEAUS[name], z))

    def _ab(k):
        # roots of mu^k - mu^(k-1) - z sum_j beta_j mu^(k-1-j)
        _beta = ode.adams_bashforth_coefficients(k)

        def _largest(z):
            _poly = np.zeros(k + 1)
            _poly[0], _poly[1] = 1.0, -1.0
            _poly[1:] -= z * _beta
            return np.abs(np.roots(_poly)).max()

        return _largest

    def _mid(z):
        return np.abs(np.roots([1.0, -2 * z, -1.0])).max()

    def _tab(name, key, note):
        # order and evaluations per step straight from the tableau
        _t = TABLEAUS[name]
        return (_t.name, key, _t.order, _t.stages, _rk(name), note)

    # an Adams-Bashforth k-step method has order k (its interpolant has
    # degree k - 1), the midpoint rule order 2 (central quotient)
    _rows = [
        _tab("Euler", "euler", "simplest; many steps"),
        _tab("Heun", "heun", "trapezoid + Euler predictor"),
        _tab("RK4", "rk4", "best one-step method per f once accuracy matters (4.2)"),
        ("Adams–Bashforth 2", "ab2", 2, 1, _ab(2), "needs a starter value"),
        ("Adams–Bashforth 4", "ab4", 4, 1, _ab(4), "high order, small region"),
        ("midpoint rule", "midpoint", 2, 1, _mid, "parasitic root; fit bent (4.1)"),
        (
            ode.IMPLICIT_EULER.name,
            "implicit_euler",
            ode.IMPLICIT_EULER.order,
            None,
            None,
            "A-stable; a solve per step",
        ),
    ]
    _lines = []
    for _name, _key, _p, _evals, _largest, _note in _rows:
        if _largest is None:
            _edge, _cost = "whole half line", "1 + a solve"
        else:
            _left = _left_end(_largest)
            _edge = "only z = 0" if _left > -1e-3 else f"[{_left:.2f}, 0]"
            _cost = str(_evals)
        _lines.append(
            f"| {_name} | {_p} | {orders[_key]:.2f} | {_cost} | {_edge} | {_note} |"
        )
    _table = "\n    ".join(_lines)
    mo.accordion(
        {
            "All methods of the chapter at a glance": mo.md(rf"""
    The order $p$ in theory and as measured in experiment 4.1, the
    evaluations of $f$ per step, and the real stability interval: the
    $z = \lambda\,\delta t \le 0$ for which no factor of the method has
    modulus above 1 (read off a grid).

    | method | $p$ | measured | $f$ per step | stable for real $z$ in | remark |
    |---|---|---|---|---|---|
    {_table}

    Higher order pays per digit (4.2); multistep methods get it for one
    evaluation per step but shrink the region; only implicit methods keep
    the whole negative axis, which is what stiff problems need.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Chapter 1, floating point.** Euler replaces $y'$ by the forward
      difference quotient whose truncation and rounding errors Chapter 1
      measures.
    - **Chapter 2, interpolation.** Adams–Bashforth integrates the
      interpolation polynomial through old slopes; more steps mean a higher
      degree and a higher order (`adams_bashforth_coefficients` integrates
      the Lagrange basis with the Gauss rule of Chapter 3).
    - **Chapter 3, quadrature.** For $y' = f(t)$ a Runge–Kutta step is a
      quadrature rule: Euler is the left rectangle rule, Heun the trapezoid
      rule, RK4 Simpson's rule (Kepler's barrel rule). The test "RK4 is
      exact for cubic $f(t)$" checks exactly that.
    - **Chapter 4, direct solvers.** Implicit Euler solves
      $(I - \delta t A)\,y_{k+1} = r_k$ in every step with the same matrix,
      so the matrix only has to be factored once.
    - **Chapter 6, nonlinear equations.** For a nonlinear $f$ the implicit
      step is a nonlinear system, solved by Newton's method (4.7).
    - **Chapter 7, eigenvalues.** For $y' = Ay$ the eigenvalues of $A$ (of
      the Jacobian for nonlinear $f$) play the role of $\lambda$ in the test
      equation: how fast the fastest one decays, compared with the time
      scale of the solution you want to follow, decides how stiff a problem
      is.
    - **[Bonus: Stability, Adaptivity and Long-Time Integration](../05_bonus_odes/).**
      It covers A-stable implicit Runge–Kutta methods of high order,
      adaptive step size with embedded pairs, Störmer–Verlet on the
      pendulum and the Kepler orbit, the stability regions of
      predictor-corrector pairs, and Adams–Bashforth methods of any order.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(5),
        value=exercises.names(5)[0],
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
    typical mistake (Heun's second slope taken at $y_k$, the Adams–Bashforth
    weights swapped, the negative root of an implicit step, ...) gets a
    hint instead of just a cross.
    "Printable worksheet" downloads a PDF with six exercises and a
    separate solution page, ready to print.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([5], count=6, seed=practice_new.value),
        filename="worksheet_chapter_5.pdf",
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
