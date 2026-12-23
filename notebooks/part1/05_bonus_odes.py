import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 5 - Bonus: Stability, Adaptivity and Long-Time Integration",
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
    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()

    # the explicit Runge-Kutta steps of chapter 5, each one only a tableau
    TABLEAUS = {"Euler": ode.EULER, "Heun": ode.HEUN, "RK4": ode.RK4}
    STEPS = {_name: ode.explicit_rk(_tab) for _name, _tab in TABLEAUS.items()}
    ROLE = {"Euler": "euler", "Heun": "heun", "RK4": "rk4"}
    FLOOR = 1e-16
    return FLOOR, ROLE, STEPS, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 5 · Bonus: Stability, Adaptivity and Long-Time Integration

    [Chapter 5](../05_odes/) builds explicit Runge–Kutta methods from their
    tableaux, measures their order and meets stiffness with implicit Euler.
    The methods here go beyond that core: implicit Runge–Kutta
    methods that are A-stable at high order, step sizes chosen by an error
    estimate, symplectic integration for problems that run for
    thousands of steps, predictor-corrector pairs, and Adams–Bashforth
    methods of any order. They reuse the chapter's `ButcherTableau`, its
    `integrate` loop and its test problems.

    *All experiments compute live; move the sliders and the plots update.*
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, ode, plt, viz):
    # three fully implicit tableaux (A, b): Gauss-Legendre with 2 stages and
    # Radau IIA with 2 and 3 stages
    _s3, _s6 = np.sqrt(3.0), np.sqrt(6.0)
    _gauss2 = (
        np.array([[1 / 4, 1 / 4 - _s3 / 6], [1 / 4 + _s3 / 6, 1 / 4]]),
        np.array([1 / 2, 1 / 2]),
    )
    _radau2 = (np.array([[5 / 12, -1 / 12], [3 / 4, 1 / 4]]), np.array([3 / 4, 1 / 4]))
    _w3 = np.array([(16 - _s6) / 36, (16 + _s6) / 36, 1 / 9])
    _radau3 = (
        np.array(
            [
                [(88 - 7 * _s6) / 360, (296 - 169 * _s6) / 1800, (-2 + 3 * _s6) / 225],
                [(296 + 169 * _s6) / 1800, (88 + 7 * _s6) / 360, (-2 - 3 * _s6) / 225],
                _w3,
            ]
        ),
        _w3,
    )

    # wide enough on the right for the closed curve of Radau IIA 3, which
    # reaches Re z = 11.8 and |Im z| = 7.5
    _x = np.linspace(-4, 13, 341)
    _y = np.linspace(-8.5, 8.5, 341)
    _Z = _x[None, :] + 1j * _y[:, None]
    # generic series roles: chapter 5 has no roles for these three methods
    _methods = (
        ("Gauss 2 (order 4)", _gauss2, "gauss_rk"),
        ("Radau IIA 2 (order 3)", _radau2, "radau_2"),
        ("Radau IIA 3 (order 5)", _radau3, "radau_3"),
    )
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.2))
    _ax = _axes[0]
    _reach = {}  # rightmost unstable point on the grid
    for _label, _m, _key in _methods:
        _absR = np.abs(ode.stability_function_full(*_m, _Z))
        viz.stability_region(_ax, _x, _y, _absR, viz.COLORS[_key], _label, fill=False)
        _reach[_label] = float(np.broadcast_to(_x, _Z.shape)[_absR > 1].max())
    _ax.axhline(0, color=viz.GRAY, linewidth=0.8)
    _ax.axvline(0, color=viz.GRAY, linewidth=0.8)
    _ax.set(
        xlabel="Re z",
        ylabel="Im z",
        aspect="equal",
        title="|R(z)| = 1: boundary of the stability region",
    )
    _ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    _ax = _axes[1]
    _neg = -np.logspace(-1, 6, 300)
    _far = {}
    for _label, _m, _key in _methods:
        _R = np.abs(ode.stability_function_full(*_m, _neg))
        _far[_label] = _R[-1]
        _ax.loglog(-_neg, np.maximum(_R, 1e-16), color=viz.COLORS[_key], label=_label)
    _ax.loglog(
        -_neg,
        1 / (1 - _neg),
        "--",
        color=viz.COLORS["implicit_euler"],
        label="implicit Euler 1/(1−z)",
    )
    _ax.set(
        xlabel="−z on the negative real axis",
        ylabel="|R(z)|",
        title="damping of stiff components",
        ylim=(1e-7, 2),
    )
    _ax.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ## 1. A-stable methods of high order

    Implicit Euler is A-stable but only of order 1. Fully implicit
    Runge–Kutta methods, where every stage depends on every other, reach
    order $2s$ (Gauss–Legendre) or $2s - 1$ (Radau IIA) with $s$ stages and
    stay A-stable. Their stability function is rational,
    $R(z) = \det(I - zA + z\,\mathbf 1 b^\top) / \det(I - zA)$,
    computed by `ode.stability_function_full` straight from the tableau.
    Solving with these methods (Newton on the stage equations) is part of
    the follow-up project,
    [Numerics Simulator](https://lukapiljic.github.io/numerics-simulator/);
    here we only look at $R$.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** none of the three curves enters the left half
    plane, so the whole left half plane is stable: A-stability at order 3,
    4 and 5. The Radau IIA methods are unstable only inside their closed
    curves, which end at $\\operatorname{{Re}} z \\approx$
    {_reach["Radau IIA 2 (order 3)"]:.1f} and
    {_reach["Radau IIA 3 (order 5)"]:.1f}; for Gauss 2 the curve is the
    imaginary axis itself
    ($|R(iy)| = 1$ exactly, no damping of oscillations) and the whole right
    half plane is unstable. On the right the plot shows the difference that
    matters for stiff problems: for $z \\to -\\infty$ Gauss keeps
    $|R| \\to$ {_far["Gauss 2 (order 4)"]:.3f}, so a very stiff component
    is hardly damped at all, while both Radau IIA methods go to
    zero (L-stable, $|R(-10^6)| \\approx$
    {_far["Radau IIA 2 (order 3)"]:.0e}). That is why stiff solvers such as
    RADAU5 are built on Radau IIA, not on Gauss.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    adapt_tol = mo.ui.slider(
        steps=[1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10],
        value=1e-5,
        label="tolerance rtol",
        show_value=True,
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Adaptive step size: let the error estimate choose δt

    A fixed step has to be small enough for the hardest part of the solution
    and is wasted everywhere else. An **embedded pair** computes two
    solutions of orders $p$ and $p - 1$ from the *same* stages $T_i$; only the
    weights differ ($b$ and $\hat b$, one more row in the tableau). Their
    difference

    $$\text{est} = \delta t \sum_i (b_i - \hat b_i)\,T_i \approx C\,\delta t^{p}$$

    estimates the local error at the cost of one extra stage. If it is
    below the tolerance the
    step is accepted, otherwise repeated; either way the next step is
    $\delta t_\text{new} = 0.9\,\delta t\,\text{err}^{-1/p}$
    (clamped to a factor between 0.2 and 5).

    Test problem: $y' = 50 / (1 + 2500 (t - 5)^2)$ with the solution
    $y = \arctan(50 (t - 5))$, flat except for a sharp front at $t = 5$.
    Methods: Bogacki–Shampine 3(2) and Dormand–Prince 5(4), the pair
    behind MATLAB's `ode45` and SciPy's `RK45`. Both are just
    `ButcherTableau` objects with the extra weights.

    All runs use `max_step = 1`. Without it, Dormand–Prince at rtol = 1e-3
    starts on the flat part with one step of length 10, none of its stages
    lands near $t = 5$, both solutions agree, and the step is accepted with
    an error of 3. An error estimate only sees what the stages sample.
    """),
            adapt_tol,
        ]
    )
    return (adapt_tol,)


@app.cell(hide_code=True)
def _(np, ode):
    def adapt_rhs(t, y):
        return 50.0 / (1.0 + 2500.0 * (t - 5.0) ** 2)

    def adapt_exact(t):
        return np.arctan(50.0 * (np.asarray(t) - 5.0))

    adapt_y0 = adapt_exact(0.0)
    adapt_pairs = {"BS3(2)": ode.BOGACKI_SHAMPINE, "DP5(4)": ode.DORMAND_PRINCE}

    # work-precision data, computed once: f evaluations vs. max error
    adapt_work = {}
    for _name, _tab in adapt_pairs.items():
        _pts = []
        for _rtol in np.logspace(-3, -11, 9):
            _sol = ode.adaptive_rk(
                _tab, adapt_rhs, (0, 10), adapt_y0, rtol=_rtol, atol=1e-13, max_step=1.0
            )
            _err = np.max(np.abs(_sol.Y[:, 0] - adapt_exact(_sol.t)))
            _pts.append((_sol.n_evals, _err))
        adapt_work[_name] = np.array(_pts)
    _rk4 = ode.explicit_rk(ode.RK4)
    _pts = []
    for _n in (50, 100, 200, 400, 800, 1600, 3200, 6400):
        _t, _Y = ode.integrate(_rk4, adapt_rhs, (0, 10), adapt_y0, 10 / _n)
        _pts.append((4 * _n, np.max(np.abs(_Y[:, 0] - adapt_exact(_t)))))
    adapt_work["RK4, fixed δt"] = np.array(_pts)
    return adapt_exact, adapt_pairs, adapt_rhs, adapt_work, adapt_y0


@app.cell(hide_code=True)
def _(
    FLOOR,
    adapt_exact,
    adapt_pairs,
    adapt_rhs,
    adapt_tol,
    adapt_work,
    adapt_y0,
    mo,
    np,
    ode,
    plt,
    viz,
):
    _colors = {
        "BS3(2)": viz.COLORS["bs3"],
        "DP5(4)": viz.COLORS["dp5"],
        "RK4, fixed δt": viz.COLORS["rk4"],
    }
    _rtol = adapt_tol.value
    _sols = {
        _name: ode.adaptive_rk(
            _tab, adapt_rhs, (0, 10), adapt_y0, rtol=_rtol, atol=1e-13, max_step=1.0
        )
        for _name, _tab in adapt_pairs.items()
    }

    _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.9))
    _tt = np.linspace(0, 10, 1000)
    _axes[0].plot(
        _tt,
        adapt_exact(_tt),
        color=viz.COLORS["reference"],
        linewidth=3,
        label="exact",
    )
    _bs = _sols["BS3(2)"]
    _axes[0].plot(
        _bs.t,
        _bs.Y[:, 0],
        "o",
        color=_colors["BS3(2)"],
        markersize=3,
        label=f"BS3(2): {_bs.n_accepted} steps",
    )
    _axes[0].set(xlabel="t", ylabel="y", title="accepted steps cluster at the front")
    _axes[0].legend(fontsize=8, loc="upper left")

    for _name, _sol in _sols.items():
        _axes[1].semilogy(
            _sol.t[:-1],
            np.diff(_sol.t),
            ".-",
            color=_colors[_name],
            linewidth=1,
            markersize=3,
            label=_name,
        )
    _axes[1].set(xlabel="t", ylabel="δt", title="step size chosen by the controller")
    _axes[1].legend(fontsize=8)

    for _name, _pts in adapt_work.items():
        _axes[2].loglog(
            _pts[:, 0],
            np.maximum(_pts[:, 1], FLOOR),
            "o-",
            color=_colors[_name],
            markersize=4,
            label=_name,
        )
    for _name, _sol in _sols.items():
        _e = np.max(np.abs(_sol.Y[:, 0] - adapt_exact(_sol.t)))
        _axes[2].plot(
            [_sol.n_evals],
            [max(_e, FLOOR)],
            "o",
            color=_colors[_name],
            markersize=10,
            markeredgecolor=viz.SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
    _axes[2].plot(
        [],
        [],
        "o",
        color=viz.COLORS["guide"],
        markersize=10,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        label=f"rtol = {_rtol:.0e} (slider)",
    )
    _axes[2].set(
        xlabel="evaluations of f", ylabel="max error", title="work vs. precision"
    )
    _axes[2].legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    _dp = _sols["DP5(4)"]
    _ratio = np.diff(_bs.t).max() / np.diff(_bs.t).min()

    # evaluations of f per attempted DP5 step, and whether its last stage is
    # the next step's first (last row of A equal to b, c = 1: "FSAL")
    _tab = adapt_pairs["DP5(4)"]
    _per = round(_dp.n_evals / (_dp.n_accepted + _dp.n_rejected))
    _fsal = bool(np.allclose(_tab.A[-1], _tab.b) and _tab.c[-1] == 1)
    if _fsal and _per == _tab.stages:
        _cost = (
            f"DP5 costs {_per} evaluations per step here ({_per - 1} in `ode45`"
            " and `RK45`, which reuse the last stage as the next step's first)"
        )
    else:
        _cost = f"DP5 costs {_per} evaluations per step"

    # fixed-step RK4 at the error of each adaptive run: interpolate its
    # best-so-far error curve (log-log) where the error ranges overlap
    _w4 = adapt_work["RK4, fixed δt"]
    _best4 = np.minimum.accumulate(_w4[:, 1])
    _keep4 = np.r_[True, np.diff(_best4) < 0]
    _le4, _lw4 = np.log(_best4[_keep4])[::-1], np.log(_w4[_keep4, 0])[::-1]
    _factors = [
        float(np.exp(np.interp(np.log(_er), _le4, _lw4)) / _ev)
        for _name in adapt_pairs
        for _ev, _er in adapt_work[_name]
        if _le4[0] <= np.log(_er) <= _le4[-1]
    ]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    At rtol = {_rtol:.0e}: BS3(2) takes {_bs.n_accepted} steps
    ({_bs.n_rejected} rejected, {_bs.n_evals} evaluations of $f$),
    DP5(4) {_dp.n_accepted} steps ({_dp.n_rejected} rejected,
    {_dp.n_evals} evaluations). The largest BS3 step is
    {_ratio:.0f}× the smallest.

    **What to notice:** the controller spends its steps where the solution
    changes and takes long strides on the flat parts. In the right panel
    the fixed-step RK4 needs about {min(_factors):.0f} to
    {max(_factors):.0f} times more evaluations for the same error, because
    its step has to resolve the front everywhere. For tight tolerances the
    higher-order pair wins: {_cost}, but its error falls like
    $\delta t^5$. The rejections
    ({_bs.n_rejected} and {_dp.n_rejected} here) happen while the steps run
    into the front: each time the controller has to cut a stride that was
    sized for the flat part.

    The error estimate is not magic: on the stiff problem of chapter 5
    (experiment 4.5) it would report "too large" as soon as $\delta t$
    leaves the stability region,
    so an adaptive *explicit* method just finds the stability limit and
    stays there (a test in `tests/part1/ch05_odes/test_ode.py` checks this).
    Stiffness still needs an implicit method.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    verlet_dt = mo.ui.slider(
        steps=[0.05, 0.1, 0.2, 0.4],
        value=0.1,
        label="Verlet step δt (RK4 uses 4 δt)",
        show_value=True,
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 3. Symplectic integration

    ### 3.1 Störmer–Verlet: an energy error that does not grow

    The pendulum of chapter 5 (experiment 4.8) again, now for
    $t \in [0, 1000]$, about 120 swings. `stormer_verlet` solves
    $q'' = a(q)$ with a half kick, a drift and a half kick:

    $$v_{k+1/2} = v_k + \tfrac{\delta t}{2} a(q_k), \quad
    q_{k+1} = q_k + \delta t\, v_{k+1/2}, \quad
    v_{k+1} = v_{k+1/2} + \tfrac{\delta t}{2} a(q_{k+1}).$$

    It has order 2 only, but it is *symplectic*: for one degree of freedom,
    like the pendulum, its step map preserves area in the phase plane; with
    more degrees of freedom it preserves the symplectic form, which is
    stronger than preserving volume. It is also time reversible. The force $a(q_{k+1})$
    is reused in the next step, so one step costs one force evaluation.
    For a fair race RK4, with four evaluations per step, gets steps of
    $4\,\delta t$: both methods do the same work.
    """),
            verlet_dt,
        ]
    )
    return (verlet_dt,)


@app.cell(hide_code=True)
def _(ROLE, STEPS, mo, np, ode, plt, verlet_dt, viz):
    def _pendulum(t, y):
        return np.array([y[1], -np.sin(y[0])])

    def _energy(Y):
        return 0.5 * Y[:, 1] ** 2 - np.cos(Y[:, 0])

    _dt, _T = verlet_dt.value, 1000.0
    _E0 = -np.cos(2.0)
    _tv, _Yv = ode.stormer_verlet(lambda q: -np.sin(q), (0, _T), 2.0, 0.0, _dt)
    _tr, _Yr = ode.integrate(STEPS["RK4"], _pendulum, (0, _T), [2.0, 0.0], 4 * _dt)
    _runs = {
        "Störmer–Verlet": (_tv, _Yv, viz.COLORS["verlet"]),
        f"RK4, δt = {4 * _dt:g}": (_tr, _Yr, viz.COLORS[ROLE["RK4"]]),
    }

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1, 1.3])
    _th = np.linspace(-2, 2, 400)
    _om = np.sqrt(np.maximum(2 * (_E0 + np.cos(_th)), 0))
    _ax1.plot(
        np.r_[_th, _th[::-1]],
        np.r_[_om, -_om[::-1]],
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.5,
        label="exact orbit",
    )
    _final = {}
    for _name, (_t, _Y, _c) in _runs.items():
        _last = _t > _T - 10  # about the last swing
        _ax1.plot(_Y[_last, 0], _Y[_last, 1], color=_c, linewidth=1.5, label=_name)
        _err = np.maximum(np.abs(_energy(_Y) - _E0) / abs(_E0), 1e-16)
        # largest error in each window of 10 time units: one value per swing
        _win = np.minimum((_t // 10).astype(int), int(_T // 10) - 1)
        _env = np.array([_err[_win == _w].max() for _w in range(int(_T // 10))])
        if _name == "Störmer–Verlet":
            _ax2.semilogy(_t, _err, color=_c, linewidth=0.4, alpha=0.25)
        _ax2.semilogy(
            10 * np.arange(len(_env)) + 5,
            _env,
            color=_c,
            linewidth=2,
            label=f"{_name}, max per 10 time units",
        )
        _final[_name] = (_err[-1], _env[0], _env[-1])
    _ax1.set(
        xlabel="angle θ",
        ylabel="angular velocity ω",
        xlim=(-2.5, 2.5),
        ylim=(-2.5, 2.5),
        title="last swing, t > 990",
    )
    _ax1.legend(fontsize=8, loc="upper right")
    _ax2.set(
        xlabel="t",
        ylabel="relative energy error",
        ylim=(1e-8, 5),
        title="energy error at equal work",
    )
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _v, _r = _final.values()
    _rest = abs(-1 - _E0) / abs(_E0)  # energy error of the pendulum at rest
    # RK4 with half its step on [0, 40]: how much does its drift shrink?
    _t2, _Y2 = ode.integrate(STEPS["RK4"], _pendulum, (0, 40.0), [2.0, 0.0], 2 * _dt)
    _e40 = np.abs(_energy(_Yr[_tr <= 40]) - _E0).max() / abs(_E0)
    _e40_half = np.abs(_energy(_Y2) - _E0).max() / abs(_E0)
    _lead = (
        "RK4 starts out more accurate than Verlet (first numbers above), yet its"
        if _r[1] < _v[1]
        else "At this step RK4 is not even more accurate in the first swing, and its"
    )
    _end = (
        " until the pendulum has lost nearly all its energy"
        f" (relative error {_r[2]:.2f}; hanging at rest would be {_rest:.2f})"
        if _r[2] > 0.9 * _rest
        else ""
    )
    _halve = (
        f"halve the RK4 step and its drift falls by a factor {_e40 / _e40_half:.0f}"
        r" (roughly like $\delta t^5$ here), but it still drifts."
        if _e40 < 0.1
        else "RK4 needs a much smaller step before its drift is even slow."
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Largest relative energy error in the first and in the last 10 time
    units: Störmer–Verlet {_v[1]:.1e} and {_v[2]:.1e}; RK4 {_r[1]:.1e} and
    {_r[2]:.1e}.

    **What to notice:** {_lead} energy error grows{_end}: every
    step removes a little energy, the orbit slowly spirals inwards, and
    after long enough any explicit Runge–Kutta method ends on the wrong
    orbit.

    The Verlet error oscillates with every swing but does
    **not grow**: it is as large at $t = 1000$ as in the first swing. A
    symplectic method conserves a slightly perturbed energy
    $\tilde H = H + O(\delta t^2)$ up to exponentially small terms, over
    times far longer than any run here, provided δt is small enough, so the
    true energy can only wobble around its start value. Halve δt and the
    wobble drops by 4 (order 2); {_halve}
    That is why molecular dynamics and planetary orbits, which run for
    millions of steps, use Verlet and not RK4.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    kepler_e = mo.ui.slider(
        steps=[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9],
        value=0.6,
        label="eccentricity e",
        show_value=True,
    )
    kepler_spp = mo.ui.slider(
        steps=[100, 200, 400, 800],
        value=400,
        label="Verlet steps per orbit (RK4: a quarter)",
        show_value=True,
    )
    mo.md(r"""
    ### 3.2 A planet around a sun: energy drift on the Kepler orbit

    The question of 3.1 again, on the problem symplectic methods were made
    for. A planet of unit mass moves under $q'' = -q/|q|^3$ (units with
    $GM = 1$). `ode_problems.kepler(e)` starts it at the point closest to
    the sun, on an ellipse with semi-major axis 1, eccentricity $e$ and
    period $2\pi$. Two quantities stay constant along the exact orbit: the
    energy $H = \tfrac12|p|^2 - 1/|q| = -\tfrac12$ and the angular momentum
    $L = q_1 p_2 - q_2 p_1 = \sqrt{1 - e^2}$.

    Both methods run for 30 orbits with the same number of force
    evaluations: Störmer–Verlet takes the chosen number of steps per orbit,
    RK4 a quarter of them. The planet is fastest near the sun, at speed
    $\sqrt{(1+e)/(1-e)}$, so a large $e$ asks for small steps there.
    """)
    return kepler_e, kepler_spp


@app.cell(hide_code=True)
def _(ROLE, STEPS, kepler_e, kepler_spp, mo, np, ode, plt, viz):
    from numprog.part1.ch05_odes import ode_problems as _op

    _e, _n = kepler_e.value, kepler_spp.value
    _orbits = 30
    _prob = _op.kepler(_e, periods=_orbits)
    _H, _L = _prob.invariants["energy"], _prob.invariants["angular_momentum"]
    _y0 = _prob.y0
    _T, _dt = _prob.t_span[1], 2 * np.pi / _n
    _tv, _Yv = ode.stormer_verlet(_prob.accel, (0, _T), _y0[:2], _y0[2:], _dt)
    _tr, _Yr = ode.integrate(STEPS["RK4"], _prob.f, (0, _T), _y0, 4 * _dt)
    _H0, _L0 = float(_H(_y0)), float(_L(_y0))
    _runs = {
        "Störmer–Verlet": (_tv, _Yv, viz.COLORS["verlet"]),
        "RK4": (_tr, _Yr, viz.COLORS[ROLE["RK4"]]),
    }

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1, 1.3])
    _E = np.linspace(0, 2 * np.pi, 400)
    _exact = _prob.reference(_E)
    _ax1.plot(
        _exact[:, 0],
        _exact[:, 1],
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.5,
        label="exact orbit",
    )
    _ax1.plot([0], [0], "o", color=viz.COLORS["guide"], markersize=9, label="sun")
    _stats = {}
    _box = {}  # max(|q1|, |q2|) along the last orbit: the square it needs
    _rad = {}  # distance to the sun along the last orbit
    for _name, (_t, _Y, _c) in _runs.items():
        _last = _t >= _T - 2 * np.pi  # the last orbit
        _ax1.plot(_Y[_last, 0], _Y[_last, 1], color=_c, linewidth=1.5, label=_name)
        _box[_name] = np.abs(_Y[_last, :2]).max(axis=1)
        _rad[_name] = np.hypot(_Y[_last, 0], _Y[_last, 1])
        _err = np.maximum(np.abs(_H(_Y) - _H0) / abs(_H0), 1e-16)
        # largest error in each orbit: one value per revolution
        _k = np.minimum((_t // (2 * np.pi)).astype(int), _orbits - 1)
        _env = np.array([_err[_k == _j].max() for _j in range(_orbits)])
        if _name == "Störmer–Verlet":
            _ax2.semilogy(_t / (2 * np.pi), _err, color=_c, linewidth=0.4, alpha=0.25)
        _ax2.semilogy(
            np.arange(_orbits) + 0.5,
            _env,
            "o-",
            color=_c,
            markersize=3,
            linewidth=2,
            label=f"{_name}, max per orbit",
        )
        _stats[_name] = {
            "first": _env[0],
            "last": _env[-1],
            "H_end": float(_H(_Y[-1])),
            "L_err": float(np.abs(_L(_Y) - _L0).max()),
            # first time the planet is unbound (H >= 0), if ever
            "t_free": float(_t[np.argmax(_H(_Y) >= 0)])
            if np.any(_H(_Y) >= 0)
            else None,
        }
    # every rotation of the exact ellipse fits in the square of half-width
    # 1 + e around the sun; widen it for last orbits up to twice that size
    _lim = max(
        [1.1 * (1 + _e)]
        + [1.05 * _b.max() for _b in _box.values() if _b.max() <= 2 * (1 + _e)]
    )
    _ax1.set(
        xlabel="q₁",
        ylabel="q₂",
        xlim=(-_lim, _lim),
        ylim=(-_lim, _lim),
        title=f"last orbit, e = {_e:g}",
    )
    _ax1.set_aspect("equal")
    _ax1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    _ax2.set(
        xlabel="time in orbits",
        ylabel="relative energy error |H − H₀| / |H₀|",
        ylim=(1e-12, 1e2),
        title=f"energy error, {_n} force evaluations per orbit",
    )
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _v, _r = _stats["Störmer–Verlet"], _stats["RK4"]
    if _r["H_end"] >= 0:
        _rk_fate = (
            "RK4 has pumped the energy up to "
            f"$H = {_r['H_end']:.2f} \\ge 0$: the planet is no longer bound "
            "and leaves the sun."
        )
    elif _r["last"] > 0.1:
        _rk_fate = (
            "RK4 ends on a visibly "
            f"{'smaller' if _r['H_end'] < _H0 else 'larger'} ellipse."
        )
    else:
        _rk_fate = (
            f"Its last orbit still looks right, but the error has grown by a factor "
            f"{_r['last'] / _r['first']:.0f} in 30 orbits and keeps growing."
        )
    if _v["t_free"] is not None:
        _when = _v["t_free"] / (2 * np.pi)
        _v_text = (
            f"With this step even Verlet loses the planet: its energy error is"
            f" {_v['first']:.1e} in the first orbit, the energy reaches"
            f" $H \\ge 0$ after {_when:.2g} orbits"
            + (", during the first pass by the sun" if _when < 0.25 else "")
            + f", and the planet leaves for good ($H = {_v['H_end']:.2f}$ at the"
            " end). A bounded energy error only helps once the step resolves"
            " the fast pass."
        )
    else:
        _v_text = (
            f"The Verlet energy error is {_v['first']:.1e} in the first orbit and"
            f" {_v['last']:.1e} in the thirtieth: it wobbles within every"
            " revolution but does not grow."
            + (
                " With so few steps per orbit even this bounded error is too"
                " large to be useful: boundedness is no substitute for"
                " resolving the fast pass."
                if _v["last"] > 0.1
                else ""
            )
        )
    _off = []
    for _name, _b in _box.items():
        if _b.min() > _lim:
            _off.append(
                f"{_name}'s last orbit lies entirely outside the left plot,"
                f" {_rad[_name].min():.3g} to {_rad[_name].max():.3g} from the"
                " sun."
            )
        elif _b.max() > _lim:
            _off.append(f"{_name}'s last orbit leaves the left plot.")
    _off_text = (" " + " ".join(_off)) if _off else ""
    _lost = (
        "with too few steps the drift turns into a lost orbit within the 30"
        " revolutions, here for Verlet as well"
        if _v["t_free"] is not None
        else "with too few steps RK4's drift turns into a lost orbit within the"
        " 30 revolutions"
    )
    viz.experiment(
        [kepler_e, kepler_spp],
        _fig,
        mo.md(rf"""
    {_v_text} The RK4 error goes from {_r["first"]:.1e}
    to {_r["last"]:.1e}. {_rk_fate}{_off_text}

    The angular momentum shows the same
    split: Verlet keeps $L$ up to rounding errors ({_v["L_err"]:.0e}),
    because every kick changes $p$ along $q$ and every drift changes $q$
    along $p$, and neither can change $q \times p$; RK4 is
    off by {_r["L_err"]:.0e}. Raise $e$ and both errors rise, since the
    fixed step has to cross the fast pass by the sun; {_lost}. A naive
    adaptive step size would resolve the pass but spoils the symplectic
    property, so long orbital runs use symplectic methods with enough steps
    per orbit.
    """),
        readout=(
            "energy error, orbit 30",
            f"Verlet {_v['last']:.1e} · RK4 {_r['last']:.1e}",
        ),
    )
    return


@app.cell
def _(mo):
    pc_corrector = mo.ui.dropdown(
        ["trapezoid", "implicit Euler"], value="trapezoid", label="corrector"
    )
    pc_m = mo.ui.slider(1, 8, step=1, value=1, label="corrections", show_value=True)
    mo.md(r"""
    ## 4. Predictor-corrector: an implicit formula used explicitly

    An implicit formula such as the trapezoid rule
    $y_{k+1} = y_k + \tfrac{\delta t}{2}\bigl(f_k + f(t_{k+1}, y_{k+1})\bigr)$
    or implicit Euler can be evaluated without solving anything: predict
    $\tilde y_{k+1}$ with explicit Euler, insert it on the right, and repeat
    that correction $m$ times (`ode.predictor_corrector`). Each correction
    costs one evaluation of $f$ and is one step of the fixed-point
    iteration $z \mapsto y_k + \delta t\,(\dots f(t_{k+1}, z))$. On
    $y' = \lambda y$ one step multiplies $y$ by a polynomial $R(z)$ of
    degree $m + 1$ (`ode.pc_stability_function`). The trapezoid rule with
    one correction is Heun's method.
    """)
    return pc_corrector, pc_m


@app.cell(hide_code=True)
def _(mo, np, ode, pc_corrector, pc_m, plt, viz):
    _corr = "trapezoid" if pc_corrector.value == "trapezoid" else "implicit_euler"
    _m = int(pc_m.value)
    _x = np.linspace(-6, 3, 451)
    _y = np.linspace(-4.5, 4.5, 451)
    _Z = _x[None, :] + 1j * _y[:, None]
    with np.errstate(all="ignore"):
        _absR = np.abs(ode.pc_stability_function(_Z, _corr, _m))
        if _corr == "trapezoid":
            _implicit = np.abs((1 + _Z / 2) / (1 - _Z / 2))
        else:
            _implicit = np.abs(1 / (1 - _Z))
    _role = "heun" if _corr == "trapezoid" else "implicit_euler"
    _radius = 2.0 if _corr == "trapezoid" else 1.0

    _fig, _ax = plt.subplots(figsize=(7, 5))
    viz.stability_region(
        _ax, _x, _y, _absR, viz.COLORS[_role], f"predictor-corrector, m = {_m}"
    )
    viz.stability_region(
        _ax,
        _x,
        _y,
        _implicit,
        viz.COLORS["guide"],
        "implicit formula (stable left of / outside the dashed line)",
        fill=False,
        linestyle="--",
    )
    _phi = np.linspace(0, 2 * np.pi, 200)
    _ax.plot(
        _radius * np.cos(_phi),
        _radius * np.sin(_phi),
        ":",
        color=viz.COLORS["guide"],
        linewidth=1,
        label=f"|z| < {_radius:g}: the corrections converge",
    )
    _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.6)
    _ax.axvline(0, color=viz.COLORS["guide"], linewidth=0.6)
    _ax.set(xlabel="Re z", ylabel="Im z", aspect="equal", title="|R(z)| ≤ 1")
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    # stability interval on the negative real axis, read off a fine grid
    _xs = np.linspace(-12, 0, 24001)
    with np.errstate(all="ignore"):
        _ok = np.abs(ode.pc_stability_function(_xs, _corr, _m)) <= 1 + 1e-12
    _bad = np.flatnonzero(~_ok)
    _left = float(_xs[_bad[-1] + 1]) if _bad.size else float(_xs[0])
    viz.experiment(
        [pc_corrector, pc_m],
        _fig,
        mo.md(rf"""
    With {_m} correction{"s" if _m > 1 else ""} the region is bounded and
    reaches $z = {_left:.2f}$ on the negative real axis; the implicit
    formula it imitates is stable on the whole left half plane. More
    corrections bring $R(z)$ closer to the implicit one only inside the
    dotted disc $|z| < {_radius:g}$, where the fixed-point iteration
    contracts; outside it the corrections diverge and the region stays
    small. A predictor-corrector method is an explicit method: cheap, no
    equation to solve, of the corrector's order after enough corrections,
    and as helpless against stiffness as every other explicit method.
    """),
        readout=("stable on the real axis down to", f"z = {_left:.2f}"),
    )
    return


@app.cell
def _(mo):
    ab_k = mo.ui.slider(1, 6, step=1, value=3, label="steps k", show_value=True)
    mo.md(r"""
    ## 5. Adams–Bashforth of any order

    The $k$-step Adams–Bashforth method puts the polynomial of degree
    $k - 1$ through the last $k$ slopes $f_n, f_{n-1}, \dots, f_{n-k+1}$
    and integrates it over the next step:
    $y_{n+1} = y_n + \delta t \sum_j \beta_j f_{n-j}$. The weights
    $\beta_j$ are integrals of Lagrange basis polynomials over $[0, 1]$
    (`ode.adams_bashforth_coefficients`, Chapter 2's `lagrange_eval` with
    Chapter 3's Gauss rule). One new evaluation of $f$ per step buys
    order $k$, but the stability region shrinks with every extra step.
    """)
    return (ab_k,)


@app.cell(hide_code=True)
def _(ab_k, mo, np, ode, plt, viz):
    from fractions import Fraction as _Fraction

    _k = int(ab_k.value)
    _beta = ode.adams_bashforth_coefficients(_k)
    _color = viz.COLORS["series_2"]  # one generic role for every k

    def _f(t, y):
        return -y + np.cos(t)

    _exact = (np.cos(2.0) + np.sin(2.0)) / 2 - 0.5 * np.exp(-2.0)
    _dts = 2.0 / 2.0 ** np.arange(4, 10)

    def _order(starter):
        # measured order of AB(k) with the given starter for y_1 .. y_{k-1}
        _e = np.maximum(
            [
                abs(
                    ode.adams_bashforth(_f, (0, 2), 0.0, _h, k=_k, starter=starter)[1][
                        -1, 0
                    ]
                    - _exact
                )
                for _h in _dts
            ],
            1e-16,
        )
        _keep = _e > 1e-13
        return _e, viz.empirical_order(_dts[_keep], _e[_keep])

    # one Dormand-Prince step has local error O(dt^6): start values accurate
    # enough for every k up to 6; RK4 (O(dt^5)) is enough up to k = 5
    _err, _p = _order(ode.explicit_rk(ode.DORMAND_PRINCE))
    _, _p_rk4 = _order(ode.explicit_rk(ode.RK4))

    # characteristic polynomial on y' = lambda y, z = lambda dt:
    # mu^k - mu^(k-1) - z sum_j beta_j mu^(k-1-j); boundary locus mu = e^{i phi}
    _mu = np.exp(1j * np.linspace(0, 2 * np.pi, 800))
    _den = sum(_b * _mu ** (_k - 1 - _j) for _j, _b in enumerate(_beta))
    _locus = (_mu**_k - _mu ** (_k - 1)) / _den
    # the left end on the real axis: the root mu = -1
    _real_left = ((-1.0) ** _k - (-1.0) ** (_k - 1)) / sum(
        _b * (-1.0) ** (_k - 1 - _j) for _j, _b in enumerate(_beta)
    )

    def _largest_root(z):
        # largest |mu| for every z, from batched companion matrices
        z = np.asarray(z, dtype=complex).ravel()
        _C = np.zeros((z.size, _k, _k), dtype=complex)
        _C[:, 0, 0] = 1 + z * _beta[0]
        for _j in range(1, _k):
            _C[:, 0, _j] = z * _beta[_j]
            _C[:, _j, _j - 1] = 1
        return np.abs(np.linalg.eigvals(_C)).max(axis=1)

    # the region is where every root has |mu| <= 1; its boundary is the part of
    # the locus where the other roots are no larger, and it sets the frame
    _on_edge = _largest_root(_locus) <= 1 + 1e-9
    _edge = _locus[_on_edge]
    _outline = (
        "here the whole locus is the region's outline"
        if _on_edge.all()
        else f"here only {_on_edge.mean():.0%} of the locus belongs to the"
        " outline, and the rest loops outside the region"
    )
    _half = 1.15 * max(abs(_real_left), np.abs(_edge.imag).max(), _edge.real.max())
    _gx = np.linspace(-1.25 * _half, 0.45 * _half, 150)
    _gy = np.linspace(-_half, _half, 150)
    _G = _largest_root(_gx[None, :] + 1j * _gy[:, None]).reshape(_gy.size, _gx.size)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4))
    _ax1.loglog(_dts, _err, "o-", color=_color, label=f"AB{_k}")
    viz.loglog_reference(_ax1, _dts, _k, (_dts[0], 2.5 * _err[0]), label=f"slope {_k}")
    _ax1.set(xlabel="step δt", ylabel="error at T = 2", title=f"order {_p:.2f}")
    _ax1.legend(fontsize=8, loc="lower right")
    viz.stability_region(_ax2, _gx, _gy, _G, _color, "stable: all |μ| ≤ 1")
    _ax2.plot(
        _locus.real,
        _locus.imag,
        color=_color,
        linewidth=0.8,
        linestyle=":",
        label="boundary locus",
    )
    _ax2.axhline(0, color=viz.COLORS["guide"], linewidth=0.6)
    _ax2.axvline(0, color=viz.COLORS["guide"], linewidth=0.6)
    _ax2.set(
        xlabel="Re z",
        ylabel="Im z",
        xlim=(_gx[0], _gx[-1]),
        ylim=(_gy[0], _gy[-1]),
        aspect="equal",
        title=f"stability region of AB{_k} (axes zoom with k)",
    )
    _ax2.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    _fr = [_Fraction(float(_b)).limit_denominator(100000) for _b in _beta]
    _common = 1
    for _q in _fr:
        _common = _common * _q.denominator // np.gcd(_common, _q.denominator)
    _weights = ", ".join(str(int(_q * _common)) for _q in _fr)
    if _k == 1:
        _start = "AB1 is explicit Euler and needs no start values."
    else:
        _start = (
            f"The start values $y_1, \\dots, y_{{{_k - 1}}}$ come from one"
            " Dormand–Prince step each, with local error $O(\\delta t^6)$."
            + (
                f" With RK4 start values (local error $O(\\delta t^5)$) the fit"
                f" would give only {_p_rk4:.2f}: the start values cap the order."
                if _p - _p_rk4 > 0.2
                else f" RK4 start values would do as well here ({_p_rk4:.2f}):"
                " their $O(\\delta t^5)$ error only shows from $k = 6$ on."
            )
        )
    viz.experiment(
        [ab_k],
        _fig,
        mo.md(rf"""
    The weights are $\beta = ({_weights})/{_common}$; they sum to 1, as
    consistency requires. The measured order is {_p:.2f} for $k = {_k}$.
    {_start}

    The stability region (shaded) is where every root of the characteristic
    polynomial has $|\mu| \le 1$. Its boundary lies on the boundary locus
    (dotted), the $z$ for which some root has $|\mu| = 1$; {_outline}.
    The region reaches $z = {_real_left:.3f}$ on the real axis and
    shrinks as $k$ grows (note the zoom): the higher order of the old slopes
    is paid with a smaller safe step, the opposite of the Runge–Kutta
    methods, whose regions grow with the number of stages.
    """),
        readout=(f"AB{_k} weights × {_common}", _weights),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Takeaways

    1. **A-stability does not have to cost order.** Fully implicit
       Runge–Kutta methods such as Gauss and Radau IIA are stable on the
       whole left half plane at high order; only Radau IIA also damps very
       stiff components (L-stability).
    2. **An embedded pair estimates its own error for one extra stage**
       and lets the
       controller put small steps only where the solution changes fast,
       which beats a fixed step at equal accuracy.
    3. **Over long times structure beats accuracy per step.** Störmer–Verlet
       keeps the energy error bounded on the pendulum and on the Kepler
       orbit, while RK4 at equal work drifts further with every period.
    """)
    return


if __name__ == "__main__":
    app.run()
