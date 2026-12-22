import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 6 - Bonus: Beyond the Core Solvers",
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
    from numprog.part1.ch04_direct_solvers import linear_direct as ld
    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part1.ch06_iterative_methods import multigrid as mg
    from numprog.part1.ch06_iterative_methods import roots as rt

    return ip, it, ld, mg, mo, rt, viz


@app.cell
def _(viz):
    import time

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

    return np, plot_errors, plt, time, zero_legend_entry


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 6 · Bonus: Beyond the Core Solvers

    [Chapter 6](../06_iterative_methods/) covers the course core: splitting
    methods, CG and its preconditioning, the multigrid V-cycle, and the
    classic root finders up to Newton. This companion goes further. It
    starts multigrid on the coarsest grid, times CG against dense LU, adds
    momentum and two Krylov methods for non-symmetric matrices, and then
    follows regula falsi and Newton to the cases where the plain methods
    struggle.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mg, mo, np, plt, viz):
    _Ns = 2 ** np.arange(2, 8) - 1
    _v_its = np.array(
        [mg.multigrid_2d(np.ones(_N * _N), tol=1e-6).iterations for _N in _Ns]
    )
    _runs = [mg.full_multigrid_2d(np.ones(_N * _N), tol=1e-6, maxiter=50) for _N in _Ns]
    # the FMG pass counts as one cycle, then V-cycles to the tolerance
    _its_m = np.array([1 + _r.iterations for _r in _runs])
    _pass_res = np.array([_r.residuals[0] for _r in _runs])

    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.semilogx(_Ns, _v_its, "o-", color=viz.COLORS["multigrid"], label="V-cycles")
    _ax.semilogx(
        _Ns,
        _its_m,
        "o-",
        color=viz.COLORS["series_4"],
        label="FMG pass + V-cycles",
    )
    _ax.set_xticks(_Ns, [str(_N) for _N in _Ns])
    _ax.minorticks_off()
    _ax.set(
        xlabel="grid size N (n = N² unknowns in 2D)",
        ylabel="cycles to 1e-6",
        ylim=(0, 1.2 * max(_v_its.max(), _its_m.max())),
        title="Multigrid cycles vs. grid size",
    )
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ## 1. Full multigrid

    The V-cycle of Chapter 6 starts from a guess on the finest grid.
    *Full multigrid* (`full_multigrid_2d`) starts on the coarsest grid
    instead and uses each solution, interpolated, as the start on the next
    finer one, with one V-cycle per level. Here $-\Delta u = 1$ on grids
    with $N = 2^L - 1$, tolerance $10^{-6}$ on the relative residual.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** full multigrid needs between {_its_m.min()} and
    {_its_m.max()} cycles, counting its first pass as one, against
    {_v_its.min()} to {_v_its.max()} for V-cycles from zero. That pass
    costs about as much as one or two V-cycles and already leaves an
    algebraic error of the size of the discretisation error $O(h^2)$ (the
    package tests check this): for the PDE nothing more is needed. Its
    relative residual is still {_pass_res[-1]:.0e} at $N = {_Ns[-1]}$, and
    the extra V-cycles only chase the algebraic tolerance $10^{{-6}}$ on
    that residual.

    Multigrid also serves as a preconditioner: one V-cycle as $M^{{-1}}$
    inside PCG (`multigrid_preconditioner`) bounds $\kappa(M^{{-1}}A)$
    independently of $N$, so the iteration count stays constant.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(it, ld, mo, np, plt, time, viz):
    def _per_call(fn, min_time=0.01):
        # repeat fn until min_time has passed: seconds per call
        calls, start = 0, time.perf_counter()
        while True:
            fn()
            calls += 1
            elapsed = time.perf_counter() - start
            if elapsed >= min_time:
                return elapsed / calls

    _sizes = {
        "cg": [8, 16, 32, 64, 128, 256],
        "dense_lu": [8, 12, 16, 24],
        "dense_lapack": [8, 12, 16, 24, 32, 40],
    }
    _fns = {}
    for _key, _Ns in _sizes.items():
        for _N in _Ns:
            _P = it.poisson_2d(_N)
            _b = np.ones(_P.n)
            if _key == "cg":
                _fn = lambda P=_P, b=_b: it.cg(P, b, tol=1e-8)  # noqa: E731
            elif _key == "dense_lu":
                _A = _P.to_dense()
                _fn = lambda A=_A, b=_b: ld.gauss_solve(A, b)  # noqa: E731
            else:
                _A = _P.to_dense()
                _fn = lambda A=_A, b=_b: np.linalg.solve(A, b)  # noqa: E731
                _fn()  # the first LAPACK call per size starts threads, untimed
            _fns[_key, _N] = _fn
    # interleaved rounds over all codes and sizes, best of the rounds: a busy
    # moment spoils one round of one point, not a whole curve
    _rounds = 1 if viz.fast_mode() else 3
    _best = dict.fromkeys(_fns, np.inf)
    for _round in range(_rounds):
        for _point, _fn in _fns.items():
            _best[_point] = min(_best[_point], _per_call(_fn))
    _times = {
        _key: np.array([_best[_key, _N] for _N in _Ns]) for _key, _Ns in _sizes.items()
    }
    _ns = {_key: np.array(_Ns) ** 2 for _key, _Ns in _sizes.items()}

    # a curve is steady if every step in n raises its time with a local
    # slope d log t / d log n inside a band around what the method costs
    # (CG about 1.5 at most, dense elimination 3 at most, both less at small
    # n); a busy machine breaks this, and then the prose below makes no
    # claim about that curve
    _ceiling = {"cg": 2.2, "dense_lu": 3.6, "dense_lapack": 3.6}
    _local = {
        _key: np.diff(np.log(_times[_key])) / np.diff(np.log(_ns[_key]))
        for _key in _sizes
    }
    _floor = dict.fromkeys(_sizes, 0.3)
    _steady = {
        _key: bool(
            np.all((_local[_key] >= _floor[_key]) & (_local[_key] <= _ceiling[_key]))
        )
        for _key in _sizes
    }
    _slopes = {
        _key: viz.empirical_order(_ns[_key][-3:], _times[_key][-3:]) for _key in _sizes
    }

    def _mb(nbytes):
        return f"{nbytes / 1e6:.1f} MB" if nbytes >= 1e6 else f"{nbytes / 1e3:.0f} kB"

    _labels = {
        "dense_lu": "dense LU, own (ch. 4)",
        "dense_lapack": "dense LU, LAPACK",
        "cg": "CG, matrix-free",
    }
    _fig, _ax = plt.subplots(figsize=(7.5, 4.5))
    for _key in ("dense_lu", "dense_lapack", "cg"):
        _t = _times[_key]
        _ax.loglog(
            _ns[_key],
            _t,
            "o-",
            color=viz.COLORS[_key],
            label=_labels[_key]
            + (
                f" (slope {_slopes[_key]:.1f})" if _steady[_key] else " (disturbed run)"
            ),
        )
        _n_last = _ns[_key][-1]
        _mem = 8 * _n_last**2 if _key != "cg" else 8 * 5 * _n_last
        _ax.annotate(
            _mb(_mem),
            (_n_last, _t[-1]),
            textcoords="offset points",
            xytext=(4, -10),
            fontsize=8,
            color=viz.TEXT_SECONDARY,
        )
    _ax.set(
        xlabel="unknowns n = N²", ylabel="time [s]", title="Solving the Poisson problem"
    )
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    # what the prose claims is read off these numbers
    _notes = []
    if _steady["cg"] and _steady["dense_lapack"]:
        _common = [_N for _N in _sizes["dense_lapack"] if _N in _sizes["cg"]]
        _ratio = {_N: _best["dense_lapack", _N] / _best["cg", _N] for _N in _common}
        _wins = [_N for _N in _common if _ratio[_N] > 1]
        _N_top = _common[-1]
        _sizes_both = ", ".join(f"$N = {_N}$" for _N in _common)
        if not _wins:
            _notes.append(
                "Measured here, LAPACK's dense solver is still faster than CG at "
                f"every size both are timed at ({_sizes_both})."
            )
        elif _wins == [_N_top]:
            _notes.append(
                f"Measured at the sizes both are timed at ({_sizes_both}), "
                "LAPACK's dense solver is faster up to the second largest, CG at "
                f"the largest, $N = {_N_top}$ ($n = {_N_top**2}$), by a factor "
                f"{_ratio[_N_top]:.0f}."
            )
        elif all(_ratio[_N] > 1 for _N in _common if _N >= _wins[0]):
            _notes.append(
                f"Measured at the sizes both are timed at ({_sizes_both}), "
                f"CG beats LAPACK's dense solver from $N = {_wins[0]}$ "
                f"($n = {_wins[0] ** 2}$) on; at $N = {_N_top}$ "
                f"($n = {_N_top**2}$) it is {_ratio[_N_top]:.0f}× faster."
            )
        else:
            _notes.append(
                f"Measured at the sizes both are timed at ({_sizes_both}), CG "
                "and LAPACK's dense solver take turns: the crossover is not "
                "clear in this run."
            )
    _short = {"cg": "CG", "dense_lapack": "LAPACK", "dense_lu": "our own LU"}
    _sl = [
        f"{_slopes[_key]:.1f} for {_short[_key]}"
        for _key in ("cg", "dense_lapack", "dense_lu")
        if _steady[_key]
    ]
    if _sl:
        _listed = _sl[0] if len(_sl) == 1 else ", ".join(_sl[:-1]) + " and " + _sl[-1]
        _notes.append(
            f"The measured slope over the last three sizes is {_listed} "
            "(theory: 1.5 for CG and 3 for dense elimination; at these small "
            "sizes the dense codes still get faster per flop as $n$ grows, "
            "which lowers their slopes)."
        )
    _bad = [
        _short[_key] for _key in ("cg", "dense_lapack", "dense_lu") if not _steady[_key]
    ]
    if _bad:
        _notes.append(
            f"The timings of {' and '.join(_bad)} are disturbed in this run "
            "(they do not grow steadily with $n$), a sign that the machine was "
            "busy: their slopes mean nothing, so run the cell again when it is "
            "idle."
        )
    _N_big = _sizes["cg"][-1]
    _dense_big = 8 * (_N_big**2) ** 2
    _how = (
        "once"
        if _rounds == 1
        else f"in {_rounds} interleaved rounds, best of the rounds"
    )
    mo.vstack(
        [
            mo.md(rf"""
    ## 2. ★ Benchmark: dense LU vs. matrix-free CG

    The same Poisson systems (tolerance $10^{{-8}}$ for CG), timed live: our
    own dense LU from Chapter 4, LAPACK's dense LU (`np.linalg.solve`), and
    CG on the stencil. Every point is measured {_how}, each measurement
    repeating the call for at least 10 ms. The labels give the memory of
    the matrix (dense) or of CG's five vectors at the largest size.
    """),
            _fig,
            mo.md(rf"""
    {" ".join(_notes)}

    **What to notice:** dense elimination costs $O(n^3)$ time and $O(n^2)$
    memory no matter how sparse $A$ is, so its curves are steep and stop
    early: $N = {_N_big}$ would need a {_dense_big / 1e9:.0f} GB matrix. CG
    costs about $n^{{1.5}}$ ($O(N)$ iterations of $O(n)$ each) and memory
    $O(n)$, so the gap to any dense solver keeps growing with $n$.
    """),
        ]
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
    _beta = ((np.sqrt(_hi) - np.sqrt(_lo)) / (np.sqrt(_hi) + np.sqrt(_lo))) ** 2
    _runs = {
        "gradient_descent": (
            "gradient descent, best fixed rate",
            it.momentum_descent(_A, _b, 2 / (_lo + _hi), tol=1e-10, maxiter=3000),
        ),
        "momentum": (
            "heavy-ball momentum, best (rate, β)",
            it.momentum_descent(
                _A,
                _b,
                4 / (np.sqrt(_hi) + np.sqrt(_lo)) ** 2,
                momentum=_beta,
                tol=1e-10,
                maxiter=3000,
            ),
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
        label="(√κ-1)/(√κ+1) per step",
    )
    _floor = min(r.residuals.min() for _, r in _runs.values())
    _gd = _runs["gradient_descent"][1]
    _gd_end = (
        f"needs {_gd.iterations} steps"
        if _gd.converged
        else f"is still at a residual of {_gd.residuals[-1]:.0e} when it stops "
        f"at the limit of {_gd.iterations} steps"
    )
    _mom = _runs["momentum"][1]
    _mom_rate = (_mom.residuals[-1] / _mom.residuals[0]) ** (1 / _mom.iterations)
    _mom_end = (
        f"reaches $10^{{-10}}$ after {_mom.iterations} steps"
        if _mom.converged
        else f"is at a residual of {_mom.residuals[-1]:.0e} after "
        f"{_mom.iterations} steps"
    )
    _ax.set(
        xlabel="iteration",
        ylabel="relative residual",
        ylim=(min(1e-11, 0.2 * _floor), 3),
        xlim=(-30, 3000),
        title="Least squares fit of degree 5 as a quadratic minimisation",
    )
    _ax.legend(fontsize=8, loc="center right")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ## 3. ★ Momentum: a step towards CG

    Fitting a polynomial of degree 5 to 50 noisy points by least squares
    (Chapter 2) means minimising $\|Vc - y\|^2$, the quadratic
    $f(c) = \tfrac12 c^T A c - b^T c$ with $A = V^TV$, $b = V^Ty$. Chapter 6
    runs gradient descent with a fixed learning rate and CG on it. Here
    heavy-ball momentum (`momentum_descent`) joins them, the method behind
    much of machine learning: each step adds a multiple $\beta$ of the
    previous step to the gradient step.
    """),
            _fig,
            mo.md(rf"""
    Here $\kappa = \operatorname{{cond}}(A) = {_kappa:.0f}$ (on $[0, 1]$
    instead of $[-1, 1]$ the monomial basis would give $10^7$, see Chapter 2).

    **What to notice:** the condition number sets the speed. Gradient
    descent with the best possible fixed step follows $(\kappa - 1)/(\kappa +
    1)$ and {_gd_end}. Momentum keeps part of the previous step, damps the
    zig-zag and {_mom_end}: on average its residual shrinks by
    {_mom_rate:.3f} per step, close to the much better rate
    $(\sqrt\kappa - 1)/(\sqrt\kappa + 1) = {_q:.3f}$. That is the rate in
    CG's error bound, so momentum is
    "a step towards CG", but only with parameters tuned from the extreme
    eigenvalues. CG needs no parameters at all and here beats even that
    rate: it finishes after {_runs["cg"][1].iterations} steps, because the
    matrix is only $6 \times 6$ and CG ends after at most $n = 6$ steps in
    exact arithmetic (rounding adds a few). Steepest descent, finally, is gradient
    descent with an exact line search instead of a
    fixed learning rate.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    gm_wind = mo.ui.slider(0, 60, step=5, value=40, label="wind |w|", show_value=True)
    gm_restart = mo.ui.dropdown(
        options=["5", "10", "20", "50"], value="10", label="restart m"
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 4. GMRES: when the matrix is not symmetric

    Add a wind $w$ to the Poisson problem: $-\Delta u + w \cdot \nabla u = 1$,
    a pollutant that diffuses and is carried along (convection–diffusion).
    Central differences for $w \cdot \nabla u$ give a skew-symmetric part, so
    the matrix (`ConvectionDiffusion2D`, matrix-free like `Poisson2D`) is not
    symmetric any more, and CG refuses it: its short recurrence relies on
    symmetry.

    **GMRES** keeps the Krylov idea of CG but minimises the residual
    $\|b - Ax_k\|$ directly over $x_0 + \operatorname{span}\{r_0, Ar_0,
    \dots, A^{k-1}r_0\}$. Arnoldi builds an orthonormal basis of that space
    and a small Hessenberg matrix, whose least squares problem is solved
    with one Givens rotation per step (the rotations of the QR algorithm in
    chapter 7); Arnoldi itself is the non-symmetric version of the Lanczos
    method (both in the [chapter 7 bonus](../07_bonus_eigenvalues/)). The
    catch: step $k$ stores $k$ vectors and orthogonalises against all of
    them. **GMRES(m)** restarts after $m$ steps to cap the
    memory; **BiCGSTAB** uses short recurrences and constant memory, but its
    residual is not monotone. Grid $32 \times 32$, wind direction $(2, 1)$.
    """),
            mo.hstack([gm_wind, gm_restart], justify="start", gap=2),
        ]
    )
    return gm_restart, gm_wind


@app.cell(hide_code=True)
def _(it, np):
    def gm_products(op, run):
        """(result, number of matrix-vector products) of run(A).

        Runs run on a copy A of op that counts its matrix-vector products.
        GMRES spends one product per step plus one for the first residual
        and one for the true residual at the end of every cycle; BiCGSTAB
        two per step (one in a step that ends half-way).
        """
        _count = [0]

        def _matvec(x):
            _count[0] += 1
            return op(x)

        _res = run(it.LinearOperator(_matvec, op.n, symmetric=op.symmetric))
        return _res, _count[0]

    def gm_axis(residuals, restart, n, total):
        """Products done after each entry of a GMRES residual history."""
        _m = n if restart is None else min(restart, n)
        _j = np.arange(len(residuals))
        _cycles = np.where(_j > 0, (_j - 1) // _m, 0)  # cycles done before step j
        _x = 1 + _j + _cycles + ((_j % _m == 0) & (_j > 0))
        _x[-1] = total  # the last entry is the true residual at the end
        return _x

    # restarted GMRES over the wind, computed once (quoted in the note below)
    _dir = np.array([2.0, 1.0]) / np.sqrt(5.0)
    gm_winds = np.arange(0, 61, 5)
    gm_by_wind = {}
    for _w in gm_winds:
        _op = it.ConvectionDiffusion2D(32, tuple(_w * _dir))
        _b = np.ones(_op.n)
        for _m in (5, 20, 50):
            _res, _total = gm_products(
                _op, lambda A, b=_b, m=_m: it.gmres(A, b, restart=m)
            )
            gm_by_wind[int(_w), _m] = _total if _res.converged else np.inf
    _calm = it.ConvectionDiffusion2D(32, (0.0, 0.0))
    gm_calm_cg = it.cg(_calm, np.ones(_calm.n)).iterations
    gm_calm_full = it.gmres(_calm, np.ones(_calm.n), restart=None).iterations
    return gm_axis, gm_by_wind, gm_calm_cg, gm_calm_full, gm_products, gm_winds


@app.cell(hide_code=True)
def _(
    gm_axis,
    gm_by_wind,
    gm_calm_cg,
    gm_calm_full,
    gm_products,
    gm_restart,
    gm_wind,
    gm_winds,
    it,
    mo,
    np,
    plt,
    viz,
):
    _N = 32
    _dir = np.array([2.0, 1.0]) / np.sqrt(5.0)
    _op = it.ConvectionDiffusion2D(_N, tuple(gm_wind.value * _dir))
    _b = np.ones(_op.n)
    _m = int(gm_restart.value)
    try:
        it.cg(_op, _b)
        _cg_note = "CG accepts it (no wind: the matrix is symmetric)."
    except ValueError as _e:
        _cg_note = f"`cg` raises: *{_e}*."
    _runs = {}
    for _name, _restart, _role in (
        ("GMRES (no restart)", None, "gmres"),
        (f"GMRES({_m})", _m, "gmres_restart"),
    ):
        _res, _total = gm_products(
            _op, lambda A, r=_restart: it.gmres(A, _b, restart=r)
        )
        _runs[_name] = (_res, gm_axis(_res.residuals, _restart, _op.n, _total), _role)
    _res, _total = gm_products(_op, lambda A: it.bicgstab(A, _b))
    _mv = 1 + 2 * np.arange(len(_res.residuals))
    _mv[-1] = _total  # a last step that ends half-way needs one product only
    _runs["BiCGSTAB"] = (_res, _mv, "bicgstab")

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), width_ratios=[1, 1.4])
    _U = _runs["GMRES (no restart)"][0].x.reshape(_N, _N)
    _im = _ax1.imshow(_U, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    _fig.colorbar(_im, ax=_ax1, shrink=0.8)
    if gm_wind.value > 0:
        _ax1.annotate(
            "",
            xy=(0.5 + 0.25 * _dir[0], 0.5 + 0.25 * _dir[1]),
            xytext=(0.5, 0.5),
            arrowprops={"arrowstyle": "->", "color": viz.SURFACE, "lw": 2},
        )
    _ax1.set(xlabel="x", ylabel="y", title=f"solution u, |w| = {gm_wind.value}")
    _ax1.grid(False)
    _counts = {}
    for _name, (_res, _mv, _role) in _runs.items():
        _ax2.semilogy(
            _mv, _res.residuals, color=viz.COLORS[_role], linewidth=1.5, label=_name
        )
        _counts[_name] = (int(_mv[-1]), _res.converged)
    _ax2.axhline(1e-8, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax2.set(
        xlabel="matrix-vector products",
        ylabel="relative residual",
        ylim=(
            1e-9,
            max(2.0, 3 * max(_r.residuals.max() for _r, _, _ in _runs.values())),
        ),
        title="convergence",
    )
    _ax2.legend(loc="upper right", fontsize=9)
    _fig.tight_layout()

    def _fmt(name):
        _k, _ok = _counts[name]
        return f"{_k}" if _ok else f"more than {_k} (not converged)"

    _full = _runs["GMRES (no restart)"][0].iterations
    # from which wind on does the shortest restart beat the longer ones?
    _beats = [
        bool(
            gm_by_wind[int(_w), 5]
            < min(gm_by_wind[int(_w), 20], gm_by_wind[int(_w), 50])
        )
        for _w in gm_winds
    ]
    _from = next((int(_w) for _i, _w in enumerate(gm_winds) if all(_beats[_i:])), None)
    if _from is not None and _from > 0:
        _flip = (
            f"but from $|w| = {_from}$ on the order flips: there $m = 5$ needs "
            f"fewer products than $m = 20$ and $m = 50$ (at $|w| = {_from}$: "
            f"{gm_by_wind[_from, 5]}, {gm_by_wind[_from, 20]} and "
            f"{gm_by_wind[_from, 50]}). The restart length is a heuristic knob, "
            "not a monotone one."
        )
    else:
        _flip = (
            "and with wind the best $m$ changes: the restart length is a "
            "heuristic knob, not a monotone one."
        )
    _calm_full = gm_by_wind[0, 50]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    {_cg_note} Matrix-vector products to reach $10^{{-8}}$ (all of them: the
    first residual, one per step, and for GMRES(m) the true residual at the
    end of every cycle): full GMRES {_fmt("GMRES (no restart)")}, GMRES({_m})
    {_fmt(f"GMRES({_m})")}, BiCGSTAB {_fmt("BiCGSTAB")}. Vectors stored: full
    GMRES {_full + 1}, GMRES({_m}) {_m + 1}, BiCGSTAB about 7.

    **What to notice:** full GMRES has the smallest residual at every step
    (that is its definition) and its curve never goes up. It pays with
    memory: one stored vector per step, here {_full + 1} vectors of length
    {_op.n}, and the orthogonalisation cost grows with every step.

    GMRES(m) restarts with an empty basis and needs more products; the
    curve shows small kinks at every restart. Without wind a larger $m$
    helps a lot ({gm_by_wind[0, 5]} products for $m = 5$, {_calm_full} for
    $m = 50$), {_flip}

    BiCGSTAB needs constant memory and two products per step, and its
    residual jumps up and down. Without wind the matrix is the Poisson
    matrix again; there CG needs {gm_calm_cg} steps and full GMRES, which
    searches the same Krylov spaces, {gm_calm_full}. The solution itself
    shows the physics: the wind pushes the maximum downwind and squeezes a
    boundary layer against the far walls.
    """),
        ]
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
    ## 5. Regula falsi: plain and Illinois

    Regula falsi keeps bisection's bracket $[a, b]$ with a sign change but
    cuts it where the chord through $(a, f(a))$ and $(b, f(b))$ crosses
    zero, like the secant method. If $f$ is convex or concave on the
    bracket, the cut always lands on the same side of the root, so the other
    endpoint never moves and the method is only linear. The **Illinois**
    variant halves the stored $f$-value of an endpoint that was kept twice in
    a row. That drags the chord over the root, and the order rises to
    $3^{1/3} \approx 1.44$. Each chord below crosses the axis at the new
    point (dot) and ends above the far end of the bracket; for Illinois that
    end lies between the graph and the axis whenever its value was halved.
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
    _runs = {
        "plain": rt.regula_falsi(_f, _a, _b, variant="plain"),
        "illinois": rt.regula_falsi(_f, _a, _b, variant="illinois"),
    }
    # plain and Illinois regula falsi have no roles of their own in viz.COLORS
    _roles = {"plain": "regula_falsi", "illinois": "illinois"}
    _names = {"plain": "plain", "illinois": "Illinois"}

    def _chords(cs):
        """Segments (x_from, y_from, x_to, y_to) of the chords, from the iterates.

        Chord 1 joins (a, f(a)) and (b, f(b)). Every later chord starts at
        the newest point (c_k, f(c_k)), passes through (c_{k+1}, 0) and ends
        above the other end of the bracket, at the value the method stored
        for it (possibly halved).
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
    _fig, _axes = plt.subplots(1, 3, figsize=(12.5, 3.8), width_ratios=[1, 1, 1.1])
    _t = np.linspace(_a, _b, 300)
    for _ax, (_key, _res) in zip(_axes[:2], _runs.items(), strict=True):
        _ax.plot(_t, _f(_t), color=viz.TEXT, linewidth=1.2)
        _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
        for _j, (_x0, _y0, _x1, _y1) in enumerate(_chords(_res.iterates)[:_k]):
            _alpha = 0.35 + 0.65 * (_j + 1) / _k
            _ax.plot(
                [_x0, _x1],
                [_y0, _y1],
                color=viz.COLORS[_roles[_key]],
                linewidth=1,
                alpha=_alpha,
            )
            _ax.plot(
                [_res.iterates[_j]],
                [0],
                "o",
                color=viz.COLORS[_roles[_key]],
                markersize=4,
                alpha=_alpha,
            )
        _ax.plot([_root], [0], "o", color=viz.TEXT, markersize=5, zorder=5)
        _ax.set(xlabel="x", title=f"{_names[_key]}: first {_k} chords")
    _axes[0].set_ylabel("f(x)")
    _orders = {}
    _zeros = False
    for _key, _res in _runs.items():
        _e = np.abs(_res.iterates - _root)
        _orders[_key] = rt.estimated_order(_e[_e > 1e-14])
        _zeros |= plot_errors(
            _axes[2],
            np.arange(1, len(_e) + 1),  # c_k is the cut of step k
            _e,
            1e-17,
            marker="o",
            markersize=3,
            color=viz.COLORS[_roles[_key]],
            label=f"{_names[_key]}: {len(_e)} steps, order {_orders[_key]:.2f}",
        )
    if _zeros:
        zero_legend_entry(_axes[2])
    _axes[2].set(xlabel="step k", ylabel="|c_k − x*|", ylim=(2e-18, 10), title="error")
    _axes[2].legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    def _steps_below(res, level=1e-12):
        """Steps until the error stays below level (None if it never does)."""
        _err = np.abs(np.asarray(res.iterates) - _root)
        _above = np.flatnonzero(_err > level)
        if _err[-1] > level:
            return None
        return int(_above[-1]) + 2 if len(_above) else 1

    # the step test of regula_falsi is no error test: count the steps to a
    # true error of 1e-12 on longer runs, for all three methods alike
    _long = {
        _key: rt.regula_falsi(_f, _a, _b, variant=_key, tol=1e-15) for _key in _runs
    }
    _n = {_key: _steps_below(_r) for _key, _r in _long.items()}
    _n["bisection"] = _steps_below(rt.bisection(_f, _a, _b, tol=1e-13))
    # the linear factor of the plain method: measured from the last error
    # ratios above rounding level, predicted from the end s that never moves
    _el = np.abs(np.asarray(_long["plain"].iterates) - _root)
    _tail = _el[_el > 1e-13][-6:]
    _q = float(np.median(_tail[1:] / _tail[:-1]))
    _sides = {np.sign(_f(_c)) for _c in _long["plain"].iterates}
    _s = (
        {np.sign(_f(_a)): _b, np.sign(_f(_b)): _a}[_sides.pop()]  # never moved
        if len(_sides) == 1
        else None
    )
    _factor = (
        rf"""about
    $1 - f'(x^*)(s - x^*)/f(s) = {1 - _df(_root) * (_s - _root) / _f(_s):.2f}$
    for the end $s = {_s:g}$ that never moves (measured: {_q:.2f})"""
        if _s is not None
        else f"about {_q:.2f}"
    )
    _half = "smaller" if _q < 0.5 else "larger"
    _stop = {_key: np.abs(_r.iterates[-1] - _root) for _key, _r in _runs.items()}
    if None in _n.values():
        _count, _readout = "", "–"
    else:
        _count = (
            f"Counted to a true error of $10^{{-12}}$ (below it for good): "
            f"plain {_n['plain']} steps, Illinois {_n['illinois']}, bisection, "
            f"which ignores the values of $f$, {_n['bisection']}."
        )
        _readout = f"{_n['plain']} / {_n['illinois']} / {_n['bisection']}"
    viz.experiment(
        [rf_problem, rf_steps],
        _fig,
        mo.md(rf"""
    Plain regula falsi: every chord swings around the same far endpoint
    (the bracket end that never moves), so the cuts creep towards the root
    from one side. Both variants stop when two consecutive cuts differ by
    less than about $10^{{-12}}$, which is no test of the error: the plain
    method stops after {len(_runs["plain"].iterates)} steps with an error of
    {_stop["plain"]:.0e}, measured order {_orders["plain"]:.2f}. {_count}

    Illinois: whenever an endpoint is kept twice its value is halved, the
    next chord falls short of the graph there and the cut jumps across the
    root, so both ends move. The measured order is
    {_orders["illinois"]:.2f}; the theoretical $3^{{1/3}} \approx 1.44$ is
    an average over cycles of three steps and only shows in the limit,
    which a run this short barely reaches.

    A stuck end makes the plain method linear, with a factor that depends
    on $f$: near the root each step multiplies the error by {_factor},
    {_half} than bisection's $1/2$. On $x^{{10}} - 1$, flat left of the root
    and steep at the stuck right end, the chords cut far short of the root
    and the factor is large.
    """),
        readout=("steps to error 1e-12: plain / Illinois / bisection", _readout),
    )
    return


@app.cell(hide_code=True)
def _(mo, np, plt, rt, viz):
    from matplotlib.colors import to_rgb

    FRACTAL_ROOTS = np.exp(2j * np.pi * np.arange(3) / 3)
    _basin, _its = rt.newton_fractal(FRACTAL_ROOTS, resolution=400, maxiter=40)
    _base = np.array([to_rgb(viz.COLORS[f"basin_{_j}"]) for _j in range(3)])

    def basin_colors(basin, its):
        """RGB image: colour = basin, darker the more steps; not converged = dark."""
        _shade = 1.0 - 0.75 * np.sqrt(np.minimum(its, 25) / 25)
        return np.where(
            (basin >= 0)[..., None],
            _base[np.maximum(basin, 0)] * _shade[..., None]
            + (1 - _shade[..., None]) * 0.1,
            0.15,
        )

    fractal_rgb = basin_colors(_basin, _its)

    def draw_fractal(ax):
        ax.imshow(fractal_rgb, extent=(-2, 2, -2, 2), interpolation="nearest")
        ax.plot(
            FRACTAL_ROOTS.real,
            FRACTAL_ROOTS.imag,
            "o",
            color=viz.SURFACE,
            markeredgecolor=viz.TEXT,
            markersize=7,
        )
        ax.set(xlabel="Re z", ylabel="Im z")
        ax.grid(False)

    _fig, _ax = plt.subplots(figsize=(4.6, 4.6))
    draw_fractal(_ax)
    _ax.set_title("drag a small box: its centre is the start")
    _fig.tight_layout()
    fractal_picker = mo.ui.matplotlib(_ax)
    mo.vstack(
        [
            mo.md(r"""
    ## 6. The Newton fractal

    Newton's method for $z^3 = 1$ in the complex plane, started from every
    point of a $400 \times 400$ grid. Each colour is the basin of one of the
    three roots (white dots), darker means more steps. Select a box in the
    picture: Newton starts at its centre and its path is drawn below.
    """),
            fractal_picker,
        ]
    )
    return FRACTAL_ROOTS, basin_colors, draw_fractal, fractal_picker


@app.cell(hide_code=True)
def _(FRACTAL_ROOTS, draw_fractal, fractal_picker, mo, np, plt, viz):
    _sel = fractal_picker.value
    if hasattr(_sel, "x_min"):
        _z0 = complex((_sel.x_min + _sel.x_max) / 2, (_sel.y_min + _sel.y_max) / 2)
    elif hasattr(_sel, "vertices"):
        _c = np.mean(np.asarray(_sel.vertices), axis=0)
        _z0 = complex(_c[0], _c[1])
    else:
        _z0 = 0.3 + 0.4j
    # Newton for p(z) = z^3 - 1, step z - (z^3 - 1) / (3 z^2), kept short
    _path = [_z0]
    with np.errstate(all="ignore"):
        for _ in range(40):
            _z = _path[-1]
            if _z == 0 or np.min(np.abs(_z - FRACTAL_ROOTS)) < 1e-10:
                break
            _path.append(_z - (_z**3 - 1) / (3 * _z**2))
    _path = np.array(_path)
    _dist = np.abs(_path[-1] - FRACTAL_ROOTS)
    _hit = int(np.argmin(_dist)) if _dist.min() < 1e-6 else None

    _fig, _ax = plt.subplots(figsize=(4.6, 4.6))
    draw_fractal(_ax)
    _shown = _path[np.abs(_path) < 3]
    _ax.plot(
        _shown.real, _shown.imag, "o-", color=viz.SURFACE, markersize=3, linewidth=1.2
    )
    _ax.plot(
        [_z0.real],
        [_z0.imag],
        "o",
        color=viz.SURFACE,
        markeredgecolor=viz.TEXT,
        markersize=9,
        zorder=5,
    )
    _ax.set(xlim=(-2, 2), ylim=(-2, 2), title=f"start {_z0.real:+.3f} {_z0.imag:+.3f}i")
    _fig.tight_layout()

    _result = (
        f"converged to root {_hit} ($e^{{2\\pi i \\cdot {_hit}/3}}$) in "
        f"{len(_path) - 1} steps"
        if _hit is not None
        else "did not converge within 40 steps"
    )
    mo.hstack(
        [
            _fig,
            mo.md(rf"""
    Newton from $z_0 = {_z0.real:.3f} {_z0.imag:+.3f}i$: {_result}.

    **What to notice:** close to a root the basins are large, smooth discs:
    there Newton is fast and safe. Along the boundaries the three colours
    interleave on every scale: an arbitrarily small change of the start
    point changes the root it finds. Newton's convergence is only
    guaranteed *locally*: near the basin boundaries, which reach out from
    the origin in three rays, the root it finds depends chaotically on the
    start. In practice one combines a robust method
    (bisection, a line search, a good initial guess) with Newton's fast
    final steps.
    """),
        ],
        widths=[1, 1],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(FRACTAL_ROOTS, np, rt, viz):
    # basins of plain and damped Newton for z^3 = 1, written as a real 2x2
    # system F(x, y) = (Re, Im) of z^3 - 1, on the same grid (row 0 = top)
    bas_R = 25 if viz.fast_mode() else 51
    # count the evaluations of F. Every step starts with F(x_k) and then
    # J(x_k): at that J call, check whether F(x_k) repeated the evaluation
    # just before it (the accepted trial point of the previous step), and
    # note the count, so that the evaluations of the last step are known
    _log = {"n": 0, "args": [None, None], "repeats": 0, "steps": 0, "at_j": 0}

    def _F(v):
        _log["n"] += 1
        _log["args"] = [_log["args"][1], np.array(v, dtype=float)]
        _p = complex(v[0], v[1]) ** 3 - 1
        return np.array([_p.real, _p.imag])

    def _J(v):
        _prev, _last = _log["args"]
        _log["repeats"] += _log["steps"] > 0 and np.array_equal(_prev, _last)
        _log["steps"] += 1
        _log["at_j"] = _log["n"]
        _d = 3 * complex(v[0], v[1]) ** 2  # Cauchy-Riemann: [[Re, -Im], [Im, Re]]
        return np.array([[_d.real, -_d.imag], [_d.imag, _d.real]])

    bas_plain = rt.newton_fractal(FRACTAL_ROOTS, resolution=bas_R, maxiter=40)
    _grid = np.linspace(-2, 2, bas_R)
    _basin = np.full((bas_R, bas_R), -1)
    _its = np.full((bas_R, bas_R), 40)
    _points = np.zeros((bas_R, bas_R))  # points where F is evaluated up to 1e-8
    _total = np.zeros((bas_R, bas_R))  # evaluations of F in the whole run
    _tail = np.zeros((bas_R, bas_R), dtype=bool)  # a step with 25+ halvings
    _repeat = np.zeros((bas_R, bas_R))  # evaluations again at the same point
    for _i, _y in enumerate(_grid[::-1]):
        for _j, _x in enumerate(_grid):
            _log.update(n=0, args=[None, None], repeats=0, steps=0, at_j=0)
            try:
                _r = rt.newton_system(_F, _J, [_x, _y], damping="armijo", maxiter=40)
            except ValueError:  # singular Jacobian at z = 0
                continue
            _d = np.abs(complex(*_r.x) - FRACTAL_ROOTS)
            if _r.converged and _d.min() < 1e-6:
                _basin[_i, _j] = int(np.argmin(_d))
                # first step within 1e-8 of the root, as in newton_fractal
                _dist = np.abs(
                    _r.iterates[:, 0]
                    + 1j * _r.iterates[:, 1]
                    - FRACTAL_ROOTS[_basin[_i, _j]]
                )
                _its[_i, _j] = int(np.argmax(_dist < 1e-8))
                # step l tried t = 1, 1/2, ..., t_l: 1 + log2(1/t_l) points,
                # with t_l read off the iterates and the full Newton step
                _z = _r.iterates[:, 0] + 1j * _r.iterates[:, 1]
                _zl = _z[: _its[_i, _j]]
                _t = np.abs(_z[1 : _its[_i, _j] + 1] - _zl) / np.abs(
                    (_zl**3 - 1) / (3 * _zl**2)
                )
                _points[_i, _j] = 1 + np.sum(1 + np.round(-np.log2(_t)))
                _total[_i, _j] = _log["n"]
                _tail[_i, _j] = _log["n"] - _log["at_j"] >= 25  # trials, last step
                _repeat[_i, _j] = _log["repeats"]
    bas_damped = (_basin, _its)
    bas_cost = (_points, _total, _tail, _repeat)
    _z = _grid[None, :] + 1j * _grid[::-1, None]
    bas_nearest = np.argmin(np.abs(_z[..., None] - FRACTAL_ROOTS), axis=-1)
    return bas_R, bas_cost, bas_damped, bas_nearest, bas_plain


@app.cell
def _(mo):
    dn_x0 = mo.ui.slider(
        0.25, 6.0, step=0.25, value=2.0, label="start x₀", show_value=True
    )
    mo.md(r"""
    ### 6.1 Damped Newton: a line search tames the steps

    Newton's step $s = -J(x)^{-1}F(x)$ always points downhill for
    $\varphi(x) = \tfrac12\|F(x)\|^2$, it is just often far too long.
    **Damped Newton** (`newton_system(..., damping="armijo")`) tries
    $t = 1, \tfrac12, \tfrac14, \dots$ and takes the first step $x + ts$
    that reduces $\|F\|^2$ by the Armijo condition
    $\|F(x + ts)\|^2 \le (1 - 2ct)\|F(x)\|^2$. Near the root $t = 1$ passes,
    so the quadratic convergence stays. First $\arctan x = 0$, the classic
    case where plain Newton overshoots: the tangent at $|x_0| \gtrsim 1.39$
    is so flat that it lands further out on the other side. Then the
    basins of $z^3 = 1$ from section 6 on a coarser grid, plain against damped.
    """)
    return (dn_x0,)


@app.cell(hide_code=True)
def _(
    bas_R,
    bas_cost,
    bas_damped,
    bas_nearest,
    bas_plain,
    basin_colors,
    dn_x0,
    FRACTAL_ROOTS,
    mo,
    np,
    plot_errors,
    plt,
    rt,
    viz,
    zero_legend_entry,
):
    _x0 = float(dn_x0.value)

    def _F(x):
        return np.arctan(x)

    def _J(x):
        return np.array([[1 / (1 + x[0] ** 2)]])

    _runs = {
        _d: rt.newton_system(_F, _J, [_x0], damping=_d, maxiter=50)
        for _d in ("none", "armijo")
    }
    # damped Newton has no role of its own in viz.COLORS
    _roles = {"none": "newton_root", "armijo": "newton_damped"}
    _names = {"none": "plain Newton", "armijo": "damped Newton"}

    _fig, _axes = plt.subplots(1, 3, figsize=(12.5, 3.6), width_ratios=[1, 1, 1.1])
    _t = np.linspace(-8, 8, 400)
    for _ax, (_key, _res) in zip(_axes[:2], _runs.items(), strict=True):
        _xs = _res.iterates[:, 0]
        _out = np.abs(_xs) > 8  # keep the first step that leaves the window
        _xs = _xs[: np.argmax(_out) + 1] if _out.any() else _xs
        _ax.plot(_t, np.arctan(_t), color=viz.TEXT, linewidth=1.2)
        _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
        for _p, _q in zip(_xs[:-1], _xs[1:], strict=True):
            _fp = np.arctan(_p)
            _s = -_fp * (1 + _p**2)  # the full Newton step
            if _s == 0:
                break
            _frac = (_q - _p) / _s  # t = 1 for plain Newton
            _ax.plot([_p, _p], [0, _fp], ":", color=viz.COLORS["guide"], linewidth=1)
            _ax.plot([_p, _q], [_fp, _fp * (1 - _frac)], color=viz.COLORS[_roles[_key]])
        _ax.plot(
            _xs, np.zeros_like(_xs), "o", color=viz.COLORS[_roles[_key]], markersize=4
        )
        _ax.set(xlim=(-8, 8), ylim=(-1.8, 1.8), xlabel="x", title=_names[_key])
    _axes[0].set_ylabel("arctan x")
    _errs = {}
    for _key, _res in _runs.items():
        _e = np.abs(_res.iterates[:, 0])
        _errs[_key] = _e[: np.argmax(_e > 1e30) or len(_e)]  # stop a divergent run
    # the convergence is cubic here: let the axis reach the smallest error
    _nonzero = np.concatenate([_e[_e > 0] for _e in _errs.values()])
    _floor = min(1e-17, 0.1 * _nonzero.min())
    _zeros = False
    for _key, _e in _errs.items():
        _zeros |= plot_errors(
            _axes[2], np.arange(len(_e)), _e, _floor, marker="o", markersize=3,
            color=viz.COLORS[_roles[_key]], label=_names[_key],
        )  # fmt: skip
    if _zeros:
        zero_legend_entry(_axes[2])
    _axes[2].set(
        xlabel="step k", ylabel="|x_k|", ylim=(0.03 * _floor, 1e31), title="error"
    )
    _axes[2].legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    _fig2, _bx = plt.subplots(1, 2, figsize=(9, 4.4))
    _stats = {}
    for _ax, (_key, (_basin, _its)) in zip(
        _bx, {"none": bas_plain, "armijo": bas_damped}.items(), strict=True
    ):
        _ax.imshow(
            basin_colors(_basin, _its), extent=(-2, 2, -2, 2), interpolation="nearest"
        )
        _ax.plot(
            FRACTAL_ROOTS.real,
            FRACTAL_ROOTS.imag,
            "o",
            color=viz.SURFACE,
            markeredgecolor=viz.TEXT,
            markersize=6,
        )
        _ax.grid(False)
        _ok = _basin >= 0
        _stats[_key] = (
            100 * np.mean(_basin == bas_nearest),
            100 * np.mean(~_ok),
            _its[_ok].mean(),
        )
        _ax.set(
            xlabel="Re z", title=f"{_names[_key]}: {_stats[_key][0]:.0f}% nearest root"
        )
    _bx[0].set_ylabel("Im z")
    _fig2.tight_layout()

    # cost per converged start, up to the first point within 1e-8 of the
    # root: Newton steps (one Jacobian each) and points at which F is
    # evaluated (the start and every trial step, t = 1 included). Plain
    # Newton evaluates F once per step; its count includes that point.
    _ok_d = bas_damped[0] >= 0
    _steps = {_key: _stats[_key][2] for _key in _stats}
    _pts = {"none": 1 + _steps["none"], "armijo": bas_cost[0][_ok_d].mean()}
    _total = bas_cost[1][_ok_d].mean()
    _tail_pct = 100 * bas_cost[2][_ok_d].mean()
    _repeat = bas_cost[3][_ok_d].mean()
    _why = []
    if _repeat > 0:
        _why.append(
            f"it evaluates $F$ a second time at each accepted point "
            f"({_repeat:.1f} evaluations per start)"
        )
    if _tail_pct > 0:
        _why.append(
            f"in {_tail_pct:.0f}% of the starts $\\|F\\|$ is down at rounding "
            "level before the step test ends the run, the Armijo test can then "
            "no longer be met, and the last step tries every halving"
        )
    _whole = (
        f"Over its whole run this implementation spends {_total:.1f} "
        "evaluations of $F$ per start"
        + (": " + "; and ".join(_why) + "." if _why else ".")
    )
    _fewer = "fewer" if _steps["armijo"] < _steps["none"] else "more"
    if _pts["armijo"] > 1.05 * _pts["none"]:
        _f_cmp = "more points than plain Newton"
    elif _pts["armijo"] < 0.95 * _pts["none"]:
        _f_cmp = "fewer points than plain Newton"
    else:
        _f_cmp = "about as many points as plain Newton"

    def _status(res):
        if res.converged and abs(res.x[0]) < 1e-8:
            return f"converges in {len(res.iterates) - 1} steps"
        return "diverges"

    viz.experiment(
        [dn_x0],
        [_fig, _fig2],
        mo.md(rf"""
    From $x_0 = {_x0:.2f}$ plain Newton {_status(_runs["none"])}, damped
    Newton {_status(_runs["armijo"])}. Push $x_0$ past about 1.39: the
    plain tangent steps land ever further out, each $|x_{{k+1}}|$
    roughly $\tfrac{{\pi}}{{2}}x_k^2$, while the damped steps stop partway
    along the same tangent and then finish with full, quadratically
    convergent steps.

    In the plane ({bas_R} × {bas_R} starts) damping does not change where
    the roots are, but it changes which start goes where. Plain Newton
    reaches the root nearest to its start from {_stats["none"][0]:.0f}% of
    the grid, the filigree of section 6 included; damped Newton from
    {_stats["armijo"][0]:.0f}%, with fewer islands along the borders.
    On average damped Newton needs {_steps["armijo"]:.1f} steps to come
    within $10^{{-8}}$ of a root, plain Newton {_steps["none"]:.1f}: damping
    needs {_fewer} Jacobians. Every trial step size costs an evaluation of
    $F$, though: counting the start and every point tried ($t = 1$
    included), damped Newton evaluates $F$ at {_pts["armijo"]:.1f} points on
    the way, {_f_cmp} ({_pts["none"]:.1f}). {_whole} A line search makes
    Newton *globally* better behaved; it cannot guarantee the nearest root,
    only a decrease of $\|F\|$.
    """),
        readout=(
            "plain / damped",
            " / ".join(
                _status(_r).replace("converges in ", "") for _r in _runs.values()
            ),
        ),
    )
    return


@app.cell
def _(mo):
    ifs_shape = mo.ui.dropdown(
        options=["a tree", "Koch curve", "Sierpinski triangle"],
        value="a tree",
        label="shape",
    )
    ifs_points = mo.ui.slider(
        steps=[1_000, 3_000, 10_000, 30_000], value=10_000, label="points",
        show_value=True,
    )  # fmt: skip
    mo.md(r"""
    ### 6.2 Self-similar sets: fractals as fixed points

    The Newton fractal is a by-product: the tangled *boundary* between the
    basins of a root finder. Fractals can also be designed: a few numbers
    are chosen, and a picture with detail at every scale follows from them.
    This takes a different kind of iteration. Take a few affine
    contractions $w_i(x) = A_i x + t_i$ of the plane and apply all of them
    to a set, $S \mapsto w_1(S) \cup \dots \cup w_k(S)$. On compact sets
    with the Hausdorff distance this map is itself a contraction, so by
    Banach's theorem it has exactly one fixed point, the *attractor*: a set
    made of $k$ shrunken copies of itself.

    The **chaos game** (`chaos_game`) draws it without handling sets: start
    anywhere, apply a randomly chosen $w_i$ in every step and plot the
    points. Each $w_i$ maps the attractor into itself and shrinks distances
    by its factor $L_i = \|A_i\|_2$, so a step multiplies the distance of
    the point to the attractor by at most $L = \max_i L_i$, and after a few
    steps every point lies on it up to rounding.
    """)
    return ifs_points, ifs_shape


@app.cell(hide_code=True)
def _(ifs_points, ifs_shape, mo, np, plt, rt, viz):
    def _aff(sx, sy, angle, tx, ty):
        _a = np.radians(angle)
        _R = np.array([[np.cos(_a), -np.sin(_a)], [np.sin(_a), np.cos(_a)]])
        return np.hstack([_R @ np.diag([sx, sy]), [[tx], [ty]]])

    _shapes = {
        # trunk, two side branches and a top: four maps
        "a tree": np.array(
            [
                _aff(0.03, 0.42, 0, 0, 0),
                _aff(0.58, 0.58, 32, 0, 0.42),
                _aff(0.55, 0.55, -28, 0, 0.32),
                _aff(0.62, 0.62, 4, 0, 0.5),
            ]
        ),
        "Koch curve": np.array(
            [
                _aff(1 / 3, 1 / 3, 0, 0, 0),
                _aff(1 / 3, 1 / 3, 60, 1 / 3, 0),
                _aff(1 / 3, 1 / 3, -60, 0.5, np.sqrt(3) / 6),
                _aff(1 / 3, 1 / 3, 0, 2 / 3, 0),
            ]
        ),
        "Sierpinski triangle": np.array(
            [
                _aff(0.5, 0.5, 0, 0, 0),
                _aff(0.5, 0.5, 0, 0.5, 0),
                _aff(0.5, 0.5, 0, 0.25, np.sqrt(3) / 4),
            ]
        ),
    }
    _maps = _shapes[ifs_shape.value]
    _pts = rt.chaos_game(_maps, n_points=int(ifs_points.value), rng=6)
    _ratios = np.linalg.norm(_maps[:, :, :2], 2, axis=(1, 2))
    # chaos_game starts at 0, the fixed point of w_1 and a point of the set.
    # A run from a start x0 off the set: the same maps in coordinates
    # y = x - x0, w_i(y) = A_i y + (A_i x0 + t_i - x0), started at y = 0
    _lo, _hi = _pts.min(axis=0), _pts.max(axis=0)
    _x0 = np.array([_hi[0] + 0.3 * (_hi[0] - _lo[0]), _hi[1]])
    _shift = _maps.copy()
    _shift[:, :, 2] += _maps[:, :, :2] @ _x0 - _x0
    _n_walk = 12
    _walk = np.vstack([_x0, _x0 + rt.chaos_game(_shift, _n_walk, rng=7, burn_in=0)])

    _fig, _ax = plt.subplots(figsize=(5.4, 4.6))
    _ax.plot(*_pts.T, ",", color=viz.COLORS["series_2"])
    _ax.plot(*_walk.T, "o-", color=viz.COLORS["series_1"], markersize=3, linewidth=0.6)
    _ax.plot(*_x0, "o", color=viz.COLORS["series_1"], markersize=7)
    _ax.set(aspect="equal", title=ifs_shape.value)
    _ax.axis("off")
    _fig.tight_layout()

    if np.allclose(_ratios, _ratios[0]):
        _dim = np.log(len(_maps)) / np.log(1 / _ratios[0])
        _extra = (
            f"All {len(_maps)} maps shrink by the same factor "
            f"{_ratios[0]:.3f}, so the set consists of {len(_maps)} copies of "
            f"itself at that scale: its similarity dimension is "
            f"log {len(_maps)} / log(1/{_ratios[0]:.3f}) = {_dim:.3f}, between "
            "a curve (1) and an area (2)."
        )
    else:
        _extra = (
            f"The {len(_maps)} maps shrink by factors between "
            f"{_ratios.min():.2f} and {_ratios.max():.2f}: the thin trunk, two "
            "side branches and the top, each a small copy of the whole tree, "
            "so the branching repeats on every scale."
        )
    viz.experiment(
        [ifs_shape, ifs_points],
        _fig,
        mo.md(rf"""
    The whole picture is stored in {_maps.size} numbers, the {_maps[0].size}
    entries of $(A_i, t_i)$ for each of the {len(_maps)} maps.
    The larger dots are a second run of {_n_walk} steps from a start off
    the set (the big dot): each step multiplies its distance to the set by
    at most $L = {_ratios.max():.2f}$, so after {_n_walk} steps by at most
    $L^{{{_n_walk}}} = {_ratios.max() ** _n_walk:.1e}$, and the start is
    forgotten. (`chaos_game` itself starts at the origin, the fixed point
    of $w_1$, which lies on the set.) {_extra} The picture is a
    fixed point, not a solution of an equation in $x$: the iteration
    converges to a whole set, and the randomness only decides in which
    order its points are visited.
    """),
        readout=("contraction factors", ", ".join(f"{_r:.2f}" for _r in _ratios)),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Takeaways

    1. **Structure beats brute force.** Full multigrid reaches the
       discretisation error in about one cycle's work, and matrix-free CG,
       with $O(n)$ memory and about $n^{1.5}$ time against dense LU's
       $O(n^2)$ and $O(n^3)$, overtakes it early (section 2 measures
       where).
    2. **Outside symmetric positive definite matrices, Krylov methods trade
       memory for robustness.** Full GMRES never lets the residual rise but
       stores one vector per step; GMRES(m) and BiCGSTAB cap the memory at
       the price of more products or a jumpy residual.
    3. **Fast local methods need a global safeguard.** Illinois keeps regula
       falsi's bracket from sticking, and a line search tames Newton's long
       steps, whose basins on their own are fractal.
    """)
    return


if __name__ == "__main__":
    app.run()
