import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 8 - Bonus: Parallelism and Performance Models",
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
    from numprog.part1.ch08_hardware import hardware as hw

    return hw, mo, viz


@app.cell
def _(hw, viz):
    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()

    # stored measurements (benchmarks/bench_matmul.py, Numba, one pinned core)
    SIZES = hw.load_results("matmul_sizes")
    META = SIZES.meta
    LABEL = {
        "ijk": "ijk",
        "ikj": "ikj",
        "jki": "jki",
        "blocked": f"blocked, b = {META.get('best_block', '?')}",
        "recursive": f"recursive, leaf = {META.get('best_leaf', '?')}",
        "blas": "BLAS, 1 thread",
    }

    def at(variant, n):
        """Stored GFLOP/s of a variant at size n (None if not measured)."""
        return dict(zip(*SIZES.series(variant), strict=True)).get(n)

    MEMORY = hw.load_results("memory")  # benchmarks/bench_memory.py
    return LABEL, MEMORY, SIZES, at, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 8 · Bonus: Parallelism and Performance Models

    [Chapter 8](../08_hardware/) measures one core: loop orders, blocking,
    space-filling curves and a cache simulator. The material here goes
    beyond that course core. It first shows why the kernels have to be
    compiled at all, then runs them on several threads, and finally
    explains the measured speeds with two performance models, the roofline
    and the ECM model. It reuses the chapter's stored benchmark data and
    its memory measurements.

    *Section 1 times plain Python live, 3.2–3.3 evaluate performance
    models live; 2.1–2.2 and 3.1 plot measurements stored with the package.
    All plots update with the widgets.*
    """)
    return


@app.cell(hide_code=True)
def _(SIZES, at, hw, mo, np, plt, viz):
    import time as _time

    _n = 64
    _rng = np.random.default_rng(8)
    _A, _B = _rng.standard_normal((_n, _n)), _rng.standard_normal((_n, _n))
    _orders = ("ijk", "ikj", "jki")
    _kernels = {_v: getattr(hw, f"matmul_{_v}") for _v in _orders}
    _fns = {_v: (lambda f=_kernels[_v]: f(_A, _B)) for _v in _orders}
    _fns["blas"] = lambda: _A @ _B

    def _per_call(fn, min_time=0.02):
        """Seconds per call, repeating fn until min_time has passed."""
        _calls, _start = 0, _time.perf_counter()
        while True:
            fn()
            _calls += 1
            _elapsed = _time.perf_counter() - _start
            if _elapsed >= min_time:
                return _elapsed / _calls

    # interleaved rounds, best of the rounds: a busy moment spoils one round
    # of one order, not the comparison
    _rounds = 1 if viz.fast_mode() else 3
    _best = dict.fromkeys(_fns, np.inf)
    for _round in range(_rounds):
        for _v, _fn in _fns.items():
            _best[_v] = min(_best[_v], _per_call(_fn))
    live = {_v: hw.gflops(_n, _n, _n, _t) for _v, _t in _best.items()}
    _stored = {_v: at(_v, _n) for _v in live}

    _fig, _ax = plt.subplots(figsize=(8, 3.8))
    _x = np.arange(len(live))
    for _i, _v in enumerate(live):
        _c = viz.COLORS[_v]
        _ax.bar(_i - 0.2, live[_v], 0.38, color=_c, alpha=0.35, hatch="//")
        _ax.bar(_i + 0.2, _stored[_v], 0.38, color=_c)
        for _dx, _g in ((-0.2, live[_v]), (0.2, _stored[_v])):
            _ax.annotate(
                f"{_g:.2g}", (_i + _dx, _g), ha="center", va="bottom", fontsize=8
            )
    _ax.bar(
        0, 0, color=viz.GRAY, alpha=0.35, hatch="//", label="live, in this notebook"
    )
    _ax.bar(0, 0, color=viz.GRAY, label="stored benchmark (Numba; BLAS for A @ B)")
    _ax.set_yscale("log")
    _ax.set_xticks(_x, ["ijk", "ikj", "jki", "A @ B (BLAS)"])
    _ax.set(ylabel="GFLOP/s (log)", ylim=(1e-3, 300), title=f"n = {_n}")
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    _py = np.array([live[_v] for _v in _orders])
    _nb = np.array([_stored[_v] for _v in _orders])
    _speedup = _nb / _py  # the same loop order, compiled against interpreted
    _spread_py = _py.max() / _py.min()
    _spread_nb = _nb.max() / _nb.min()
    # the interpreted orders do the same interpreter work up to a few index
    # operations; a spread close to the compiled one means a busy machine
    _steady = _spread_py < min(1.5, _spread_nb)
    live_steady = bool(_steady)
    _common = [
        _n2
        for _n2 in SIZES.series("jki")[0]
        if at("ikj", _n2) is not None and at("jki", _n2) is not None
    ]
    _gap, _n_gap = max((at("ikj", _n2) / at("jki", _n2), _n2) for _n2 in _common)
    _pow2 = _n_gap & (_n_gap - 1) == 0
    _near = min(
        (_n2 for _n2 in _common if _n2 & (_n2 - 1)), key=lambda _n2: abs(_n2 - _n_gap)
    )
    _gap_text = f"it reaches {_gap:.0f}× at $n = {_n_gap}$" + (
        f", a power of two, where the column walk also hits the cache-set"
        f" conflicts of 4.3; at $n = {_near}$ it is"
        f" {at('ikj', _near) / at('jki', _near):.1f}×"
        if _pow2
        else ""
    )
    _how = (
        "once"
        if _rounds == 1
        else f"in {_rounds} interleaved rounds, best of the rounds"
    )
    if _steady:
        _interp = f"""Interpreted, the three orders run at
    {_py.min():.3f}–{_py.max():.3f} GFLOP/s, within a factor
    {_spread_py:.2f} of each other: every single `C[i, j] += a * B[k, j]`
    costs dozens of interpreter operations, and that overhead hides the
    memory access pattern."""
        _notice = """you cannot study the cache in an interpreter. The
    benchmarks therefore compile the kernels, and the browser can only show
    their stored results."""
    else:
        _interp = f"""Interpreted, the three orders ran at
    {_py.min():.3f}–{_py.max():.3f} GFLOP/s in this run, a factor
    {_spread_py:.1f} apart. They do the same interpreter work up to a few
    index operations, so a spread this large is a sign that the machine was
    busy during the measurement: run the cell again when it is idle."""
        _notice = """compiled, the loop order decides the speed; the
    interpreted timings of this run look disturbed, so they cannot show
    how much it matters in an interpreter."""
    mo.vstack(
        [
            mo.md(rf"""
    ## 1. Interpreter overhead (live)

    The three loop orders as plain Python, timed right now in this notebook
    (in the browser: Python compiled to WebAssembly), next to the stored
    Numba timings of the same source and `A @ B`. Every live bar is
    measured {_how}, each measurement repeating the call for at least
    20 ms.
    """),
            _fig,
            mo.md(rf"""
    {_interp} Compiled, the same loop order is
    {_speedup.min():.0f}–{_speedup.max():.0f}× faster, and now the order
    matters: at $n = {_n}$ ikj beats jki by a factor
    {_stored["ikj"] / _stored["jki"]:.1f}, and over the sizes of chapter 8,
    experiment 4.1, {_gap_text}. BLAS is another
    {_stored["blas"] / _nb.max():.1f}× above the best compiled loop.
    The live `A @ B` reaches {live["blas"]:.1f} GFLOP/s here, i.e.
    {live["blas"] / _stored["blas"]:.0%} of the stored native BLAS; in the
    browser NumPy is compiled to WebAssembly without a tuned BLAS, so this
    bar drops far below the stored one.

    **What to notice:** {_notice}
    """),
        ]
    )
    return live, live_steady


@app.cell
def _(hw, mo):
    PARALLEL = hw.load_results("parallel")
    par_n = mo.ui.dropdown(
        options={str(_n): _n for _n in sorted({_r.n for _r in PARALLEL.records})},
        value=str(max(_r.n for _r in PARALLEL.records)),
        label="grid size N",
    )
    mo.vstack(
        [
            mo.md(rf"""
    ## 2. Parallel sweeps

    ### 2.1 Jacobi vs. Gauss–Seidel (stored measurements)

    Chapter 6 found Gauss–Seidel twice as fast as Jacobi *per sweep*. On a
    multicore CPU the picture changes: a Jacobi sweep reads only old
    values, so all rows can be updated at the same time (`prange` in
    `jacobi_sweep_kernel`). Lexicographic Gauss–Seidel needs the new value
    of the left and upper neighbour first, so it is sequential in this loop
    order (only a wavefront along the anti-diagonals could run in
    parallel).
    **Red-black** Gauss–Seidel splits the grid like a chessboard; every
    colour only has neighbours of the other colour, so each half sweep is
    as parallel as Jacobi and the method still converges like Gauss–Seidel.

    Measured with Numba on {PARALLEL.meta.get("cpu", "an unknown CPU")}
    with 1 to {PARALLEL.meta.get("threads_available", "?")} threads (power
    profile: {PARALLEL.meta.get("power_profile", "unknown")}), as million
    point updates per second (benchmarks/bench_parallel.py).
    """),
            par_n,
        ]
    )
    return PARALLEL, par_n


@app.cell(hide_code=True)
def _(PARALLEL, mo, np, par_n, plt, viz):
    _N = par_n.value

    def _rate(variant):
        _recs = sorted(
            (_r for _r in PARALLEL.records if _r.variant == variant and _r.n == _N),
            key=lambda _r: _r.block,
        )
        return (
            np.array([_r.block for _r in _recs]),
            np.array([_N * _N / _r.median_s / 1e6 for _r in _recs]),
        )

    _tj, _rj = _rate("jacobi")
    _tr, _rr = _rate("red_black")
    _, _rg = _rate("gauss_seidel")
    _rb = _rr / (_rj / 2)  # red-black progress relative to Jacobi

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax1.plot(_tj, _rj, "o-", color=viz.COLORS["jacobi"], label="Jacobi")
    _ax1.plot(_tr, _rr, "o-", color=viz.COLORS["gauss_seidel"], label="red-black GS")
    _ax1.axhline(
        _rg[0],
        color=viz.COLORS["sor"],
        linestyle="--",
        label="lexicographic GS (1 thread)",
    )
    _ax1.set(
        xlabel="threads",
        ylabel="million updates / s",
        ylim=(0, 1.3 * max(_rj.max(), _rr.max(), _rg[0])),
        title=f"Throughput, N = {_N}",
    )
    # one row above the curves: the dashed line runs low across the panel
    _ax1.legend(fontsize=8, loc="upper center", ncol=3)

    # per unit of convergence: GS needs about half the sweeps of Jacobi
    _ax2.plot(_tj, _rj / 2, "o-", color=viz.COLORS["jacobi"], label="Jacobi / 2")
    _ax2.plot(_tr, _rr, "o-", color=viz.COLORS["gauss_seidel"], label="red-black GS")
    _ax2.axhline(
        _rg[0], color=viz.COLORS["sor"], linestyle="--", label="lexicographic GS"
    )
    _ax2.set(
        xlabel="threads",
        ylabel="million points / s, in GS sweeps",
        ylim=(0, 1.3 * max(_rj.max() / 2, _rr.max(), _rg[0])),
        title="Progress per second (GS sweep = 2 Jacobi sweeps)",
    )
    _ax2.legend(fontsize=8, loc="upper center", ncol=3)
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    With one thread: Jacobi {_rj[0]:.0f}, red-black {_rr[0]:.0f},
    lexicographic Gauss–Seidel {_rg[0]:.0f} million updates per second; best
    Jacobi rate {_rj.max():.0f} at {_tj[np.argmax(_rj)]} threads.

    **What to notice:** even on *one* core Jacobi is several times faster
    per update than lexicographic Gauss–Seidel. Its inner loop has no
    dependency from one point to the next, so the compiler vectorises it
    (several points per instruction); Gauss–Seidel's loop-carried dependency
    forbids that. Red-black lies in between: it is independent within a
    colour but walks memory with stride 2, twice per sweep.

    More threads help only up to a point. A sweep does 6 flops per grid
    point and streams 24 bytes for it ($u$, $f$ and the output), far too
    little arithmetic to keep the cores busy once the grid does not fit
    into the caches (N = 4096: {3 * 8 * 4096**2 / 2**20:.0f} MiB). Such a
    kernel is limited by memory bandwidth, the same memory wall as in
    chapter 8, experiment 4.1. These stored runs flatten earlier than that
    limit: they were taken in power-saver mode, unpinned, on a hybrid CPU
    where some threads run on slower efficiency cores, and the small grid
    flattens too although it fits into L2. Rerun the benchmark on AC power
    with the performance profile for clean numbers.

    In convergence terms (right), red-black reaches {_rb.min():.2f} to
    {_rb.max():.2f} times the progress of Jacobi at this grid size, while
    lexicographic Gauss–Seidel, the better method on paper, is by far the
    slowest in practice.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(PARALLEL, hw, mo, np, par_n, plt, viz):
    _N = par_n.value
    _recs = sorted(
        (_r for _r in PARALLEL.records if _r.variant == "jacobi" and _r.n == _N),
        key=lambda _r: _r.block,
    )
    _p = np.array([_r.block for _r in _recs], dtype=float)
    _S = _recs[0].median_s / np.array([_r.median_s for _r in _recs])
    _f = hw.fit_amdahl(_p, _S)
    _e = hw.karp_flatt(_S[1:], _p[1:])
    _pp = np.linspace(1, _p.max(), 200)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax1.plot(
        _pp, _pp, color=viz.COLORS["reference"], linestyle=":", label="ideal S = p"
    )
    _ax1.plot(
        _pp,
        hw.amdahl_speedup(_f, _pp),
        color=viz.COLORS["amdahl"],
        label=f"Amdahl fit, f = {_f:.2f}",
    )
    _ax1.plot(_p, _S, "o", color=viz.COLORS["measured"], label="measured (Jacobi)")
    _ax1.set(
        xlabel="threads p",
        ylabel="speedup S(p) = T(1) / T(p)",
        ylim=(0, max(4.0, 1.2 * _S.max())),
        title=f"Strong scaling, N = {_N}",
    )
    _ax1.legend(fontsize=8)
    _ax2.plot(_p[1:], _e, "o-", color=viz.COLORS["measured"])
    _ax2.axhline(_f, color=viz.COLORS["amdahl"], linestyle="--", label="Amdahl fit")
    _ax2.set(
        xlabel="threads p",
        ylabel="serial fraction e(p)",
        ylim=(0, None),
        title="Karp–Flatt: Amdahl's law solved for f",
    )
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    _trend = (
        "grows"
        if _e[-1] > 1.2 * _e[0]
        else "falls"
        if _e[-1] < 0.8 * _e[0]
        else "stays roughly level"
    )
    if 1 / max(_f, 1e-9) < _S.max():
        _bound = f"""{_f:.2f}, but then Amdahl would allow at most
    {1 / max(_f, 1e-9):.1f}×, less than the measured {_S.max():.2f}×: the
    speedup rises and falls again, which Amdahl's law cannot describe, so
    the fit is poor for this grid."""
    else:
        _bound = f"""{_f:.2f}, so Amdahl allows at most
    {1 / max(_f, 1e-9):.1f}× however many threads."""
    mo.vstack(
        [
            mo.md(r"""
    ### 2.2 How far can it scale? Amdahl's law and the Karp–Flatt metric

    If a fraction $f$ of the one-thread run time is serial, $p$ threads
    give at most

    $$S(p) = \frac{1}{f + (1 - f)/p} < \frac{1}{f}$$

    (**Amdahl's law**, strong scaling: same problem, more threads). Solved
    for $f$, one measurement $S(p)$ gives the **Karp–Flatt metric**
    $e(p) = (1/S - 1/p)/(1 - 1/p)$. For a code with a truly fixed serial
    part, $e(p)$ is the same for every $p$. If $e(p)$ grows with $p$, the
    loss comes from an overhead that grows with the thread count instead.
    (Gustafson's law, $S = f' + (1 - f')p$ with $f'$ the serial fraction
    of the run on $p$ threads, answers the other question: how much larger
    a problem $p$ threads solve in the same time.)
    """),
            _fig,
            mo.md(rf"""
    For N = {_N}: best measured speedup {_S.max():.2f} at
    {int(_p[np.argmax(_S)])} threads; the fitted serial fraction is
    {_bound} Here $e(p)$ {_trend} from {_e[0]:.2f} to {_e[-1]:.2f}.

    **What to notice:** a Jacobi sweep has no serial part at all, every row
    is independent, yet the fit claims a large one. The "serial fraction"
    therefore measures something else that the threads share or that grows
    with their number: in these runs (power profile
    {PARALLEL.meta.get("power_profile", "unknown")}) the power limit and the
    slower efficiency cores (2.1), memory bandwidth on a machine whose
    threads reach it, and the cost of starting threads. A Karp–Flatt value that
    is large or rising is the signal to look for such a shared bottleneck
    instead of adding cores. Values above 1 mean the parallel run is *slower* than one
    thread: for the smallest grid, starting and synchronising threads costs
    more than a whole sweep.
    """),
        ]
    )
    return


@app.cell
def _():
    from numprog.part1.ch08_hardware import ecm

    return (ecm,)


@app.cell(hide_code=True)
def _(ecm, mo, plt, viz):
    from matplotlib.patches import Rectangle as _Rectangle

    _flynn_rows = []
    for _i, _d in ((1, 1), (1, 8), (8, 1), (8, 8)):
        _cls = ecm.flynn_class(_i, _d)
        _name, _meaning = ecm.FLYNN[_cls].split(": ", 1)
        _flynn_rows.append(f"| **{_cls}** | {_i} × {_d} | {_name}: {_meaning} |")
    _flynn_table = "\n".join(
        [
            "| class | instruction × data streams | meaning |",
            "|---|---|---|",
            *_flynn_rows,
        ]
    )
    _memory_table = "\n".join(
        [
            "| memory model | meaning |",
            "|---|---|",
            *(f"| **{_k}** | {_v} |" for _k, _v in ecm.MEMORY_MODELS.items()),
        ]
    )

    def _box(ax, x, y, w, h, label, role):
        _fill = viz.COLORS[role]
        ax.add_patch(
            _Rectangle((x, y), w, h, facecolor=_fill, edgecolor=viz.COLORS["guide"])
        )
        _ink = viz.SURFACE if role == "compute" else viz.TEXT_SECONDARY
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=_ink)

    def _socket(ax, x0, width, cores, memory_label):
        _w = width / cores
        for _k in range(cores):
            _x = x0 + _k * _w + 0.1
            _box(ax, _x, 4.2, _w - 0.2, 1.0, "C", "compute")
            ax.plot([_x + (_w - 0.2) / 2] * 2, [4.2, 3.2], color=viz.COLORS["guide"])
        ax.plot([x0 + 0.1, x0 + width - 0.1], [3.2, 3.2], color=viz.COLORS["guide"])
        ax.plot([x0 + width / 2] * 2, [3.2, 2.2], color=viz.COLORS["guide"])
        _box(ax, x0 + 0.3, 1.0, width - 0.6, 1.2, memory_label, "shade")

    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.0))
    _socket(_axes[0], 1.0, 8.0, 4, "memory")
    _socket(_axes[1], 0.3, 4.2, 2, "memory 0")
    _socket(_axes[1], 5.5, 4.2, 2, "memory 1")
    _axes[1].annotate(
        "",
        xy=(5.6, 3.2),
        xytext=(4.4, 3.2),
        arrowprops={"arrowstyle": "<->", "color": viz.COLORS["comm"], "lw": 2},
    )
    _axes[1].text(5.0, 3.5, "link", ha="center", color=viz.COLORS["comm"])
    _socket(_axes[2], 0.3, 4.2, 2, "memory 0")
    _socket(_axes[2], 5.5, 4.2, 2, "memory 1")
    _axes[2].plot(
        [2.4, 2.4, 7.6, 7.6], [1.0, 0.3, 0.3, 1.0], color=viz.COLORS["comm"], lw=2
    )
    _axes[2].text(5.0, 0.5, "network (messages)", ha="center", color=viz.COLORS["comm"])
    _titles = (
        "UMA: one memory, one bus",
        "ccNUMA: one address space,\none memory per socket",
        "distributed: one address\nspace per node",
    )
    for _ax, _title in zip(_axes, _titles, strict=True):
        _ax.set(xlim=(0, 10), ylim=(0, 5.6))
        _ax.set_title(_title, fontsize=10)
        _ax.axis("off")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 2.3 Who runs what, and who sees which memory

    The speedups of 2.1 came from several cores running the same sweep on
    different rows. Two old classifications name what kind of parallelism
    that is. **Flynn's taxonomy** counts the instruction streams and the
    data streams a machine works on at the same time:
    """),
            mo.md(_flynn_table),
            mo.md(rf"""
    A modern CPU is both SIMD and MIMD at once: each core is MIMD with
    respect to the others, and inside a core the AVX units are SIMD
    ({ecm.TEACHING_MACHINE.simd_doubles} doubles per instruction on the
    machine of 3.2). The second question is what a core
    can *address*. With **shared memory** every core can load every
    address; with **distributed memory** it can only load its own node's
    memory and has to ask for the rest in a message (MPI). Between
    the two sits the machine of most servers: one address space, but each
    socket owns part of the memory.
    """),
            mo.md(_memory_table),
            _fig,
            mo.md(r"""
    The ccNUMA picture explains section 3.3: the program sees one memory,
    but a load from the other socket's memory crosses the link, which is
    slower and shared. Threads assume shared memory; MPI works on all
    three. Both are the subject of the follow-up project,
    [Numerics Simulator](https://lukapiljic.github.io/numerics-simulator/).
    """),
        ]
    )
    return


@app.cell
def _(mo):
    roof_n = mo.ui.dropdown(
        options=["768", "1000", "1536"], value="1000", label="matrix size n"
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 3. Performance models

    ### 3.1 ★ The roofline: one picture for all kernels (stored measurements)

    A kernel that does $I$ flops per byte it moves (its *arithmetic
    intensity*) can never run faster than $\min(P, I \cdot B)$: the peak
    compute rate $P$ of the core, or the rate $I \cdot B$ at which memory of
    bandwidth $B$ can feed it. On log-log axes that is a slanted roof
    (memory-bound) meeting a flat roof (compute-bound) at the *ridge
    point* $I = P / B$.

    Both roofs come from the stored measurements: $P$ = single-thread BLAS
    (the best matrix product available), $B$ = the stride-8 sum over the
    largest array of the memory warm-up in chapter 8, which pulls every
    cache line from DRAM. The intensities assume ideal reuse
    (`kernel_counts`: every input loaded once, every output stored once):
    a sum does 1 flop per 8 bytes, a
    Jacobi sweep 6 flops per 24 bytes, a matrix product $2n^3$ flops per
    $24 n^2$ bytes, $n/12$.
    """),
            roof_n,
        ]
    )
    return (roof_n,)


@app.cell(hide_code=True)
def _(LABEL, MEMORY, PARALLEL, SIZES, at, hw, mo, np, plt, roof_n, viz):
    _n = int(roof_n.value)
    # P: the best single-thread BLAS rate at any size, so no point lies above
    _bn, _bg = SIZES.series("blas")
    _peak, _n_peak = float(_bg.max()), int(_bn[_bg.argmax()])
    _big = max(_r.n for _r in MEMORY.records)

    def _time(variant, size):
        return next(
            _r.median_s
            for _r in MEMORY.records
            if _r.variant == variant and _r.n == size
        )

    _bw = hw.bandwidth_gbs(_big, _time("stride8", _big))
    # one chain of dependent scalar adds: the best stride-1 rate at any size,
    # and the range of rates over the arrays that fit into the caches
    _l3 = int(MEMORY.meta.get("l3_bytes", 0) or 0)
    _s1 = [_r for _r in MEMORY.records if _r.variant == "stride1"]
    _chain = max((_r.n / 8) / _r.median_s / 1e9 for _r in _s1)
    _in_cache = [(_r.n / 8) / _r.median_s / 1e9 for _r in _s1 if _r.n <= _l3]
    if not _in_cache:  # the header did not report the L3 size
        _in_cache = [_chain]
    _ridge = hw.ridge_intensity(_peak, _bw)

    _points = {
        "sum, 256 MiB": (
            0.125,
            (_big / 8) / _time("stride1", _big) / 1e9,
            viz.TEXT_SECONDARY,
        ),
    }
    _jac = [_r for _r in PARALLEL.records if _r.variant == "jacobi" and _r.n == 4096]
    _flops_jac = hw.kernel_counts("jacobi", 4096)[0]
    _one = next(_r for _r in _jac if _r.block == 1)
    _best = min(_jac, key=lambda _r: _r.median_s)
    _points["Jacobi, N = 4096, 1 thread"] = (
        0.25,
        _flops_jac / _one.median_s / 1e9,
        viz.COLORS["jacobi"],
    )
    _points[f"Jacobi, {_best.block} threads"] = (
        0.25,
        _flops_jac / _best.median_s / 1e9,
        viz.COLORS["jacobi"],
    )
    _ai_mm = hw.arithmetic_intensity("matmul", _n)
    for _v in ("ijk", "jki", "ikj", "blocked", "recursive", "blas"):
        if at(_v, _n) is not None:
            _points[f"{LABEL[_v]}, n = {_n}"] = (_ai_mm, at(_v, _n), viz.COLORS[_v])

    _I = np.logspace(-2, 3, 400)
    _fig, _ax = plt.subplots(figsize=(9, 5))
    _ax.loglog(_I, hw.roofline(_I, _peak, _bw), color=viz.TEXT, linewidth=2.5)
    _ax.axhline(_chain, color=viz.GRAY, linestyle="--", linewidth=1)
    _ax.text(
        0.011,
        _chain * 1.12,
        "one chain of dependent adds (the sum, in cache)",
        color=viz.TEXT_SECONDARY,
        fontsize=9,
    )
    _ax.text(
        0.011,
        _peak * 1.12,
        f"peak P = {_peak:.0f} GFLOP/s (BLAS, 1 core, best at n = {_n_peak})",
        color=viz.TEXT_SECONDARY,
        fontsize=9,
    )
    _ax.text(
        0.02,
        0.02 * _bw * 1.4,
        f"B = {_bw:.0f} GB/s",
        rotation=33,
        color=viz.TEXT_SECONDARY,
        fontsize=9,
    )
    _ax.axvline(_ridge, color=viz.GRAY, linestyle=":", linewidth=1)
    # nine points, four hues: the shape tells them apart; Jacobi on all
    # threads and recursive (which shares blocked's colour) are hollow
    _markers = iter("oDs^v<>hp")
    for _label, (_ai, _perf, _c) in _points.items():
        _hollow = _label.startswith(("Jacobi, " + str(_best.block), "recursive"))
        _ax.plot(
            _ai,
            _perf,
            next(_markers),
            color=_c,
            markersize=8,
            markerfacecolor="none" if _hollow else _c,
            markeredgewidth=1.8 if _hollow else 1.0,
            label=_label,
        )
    _ax.set(
        xlabel="arithmetic intensity [flop / byte]",
        ylabel="GFLOP/s",
        xlim=(0.01, 1000),
        ylim=(0.1, 3 * _peak),
        title="Roofline of one core (stored measurements)",
    )
    _ax.legend(loc="lower right", fontsize=8)
    _fig.tight_layout()

    _pct = {
        _k: 100 * _p / hw.roofline(_a, _peak, _bw)
        for _k, (_a, _p, _) in _points.items()
    }
    _ikj = f"ikj, n = {_n}"
    _blas = f"{LABEL['blas']}, n = {_n}"
    _col = [_pct[f"{_v}, n = {_n}"] for _v in ("ijk", "jki") if at(_v, _n)]
    _cols = (
        "the column-walking orders "
        + (
            f"{min(_col):.0f}–{max(_col):.0f} %"
            if len(_col) > 1
            else f"{_col[0]:.0f} %"
        )
        if _col
        else "the column-walking orders were not measured at this size"
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Ridge point $P/B$ = {_ridge:.1f} flop/byte. Share of the roof reached:
    sum {_pct["sum, 256 MiB"]:.0f} %, Jacobi (1 thread)
    {_pct["Jacobi, N = 4096, 1 thread"]:.0f} %, ikj {_pct[_ikj]:.0f} %,
    BLAS {_pct[_blas]:.0f} % (the roof is its best rate over all sizes, at
    $n = {_n_peak}$).

    **What to notice:** the roofline sorts the kernels into two worlds.
    The **sum** and the **Jacobi sweep** sit left of the ridge: even with
    perfect caching they could not beat $I \cdot B$, a few GFLOP/s,
    whatever the core can do. A memory-bound kernel's ceiling is
    $I \cdot B$, and the cores share one memory bus, so extra threads
    cannot lift it past the bus bandwidth.

    The drawn roof is the bandwidth
    of *one* core. The stored Jacobi points lie below even that, so in
    these power-saver runs the roof is not what stopped them (see 2.1); a
    rerun on AC power, together with a multi-core bandwidth measurement,
    would be needed to see the threads run into it.

    The sum
    meets a second, lower ceiling first: its loop is one chain of additions,
    each waiting for the previous one, so inside the caches it runs at
    {min(_in_cache):.1f}–{max(_in_cache):.1f} GFLOP/s, the smallest
    arrays slowest (the dashed line is the best rate at any size). From DRAM it
    drops further, below both lines: there both limits act at once (eight
    dependent adds per cache line, and the line has to arrive first),
    while the roofline only takes the smaller of the two. It gives upper
    bounds, not predictions.

    The **matrix products** have intensity $n/12$, far right of the ridge:
    on paper they are all compute-bound and could reach the peak. BLAS
    comes close ({_pct[_blas]:.0f} %). The loop orders stay far below it
    (ikj {_pct[_ikj]:.0f} %, {_cols}), because the roofline
    assumes ideal reuse and they do not get it: every cache miss moves
    bytes the model does not count, which lowers the *effective* intensity
    until the kernel is memory-bound after all. Blocking (chapter 8,
    experiment 4.2) and the recursive order win back part of the reuse;
    register blocking and SIMD, which BLAS adds, win the rest. The roofline
    does not say how to make a kernel fast, but it says which roof to aim
    for.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    ecm_kind = mo.ui.dropdown(
        options={
            "STREAM triad": "triad",
            "Jacobi sweep, N = 1000": "jacobi",
            "sum": "sum",
        },
        value="STREAM triad",
        label="kernel",
    )
    ecm_overlap = mo.ui.radio(
        options={"none (take turns)": "none", "full (all at once)": "full"},
        value="none (take turns)",
        label="transfer overlap",
        inline=True,
    )
    ecm_bw = mo.ui.slider(
        10, 80, step=5, value=40, label="memory bandwidth [GB/s]", show_value=True
    )
    mo.md(r"""
    ### 3.2 ★ The ECM model: why one core does not reach the roofline (live model)

    The roofline of 3.1 says what a memory-bound kernel *could* reach,
    $I \cdot B$, but not how many cores it takes. A single core usually gets
    only a fraction of $B$, and a memory-bound kernel saturates after a
    few cores. The **Execution-Cache-Memory (ECM) model** explains how
    both arise by counting cycles.
    Take one *unit of work*: enough iterations that every array moves one
    64-byte cache line (8 iterations for doubles). Then ask how long each
    part of the machine is busy with it:

    - $T_\mathrm{OL}$, the arithmetic, which overlaps with everything else
      (every arithmetic instruction, a lone add or multiply too, takes a
      whole slot of the FMA units);
    - $T_\mathrm{nOL}$, the loads and stores between registers and L1;
    - $T_\mathrm{L1L2}$, $T_\mathrm{L2L3}$, $T_\mathrm{L3Mem}$, moving the
      cache lines one level up, one link at a time (a store first reads its
      line: *write-allocate*).

    On many CPUs the data transfers do not overlap with each other, so a
    core needs

    $$
    T_\mathrm{ECM} = \max\bigl(T_\mathrm{OL},\
    T_\mathrm{nOL} + T_\mathrm{L1L2} + T_\mathrm{L2L3} + T_\mathrm{L3Mem}\bigr)
    $$

    cycles per unit with the data in memory. The usual shorthand lists the
    inputs as `{T_OL || T_nOL | T_L1L2 | T_L2L3 | T_L3Mem} cy` and the
    predictions for data in L1, L2, L3 and memory as
    `{L1 ⌉ L2 ⌉ L3 ⌉ Mem} cy` (the readout of the card). With $n$ cores a unit
    takes $\max(T_\mathrm{ECM}/n,\ T_\mathrm{L3Mem})$ cycles, since the
    memory interface is shared. Performance grows linearly until

    $$n_s = \left\lceil T_\mathrm{ECM} / T_\mathrm{L3Mem} \right\rceil$$

    cores keep the interface busy all the time, and from there on it sits
    exactly on the roofline's memory bound. The machine is a teaching
    socket with round numbers (`ecm.TEACHING_MACHINE`: 2 GHz, 8 cores,
    AVX2 with two FMA units); the bandwidth slider changes only
    $T_\mathrm{L3Mem}$. "Full overlap" is the optimistic opposite: all
    transfers run at the same time and the slowest one decides, which is
    the roofline's assumption applied level by level.
    """)
    return ecm_bw, ecm_kind, ecm_overlap


@app.cell(hide_code=True)
def _(ecm, ecm_bw, ecm_kind, ecm_overlap, mo, plt, viz):
    from dataclasses import replace as _replace

    _base = ecm.TEACHING_MACHINE
    _links = _base.cycles_per_line
    _m = _replace(
        _base,
        cycles_per_line=(
            _links[0],
            _links[1],
            _base.line_bytes * _base.clock_ghz / ecm_bw.value,
        ),
    )
    _n = 1000  # grid width of the Jacobi sweep
    _kernel = ecm.ecm_kernel(ecm_kind.value, _n, _m)
    _ov = ecm_overlap.value
    _other = "full" if _ov == "none" else "none"
    _pred = ecm.ecm_prediction(_kernel, _m, _ov)
    _alt = ecm.ecm_prediction(_kernel, _m, _other)
    _sc = ecm.ecm_scaling(_pred)
    _sa = ecm.ecm_scaling(_alt)
    _ns = _sc.saturation_cores
    _label = {"none": "ECM, no overlap", "full": "ECM, full overlap"}

    _fig, (_ax1, _ax2) = plt.subplots(
        1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    _ax1.plot(
        _sc.cores,
        _sc.roofline_gflops,
        color=viz.COLORS["reference"],
        linewidth=3,
        label="roofline min(n P, I B)",
    )
    _ax1.plot(
        _sa.cores,
        _sa.gflops,
        "o--",
        color=viz.COLORS["faint"],
        label=_label[_other],
    )
    _ax1.plot(
        _sc.cores, _sc.gflops, "o-", color=viz.COLORS["series_2"], label=_label[_ov]
    )
    if _ns <= _m.cores:
        _ax1.axvline(_ns, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
        _ax1.text(
            _ns + 0.1,
            0.08 * _sc.saturated_gflops,
            f"n_s = {_ns}",
            color=viz.COLORS["guide"],
        )
    _ax1.set(
        xlabel="cores",
        ylabel="GFLOP/s",
        ylim=(0, 1.2 * _sc.saturated_gflops),
        xticks=_sc.cores,
        title=f"{_kernel.name} on {_m.cores} cores, B = {_m.bandwidth_gbs:.0f} GB/s",
    )
    _ax1.legend(loc="lower right", fontsize=9)

    # one core, one unit of work: who is busy when
    _parts = [
        ("T_OL", _pred.t_ol, "reference"),
        ("T_nOL", _pred.t_nol, "series_3"),
        ("T_L1L2", _pred.transfers[0], "series_4"),
        ("T_L2L3", _pred.transfers[1], "series_2"),
        ("T_L3Mem", _pred.transfers[2], "series_1"),
    ]
    _start = 0.0
    for _row, (_name, _t, _role) in enumerate(_parts):
        _left = 0.0 if (_row <= 1 or _ov == "full") else _start
        _ax2.barh(_row, _t, left=_left, color=viz.COLORS[_role], height=0.6)
        _ax2.text(
            _left + _t + 0.3, _row, f"{_t:g}", va="center", color=viz.TEXT_SECONDARY
        )
        if _row >= 1:
            _start = _left + _t
    _ax2.axvline(_pred.t_ecm, color=viz.COLORS["guide"], linestyle="--", linewidth=1)
    _ax2.set(
        yticks=range(len(_parts)),
        yticklabels=[_p[0] for _p in _parts],
        xlabel="cycles per unit of work (one core)",
        xlim=(0, 1.25 * max(_pred.t_ecm, _alt.t_ecm)),
        title=f"T_ECM = {_pred.t_ecm:g} cy ({_pred.iterations} iterations)",
    )
    _ax2.invert_yaxis()
    _fig.tight_layout()

    _one = _pred.gflops()
    _share = 100 * _one / _sc.saturated_gflops
    if _ns <= _m.cores:
        _scaling = f"""
    Performance grows linearly until
    $n_s = \\lceil {_pred.t_ecm:g} / {_pred.t_mem:g} \\rceil = {_ns}$ cores
    and is flat from there on, exactly on the roofline's
    {_sc.saturated_gflops:.2f} GFLOP/s: the ECM model and the roofline
    agree once the memory interface is saturated, and differ before it."""
    else:
        _scaling = f"""
    Here $n_s = \\lceil {_pred.t_ecm:g} / {_pred.t_mem:g} \\rceil = {_ns}$
    is more than the {_m.cores} cores of the socket: memory is so fast that
    the cores cannot saturate it, and the roofline's
    {_sc.saturated_gflops:.2f} GFLOP/s is out of reach."""
    # memory transfer the longest term: one core alone saturates memory
    _mem_bound_core = _pred.t_mem >= _pred.t_ecm * (1 - 1e-9)
    if _mem_bound_core:
        _intro = f"""
    One core needs $T_\\mathrm{{ECM}}$ = {_pred.t_ecm:g} cycles per unit
    of work, and the memory interface is busy for all of them
    ($T_\\mathrm{{L3Mem}}$ = {_pred.t_mem:g}): with this rule and this
    bandwidth the memory transfer is the longest term, so a single core
    already saturates memory and reaches the roofline's
    {_sc.saturated_gflops:.2f} GFLOP/s. The roofline (grey) is flat at every
    core count, and the ECM curve lies on it from the first core."""
        _faster = """Then make memory faster: once the memory
    transfer is no longer the longest term, one core falls short of the
    roofline and $n_s$ grows."""
    else:
        _intro = f"""
    One core needs $T_\\mathrm{{ECM}}$ = {_pred.t_ecm:g} cycles per unit
    of work, while the memory interface is busy for only
    $T_\\mathrm{{L3Mem}}$ = {_pred.t_mem:g} of them. So one core reaches
    {_one:.2f} GFLOP/s, {_share:.0f} % of the roofline bound, even though
    the kernel is purely memory-bound. {_scaling} The roofline (grey) is
    flat at every core count because the kernel is memory-bound even on one
    core; it cannot tell that the first cores fall short of it."""
        _faster = """Then make memory faster: the plateau rises,
    but each core speeds up much less, because only one of its terms
    shrinks, so $n_s$ grows."""
    _rows_b, _l1 = 3 * _n * 8, _m.cache_bytes[0]
    _fit = "do not fit" if _rows_b > _l1 / 2 else "fit"
    _u_loads = {1: "once", 2: "twice", 3: "three times"}.get(
        int(_kernel.lines[0] - 3), f"{_kernel.lines[0] - 3:g} times"
    )
    if ecm_kind.value == "jacobi":
        _tri = ecm.ecm_prediction(ecm.ecm_kernel("triad", _n, _m), _m, _ov)
        _tri_plateau = ecm.ecm_scaling(_tri).saturated_gflops
        _vs_triad = (
            f"is {'higher' if _pred.intensity > _tri.intensity else 'not higher'}"
            f" than the triad's ({_tri.intensity:.3f}), and its plateau is"
            f" {_sc.saturated_gflops:.2f} against {_tri_plateau:.2f} GFLOP/s"
        )
        _wa = _pred.mem_bytes / _pred.iterations
        _no_wa = (_pred.mem_bytes - _m.line_bytes) / _pred.iterations
        _kernel_note = f"""
    The Jacobi sweep moves {_kernel.lines[0]:g} lines per unit between L1
    and L2 but {_kernel.lines[2]:g} from memory: three grid rows of {_n}
    doubles ({_rows_b / 1000:.0f} KB) {_fit} into half of the
    {_l1 // 1024} KiB L1, so each line of $u$ comes from L2 {_u_loads}; in
    L2 and L3 the *layer condition* holds and it is loaded once. Its
    intensity, {_pred.intensity:.3f} flop/byte, {_vs_triad}. (3.1 counted
    {_no_wa:g} bytes per point; with the write-allocate of the output it is
    {_wa:g}, hence {_pred.intensity:.3f} instead of
    {_pred.flops / _pred.iterations / _no_wa:.2f}.)"""
    else:
        _side = (
            "far left of the ridge"
            if _pred.intensity < _m.ridge_intensity()
            else "right of the ridge"
        )
        _kernel_note = f"""
    Its intensity is {_pred.intensity:.3f} flop/byte, {_side} at
    {_m.ridge_intensity():.1f}"""
        if _pred.t_ol < _pred.t_ecm:
            _kernel_note += f""": the arithmetic takes only
    $T_\\mathrm{{OL}}$ = {_pred.t_ol:g} of the {_pred.t_ecm:g} cycles and
    is not the bottleneck."""
        else:
            _kernel_note += f""": the arithmetic,
    $T_\\mathrm{{OL}}$ = {_pred.t_ol:g} cycles, sets the pace."""
        if ecm_kind.value == "sum":
            _kernel_note += """ (That assumes a sum vectorised with several
    accumulators; the scalar sum of 3.1 is held back by its dependency
    chain instead.)"""

    viz.experiment(
        [ecm_kind, ecm_overlap, ecm_bw],
        _fig,
        mo.md(f"""
    {_intro}
    {_kernel_note}

    Switch to the other overlap rule: with full overlap one core needs
    {_alt.t_ecm if _ov == "none" else _pred.t_ecm:g} instead of
    {_pred.t_ecm if _ov == "none" else _alt.t_ecm:g} cycles and
    saturates with
    {_alt.saturation_cores if _ov == "none" else _ns} instead of
    {_ns if _ov == "none" else _alt.saturation_cores} cores. Real CPUs lie
    between the two; measuring the single-core bandwidth tells which.
    {_faster}
    """),
        readout=(
            "ECM model → prediction",
            f"{_pred.model_notation} → {_pred.prediction_notation}, n_s = {_ns}",
        ),
    )
    return


@app.cell
def _(ecm, hw, mo):
    numa_sockets = mo.ui.slider(1, 4, value=2, label="sockets", show_value=True)
    numa_link = mo.ui.slider(
        5, 40, step=5, value=20, label="link between sockets [GB/s]", show_value=True
    )
    from dataclasses import replace as _replace

    # all channels, and half of them: the memory link takes twice as long
    _full = ecm.TEACHING_MACHINE
    _links = _full.cycles_per_line
    _channels = (
        _full,
        _replace(_full, cycles_per_line=(_links[0], _links[1], 2 * _links[2])),
    )
    # roofline of the whole socket with all channels and with half of them
    _n_mm = 1000
    _ai = {
        "matmul": hw.arithmetic_intensity("matmul", _n_mm),
        "matvec": hw.arithmetic_intensity("matvec", _n_mm),
    }
    _roof = {
        _k: [float(_mc.roofline(_v)) for _mc in _channels] for _k, _v in _ai.items()
    }
    _mm_roof = (
        f"the full {_roof['matmul'][0]:.0f} GFLOP/s of the socket with all "
        "channels and with half"
        if _roof["matmul"][0] == _roof["matmul"][1]
        else f"{_roof['matmul'][0]:.0f} and {_roof['matmul'][1]:.0f} GFLOP/s"
    )
    mo.md(
        r"""
    ### 3.3 ccNUMA: where the pages live (live model)

    A server with several sockets is a ccNUMA machine (2.3): one address
    space, one memory interface per socket. The operating system places a
    page on the socket of the thread that *first writes* it. If one thread
    initialises an array (serial-init) and many threads then work on it,
    every page sits on socket 0: the other sockets reach it through the
    link, and all of them share socket 0's memory interface. If every
    thread initialises the part it will later use (first-touch), every
    socket streams from its own memory.

    The model below runs the STREAM triad on every core of
    `ecm.TEACHING_MACHINE`, one socket per memory: a thread asks for the
    single-core ECM bandwidth of 3.2, a socket's memory delivers at most
    $B$, the link carries at most the chosen bandwidth.

    $B$ itself is the sum over the socket's **memory channels**, the
    independent paths to its memory modules. A board with only half of its
    channels populated has half the $B$: a memory-bound kernel (the triad,
    or a multi-threaded matrix product without enough cache reuse) then
    saturates the socket at half the bandwidth and with no more cores (in the
    ECM model of 3.2 the memory transfer time doubles and $T_{ECM}$ grows
    by less, so $n_s = \lceil T_{ECM} / T_{L3Mem} \rceil$ cannot grow and
    usually drops). For the triad on `ecm.TEACHING_MACHINE` without overlap:
    """
        + ", ".join(
            f"$B = {_mc.bandwidth_gbs:.0f}$ GB/s saturates at "
            f"$n_s = {ecm.ecm_prediction('triad', _mc).saturation_cores}$ cores"
            for _mc in _channels
        )
        + rf""". Count the channels before comparing two machines.

    A product with enough cache reuse does not notice. At $n = {_n_mm}$ a
    matrix product does {_ai["matmul"]:.0f} flops per byte of compulsory
    traffic (`kernel_counts`), far right of the ridge
    ({_channels[0].ridge_intensity():.1f} flop/byte with all channels,
    {_channels[1].ridge_intensity():.1f} with half), so the roofline
    allows {_mm_roof}. A matrix-vector product of the same size, at
    {_ai["matvec"]:.4f} flop/byte, drops from {_roof["matvec"][0]:.1f} to
    {_roof["matvec"][1]:.1f} GFLOP/s.
    """
    )
    return numa_link, numa_sockets


@app.cell(hide_code=True)
def _(ecm, mo, np, numa_link, numa_sockets, plt, viz):
    _m = ecm.TEACHING_MACHINE
    _s = numa_sockets.value
    _link = float(numa_link.value)
    _per = np.arange(1, _m.cores + 1)
    _threads = _s * _per
    _ft = ecm.numa_bandwidth("first-touch", _s, _per, _m, link_gbs=_link)
    _si = ecm.numa_bandwidth("serial-init", _s, _per, _m, link_gbs=_link)
    _big = _m.bandwidth_gbs

    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.axhline(_big, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax.text(
        _threads[-1],
        _big * 1.03,
        "one socket's memory",
        ha="right",
        va="bottom",
        color=viz.COLORS["guide"],
    )
    _ax.plot(_threads, _ft, "o-", color=viz.COLORS["series_2"], label="first-touch")
    _ax.plot(_threads, _si, "s--", color=viz.COLORS["series_1"], label="serial-init")
    _ax.set(
        xlabel=f"threads ({_s} socket{'s' if _s > 1 else ''} × threads per socket)",
        ylabel="memory bandwidth [GB/s]",
        ylim=(0, 1.15 * _s * _big),
        xticks=_threads,
        title=f"STREAM triad on {_s} socket{'s' if _s > 1 else ''}",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    _b1 = float(ecm.numa_bandwidth("first-touch", 1, [1], _m)[0])
    _sat = int(_per[np.argmax(_ft / _s >= _big)])
    if _s == 1:
        _note = f"""
    With one socket the two curves coincide: there is only one memory, so
    it does not matter who wrote the pages. One thread streams
    {_b1:.1f} GB/s (the single-core ECM bandwidth of 3.2), and from
    {_sat} threads on the socket's {_big:.0f} GB/s are used up. Add a
    second socket.
    """
    else:
        if _si[0] < _ft[0] - 1e-9 and np.isclose(_si[0], _big):
            _few = f"""With one thread per socket serial-init reaches
    {_si[0]:.1f} GB/s instead of {_ft[0]:.1f}: all {_s} threads share socket
    0's {_big:.0f} GB/s memory, which caps them before the {_link:.0f} GB/s
    link does."""
        elif _si[0] < _ft[0] - 1e-9:
            _few = f"""With one thread per socket serial-init reaches
    {_si[0]:.1f} GB/s instead of {_ft[0]:.1f}: the remote threads share the
    {_link:.0f} GB/s link."""
        else:
            _few = f"""With one thread per socket both reach {_si[0]:.1f}
    GB/s: the {_link:.0f} GB/s link still carries the remote traffic.
    Narrow it to see the link become the first limit."""
        _note = f"""
    With first-touch every socket streams from its own memory, and the
    node reaches {_ft[-1]:.0f} GB/s, {_s} × the {_big:.0f} GB/s of one
    socket. With serial-init all pages sit on socket 0: however many
    threads run, the whole node gets at most {_si[-1]:.0f} GB/s, the
    bandwidth of a single socket, {_ft[-1] / _si[-1]:.0f}× less. {_few}
    The fix costs nothing: initialise the arrays in a parallel loop with
    the same schedule as the compute loop, so that every thread
    first-touches its own part. A program that runs fine on a one-socket
    laptop can lose most of a server this way.
    """

    viz.experiment(
        [numa_sockets, numa_link],
        _fig,
        mo.md(_note),
        readout=(
            "full node: first-touch / serial-init",
            f"{_ft[-1]:.0f} / {_si[-1]:.0f} GB/s",
        ),
    )
    return


@app.cell(hide_code=True)
def _(MEMORY, PARALLEL, hw, live, live_steady, mo):
    _orders = ("ijk", "ikj", "jki")
    _spread = max(live[_v] for _v in _orders) / min(live[_v] for _v in _orders)
    if live_steady:
        _interp = (
            "Interpreted, the three loop orders ran within a factor"
            f" {_spread:.2f} of each other in section 1"
        )
    else:
        _interp = (
            "Interpreted, every loop order pays the same overhead per element"
            " access (this run's live timings look disturbed, see section 1)"
        )
    # Jacobi at its best against the single-core bandwidth of 3.1
    _big = max(_r.n for _r in MEMORY.records)
    _t8 = next(
        _r.median_s for _r in MEMORY.records if _r.variant == "stride8" and _r.n == _big
    )
    _bw = hw.bandwidth_gbs(_big, _t8)
    # the largest grid, the one that streams from memory (as in 3.1)
    _nj = max(_r.n for _r in PARALLEL.records if _r.variant == "jacobi")
    _jac = [_r for _r in PARALLEL.records if _r.variant == "jacobi" and _r.n == _nj]
    _best = min(_jac, key=lambda _r: _r.median_s)
    _profile = PARALLEL.meta.get("power_profile", "unknown")
    _jac_gbs = hw.kernel_counts("jacobi", _best.n)[1] / _best.median_s / 1e9
    if _jac_gbs < _bw:
        _scaling = (
            "**A memory-bound kernel stops scaling at the latest when the"
            " memory bus is full; the stored Jacobi runs flattened earlier.**"
            f" At its best (N = {_best.n}, {_best.block} threads) Jacobi moved"
            f" {_jac_gbs:.1f} GB/s, less than the {_bw:.1f} GB/s that one core"
            " pulls from memory (3.1). What stopped it was not the bus but a"
            " shared limit such as the power budget or the slower efficiency"
            f" cores (power profile of the runs: {_profile})."
            " Jacobi has no serial part, so a large or rising Karp–Flatt value"
            " points to such a shared bottleneck (power limit, slower cores,"
            " bandwidth), not to serial code."
        )
    else:
        _scaling = (
            "**A memory-bound kernel stops scaling when the memory bus is full,"
            " whatever the core count.** At its best"
            f" (N = {_best.n}, {_best.block} threads) Jacobi moved"
            f" {_jac_gbs:.1f} GB/s, at least the {_bw:.1f} GB/s of one core"
            " (3.1). Jacobi has no serial part, so a large or rising"
            " Karp–Flatt value points to a shared bottleneck (bandwidth, power"
            " limit, slower cores), not to serial code."
        )
    mo.md(rf"""
    ## 4. Takeaways

    1. **An interpreter hides the memory hierarchy.** {_interp}; only
       compiled code shows the cache effects, which is why the benchmarks
       use Numba.
    2. {_scaling}
    3. **Performance models give bounds and explain the gap to them.** The
       roofline sorts kernels into memory-bound and compute-bound; the ECM
       model counts cycles per cache line and predicts how many cores
       saturate the memory interface; on ccNUMA machines the page placement
       decides whether all sockets' memory is used.
    """)
    return


if __name__ == "__main__":
    app.run()
