import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 8 - Hardware-Aware Numerics",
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
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()

    # stored measurements (benchmarks/bench_matmul.py, Numba, one pinned core)
    SIZES = hw.load_results("matmul_sizes")
    BLOCKS = hw.load_results("matmul_blocks")
    META = SIZES.meta

    def meta_int(key):
        """Integer value from the benchmark header, None if not reported."""
        try:
            return int(META[key])
        except (KeyError, ValueError):
            return None

    CACHES = {"L1": meta_int("l1d_bytes"), "L2": meta_int("l2_bytes")}
    CACHES["L3"] = meta_int("l3_bytes")
    LABEL = {
        "ijk": "ijk",
        "ikj": "ikj",
        "jki": "jki",
        "blocked": f"blocked, b = {META.get('best_block', '?')}",
        "recursive": f"recursive, leaf = {META.get('best_leaf', '?')}",
        "blas": "BLAS, 1 thread",
    }
    STYLE = {
        "ijk": {"marker": "o"},
        "ikj": {"marker": "o"},
        "jki": {"marker": "o"},
        "blocked": {"marker": "o"},
        "recursive": {"marker": "s", "linestyle": "--", "markerfacecolor": "none"},
        "blas": {"marker": "none", "linestyle": "--", "linewidth": 2.2},
    }
    HARDWARE = (
        f"{META.get('cpu', 'unknown CPU')}, pinned to core "
        f"{META.get('pinned_cpu', '?')}, {META.get('blas', 'BLAS')} with "
        f"{META.get('blas_threads', '?')} thread(s), Numba {META.get('numba', '?')}, "
        f"measured {META.get('date', '?')}"
    )

    def fmt_bytes(b):
        """48 KiB, 3 MiB, ... for a byte count (or 'not reported')."""
        if b is None:
            return "not reported"
        for unit, size in (("MiB", 2**20), ("KiB", 2**10)):
            if b >= size:
                return f"{b / size:g} {unit}"
        return f"{b} B"

    def at(variant, n):
        """Stored GFLOP/s of a variant at size n (None if not measured)."""
        return dict(zip(*SIZES.series(variant), strict=True)).get(n)

    MEMORY = hw.load_results("memory")  # benchmarks/bench_memory.py

    def memory_series(variant):
        """(array size in bytes, median seconds per call) of one memory kernel."""
        recs = sorted(
            (r for r in MEMORY.records if r.variant == variant), key=lambda r: r.n
        )
        return np.array([r.n for r in recs]), np.array([r.median_s for r in recs])

    def level_latency():
        """Median measured ns per dependent load well inside each level."""
        _b, _t = memory_series("chase")
        _ns = _t / (_b / 8) * 1e9
        if None in CACHES.values():
            return {}
        _l1, _l2, _l3 = CACHES["L1"], CACHES["L2"], CACHES["L3"]
        _bands = {
            "L1": (0, _l1 / 2),
            "L2": (2 * _l1, _l2 / 2),
            "L3": (2 * _l2, _l3 / 2),
            "RAM": (4 * _l3, np.inf),
        }
        _out = {}
        for _lvl, (_lo, _hi) in _bands.items():
            _sel = (_b >= _lo) & (_b <= _hi)
            if _sel.any():
                _out[_lvl] = float(np.median(_ns[_sel]))
        return _out

    LATENCY = level_latency()

    return (
        BLOCKS,
        CACHES,
        HARDWARE,
        LABEL,
        LATENCY,
        META,
        SIZES,
        STYLE,
        at,
        fmt_bytes,
        inspect,
        memory_series,
        meta_int,
        np,
        plt,
    )


@app.cell(hide_code=True)
def _(LABEL, SIZES, mo):
    _all = [_g for _v in LABEL for _g in SIZES.series(_v)[1]]
    mo.md(rf"""
    # Chapter 8 · Hardware-Aware Numerics

    Chapters 1–7 counted flops. This chapter measures time, and finds that
    the same $2n^3$ flops of a matrix product run anywhere between
    {min(_all):.2f} GFLOP/s and {max(_all):.0f} GFLOP/s on one core of the
    same laptop. The arithmetic is
    identical every time; what differs is how the data moves.

    **In this chapter**

    - how a matrix lies in memory, and why the order of three loops
      changes the speed;
    - arithmetic intensity and the roofline: when memory, not arithmetic,
      sets the pace;
    - blocking and recursion: matrix products that reuse what sits in the
      cache;
    - space-filling curves (Hilbert, Peano, Morton) and the Peano product,
      measured in a cache simulator.

    *Experiments 4.4–4.7 compute live; the warm-up and 4.1–4.3 plot
    measurements stored with the package. All plots update with the
    widgets.*
    """)
    return


@app.cell(hide_code=True)
def _(CACHES, LATENCY, META, at, fmt_bytes, mo):
    def _lat(level):
        return "–" if level not in LATENCY else f"{LATENCY[level]:.1f} ns"

    # one load from main memory in units of arithmetic, at measured speeds
    _n = 1000
    _speed = {_v: at(_v, _n) for _v in ("ikj", "blocked", "recursive", "blas")}
    _ram = LATENCY.get("RAM", 100.0)
    _flops_per_load = round(_ram * _speed["blas"], -2)  # ns * GFLOP/s = flops

    _text = mo.md(rf"""
    ## 1. Problem and intuition

    A modern core finishes several fused multiply-adds per clock cycle, tens
    of flops per nanosecond. A value that has to come from main memory takes
    on the order of 100 ns to arrive. If every operand came from RAM the core
    would spend more than 99 % of its time waiting: the **memory wall**.

    The hardware answers with a hierarchy of small, fast memories close to
    the core. The sizes below are read from the header of the stored
    benchmark files, i.e. from the machine that produced them
    ({META.get("cpu", "unknown CPU")}), and the latencies were measured on
    it by chasing pointers through arrays of growing size (the warm-up
    experiment in section 4).

    | level | size on this machine | measured latency per load |
    |---|---|---|
    | registers | a few hundred bytes | 0 cycles |
    | L1 data cache (per core) | {fmt_bytes(CACHES["L1"])} | {_lat("L1")} |
    | L2 cache (per core) | {fmt_bytes(CACHES["L2"])} | {_lat("L2")} |
    | L3 cache (shared) | {fmt_bytes(CACHES["L3"])} | {_lat("L3")} |
    | main memory | gigabytes | {_lat("RAM")} |

    Memory moves in **cache lines** of {META.get("line_bytes", "64")} bytes,
    i.e. 8 doubles. Loading one double brings its seven neighbours along for
    free, which pays off only if the program uses them next (**spatial
    locality**). A value used again soon is still in a cache (**temporal
    locality**). Fast numerical code is code that has both.
    """)
    _aside = mo.accordion(
        {
            "What one trip to memory costs, in flops": mo.md(rf"""
    One load from main memory takes {_ram:.0f} ns on this machine when the
    next address depends on the loaded value. In the same time the core
    could do about {_flops_per_load:,.0f} flops, at the
    {_speed["blas"]:.0f} GFLOP/s that the library product (BLAS) reaches at
    $n = {_n}$. So a program with one such load per
    {_flops_per_load:,.0f} flops already spends half of its time waiting.

    The name "memory wall" was made popular by W. A. Wulf and S. A. McKee
    (*Hitting the memory wall*, ACM SIGARCH Computer Architecture News 23,
    1995).
    Regular access is much cheaper than this worst case: the hardware
    recognises a walk through neighbouring lines and fetches them ahead of
    time, as the warm-up in section 4 shows.
    """),
            "Cache-aware or cache-oblivious": mo.md(rf"""
    There are two ways to make a program reuse what is in the cache, and
    this chapter builds one of each.

    - A **cache-aware** program contains the size of the cache as a
      parameter. The blocked product (section 2, experiment 4.2) has the
      tile side $b$, and $b = {META.get("best_block", "?")}$ was the best
      choice measured on this machine. Another machine needs another
      measurement.
    - A **cache-oblivious** program has no such parameter. The recursive
      product keeps halving its blocks, so at some depth they fit into each
      cache, whatever its size (the term and the theory are from Frigo et
      al., cited in section 2).

    At $n = {_n}$ the plain ikj loop reaches {_speed["ikj"]:.1f} GFLOP/s, the
    blocked product {_speed["blocked"]:.1f}, the recursive one
    {_speed["recursive"]:.1f} and BLAS {_speed["blas"]:.1f}. The
    cache-aware and the cache-oblivious product are close
    ({_speed["blocked"]:.1f} and {_speed["recursive"]:.1f} GFLOP/s), and the
    border between them is soft: our recursion stops at a leaf size
    ({META.get("best_leaf", "?")}) that was measured too. The step to BLAS
    has another reason: its inner kernel is written for the registers and
    vector units of this very processor.
    """),
        }
    )
    mo.vstack([_text, _aside])
    return


@app.cell(hide_code=True)
def _(META, mo, np, plt, viz):
    from matplotlib.colors import ListedColormap as _Cmap

    # a 4 x 4 matrix of doubles stored row by row; the shades are cache lines
    _n = 4
    _line = int(META.get("line_bytes", 64))
    _per_line = _line // 8
    _addr = np.arange(_n * _n).reshape(_n, _n)
    _walks = [
        ("row walk A[2, :], stride 1", _addr[2, :], viz.COLORS["series_2"]),
        (f"column walk A[:, 1], stride n = {_n}", _addr[:, 1], viz.COLORS["series_1"]),
    ]
    _fig, _axd = plt.subplot_mosaic(
        [["m0", "m1"], ["s0", "s0"], ["s1", "s1"]],
        figsize=(8.5, 4.6),
        height_ratios=[2.6, 0.75, 1.0],
    )
    for _col, (_title, _cells, _c) in enumerate(_walks):
        _cmap = _Cmap([viz.COLORS["shade"], viz.COLORS["faint"], _c])
        _code = (_addr // _per_line) % 2
        _code[np.isin(_addr, _cells)] = 2
        _top, _bot = _axd[f"m{_col}"], _axd[f"s{_col}"]
        _top.imshow(_code, cmap=_cmap, vmin=0, vmax=2)
        _bot.imshow(_code.reshape(1, -1), cmap=_cmap, vmin=0, vmax=2, aspect="auto")
        for _a in _addr.ravel():
            _r, _cc = divmod(int(_a), _n)
            _ink = viz.SURFACE if _code[_r, _cc] == 2 else viz.TEXT
            _top.text(_cc, _r, str(_a), ha="center", va="center", color=_ink)
            _bot.text(_a, 0, str(_a), ha="center", va="center", color=_ink)
        # the walk: one arrow through the matrix, one hop per step in memory
        _r0, _c0 = divmod(int(_cells[0]), _n)
        _r1, _c1 = divmod(int(_cells[-1]), _n)
        _off = (0.0, 0.32) if _col == 0 else (0.32, 0.0)
        _top.annotate(
            "",
            xy=(_c1 + _off[0], _r1 + _off[1]),
            xytext=(_c0 + _off[0], _r0 + _off[1]),
            arrowprops={"arrowstyle": "->", "color": viz.SURFACE, "linewidth": 1.5},
        )
        for _a0, _a1 in zip(_cells[:-1], _cells[1:], strict=True):
            _bot.annotate(
                "",
                xy=(_a1, -0.5),
                xytext=(_a0, -0.5),
                arrowprops={
                    "arrowstyle": "->",
                    "color": _c,
                    "linewidth": 1.5,
                    "connectionstyle": "arc3,rad=-0.4",
                },
            )
        for _x in np.arange(_per_line, _n * _n, _per_line) - 0.5:
            _bot.plot([_x, _x], [-0.5, 0.5], color=viz.TEXT, linewidth=2)
        _top.set_title(_title)
        _bot.set_ylabel(
            "row walk" if _col == 0 else "column walk",
            rotation=0,
            ha="right",
            va="center",
            fontsize=9,
        )
        for _ax in (_top, _bot):
            _ax.set_xticks([])
            _ax.set_yticks([])
            _ax.grid(False)
    _axd["s0"].set_ylim(0.5, -1.6)
    _axd["s1"].set_ylim(1.4, -1.6)
    for _m in range(_n * _n // _per_line):
        _axd["s1"].text(
            (_m + 0.5) * _per_line - 0.5,
            0.95,
            f"cache line {_m} ({_line} bytes)",
            ha="center",
            va="center",
            fontsize=9,
            color=viz.TEXT_SECONDARY,
        )
    _axd["s0"].set_title("the same addresses in memory", fontsize=10)
    _fig.tight_layout()
    _big = 1000
    mech_rows = mo.vstack(
        [
            _fig,
            mo.md(rf"""
    The numbers are addresses in doubles; the two shades are cache lines of
    {_per_line} doubles ({_line} bytes). Along a row {_per_line} steps share
    one line. Down a column every step needs a new line once a row is
    longer than a line: at $n = {_big}$ a step jumps $8n = {8 * _big:,}$
    bytes, {8 * _big // _line} lines.
    """),
        ]
    )
    return (mech_rows,)


@app.cell(hide_code=True)
def _(META, at, mo, np, plt, viz):
    from matplotlib.colors import ListedColormap as _Cmap
    from matplotlib.patches import Patch as _Patch

    # what the innermost loop touches: 0 = nothing, 1 = a walk with stride 1,
    # 2 = a walk with stride n, 3 = one entry fixed for the whole loop
    _n, _i, _j, _k = 5, 1, 3, 2
    _cmap = _Cmap(
        [
            viz.COLORS["shade"],
            viz.COLORS["series_2"],
            viz.COLORS["series_1"],
            viz.COLORS["series_4"],
        ]
    )

    def _touch(kind, where):
        _g = np.zeros((_n, _n), dtype=int)
        if kind == "row":
            _g[where, :] = 1
        elif kind == "col":
            _g[:, where] = 2
        else:
            _g[where] = 3
        return _g

    _orders = {
        "ijk": [("C", "fix", (_i, _j)), ("A", "row", _i), ("B", "col", _j)],
        "ikj": [("C", "row", _i), ("A", "fix", (_i, _k)), ("B", "row", _k)],
    }
    _inner = {"ijk": "k", "ikj": "j"}
    _fig, _axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for _row, (_order, _panels) in zip(_axes, _orders.items(), strict=True):
        for _ax, (_name, _kind, _where) in zip(_row, _panels, strict=True):
            _ax.imshow(_touch(_kind, _where), cmap=_cmap, vmin=0, vmax=3)
            if _kind != "fix":
                _span = (-0.3, _n - 0.7)  # (x, y) of start and end of the walk
                _ends = [(_s, _where) for _s in _span]
                if _kind == "col":
                    _ends = [(_where, _s) for _s in _span]
                _ax.annotate(
                    "",
                    xy=_ends[1],
                    xytext=_ends[0],
                    arrowprops={"arrowstyle": "->", "color": viz.SURFACE},
                )
            _ax.set_title(_name)
            _ax.set_xticks(np.arange(-0.5, _n), minor=True)
            _ax.set_yticks(np.arange(-0.5, _n), minor=True)
            _ax.grid(which="minor", color=viz.SURFACE, linewidth=1)
            _ax.grid(which="major", visible=False)
            _ax.tick_params(which="both", length=0)
            _ax.set_xticks([])
            _ax.set_yticks([])
        _row[0].set_ylabel(f"{_order}: inner loop over {_inner[_order]}", fontsize=10)
    _fig.legend(
        handles=[
            _Patch(color=viz.COLORS["series_2"], label="walked with stride 1"),
            _Patch(color=viz.COLORS["series_1"], label="walked with stride n"),
            _Patch(color=viz.COLORS["series_4"], label="one entry, fixed"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    _fig.tight_layout(rect=(0, 0.07, 1, 1))
    _per_line = int(META.get("line_bytes", 64)) // 8
    _g = {_v: at(_v, 1000) for _v in ("ijk", "ikj")}
    mech_loops = mo.vstack(
        [
            _fig,
            mo.md(rf"""
    One run of the innermost loop in each order. ijk takes a new cache line
    of $B$ in every step, ikj one line of $B$ and one of $C$ per
    {_per_line} steps. Measured in 4.1 at $n = 1000$: ijk
    {_g["ijk"]:.1f} GFLOP/s, ikj {_g["ikj"]:.1f} GFLOP/s, a factor
    {_g["ikj"] / _g["ijk"]:.1f} for the same flops.
    """),
        ]
    )
    return (mech_loops,)


@app.cell(hide_code=True)
def _(SIZES, hw, memory_series, mo, np, plt, viz):
    # the roofs as in the bonus notebook (3.1): P = the best single-thread
    # BLAS rate at any size, B = the stride-8 sum over the largest array of
    # the memory warm-up
    _bn, _bg = SIZES.series("blas")
    _peak, _n_peak = float(_bg.max()), int(_bn[_bg.argmax()])
    _bytes, _secs = memory_series("stride8")
    _bw = hw.bandwidth_gbs(_bytes[-1], _secs[-1])
    _ridge = hw.ridge_intensity(_peak, _bw)
    _I = np.logspace(-2, 3, 300)
    _fig, _ax = plt.subplots(figsize=(7.5, 2.9))
    _ax.loglog(_I, hw.roofline(_I, _peak, _bw), color=viz.TEXT, linewidth=2)
    _ax.axvline(_ridge, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _points = [
        ("matvec, n = 10⁴", "matvec", 10_000, viz.COLORS["series_1"]),
        ("matmul, n = 32", "matmul", 32, viz.COLORS["series_2"]),
        ("matmul, n = 1000", "matmul", 1000, viz.COLORS["series_2"]),
    ]
    for _label, _kernel, _nk, _c in _points:
        _ai = hw.arithmetic_intensity(_kernel, _nk)
        _ax.plot(_ai, hw.roofline(_ai, _peak, _bw), "o", color=_c, markersize=8)
        _ax.annotate(
            _label,
            (_ai, hw.roofline(_ai, _peak, _bw)),
            xytext=(6, -14),
            textcoords="offset points",
            fontsize=9,
        )
    _ax.text(
        0.012,
        _peak * 1.4,
        f"peak P = {_peak:.0f} GFLOP/s",
        fontsize=9,
        color=viz.TEXT_SECONDARY,
    )
    _ax.text(
        _ridge * 1.15,
        0.15,
        f"ridge P / B = {_ridge:.1f}",
        fontsize=9,
        color=viz.TEXT_SECONDARY,
    )
    _ax.set(
        xlabel="arithmetic intensity [flop / byte]",
        ylabel="GFLOP/s, at most",
        xlim=(0.01, 1000),
        ylim=(0.1, 4 * _peak),
        title="roofline: min(P, I · B)",
    )
    _ax.xaxis.set_minor_formatter(plt.NullFormatter())
    _fig.tight_layout()
    _mv = hw.roofline(hw.arithmetic_intensity("matvec", 10_000), _peak, _bw)
    mech_roofline = mo.vstack(
        [
            _fig,
            mo.md(rf"""
    The speed bound of a kernel with $I$ flops per byte, from this machine's
    stored measurements: peak $P = {_peak:.0f}$ GFLOP/s (BLAS on one core,
    its best rate, at $n = {_n_peak}$),
    memory bandwidth $B = {_bw:.1f}$ GB/s. A matrix-vector product with
    $A$ in RAM ($n = 10^4$) stays below {float(_mv):.1f} GFLOP/s,
    {float(_mv) / _peak:.0%} of the peak. For a matrix product with ideal
    reuse ($I = n/12$) bandwidth stops being the limit from
    $n \approx {12 * _ridge:.0f}$, but plain loop orders do not achieve that
    reuse. The bonus notebook (3.1) adds the measured kernels.
    """),
        ]
    )
    return (mech_roofline,)


@app.cell(hide_code=True)
def _(CACHES, mo, np, plt, viz):
    from matplotlib.colors import ListedColormap as _Cmap

    # 4 x 4 tiles of 3 x 3 elements; 0 = other tiles, 1 = tiles that feed
    # C_IJ, 2 = the pair multiplied in this step, 3 = C_IJ
    _t, _s = 4, 3
    _I, _J, _K = 1, 2, 3
    _cmap = _Cmap(
        [
            viz.COLORS["shade"],
            viz.COLORS["faint"],
            viz.COLORS["series_2"],
            viz.COLORS["series_3"],
        ]
    )
    _tiles = {"C": np.zeros((_t, _t), dtype=int)}
    _tiles["C"][_I - 1, _J - 1] = 3
    _tiles["A"] = np.zeros((_t, _t), dtype=int)
    _tiles["A"][_I - 1, :] = 1
    _tiles["A"][_I - 1, _K - 1] = 2
    _tiles["B"] = np.zeros((_t, _t), dtype=int)
    _tiles["B"][:, _J - 1] = 1
    _tiles["B"][_K - 1, _J - 1] = 2
    _titles = {
        "C": f"C, tile ({_I}, {_J})",
        "A": f"A, tile row {_I}",
        "B": f"B, tile column {_J}",
    }
    _fig, _axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for _ax, (_name, _T) in zip(_axes, _tiles.items(), strict=True):
        _ax.imshow(
            np.kron(_T, np.ones((_s, _s), dtype=int)), cmap=_cmap, vmin=0, vmax=3
        )
        for _x in np.arange(-0.5, _t * _s, 1.0):
            _w = 2.5 if (_x + 0.5) % _s == 0 else 0.5
            _ax.axvline(_x, color=viz.SURFACE, linewidth=_w)
            _ax.axhline(_x, color=viz.SURFACE, linewidth=_w)
        for (_r, _c), _v in np.ndenumerate(_T):
            if _v:
                _ax.text(
                    _c * _s + 1,
                    _r * _s + 1,
                    f"${_name}_{{{_r + 1}{_c + 1}}}$",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color=viz.SURFACE if _v >= 2 else viz.TEXT,
                )
        _ax.set_title(_titles[_name])
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.grid(False)
    _fig.tight_layout(w_pad=4)
    for _left, _right, _sym in ((0, 1, "+="), (1, 2, "·")):
        _x = (_axes[_left].get_position().x1 + _axes[_right].get_position().x0) / 2
        _fig.text(_x, 0.45, _sym, ha="center", va="center", fontsize=30)
    _l1 = CACHES["L1"]
    _b = 32 if _l1 is None else int((_l1 / 24) ** 0.5)
    _fit = "" if _l1 is None else f", within the {_l1 // 1024} KiB of L1"
    mech_tiles = mo.vstack(
        [
            _fig,
            mo.md(rf"""
    $C_{{{_I}{_J}}}$ adds up the products $A_{{{_I}K}} B_{{K{_J}}}$ for
    $K = 1, \dots, {_t}$ (dark: $K = {_K}$). With $b = {_b}$ the three tiles
    take {3 * _b**2 * 8 / 1024:.1f} KiB{_fit}. Every element loaded is
    used $b = {_b}$ times:
    {2 * _b**3:,} flops on {16 * _b**2:,} bytes, {_b / 8:.1f} flop per byte.
    """),
        ]
    )
    return (mech_tiles,)


@app.cell(hide_code=True)
def _(CACHES, META, SIZES, fmt_bytes, mo, np, plt, viz):
    from matplotlib.patches import Rectangle as _Rect

    _n = int(max(SIZES.series("recursive")[0]))
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9, 3.2), width_ratios=[1, 1.7])
    # left: the four blocks of C, each the sum of two of the eight products
    _quad = ("series_1", "series_2", "series_3", "series_4")
    for _q, (_r, _c) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        _ax1.add_patch(
            _Rect(
                (_c, _r),
                1,
                1,
                facecolor=viz.COLORS[_quad[_q]],
                edgecolor=viz.SURFACE,
                linewidth=3,
            )
        )
        _ax1.text(
            _c + 0.5,
            _r + 0.5,
            f"$A_{{{_r + 1}1}} B_{{1{_c + 1}}}$\n$+\\ A_{{{_r + 1}2}} B_{{2{_c + 1}}}$",
            ha="center",
            va="center",
            fontsize=12,
            color=viz.SURFACE,
        )
    _ax1.set(xlim=(0, 2), ylim=(2, 0), aspect="equal")
    _ax1.set_xticks([])
    _ax1.set_yticks([])
    _ax1.grid(False)
    _ax1.set_title("C: 4 blocks, 8 products")
    # right: bytes of the three blocks of one subproblem at depth d
    _d = np.arange(0, int(np.log2(_n)) - 2)
    _ws = 3 * 8 * (_n / 2.0**_d) ** 2
    _ax2.semilogy(_d, _ws, "o-", color=viz.COLORS["recursive"])
    _fits = {}
    for _name, _bytes in CACHES.items():
        if _bytes is None:
            continue
        _fits[_name] = int(_d[np.argmax(_ws < _bytes)])
        _ax2.axhline(_bytes, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
        _ax2.text(
            _d[-1],
            _bytes * 1.3,
            f"{_name}, {fmt_bytes(_bytes)}",
            ha="right",
            fontsize=9,
            color=viz.TEXT_SECONDARY,
        )
    _leaf = int(META.get("best_leaf", 0) or 0)
    _d_leaf = int(np.log2(_n // _leaf)) if _leaf else None
    if _d_leaf is not None:
        _ax2.axvline(_d_leaf, color=viz.COLORS["guide"], linestyle="--", linewidth=1)
    _ax2.set(
        xlabel="recursion depth d",
        ylabel="bytes of 3 blocks",
        title=f"n = {_n}: blocks of side $n / 2^d$",
    )
    _ax2.set_xticks(_d)
    _fig.tight_layout()
    _fit_text = ", ".join(
        f"{_name} from $d = {_v}$ (side {_n // 2**_v})"
        for _name, _v in reversed(_fits.items())
    )
    _leaf_text = (
        ""
        if _d_leaf is None
        else (
            f" The recursive kernel of 4.1 stops at leaf {_leaf}, $d = {_d_leaf}$"
            f" (dashed), after {8**_d_leaf} leaf products."
        )
    )
    mech_recursion = mo.vstack(
        [
            _fig,
            mo.md(
                rf"""
    Left: each block of $C$ needs two of the eight block products. Right:
    one subproblem works on three blocks of side $n/2^d$. For $n = {_n}$
    they fit into {_fit_text}.{_leaf_text}
    """
            ),
        ]
    )
    return (mech_recursion,)


@app.cell(hide_code=True)
def _(
    CACHES,
    hw,
    mech_loops,
    mech_recursion,
    mech_roofline,
    mech_rows,
    mech_tiles,
    mo,
    np,
    plt,
    viz,
):
    def _b(cache):
        return "?" if cache is None else f"{(cache / 24) ** 0.5:.0f}"

    _text_rows = mo.md(r"""
    ## 2. Mechanism

    **Row-major storage.** NumPy, like C, stores a matrix row by row:
    `A[i, j]` and `A[i, j+1]` are neighbours in memory, `A[i, j]` and
    `A[i+1, j]` are $8n$ bytes apart. A loop along a row uses all 8 doubles
    of every cache line it loads; a loop down a column uses one of them and,
    for large $n$, needs a new line in every step. *The stride of the
    innermost loop decides everything.*
    """)
    _text_loops = mo.md(r"""
    **Loop order.** $C = AB$ is three nested loops over $i, j, k$, and every
    order of them computes the same sums $c_{ij} = \sum_k a_{ik} b_{kj}$.
    Only the innermost loop differs:

    | order | innermost loop | walks along | strides |
    |---|---|---|---|
    | ijk | $k$ | a row of $A$, a column of $B$ | $1$ and $n$ |
    | ikj | $j$ | a row of $B$ and a row of $C$ | $1$ and $1$ |
    | jki | $i$ | a column of $A$ and a column of $C$ | $n$ and $n$ |
    """)
    _text_intensity = mo.md(r"""
    **Arithmetic intensity.** The product of two $n \times n$ matrices does
    $2n^3$ flops on $3n^2$ numbers, so every number takes part in about $n$
    operations. That reuse is why matrix multiplication *can* run close to
    the peak of the core, but only if a number is still in a cache when it
    is used again. Plain ikj uses a row of $B$ once per row of $C$ and moves
    on: for large $n$ all of $B$ streams through the caches once per row
    of $A$.
    """)
    _text_blocking = mo.md(rf"""
    **Blocking.** Cut the matrices into $b \times b$ tiles and multiply tile
    by tile. Three tiles take $3b^2 \cdot 8$ bytes; if they fit into a cache
    level, every tile loaded is used $b$ times before it is evicted. On this
    machine $3b^2 \cdot 8\,\mathrm{{B}} \le$ cache gives $b \approx {_b(CACHES["L1"])}$
    for L1 and $b \approx {_b(CACHES["L2"])}$ for L2. Per tile update, with
    the $C$ tile kept in cache, $2b^3$ flops load $2 \cdot 8b^2$ bytes of
    $A$ and $B$: $b/8$ flop per byte. Counted for a whole $n \times n$
    product including the store of $C$ (`kernel_counts`, the roofline of
    the bonus notebook), the intensity is $2n^3 / 24n^2 = n/12$. Both grow
    linearly; the factor $3/2$ between them is the traffic of $C$.
    """)
    _text_recursion = mo.md(r"""
    **Recursion.** Split all three matrices into $2 \times 2$ blocks. The
    product rule for $2 \times 2$ matrices holds with blocks in place of
    numbers, as long as the order of each product is kept ($A$ on the
    left):

    $$
    \begin{pmatrix} C_{11} & C_{12} \\ C_{21} & C_{22} \end{pmatrix}
    =
    \begin{pmatrix}
    A_{11} B_{11} + A_{12} B_{21} & A_{11} B_{12} + A_{12} B_{22} \\
    A_{21} B_{11} + A_{22} B_{21} & A_{21} B_{12} + A_{22} B_{22}
    \end{pmatrix}.
    $$

    Each of the eight block products is again a matrix product, so the
    algorithm recurses on it while the blocks are too large; after $d$
    splits there are $8^d$ products of blocks of side $n/2^d$. This blocks
    for every cache level at once: deep in the recursion the subproblems
    fit into L1, a few levels up into L2, without the code knowing any
    cache size. Such algorithms are called **cache-oblivious** (M. Frigo,
    C. E. Leiserson, H. Prokop, S. Ramachandran, *Cache-oblivious
    algorithms*, FOCS 1999). The recursion stops at a leaf size where the
    loop overhead of tiny blocks no longer matters. The same split also
    parallelises: the four blocks of $C$ are independent, so four cores can
    compute one each (two block products apiece) without sharing a single
    output element.
    """)
    # matrix-vector vs. matrix-matrix: flops per byte moved (kernel_counts)
    _mv = {_n: hw.arithmetic_intensity("matvec", _n) for _n in (100, 10_000)}
    _nb = 1000

    def _batch(m):
        """Flops per byte of A X, A of side _nb, X with m columns."""
        return 2 * _nb**2 * m / (8 * (_nb**2 + 2 * _nb * m))

    # the heat equation for several initial states: e^{-tA} X by a Taylor sum
    from numprog.part1.ch06_iterative_methods import iterative as _it

    _grid = 9
    _A = _it.poisson_2d(_grid).to_dense()
    _nl = len(_A)
    _lam, _V = np.linalg.eigh(_A)
    _X = np.random.default_rng(8).standard_normal((_nl, 4))
    _tt = 2 / _lam.max()
    _ref = _V @ (np.exp(-_tt * _lam)[:, None] * (_V.T @ _X))
    _term, _sum, _terms = _X.copy(), _X.copy(), 0
    while np.linalg.norm(_term) > 1e-13 * np.linalg.norm(_ref):
        _terms += 1
        _term = -_tt * (_A @ _term) / _terms
        _sum = _sum + _term
    _err = np.linalg.norm(_sum - _ref) / np.linalg.norm(_ref)
    _matvec = mo.accordion(
        {
            "Matrix-vector products cannot be blocked": mo.md(rf"""
    Most methods of this course multiply a matrix by a *vector*: every
    Jacobi or Gauss–Seidel sweep (chapter 6), every step of the power
    iteration (chapter 7). A product $y = Ax$ does $2n^2$ flops on
    $n^2 + 2n$ numbers, so every element of $A$ takes part in a single
    multiply-add. Its intensity (`kernel_counts`) is {_mv[100]:.3f}
    flop/byte at $n = 100$ and {_mv[10_000]:.5f} at $n = 10^4$, never more
    than $1/4$: no loop order or tiling can reuse an element that is
    needed only once, so for a large $A$ the memory bandwidth alone sets
    the speed.

    Matrix products appear where many vectors meet the same matrix: many
    right-hand sides after one LU decomposition (chapter 4), the update
    $A_{{22}} - L_{{21}} U_{{12}}$ of the remaining block in a blocked LU,
    LAPACK's blocked reduction to tridiagonal form before the QR
    iteration (chapter 7 does that reduction with rank-1 updates, one
    reflection at a time). Collecting $m$ matrix-vector products
    with one $A$ into a single product $AX$, $X$ with $m$ columns, is the
    standard remedy: for $n = {_nb}$ the intensity grows from
    {_batch(1):.2f} ($m = 1$) to {_batch(8):.1f} ($m = 8$) and
    {_batch(64):.1f} ($m = 64$) flop/byte.

    A simulation can be batched in the same way. The heat equation
    $u' = -Au$, with the five-point Laplacian $A$ on a
    ${_grid} \times {_grid}$ grid (chapter 6), has the solution
    $u(t) = e^{{-tA}} u(0)$. To follow {_X.shape[1]} initial states at once,
    put them into the columns of $X$ and sum $e^{{-tA}} X$ as a Taylor
    series: every term is $-tA/j$ times the one before, one product of $A$
    with {_X.shape[1]} columns instead of {_X.shape[1]} separate passes over
    $A$. For $t = 2/\lambda_{{\max}}(A) \approx {_tt:.2g}$ the series needs
    {_terms} terms for a relative error of {_err:.0e}, checked against the
    eigenvalues and eigenvectors of $A$ (chapter 7).
    """)
        }
    )
    _sfc = mo.md(r"""
    **Space-filling curves.** The recursion visits the blocks of $C$ in
    Z-order (Morton order). More generally, laying out a 2D grid along a
    curve that keeps 2D neighbours close in 1D memory improves locality for
    any stencil or tile access. Such orders come from a construction of
    pure mathematics. A **space-filling curve** is a continuous map
    $f: [0, 1] \to [0, 1]^2$ that is onto: its image is the whole square,
    so this "curve" has positive area. It is built by refinement. Cut the
    interval into 4 equal pieces and the square into 4 quadrants, map the
    $m$-th piece onto the $m$-th quadrant, and repeat inside every piece,
    keeping two rules:

    - **neighbourhood**: neighbouring subintervals go to neighbouring
      subsquares (they share an edge);
    - **inclusion**: a subinterval of a piece goes into the subsquare of
      that piece, so nested intervals go to nested squares.

    The nested squares around a parameter $t$ shrink to one point, which is
    $f(t)$, and the neighbourhood rule makes $f$ continuous. Computers never
    use the limit, only the **iterates**: level $L$ is the order in which
    the $4^L$ cells of a $2^L \times 2^L$ grid are visited. The
    **Hilbert curve** (1891) is built this way: every step goes to an
    adjacent cell. Peano's curve, the first such curve, published in 1890,
    does the same with $3 \times 3$ pieces, and **Lebesgue's curve** is the continuous
    relative of the Z-order. Experiment 4.4 draws all of them.
    """)
    # how a Hilbert iterate is built: name the map that turns level 2 into
    # each quadrant's copy inside level 3 (found by trying all 8 symmetries)
    _sym = {
        "shifted unchanged": lambda c, s: c,
        "mirrored at the main diagonal": lambda c, s: c[:, ::-1],
        "mirrored at the other diagonal": lambda c, s: s - 1 - c[:, ::-1],
        "turned by 180°": lambda c, s: s - 1 - c,
        "mirrored top to bottom": lambda c, s: np.column_stack(
            [s - 1 - c[:, 0], c[:, 1]]
        ),
        "mirrored left to right": lambda c, s: np.column_stack(
            [c[:, 0], s - 1 - c[:, 1]]
        ),
        "turned clockwise": lambda c, s: np.column_stack([c[:, 1], s - 1 - c[:, 0]]),
        "turned anticlockwise": lambda c, s: np.column_stack(
            [s - 1 - c[:, 1], c[:, 0]]
        ),
    }
    _prev, _whole = hw.hilbert_curve(2), hw.hilbert_curve(3)
    _q = len(_prev)
    _maps = []
    for _part in np.split(_whole, 4):
        _local = _part - _part.min(axis=0)
        _maps.append(
            next(_k for _k, _f in _sym.items() if np.array_equal(_f(_prev, 4), _local))
        )
    _quad = (viz.BLUE, viz.ORANGE, viz.AQUA, viz.VIOLET)
    _bfig, _baxes = plt.subplots(1, 3, figsize=(9, 3.2))
    for _ax, _lev in zip(_baxes, (1, 2, 3), strict=True):
        _c = hw.hilbert_curve(_lev)
        _side = 2**_lev
        if _lev == 1:
            _ax.plot(_c[:, 1], _c[:, 0], color=viz.COLORS["guide"], linewidth=2)
            for _m, (_r, _cc) in enumerate(_c):
                _ax.plot(_cc, _r, "o", color=_quad[_m], markersize=16)
                _ax.annotate(
                    str(_m),
                    (_cc, _r),
                    ha="center",
                    va="center",
                    color=viz.COLORS["shade"],
                )
        else:
            for _m, _part in enumerate(np.split(_c, 4)):
                _ax.plot(_part[:, 1], _part[:, 0], color=_quad[_m], linewidth=2)
                if _m:  # the step that joins this copy to the one before
                    _join = _c[_m * len(_part) - 1 : _m * len(_part) + 1]
                    _ax.plot(
                        _join[:, 1],
                        _join[:, 0],
                        color=viz.TEXT,
                        linestyle=":",
                        linewidth=2,
                    )
            _ax.plot(_c[0, 1], _c[0, 0], "s", color=viz.TEXT, markersize=5)  # start
        _ax.set(xlim=(-0.5, _side - 0.5), ylim=(_side - 0.5, -0.5), aspect="equal")
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.grid(False)
        _ax.set_title(f"level {_lev}" + (" (generator)" if _lev == 1 else ""))
    _bfig.tight_layout()
    _bottom = (
        f"both {_maps[1]}" if _maps[1] == _maps[2] else f"{_maps[1]} and {_maps[2]}"
    )
    _build = mo.vstack(
        [
            mo.md(rf"""
    **How an iterate is built.** Level 1 visits the four quadrants in the
    order 0, 1, 2, 3 (left). Level $L + 1$ is four copies of level $L$,
    one per quadrant in that order, each moved into its quadrant and, where
    needed, mirrored or turned so that it ends in the cell next to the one
    where the following copy begins; the dotted
    steps link them. In the Hilbert curve the copy in the top left
    quadrant is {_maps[0]}, the two bottom copies are {_bottom},
    and the top right copy is {_maps[3]} (read off level 3, where each
    copy has {_q} cells). The same four maps build every further level.
    """),
            _bfig,
        ]
    )
    _key = mo.callout(
        mo.md(
            "**Key idea.** Along the Hilbert curve (and the Z-order) every "
            "aligned run of $4^k$ positions is an aligned $2^k \\times 2^k$ "
            "square of the grid (along Peano's: $9^k$ positions, a "
            "$3^k \\times 3^k$ square), so a contiguous stretch of memory is "
            "a compact 2D block, at every scale at once."
        ),
        kind="info",
    )
    _variants = mo.accordion(
        {
            "Moore's closed curve and the many Peano curves": mo.md(r"""
    Among the curves built from four quadrant copies, the best-known
    sibling of Hilbert's is **Moore's curve**, four Hilbert curves arranged
    in a loop so that the curve ends next to where it started
    (`moore_curve`), while Hilbert's own starts and ends at the two corners
    of one side. A closed loop suits periodic
    domains and processes arranged in a ring.

    With $3 \times 3$ pieces there
    is much more freedom: on a $3 \times 3$ grid only the two serpentines
    (down the columns or along the rows) run from a corner to the opposite
    one, and each of the nine sub-blocks can be oriented in several ways.
    The *serpentine* type used here only mirrors its sub-blocks; other
    variants orient the sub-blocks differently, and the *meander* type
    visits the nine sub-blocks in a different $3 \times 3$ pattern. Many
    valid Peano curves exist.
    """)
        }
    )
    _pairs = [
        (_a, _b)
        for _a in hw.PEANO_TYPES
        for _b in hw.PEANO_TYPES
        if hw.PEANO_TYPES[_a][0] == hw.PEANO_TYPES[_b][1]
    ]
    # a table of its own: rows built at run time are not indented like the
    # literal text around them, which would turn them into a code block
    _table = mo.md(
        "\n".join(
            [
                "| types of $A$, $B$ | "
                + " | ".join(_a + _b for _a, _b in _pairs)
                + " |",
                "|---|" + "---|" * len(_pairs),
                "| type of $C$ | "
                + " | ".join(hw.peano_product_type(*_p) for _p in _pairs)
                + " |",
            ]
        )
    )
    # how long the 3D walk stays inside an aligned block once it is there
    _n3, _side3 = 27, 9
    _walk = hw.peano_curve_3d(3) // _side3
    _stays = []
    for _axes3 in ((0, 1), (1, 2), (0, 2)):  # blocks of A, B, C
        _moved = np.any(np.diff(_walk[:, _axes3], axis=0) != 0, axis=1)
        _cuts = np.r_[0, np.flatnonzero(_moved) + 1, len(_walk)]
        _stays.append(int(np.diff(_cuts).min()))
    _stay = min(_stays)
    _peano = mo.md(
        rf"""
    **The Peano product.** This algorithm is due to M. Bader and C. Zenger
    ([*Cache oblivious matrix multiplication using an element ordering based
    on a Peano curve*](https://doi.org/10.1016/j.laa.2006.03.018), Linear
    Algebra and its Applications 417, 2006). It repairs a weakness of the
    recursive product, whose leaves follow each other in Z-order and
    therefore jump through memory.

    Start with $3 \times 3$ matrices. The product consists of 27 updates
    $c_{{ij}} \mathrel{{+}}= a_{{ik}} b_{{kj}}$, one for each point
    $(i, k, j)$ of a small cube, and the order of the updates is free. Walk
    through the cube like a serpentine, $i$ fastest and $j$ slowest, so that
    every step changes exactly one index by 1 (`peano_curve_3d`). Seen from
    the side of $A$, only the indices $i$ and $k$ matter, and there the walk
    moves back and forth along the 2D Peano curve; the same holds for $B$
    with $(k, j)$ and for $C$ with $(i, j)$. If all three matrices are
    *stored* along the Peano curve, every update therefore finds each
    operand where the last one was or right next to it.

    Larger matrices repeat the scheme with blocks in place of numbers
    (`matmul_peano`), and this is where the cache profits. Counted for
    $n = {_n3}$: whenever the walk enters an aligned
    ${_side3} \times {_side3}$ block of one of the matrices, it stays there
    for at least {_stay} updates in a row. The {_side3**2} elements of the
    block are loaded once and used at least {_stay // _side3**2} times on
    average before the block is left.
    """
    )
    _types_head = mo.md(
        r"""
    A block of a matrix stored along the curve is a copy of the curve of
    one of four **types**: P (as it is), Q (columns reversed), R (rows
    reversed) and S (both). The block at block position $(r, c)$ reverses
    its rows when $c$ is odd and its columns when $r$ is odd, so in a
    block update $C_{ij} \mathrel{+}= A_{ik} B_{kj}$ the row reversal of
    $A$ and the column reversal of $B$ agree (both follow $k$), and $C$
    reverses its rows like $B$ and its columns like $A$. Only
    """
        + f"{len(_pairs)} of the {len(hw.PEANO_TYPES) ** 2}"
        + r""" type pairs occur:
    """
    )
    _types_tail = mo.md(r"""
    Each pair is the scheme PP → P with some index ranges walked backwards
    (`peano_product_type`), so a program needs one routine and three signs,
    not eight routines. In practice the recursion stops at leaf blocks that
    fit into L1. The order inside a leaf no longer matters for the cache, so
    a leaf can be an ordinary dense array for a tuned kernel, and only the
    leaves follow the curve. The traces of 4.7
    (`trace_matmul(..., layout="peano")`) go down to single elements.
    """)
    _types = mo.vstack([_types_head, _table, _types_tail])
    # zero leaf blocks of the five-point Laplacian _A from above
    _lap = _A != 0
    _rows = []
    for _leaf in (27, 9, 3):
        _m = _nl // _leaf
        _nz = _lap.reshape(_m, _leaf, _m, _leaf).any(axis=(1, 3))
        _left = int((_nz[:, :, None] & _nz[None, :, :]).sum())
        _rows.append(
            f"| {_leaf} | {_m * _m} | {_m * _m - int(_nz.sum())} "
            f"({1 - _nz.mean():.0%}) | {_left} of {_m**3} "
            f"({_left / _m**3:.1%}) |"
        )
    _sparse_head = mo.md(
        rf"""
    Nothing in the recursion needs full blocks. Cut the
    ${_nl} \times {_nl}$ matrix of the five-point Laplacian on a
    ${_grid} \times {_grid}$ grid (chapter 6, `poisson_2d`) into leaf
    blocks and count the zero ones, and the block products
    $A_{{ik}} A_{{kj}}$ of $A^2$ in which neither factor is zero:
    """
    )
    _sparse_table = mo.md(
        "| leaf size | leaf blocks | zero blocks | block products left |\n"
        "|---|---|---|---|\n" + "\n".join(_rows)
    )
    _sparse_tail = mo.md(r"""
    A zero block needs no memory, and every product it takes part in can be
    skipped before any arithmetic starts. Smaller leaves skip more work but
    cost more bookkeeping per block, the same trade-off as the tile size in
    4.2.
    """)
    _sparse = mo.vstack([_sparse_head, _sparse_table, _sparse_tail])
    mo.vstack(
        [
            _text_rows,
            mech_rows,
            _text_loops,
            mech_loops,
            _text_intensity,
            mech_roofline,
            _text_blocking,
            mech_tiles,
            _text_recursion,
            mech_recursion,
            _matvec,
            _sfc,
            _build,
            _key,
            _variants,
            _peano,
            mo.accordion(
                {
                    "Block types: the eight rules of the Peano product": _types,
                    "Skipping zero blocks: a sparse matrix in the same scheme": _sparse,
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(SIZES, hw, inspect, mo):
    _funcs = [
        hw.ikj_kernel,
        hw.blocked_kernel,
        hw.recursive_kernel,
        hw.peano_kernel,
        hw.hilbert_curve,
        hw.simulate_cache,
    ]
    # the kernels with stored timings, read from the benchmark file itself
    _timed = [_v for _v in SIZES.variants() if _v != "blas"]
    _timed_text = ", ".join(_timed[:-1]) + f" and {_timed[-1]}"
    mo.vstack(
        [
            mo.md(f"""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch08_hardware/`) and tested in
    `tests/part1/ch08_hardware/`. `benchmarks/bench_matmul.py` compiles
    the matrix kernels with Numba, times {_timed_text} against BLAS, and
    stores the timings in `numprog/data/` (4.1–4.3). The Peano kernel,
    the curve and the cache simulator are not benchmarked: they run as
    plain Python in 4.4–4.7, here and in the browser.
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
def _(BLOCKS, HARDWARE, at, meta_int, mo):
    # the same kernel and parameter, measured in both experiments (4.1, 4.2)
    _n2 = BLOCKS.records[0].n
    _twice = []
    for _v, _key, _par in (
        ("blocked", "best_block", "$b = {}$"),
        ("recursive", "best_leaf", "leaf {}"),
    ):
        _p = meta_int(_key)
        _g2 = dict(zip(*BLOCKS.series(_v, x="block"), strict=True)).get(_p)
        if _p is not None and _g2 is not None and at(_v, _n2) is not None:
            _twice.append((f"{_v} ({_par.format(_p)})", at(_v, _n2), _g2))
    if _twice:
        _apart = max(max(_a, _b) / min(_a, _b) - 1 for _, _a, _b in _twice)
        _repeat = (
            f"The same kernel with the same parameter ran at $n = {_n2}$ in both "
            "4.1 and 4.2: "
            + ", ".join(
                f"{_lbl} at {_a:.1f} and {_b:.1f} GFLOP/s" for _lbl, _a, _b in _twice
            )
            + f", up to {_apart:.0%} apart (measured from the lower value). Read "
            "differences of that size as noise, not as a ranking."
        )
    else:
        _repeat = "Read small differences as noise."
    mo.md(rf"""
    ## 4. Experiments

    Apart from the curves in 4.4–4.5, the simulator in 4.6 and the Peano
    product in 4.7, every plot shows stored measurements: Numba does not
    run in the browser.
    **Protocol:** each
    kernel is compiled and warmed up on the very arrays it is timed on, then
    timed as the median of 5 samples of at least 20 ms each (3 samples if
    one run takes more than a second). The variants alternate for every
    $n$, so slow drift hits them all equally, and the core is kept busy for
    a second before each $n$ so that its clock is steady.

    *Machine:* {HARDWARE}.

    {_repeat}
    """)
    return


@app.cell(hide_code=True)
def _(CACHES, LATENCY, fmt_bytes, memory_series, mo, plt, viz):
    _b, _t = memory_series("chase")
    _ns = _t / (_b / 8) * 1e9
    _b1, _t1 = memory_series("stride1")
    _b8, _t8 = memory_series("stride8")
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    _ax1.plot(_b, _ns, marker="o", markersize=3, color=viz.BLUE)
    _ax1.set(xscale="log", yscale="log", xlabel="array size", ylabel="ns per load")
    _ax1.set_title("latency: dependent loads in random order")
    _ax2.plot(
        _b1,
        _b1 / _t1 / 1e9,
        marker="o",
        markersize=3,
        color=viz.BLUE,
        label="stride 1 (all 8 doubles of a line used)",
    )
    _ax2.plot(
        _b8,
        _b8 / 8 / _t8 / 1e9,
        marker="s",
        markersize=3,
        color=viz.ORANGE,
        label="stride 8 (1 double per line used)",
    )
    _ax2.set(xscale="log", xlabel="array size", ylabel="useful GB/s")
    _ax2.set_ylim(bottom=0)
    _ax2.set_title("bandwidth: sequential sum")
    _ax2.legend(fontsize=8, loc="lower left")
    for _ax in (_ax1, _ax2):
        for _name, _bytes in CACHES.items():
            if _bytes is not None:
                _ax.axvline(
                    _bytes, color=viz.TEXT_SECONDARY, linestyle=":", linewidth=1
                )
                _ax.annotate(
                    _name,
                    (_bytes, 1),
                    xycoords=("data", "axes fraction"),
                    xytext=(3, -12),
                    textcoords="offset points",
                    fontsize=8,
                    color=viz.TEXT_SECONDARY,
                )
        _ticks = [2**k for k in range(12, 29, 4)]
        _ax.set_xticks(_ticks, [fmt_bytes(_k) for _k in _ticks])
    _fig.tight_layout()

    _gb1 = _b1 / _t1 / 1e9
    _gb8 = _b8 / 8 / _t8 / 1e9
    _gb_cache = _gb1[_b1 <= (CACHES["L2"] or 0)].max(initial=0.0)
    _gb_ram, _gb8_ram = _gb1[-1], _gb8[-1]
    _lat_text = (
        ", ".join(f"{_k} {_v:.1f} ns" for _k, _v in LATENCY.items())
        if LATENCY
        else "not available"
    )
    _ratio = LATENCY["RAM"] / LATENCY["L1"] if {"L1", "RAM"} <= set(LATENCY) else 0
    mo.vstack(
        [
            mo.md(r"""
    ### Warm-up: the memory hierarchy, measured

    Left: one long chain `j = next[j]` through an array that forms a single
    random cycle. Every load needs the previous one, and the order is
    unpredictable, so each step costs the full latency of the level that
    holds the array. Right: a plain sum over the same sizes, reading every
    element (stride 1) or one element per cache line (stride 8). Dotted:
    the cache sizes from the header.
    """),
            _fig,
            mo.md(rf"""
    Measured latency inside each level: {_lat_text}. Main memory is
    {_ratio:.0f}× slower than L1. The staircase follows the cache sizes,
    with rounded steps: an array somewhat larger than a level still finds
    part of its loads there, so the latency climbs gradually to the next
    plateau, and the shared L3 starts to miss a bit before it is full.

    The bandwidth panel looks completely different: the sequential sum
    reads up to {_gb_cache:.0f} GB/s from the caches and still
    {_gb_ram:.0f} GB/s from main memory. The access pattern is predictable,
    so the hardware **prefetcher** requests the next lines long before they
    are needed and hides almost all of the latency on the left. The sum is
    limited by its own additions, though: each one waits for the previous
    result. Well inside L2, stride 8, with an eighth of the additions, keeps
    up with stride 1. Once the lines have to come from L3 and main memory,
    every line delivers one useful double instead of eight, and stride 8
    falls to {_gb8_ram:.1f} GB/s of useful data,
    {_gb_ram / _gb8_ram:.1f}× less than stride 1. In whole lines that is
    {8 * _gb8_ram:.0f} GB/s, the bandwidth $B$ of the roofline: even from
    main memory the stride-1 sum, at {_gb_ram:.0f} GB/s, does not use all of
    it, because its dependent additions cannot keep up.

    **What to notice:** latency is the price of an *unpredictable* access,
    bandwidth the price of a predictable one. Fast loops are predictable and
    use every byte of every line, which is exactly what the loop orders and
    blocking in 4.1–4.3 are about.
    """),
        ]
    )
    return


@app.cell
def _(CACHES, LABEL, SIZES, meta_int, mo):
    gflops_pick = mo.ui.multiselect(
        options={LABEL[_v]: _v for _v in SIZES.variants()},
        value=[LABEL[_v] for _v in SIZES.variants()],
        label="variants",
    )
    _all_n = sorted({_r.n for _r in SIZES.records})
    # the recursion halves a side, rounding up, while it exceeds the leaf
    _leaf = meta_int("best_leaf")
    _n_ref = 1000 if 1000 in _all_n else _all_n[-1]
    _leaf_text = " with a leaf size in place of the tile size"
    if _leaf:
        _side = _n_ref
        while _side > _leaf:
            _side = (_side + 1) // 2
        _three = 3 * _side**2 * 8
        _in = [_k for _k, _v in CACHES.items() if _v is not None and _three <= _v]
        _out = [_k for _k, _v in CACHES.items() if _v is not None and _three > _v]
        _fits = (f" fit into {_in[0]}" if _in else " fit into no cache level") + (
            f" but not into {' or '.join(_out)}" if _in and _out else ""
        )
        _leaf_text = (
            f" with the cache size replaced by a leaf size ({_leaf}, chosen in"
            f" 4.2). Up to $n = {_leaf}$ it does not split at all; at"
            f" $n = {_n_ref}$ its leaves have side {_side}, and three of them"
            f" ({_three / 2**20:.1f} MiB){_fits}"
        )
    mo.vstack(
        [
            mo.md(rf"""
    ### 4.1 GFLOP/s over the matrix size

    All six variants on $n \times n$ matrices, $n$ from {_all_n[0]} to
    {_all_n[-1]} (variants are dropped once one run exceeds 5 s). Dotted
    lines: the $n$ at which the three matrices together
    ($3n^2 \cdot 8$ bytes) just fill a cache level. Recursive is dashed in
    the colour of blocked: the same idea,{_leaf_text}.
    """),
            gflops_pick,
        ]
    )
    return (gflops_pick,)


@app.cell(hide_code=True)
def _(CACHES, HARDWARE, LABEL, SIZES, STYLE, at, gflops_pick, mo, plt, viz):
    _fig, _ax = plt.subplots(figsize=(8.5, 4.4))
    for _v in SIZES.variants():
        if _v in gflops_pick.value:
            _n, _g = SIZES.series(_v)
            _ax.plot(_n, _g, color=viz.COLORS[_v], label=LABEL[_v], **STYLE[_v])
    for _name, _bytes in CACHES.items():
        if _bytes is not None:
            _nc = (_bytes / 24) ** 0.5
            _ax.axvline(_nc, color=viz.TEXT_SECONDARY, linestyle=":", linewidth=1)
            _ax.annotate(
                f"3 matrices\nfit in {_name}",
                (_nc, 0.3),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=8,
                color=viz.TEXT_SECONDARY,
            )
    _ax.set_xscale("log", base=2)
    _ax.set_yscale("log")
    _ax.set(xlabel="n", ylabel="GFLOP/s (log)", ylim=(0.25, 120))
    _ax.set_title("same 2n³ flops, different memory traffic")
    if gflops_pick.value:
        _ax.legend(fontsize=8, loc="upper left", ncol=3)
    _fig.tight_layout()

    _nmax = max(SIZES.series("ikj")[0])
    _ikj_n, _ikj_g = SIZES.series("ikj")
    _peak = _ikj_g.max()
    _n_peak = _ikj_n[_ikj_g.argmax()]
    _end = {_v: at(_v, _nmax) for _v in ("ikj", "blocked", "recursive", "blas")}
    _best_own = max(_end["blocked"], _end["recursive"])
    _slow = {_v: (max(SIZES.series(_v)[0])) for _v in ("ijk", "jki")}
    mo.vstack(
        [
            _fig,
            mo.md(f"<small>{HARDWARE}</small>"),
            mo.md(rf"""
    **What to notice:** ikj peaks at {_peak:.1f} GFLOP/s ($n = {_n_peak}$)
    while everything fits into the caches and ends at
    {_end["ikj"]:.1f} GFLOP/s at $n = {_nmax}$, a factor
    {_peak / _end["ikj"]:.1f} lower. The column-walking ijk and jki collapse
    much earlier, and at the powers of two most of all (4.3); they were
    dropped after $n = {_slow["ijk"]}$ and $n = {_slow["jki"]}$. Blocked and
    recursive stay flatter and end at {_end["blocked"]:.1f} and
    {_end["recursive"]:.1f} GFLOP/s, up to {_best_own / _end["ikj"]:.1f}× above
    ikj: blocking pays, but modestly, because ikj already streams contiguous
    rows that the hardware prefetcher loads ahead of time. Single-threaded
    BLAS sits another {_end["blas"] / _best_own:.1f}× higher. That gap is
    not cache blocking: BLAS keeps small blocks of $C$ in registers, copies
    tiles into packed buffers and uses hand-tuned SIMD code.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(BLOCKS, CACHES, META, at, mo, np, plt, viz):
    _n = BLOCKS.records[0].n

    def _leaf_side(leaf):
        """Largest leaf side at size _n: halve (rounding up) while > leaf."""
        _s = _n
        while _s > leaf:
            _s = (_s + 1) // 2
        return _s

    _b, _g = BLOCKS.series("blocked", x="block")
    _lim, _gr = BLOCKS.series("recursive", x="block")
    _side = np.array([_leaf_side(int(_x)) for _x in _lim])
    _sides = np.unique(_side)
    _mean = np.array([_gr[_side == _s].mean() for _s in _sides])
    _fig, _ax = plt.subplots(figsize=(8, 3.8))
    _ax.plot(_b, _g, "o-", color=viz.COLORS["blocked"], label="blocked, over tile b")
    _ax.plot(
        _sides,
        _mean,
        "--",
        color=viz.COLORS["recursive"],
        label="recursive, over leaf side (mean of repeats)",
    )
    _ax.plot(
        _side,
        _gr,
        "s",
        color=viz.COLORS["recursive"],
        markerfacecolor="none",
        label="recursive, each leaf limit measured",
    )
    for _name in ("L1", "L2"):
        if CACHES[_name] is not None:
            _bc = (CACHES[_name] / 24) ** 0.5
            _ax.axvline(_bc, color=viz.TEXT_SECONDARY, linestyle=":", linewidth=1)
            _ax.annotate(
                f"3 tiles\nfill {_name}",
                (_bc, 1.0),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=8,
                color=viz.TEXT_SECONDARY,
            )
    _ax.set_xscale("log", base=2)
    _ax.set(
        xlabel="tile side b (blocked), leaf side (recursive)",
        ylabel="GFLOP/s",
        ylim=(0, None),
        title=f"n = {_n}",
    )
    _ax.legend(fontsize=8, loc="center right")
    _fig.tight_layout()

    _i = _g.argmax()
    _good = np.flatnonzero(_g >= 0.9 * _g[_i])
    _lo, _hi = _good.min(), _good.max()
    _worst = _g[_lo : _hi + 1].min() / _g[_i]
    _l2 = CACHES["L2"]
    _past = (
        ", past the L2 marker,"
        if _l2 is not None and _b[_hi] > (_l2 / 24) ** 0.5
        else ""
    )
    _l3 = "" if CACHES["L3"] is None else f" (and the {CACHES['L3'] // 2**20} MiB L3)"
    # leaf limits that give the same leaves: the same computation, measured twice
    _pairs = [
        (_s, _lim[_side == _s], _gr[_side == _s])
        for _s in _sides
        if (_side == _s).sum() > 1
    ]
    if _pairs:
        _s_ex, _l_ex, _g_ex = _pairs[-1]
        _rep = max(_gg.max() / _gg.min() - 1 for _, _, _gg in _pairs)
        _pair_text = (
            f" The recursion halves a block, rounding up, while it is larger"
            f" than the leaf limit, so several limits give the same leaves: at"
            f" $n = {_n}$ the limits {' and '.join(str(int(_x)) for _x in _l_ex)}"
            f" both stop at side {_s_ex}. Such points are the same computation"
            f" measured twice ({' and '.join(f'{_x:.1f}' for _x in _g_ex)}"
            f" GFLOP/s); over all {len(_pairs)} pairs they differ by at most"
            f" {_rep:.0%}."
        )
    else:
        _pair_text = ""
    _best_side = _sides[_mean.argmax()]
    _best_lim = _lim[_side == _best_side]
    _best_lim = ("limit " if len(_best_lim) == 1 else "limits ") + " and ".join(
        str(int(_x)) for _x in _best_lim
    )
    _used = {
        "blocked": META.get("best_block", "?"),
        "recursive": META.get("best_leaf", "?"),
    }
    _in_41 = [at(_v, _n) for _v in _used]
    _again = (
        f", where at $n = {_n}$ they ran at {_in_41[0]:.1f} and {_in_41[1]:.1f}"
        " GFLOP/s (protocol above)"
        if None not in _in_41
        else ""
    )
    mo.vstack(
        [
            mo.md(rf"""
    ### 4.2 Block size

    Blocked over the tile size $b$ and recursive over the size of its
    leaves, both at $n = {_n}$ (not a power of two, so that the cache-set
    conflicts of 4.3 do not mix in). Dotted: the $b$ at which three tiles,
    $3b^2 \cdot 8$ bytes, fill L1 and L2.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** tiny tiles are slow, {_g[0]:.1f} GFLOP/s at
    $b = {_b[0]}$: the inner loop runs only $b$ times, so loop overhead and
    the unvectorised remainder dominate. The curve rises until the tiles
    approach the L1 limit; from $b = {_b[_lo]}$ to $b = {_b[_hi]}${_past}
    it never drops below {_worst:.0%} of its best
    ({_g[_i]:.1f} GFLOP/s at $b = {_b[_i]}$). Falling out of L1 costs
    little here because the tile rows are streamed in order, and the
    prefetcher keeps L2{_l3} busy delivering them.{_pair_text} The
    recursive kernel is fastest with leaves of side {_best_side}
    ({_mean.max():.1f} GFLOP/s, {_best_lim}). The benchmark used
    $b = {_used["blocked"]}$ and leaf limit {_used["recursive"]} for
    4.1{_again}. The lesson is to measure: the textbook rule gives the
    right order of magnitude for $b$, and the machine decides the rest.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(at, meta_int, mo, np, plt, viz):
    _pairs = [(500, 512), (1000, 1024)]
    _sizes = [_n for _p in _pairs for _n in _p]
    _vars = ["ijk", "jki", "ikj"]
    _fig, _ax = plt.subplots(figsize=(8.5, 3.8))
    _w = 0.2
    for _i, _v in enumerate(_vars):
        for _j, _n in enumerate(_sizes):
            _g = at(_v, _n)
            if _g is None:
                continue
            _pow2 = _n in (512, 1024)
            _ax.bar(
                _i + (_j - 1.5) * _w,
                _g,
                _w * 0.92,
                color=viz.COLORS[_v],
                alpha=0.45 if _pow2 else 1.0,
                hatch="//" if _pow2 else None,
            )
            _ax.annotate(
                str(_n),
                (_i + (_j - 1.5) * _w, _g),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    _ax.bar(0, 0, color=viz.GRAY, label="n = 500, 1000")
    _ax.bar(0, 0, color=viz.GRAY, alpha=0.45, hatch="//", label="n = 512, 1024")
    _ax.set_yscale("log")
    _ax.set_xticks(range(len(_vars)), _vars)
    _ax.set(ylabel="GFLOP/s (log)", ylim=(0.2, 60), title="almost the same n")
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    _l1, _ways, _line = (meta_int(k) for k in ("l1d_bytes", "l1d_ways", "line_bytes"))
    if None in (_l1, _ways, _line):
        _sets_text = "The machine did not report its L1 geometry."
    else:
        _sets = _l1 // (_ways * _line)
        # distinct L1 sets that the n elements of one matrix column map to
        _hit = {
            _n: len(np.unique((np.arange(_n) * _n * 8 // _line) % _sets))
            for _n in _sizes
        }
        _sets_text = rf"""
    The L1 cache of this core has {_l1 // 1024} KiB in lines of {_line}
    bytes, organised as $\text{{sets}} = {_l1} / ({_ways} \cdot {_line}) =
    {_sets}$ sets of {_ways} lines each. A line can only go into one set,
    chosen by its address modulo ${_sets} \cdot {_line} = {_sets * _line}$
    bytes. A row of a $512 \times 512$ matrix is $512 \cdot 8 = 4096$ bytes
    long, a multiple of {_sets * _line}, so all elements of a column fall
    into the **same** set: a column of $n = 512$ touches
    {_hit[512]} set(s), a column of $n = 500$ touches {_hit[500]}
    ($n = 1024$: {_hit[1024]}, $n = 1000$: {_hit[1000]}). Only {_ways}
    lines of a column fit before the first is evicted again."""
    _loss = {
        _v: [at(_v, _a) / at(_v, _b) for _a, _b in _pairs if at(_v, _b)] for _v in _vars
    }
    _loss_text = ", ".join(
        f"{_v} {' and '.join(f'{_x:.1f}×' for _x in _loss[_v])}" for _v in _vars
    )
    mo.vstack(
        [
            mo.md(rf"""
    ### 4.3 What breaks if n is a power of two

    The stored GFLOP/s at $n = 500$ vs. $512$ and $1000$ vs. $1024$: $n$ is
    {512 / 500 - 1:.1%} larger ({(512 / 500) ** 3 - 1:.0%} more flops), so
    the speed in GFLOP/s should barely change.
    """),
            _fig,
            mo.md(rf"""
    Slowdown from the smaller size to the power of two: {_loss_text}.
    {_sets_text}

    **What to notice:** the variants that walk down columns (ijk through
    $B$, jki through $A$ and $C$) lose several times their speed to these
    **cache-set conflicts**, while ikj, which walks along rows, barely
    notices. Benchmarks at powers of two only are a trap, and padding a
    leading dimension from 1024 to 1032 is a classic fix.
    """),
        ]
    )
    return


@app.cell
def _(hw, mo):
    CURVES = {
        "Hilbert": ("hilbert", hw.hilbert_curve),
        "row-major": ("row_major", hw.row_major_curve),
        "Lebesgue / Morton (Z-order)": ("morton", hw.morton_curve),
    }
    ONLY_44 = {  # only drawn in 4.4; Peano has side 3^level
        "Moore (closed Hilbert)": ("hilbert", hw.moore_curve),
        "Peano (3 × 3)": ("peano", hw.peano_curve),
    }
    curve_kind = mo.ui.dropdown([*CURVES, *ONLY_44], value="Hilbert", label="order")
    curve_level = mo.ui.slider(1, 6, value=3, label="level", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ### 4.4 Space-filling curves (live)

    Ways to lay out a $2^L \times 2^L$ grid in 1D memory, plus the Peano
    curve on a $3^L \times 3^L$ grid (levels above 4 are shown at level 4,
    $81 \times 81$). Left: the order in which the cells are stored. Right:
    each cell coloured by its position in memory (its address).
    """),
            mo.hstack([curve_kind, curve_level], justify="start", gap=2),
        ]
    )
    return CURVES, ONLY_44, curve_kind, curve_level


@app.cell(hide_code=True)
def _(CURVES, ONLY_44, curve_kind, curve_level, hw, mo, np, plt, viz):
    from matplotlib.ticker import MaxNLocator

    _role, _make = {**CURVES, **ONLY_44}[curve_kind.value]
    _L = curve_level.value if _role != "peano" else min(curve_level.value, 4)
    _c = _make(_L)
    _N = round(len(_c) ** 0.5)
    _index = hw.visit_index(_c)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9, 4.3))
    _ax1.plot(
        _c[:, 1],
        _c[:, 0],
        color=viz.COLORS[_role],
        linewidth=max(0.5, 2.5 - 0.35 * np.log2(_N)) if _N > 1 else 2.5,
        marker="o" if _N <= 9 else None,
        markersize=3,
    )
    _ax1.plot(*_c[0, ::-1], "o", color=viz.TEXT, markersize=6)
    if _make is hw.moore_curve and _N > 1:  # close the loop
        _ax1.plot(*_c[[-1, 0], ::-1].T, color=viz.COLORS["guide"], linestyle=":")
    _ax1.set(xlim=(-0.5, _N - 0.5), ylim=(_N - 0.5, -0.5), aspect="equal")
    _ax1.set_title(f"{curve_kind.value}, {_N} × {_N} (black: address 0)")
    _ax1.set(xlabel="column", ylabel="row")
    _ax1.grid(False)
    _im = _ax2.imshow(_index, cmap="viridis", interpolation="nearest")
    _fig.colorbar(_im, ax=_ax2, fraction=0.046, pad=0.04, label="address")
    _ax2.set_title("address of each cell")
    _ax2.grid(False)
    for _ax in (_ax1, _ax2):  # integer cell indices only, also on tiny grids
        _ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _fig.tight_layout()
    _steps = np.abs(np.diff(_c, axis=0)).sum(axis=1)
    if len(_steps) and _steps.max() > 1:
        _step_text = (
            f"Between consecutive addresses the order moves up to "
            f"{_steps.max()} cells (Manhattan distance); "
            f"{np.mean(_steps == 1):.0%} of its steps go to an adjacent cell."
        )
    else:
        _step_text = (
            "Every step between consecutive addresses goes to an adjacent cell."
        )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    {_step_text}

    **What to notice:** row-major keeps a row contiguous and puts the cell
    below at distance $N$. The Hilbert curve never jumps, and every aligned
    $2^k \times 2^k$ square is one contiguous range of addresses: on the
    right, the colour changes smoothly inside every quadrant. Moore's
    variant does the same and closes into a loop (dotted: its last step
    back to the start).

    The Morton order, the iterate of Lebesgue's curve,
    keeps the aligned squares too, but it copies the quadrants without
    turning them: that makes its address plain bit interleaving of row and
    column, and it is also why the discrete order jumps between quadrants.
    (Lebesgue's continuous curve fills these jumps with straight segments
    and is still a genuine space-filling curve.) Peano's curve, the oldest
    one (1890), never jumps either, with $3 \times 3$ blocks, and ends in
    the opposite corner.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    limit_curve = mo.ui.dropdown(["Hilbert", "Peano"], value="Hilbert", label="curve")
    limit_t = mo.ui.slider(
        0.0, 1.0, step=0.001, value=0.3, label="parameter t", show_value=True
    )
    limit_level = mo.ui.slider(1, 6, value=4, label="levels", show_value=True)
    mo.md(r"""
    **From the iterates to the curve (live).** The space-filling curve
    itself is the limit of the orders above (section 2). Pick a parameter
    $t \in [0, 1]$: at every level it lies in one of the equal
    subintervals, and that subinterval is mapped onto one cell of the
    grid. The cells of successive levels are nested squares that close in
    on the point $f(t)$ (`hilbert_point`, `peano_point`).
    """)
    return limit_curve, limit_level, limit_t


@app.cell(hide_code=True)
def _(hw, limit_curve, limit_level, limit_t, mo, plt, viz):
    _hil = limit_curve.value == "Hilbert"
    _base = 2 if _hil else 3
    _L = limit_level.value if _hil else min(limit_level.value, 4)
    _t = float(limit_t.value)
    _point = hw.hilbert_point if _hil else hw.peano_point
    _color = viz.COLORS["hilbert" if _hil else "peano"]
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), width_ratios=[1, 1.1])
    for _l in range(1, _L + 1):
        _m = _base ** (2 * _l)
        _d = min(int(_t * _m), _m - 1)
        _ax1.barh(_l, 1 / _m, left=_d / _m, height=0.55, color=_color)
        _ax1.barh(_l, 1, height=0.55, color=viz.COLORS["shade"], zorder=0)
    _ax1.axvline(_t, color=viz.TEXT, linewidth=1)
    _ax1.set(xlim=(0, 1), ylim=(_L + 0.6, 0.4), xlabel="t", ylabel="level")
    _ax1.set_yticks(range(1, _L + 1))
    _ax1.set_title(f"the subinterval that holds t = {_t:.3f}")
    _ax1.grid(False)

    _c = hw.hilbert_curve(_L) if _hil else hw.peano_curve(_L)
    _N = _base**_L
    _ax2.plot(
        (_c[:, 1] + 0.5) / _N,
        (_c[:, 0] + 0.5) / _N,
        color=viz.COLORS["faint"],
        linewidth=0.8,
    )
    for _l in range(1, _L + 1):
        _n = _base**_l
        _p = _point(_t, _l)
        _ax2.add_patch(
            plt.Rectangle(
                (_p[1] - 0.5 / _n, _p[0] - 0.5 / _n),
                1 / _n,
                1 / _n,
                fill=False,
                edgecolor=_color,
                linewidth=2.4 - 1.6 * (_l - 1) / max(_L - 1, 1),
            )
        )
    _p = _point(_t, _L)
    _ax2.plot(_p[1], _p[0], "o", color=viz.TEXT, markersize=4)
    _ax2.set(xlim=(0, 1), ylim=(1, 0), aspect="equal")
    _ax2.set(xlabel="column (unit square)", ylabel="row (unit square, downwards)")
    _ax2.set_title(f"{limit_curve.value}: nested squares, level 1 to {_L}")
    _ax2.grid(False)
    _fig.tight_layout()

    _len, _side = 1 / _base ** (2 * _L), 1 / _base**_L
    _lo = _p - 0.5 * _side
    _note = mo.md(rf"""
    Each level cuts the subinterval into {_base**2} pieces and the square
    into {_base**2} subsquares of side 1/{_base} of the one before. At
    level {_L} the subinterval around $t$ has length
    $1/{_base ** (2 * _L)} \approx {_len:.1e}$, the square side
    $1/{_N} \approx {_side:.3f}$: dividing the parameter range by
    {_base**2} only divides the distance by {_base}. Two parameters closer
    than one subinterval lie in the same or neighbouring squares, which is
    the continuity of $f$, with $|f(s) - f(t)| \le C\,|s - t|^{{1/2}}$
    (Hölder exponent 1/2). The faint line is the
    iterate of level {_L}; the computer only ever uses such iterates.
    """)
    viz.experiment(
        [limit_curve, limit_t, limit_level],
        _fig,
        _note,
        readout=(
            f"f(t) lies in (level {_L})",
            f"rows {_lo[0]:.4f}–{_lo[0] + _side:.4f}, "
            f"columns {_lo[1]:.4f}–{_lo[1] + _side:.4f}",
        ),
    )
    return


@app.cell
def _(mo):
    loc_block = mo.ui.slider(
        steps=[8, 16, 32, 64, 128],
        value=64,
        label="memory block (cells)",
        show_value=True,
    )
    loc_window = mo.ui.slider(
        steps=[4, 8, 16], value=8, label="tile (w × w)", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 Locality in numbers

    A $64 \times 64$ grid (level 6) in the three orders. Memory is cut into
    blocks of consecutive addresses, think of a cache line (8 doubles) or a
    page. Left: how many different blocks a $w \times w$ tile of the grid
    touches, averaged over all tile positions; fewer blocks means fewer
    cache misses for a stencil or a tiled loop. Right: the address distance
    between grid neighbours.
    """),
            mo.hstack([loc_block, loc_window], justify="start", gap=2),
        ]
    )
    return loc_block, loc_window


@app.cell(hide_code=True)
def _(CURVES, hw, loc_block, loc_window, mo, np, plt, viz):
    _blk, _w = loc_block.value, loc_window.value
    _touched, _dist = {}, {}
    for _label, (_role, _make) in CURVES.items():
        _index = hw.visit_index(_make(6))
        _touched[_label] = hw.blocks_touched(_index, window=_w, block=_blk)
        _dist[_label] = hw.neighbor_distances(_index)
    _ideal = -(-(_w * _w) // _blk)  # a tile needs at least ceil(w^2 / block) blocks
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for _i, (_label, (_role, _)) in enumerate(CURVES.items()):
        _ax1.bar(_i, _touched[_label], 0.6, color=viz.COLORS[_role])
        _ax1.annotate(
            f"{_touched[_label]:.2f}",
            (_i, _touched[_label]),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    _ax1.axhline(
        _ideal,
        color=viz.COLORS["reference"],
        linestyle="--",
        linewidth=1.5,
        label="lower bound ⌈w²/block⌉",
    )
    _ax1.legend(fontsize=8, loc="upper right")
    _ax1.set_xticks(range(3), ["Hilbert", "row-major", "Morton"])
    _ax1.set(
        ylabel="blocks per tile",
        ylim=(0, 1.3 * max(_touched.values())),  # headroom for the legend
        title=f"{_w} × {_w} tile, blocks of {_blk}",
    )
    _bins = np.logspace(0, np.log10(4096), 25)
    # Hilbert filled underneath: its first bin is almost exactly as high as
    # row-major's, so two outlines would hide one of them
    for _label, (_role, _) in CURVES.items():
        _filled = _role == "hilbert"
        _ax2.hist(
            _dist[_label],
            bins=_bins,
            histtype="stepfilled" if _filled else "step",
            alpha=0.35 if _filled else 1.0,
            linewidth=1.8,
            color=viz.COLORS[_role],
            label=_label,
            zorder=1 if _filled else 2,
        )
    _ax2.set_xscale("log")
    _ax2.set_yscale("log")
    # room above the tallest bar for the legend
    _tallest = max(np.histogram(_d, _bins)[0].max() for _d in _dist.values())
    _ax2.set_ylim(top=20 * _tallest)
    _ax2.set(xlabel="address distance of grid neighbours", ylabel="pairs")
    _ax2.set_title("near in 2D, near in memory?")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    _h, _r, _m = (_touched[_k] for _k in CURVES)
    _dh, _dr, _dm = (_dist[_k] for _k in CURVES)
    _same = "exactly as many" if np.isclose(_h, _m) else "about as many"
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    With blocks of {_blk} cells, a tile of {_w} × {_w} cells touches
    {_r:.2f} blocks in row-major order and {_h:.2f} along the Hilbert curve
    ({_r / _h:.1f}× fewer; the lower bound is {_ideal}). Morton touches
    {_same} blocks as Hilbert ({_m:.2f}): what counts for blocks is that
    aligned squares are contiguous, and both orders have that. Their
    difference is on the right: {np.mean(_dh == 1):.0%} of all Hilbert
    neighbours are adjacent in memory (Morton {np.mean(_dm == 1):.0%}),
    the median distance is {np.median(_dh):.0f} (Morton
    {np.median(_dm):.0f}), but a few pairs across the big quadrant borders
    are {_dh.max()} apart (Morton {_dm.max()}). Row-major has only two
    distances, {_dr.min()} along a row and {_dr.max()} = $N$ down a
    column.

    **What to notice:** move the block size. With small blocks every order
    needs many and the curves win little. The gain is largest when a block
    is one grid row (64 cells): row-major then needs exactly one block per
    row of the tile, while the curves cover the tile with a few aligned
    squares. With blocks of two rows row-major needs only about half as
    many blocks, and the gain shrinks again.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(hw, mo, np, plt, viz):
    _order = hw.recursive_leaf_order(8, 1)
    _cblocks = _order[_order[:, 1] == 0][:, [0, 2]]  # C blocks, first k slice
    _matches = bool((_cblocks == hw.morton_curve(3)).all())
    _fig, _ax = plt.subplots(figsize=(3.8, 3.8))
    _ax.plot(_cblocks[:, 1], _cblocks[:, 0], color=viz.COLORS["morton"], linewidth=1.5)
    for _t, (_i, _j) in enumerate(_cblocks):
        _ax.annotate(str(_t), (_j, _i), ha="center", va="center", fontsize=7)
    _ax.set(xlim=(-0.5, 7.5), ylim=(7.5, -0.5), aspect="equal")
    _ax.set(xlabel="block column of C", ylabel="block row of C")
    _ax.set_title("matmul_recursive, 8 × 8 blocks")
    _ax.grid(False)
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(rf"""
    **The recursion walks $C$ in Morton order.** Here `recursive_leaf_order`
    for an $8 \times 8$ matrix with leaf size 1: the numbers are the order
    in which the recursive matmul first visits each block of $C$. The
    order equals `morton_curve(3)`: **{"yes" if _matches else "no"}**
    (checked in this cell). Quadrant splitting *is* the Z-order, which is
    why the recursive kernel needs no cache size: every subproblem, one
    aligned square each of $A$, $B$ and $C$, is finished before the next
    one starts, and at some depth those three squares fit into the cache.
    """),
        ],
        widths=[1, 1.4],
        align="center",
    )
    return


@app.cell
def _(mo):
    sim_cache = mo.ui.dropdown(
        options=["1", "2", "4", "8", "16", "32"], value="4", label="cache [KiB]"
    )
    sim_line = mo.ui.dropdown(
        options=["16", "32", "64", "128"], value="64", label="line [bytes]"
    )
    sim_ways = mo.ui.dropdown(options=["1", "2", "8"], value="8", label="ways")
    sim_n = mo.ui.dropdown(options=["16", "32", "48"], value="32", label="matrix n")
    sim_b = mo.ui.dropdown(options=["4", "8", "16"], value="8", label="tile / leaf b")
    mo.vstack(
        [
            mo.md(r"""
    ### 4.6 ★ A cache simulator in the browser (live)

    The benchmarks above need Numba and a real CPU. This one runs right
    here. `trace_matmul` runs the *same kernels* on matrices that log the
    address of every element they touch (`TracedMatrix`; the product comes
    out unchanged), and `simulate_cache` replays that address stream
    through a set-associative LRU cache written in pure Python: a line is a
    hit if it is still cached, otherwise a miss loads it and evicts the
    least recently used line of its set. The matrices are small (a few
    KiB each) so that it stays fast, and the cache is small to match.
    Change the cache and watch which loop order suffers.
    """),
            mo.hstack([sim_cache, sim_line, sim_ways, sim_n, sim_b], justify="start"),
        ]
    )
    return sim_b, sim_cache, sim_line, sim_n, sim_ways


@app.cell(hide_code=True)
def _(LABEL, at, hw, mo, np, plt, sim_b, sim_cache, sim_line, sim_n, sim_ways, viz):
    _n, _b = int(sim_n.value), int(sim_b.value)
    _cache = 1024 * int(sim_cache.value)
    _line, _ways = int(sim_line.value), int(sim_ways.value)
    _variants = ("ijk", "jki", "ikj", "blocked", "recursive", "peano")
    _stats = {}
    for _v in _variants:
        _addr, _tags, _ = hw.trace_matmul(_v, _n, block=_b)
        _stats[_v] = hw.simulate_cache(_addr, _cache, _line, _ways, _tags)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.3, 1])
    _bottom = np.zeros(len(_variants))
    for _tag, _name, _c in (
        (0, "A", viz.BLUE),
        (1, "B", viz.ORANGE),
        (2, "C", viz.AQUA),
    ):
        _h = np.array([_stats[_v].misses_by_tag.get(_tag, 0) for _v in _variants])
        _ax1.bar(_variants, _h, bottom=_bottom, color=_c, label=f"misses in {_name}")
        _bottom += _h
    _ax1.set(
        ylabel="cache misses",
        title=(
            f"{_n} × {_n} matrices ({8 * _n * _n // 1024} KiB each), "
            f"{sim_cache.value} KiB cache"
        ),
    )
    _ax1.legend(loc="upper right", fontsize=9)

    for _v in _variants:
        _g = at(_v, 1000) if _v in LABEL else None  # peano: not benchmarked
        if _g is None:
            continue
        _ax2.loglog(_stats[_v].miss_rate, _g, "o", color=viz.COLORS[_v], markersize=9)
        _ax2.annotate(
            LABEL[_v].split(",")[0],
            (_stats[_v].miss_rate, _g),
            textcoords="offset points",
            xytext=(7, 4),
            fontsize=9,
        )
    _ax2.set(
        xlabel="simulated miss rate (this cache)",
        ylabel="measured GFLOP/s, n = 1000 (4.1)",
        title="simulation vs. measurement",
    )
    for _axis in (_ax2.xaxis, _ax2.yaxis):
        _axis.set_minor_formatter(plt.NullFormatter())
    _fig.tight_layout()

    _rate = {_v: 100 * _stats[_v].miss_rate for _v in _variants}
    _floor = 3 * 8 * _n * _n // _line  # every line of A, B, C loaded once

    def _share(v, tags):
        """Fraction of the misses of variant v that fall into these matrices."""
        _by = _stats[v].misses_by_tag
        return sum(_by.get(_t, 0) for _t in tags) / max(_stats[v].misses, 1)

    _sh_b, _sh_ac = _share("ijk", (1,)), _share("jki", (0, 2))
    if _sh_b >= 0.8:
        _ijk = (
            f"ijk misses almost only in **B** ({_sh_b:.0%} of its misses: the"
            " column walk, a new line in every step)"
        )
    elif _sh_b >= 0.5:
        _ijk = f"ijk misses mostly in **B** ({_sh_b:.0%}: the column walk)"
    else:
        _ijk = (
            f"only {_sh_b:.0%} of ijk's misses are in **B** with this cache: its"
            " column walk costs little here"
        )
    _orders = ("ijk", "jki", "ikj")
    _most = max(_orders, key=lambda _v: _stats[_v].misses)
    _jki = f"jki has {_sh_ac:.0%} of its misses in **A and C** (two column walks)"
    if _most == "jki":
        _jki += ", the most of the three loop orders"
    _ikj = f"ikj walks rows, {_stats['ikj'].misses / _floor:.1f}× the minimum"
    if _most != "jki":
        _ikj += f"; here {_most} misses most"
    _rb = _stats["blocked"].misses / _floor
    _rr = _stats["recursive"].misses / _floor
    _tile = 3 * _b * _b * 8
    _tile_text = f"three tiles of side {_b} ({_tile / 1024:g} KiB)"
    if max(_rb, _rr) < 5:
        _block = (
            "Blocking and the recursive order come within a small factor of"
            f" the unavoidable minimum ({_rb:.1f}× and {_rr:.1f}× here): they"
            " reuse a tile while it is still in the cache."
        )
    elif _tile > _cache:
        _block = (
            f"Blocking and the recursive order stay at {_rb:.1f}× and"
            f" {_rr:.1f}× the unavoidable minimum: {_tile_text} do not fit into"
            f" the {sim_cache.value} KiB cache."
        )
    else:
        # the lines of the first tile of A, B and C (stored one after the
        # other, as in trace_matmul) and how many of them share one set
        _sets = _cache // (_line * _ways)
        _ii, _jj = np.meshgrid(np.arange(_b), np.arange(_b))
        _tl = (
            np.unique([_t * 8 * _n * _n + 8 * (_ii * _n + _jj) for _t in range(3)])
            // _line
        )
        _crowd = int(np.bincount(np.unique(_tl) % _sets).max())
        _why = (
            f"their lines crowd into the same sets, up to {_crowd} lines for"
            f" a set of {_ways} way{'s' if _ways > 1 else ''}, and evict each"
            " other (conflict misses, as in 4.3)"
            if _crowd > _ways
            else "a tile is used again only after the kernel has moved through"
            " other tiles, and with this cache its lines are evicted by then"
        )
        _block = (
            f"Blocking and the recursive order stay at {_rb:.1f}× and"
            f" {_rr:.1f}× the unavoidable minimum, although {_tile_text} would"
            f" fit into the {sim_cache.value} KiB cache: {_why}."
        )
    # simulated miss rates against the measured GFLOP/s, pair by pair
    _bench = [_v for _v in _variants if _v in LABEL and at(_v, 1000) is not None]
    _pairs = [(_x, _y) for _i, _x in enumerate(_bench) for _y in _bench[_i + 1 :]]
    _agree = sum(
        (_stats[_x].miss_rate - _stats[_y].miss_rate) * (at(_x, 1000) - at(_y, 1000))
        < 0
        for _x, _y in _pairs
    )
    if _agree == len(_pairs):
        _lead = "the bars explain the measurements without a single timing."
        _right = (
            "On the right, the simulated miss rates come in exactly the"
            " reverse order of the measured GFLOP/s at $n = 1000$: more"
            " misses, fewer flops per second."
        )
    else:
        _lead = "the bars show where each order loses its lines."
        _right = (
            f"On the right, with this cache only {_agree} of the"
            f" {len(_pairs)} pairs of kernels are ordered like the measured"
            " GFLOP/s at $n = 1000$ (more misses, fewer flops per second);"
            " the cache settings change the simulated order, the measured one"
            " stays."
        )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Miss rates: ijk {_rate["ijk"]:.1f} %, jki {_rate["jki"]:.1f} %, ikj
    {_rate["ikj"]:.1f} %, blocked {_rate["blocked"]:.1f} %, recursive
    {_rate["recursive"]:.1f} %, Peano order {_rate["peano"]:.1f} % of
    {_stats["ikj"].accesses:,} accesses (ikj). All matrices are stored row
    by row here; 4.7 stores them along the Peano curve.
    The unavoidable minimum is {_floor:,} misses: every line of A, B and C
    loaded once.

    **What to notice:** {_lead} {_ijk}; {_jki}; {_ikj}. {_block}

    {_right}

    Things to try: a cache larger than all three matrices (32 KiB at
    $n = 16$) makes every order equal; longer lines never hurt ikj's row
    walks but can hurt jki's column walks, because fewer lines fit into the
    same cache; a direct-mapped cache (1 way) adds *conflict* misses when
    rows of the matrices map to the same sets, the effect behind the
    power-of-two dips of 4.3; and a tile too large for the cache
    ($b = 16$ in 1 KiB with 8 ways) costs blocking its lead over ikj.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(hw, mo, np, plt, viz):
    _L = 7
    _N = 2**_L
    _layouts = {
        "row-major": (hw.row_major_curve, viz.ORANGE),
        "Hilbert": (hw.hilbert_curve, viz.BLUE),
        "Morton (Z)": (hw.morton_curve, viz.AQUA),
    }
    _kib = np.array([0.5, 1, 2, 3, 4, 6, 8, 12, 16, 32])
    _compulsory = _N * _N * 8 // 64
    _misses = {}
    for _name, (_make, _) in _layouts.items():
        _trace = hw.stencil_trace(_make(_L))
        _row = []
        for _k in _kib:
            # 8 ways where possible, fewer for the tiniest caches; 3, 6, 12 KiB
            # use 12 ways so that the number of sets stays a power of two
            _ways = 12 if _k in (3, 6, 12) else min(8, int(_k * 1024) // 64)
            _row.append(hw.simulate_cache(_trace, int(_k * 1024), 64, _ways).misses)
        _misses[_name] = np.array(_row)

    _fig, _ax = plt.subplots(figsize=(8, 4))
    for _name, (_, _c) in _layouts.items():
        _ax.semilogx(_kib, _misses[_name] / _compulsory, "o-", color=_c, label=_name)
    _ax.axhline(1, color=viz.GRAY, linestyle=":", linewidth=1)
    _ax.axvline(3 * _N * 8 / 1024, color=viz.GRAY, linestyle="--", linewidth=1)
    _ax.text(3 * _N * 8 / 1024 * 1.05, 2.8, "3 grid rows fit", color=viz.TEXT_SECONDARY)
    _ax.set(
        xlabel="cache size [KiB]",
        ylabel="misses / compulsory misses",
        title=f"5-point stencil sweep, {_N} × {_N} grid stored along each order",
    )
    _ax.set_xticks(_kib, [f"{_k:g}" for _k in _kib])
    _ax.xaxis.set_minor_formatter(plt.NullFormatter())
    _ax.legend(loc="upper right")
    _fig.tight_layout()

    _small, _large = 2, 8
    _i_s, _i_l = list(_kib).index(_small), list(_kib).index(_large)
    mo.vstack(
        [
            mo.md(r"""
    **Space-filling curves in the simulator.** The same simulator answers
    the question 4.4 and 4.5 left open: does a Hilbert layout really save
    cache misses? `stencil_trace` stores a grid in the order of a curve
    and sweeps it in that order, reading every cell's five-point stencil,
    as a Jacobi sweep does. The plot counts the misses relative to the
    unavoidable minimum (every line loaded once).
    """),
            _fig,
            mo.md(rf"""
    At {_small} KiB: row-major {_misses["row-major"][_i_s] / _compulsory:.1f}×,
    Hilbert {_misses["Hilbert"][_i_s] / _compulsory:.1f}× the minimum; at
    {_large} KiB: row-major {_misses["row-major"][_i_l] / _compulsory:.2f}×,
    Hilbert {_misses["Hilbert"][_i_l] / _compulsory:.2f}×.

    **What to notice:** row-major has a cliff. A row-major stencil sweep
    needs the row above, the current row and the row below in cache; once
    those three rows fit, every line is loaded exactly once and nothing
    beats it. Below that size every line is loaded three times. The curves
    never reach the minimum (their neighbours are sometimes far away in
    memory, 4.5), but they degrade gracefully: at every cache size some
    block of the grid fits, the same cache-oblivious idea as the recursive
    matrix product. So a Hilbert layout pays off when rows are long
    compared with the cache, in large 2D or 3D grids, and costs a little
    when they are short.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    peano_size = mo.ui.dropdown(
        {"3 × 3": 1, "9 × 9": 2}, value="3 × 3", label="matrices"
    )
    mo.md(r"""
    ### 4.7 ★ The Peano product: every step touches a neighbour (live)

    `matmul_peano` does the updates $c_{ij} \mathrel{+}= a_{ik} b_{kj}$ in
    the order of the 3D Peano curve (section 2). Here the matrices are
    $3 \times 3$ or $9 \times 9$ with leaf size 1, so every step is a single
    update. Top: the elements the chosen update reads, in each matrix
    numbered along the Peano curve. Bottom: imagine a finger on the current
    element of each matrix. The curves add up how far the three fingers
    have travelled through memory, in elements, if the same updates run on
    matrices stored along the Peano curve or row by row (both traced from
    the real kernel, `trace_matmul`).
    """)
    return (peano_size,)


@app.cell
def _(mo, peano_size):
    peano_step = mo.ui.slider(
        0,
        27**peano_size.value - 1,
        value=4 * peano_size.value,
        label="update",
        show_value=True,
    )
    return (peano_step,)


@app.cell
def _(hw):
    # small matrices through a small cache: order and storage, computed once
    PEANO_RUNS = {
        "ikj, row-major": ("ikj", "row_major"),
        "recursive, row-major": ("recursive", "row_major"),
        "Peano order, row-major": ("peano", "row_major"),
        "ikj, Peano layout": ("ikj", "peano"),
        "Peano order, Peano layout": ("peano", "peano"),
    }
    PEANO_SETUP = {"n": 27, "leaf": 3, "cache": 2048, "line": 64, "ways": 8}
    PEANO_MISSES = {}
    for _name, (_v, _layout) in PEANO_RUNS.items():
        _addr, _tags, _ = hw.trace_matmul(
            _v, PEANO_SETUP["n"], block=PEANO_SETUP["leaf"], layout=_layout
        )
        PEANO_MISSES[_name] = hw.simulate_cache(
            _addr,
            PEANO_SETUP["cache"],
            PEANO_SETUP["line"],
            PEANO_SETUP["ways"],
            _tags,
        ).misses
    PEANO_COMPULSORY = 3 * PEANO_SETUP["n"] ** 2 * 8 // PEANO_SETUP["line"]
    return PEANO_COMPULSORY, PEANO_MISSES, PEANO_SETUP


@app.cell(hide_code=True)
def _(
    PEANO_COMPULSORY,
    PEANO_MISSES,
    PEANO_SETUP,
    hw,
    mo,
    np,
    peano_size,
    peano_step,
    plt,
    viz,
):
    _L = peano_size.value
    _n = 3**_L
    _t = min(peano_step.value, 27**_L - 1)
    _order = hw.peano_curve_3d(_L)
    _index = hw.visit_index(hw.peano_curve(_L))

    def _positions(layout):
        """Element positions of the a, b, c read by every update."""
        _addr, _tags, _ = hw.trace_matmul("peano", _n, block=1, layout=layout)
        _pos = _addr // 8 - _tags.astype(np.int64) * _n * _n
        return _pos[_tags == 0], _pos[_tags == 1], _pos[_tags == 2][::2]

    _peano_pos = _positions("peano")
    _row_pos = _positions("row_major")
    _i, _k, _j = (int(_x) for _x in _order[_t])
    _cells = {"A": (_i, _k), "B": (_k, _j), "C": (_i, _j)}
    _colors = {"A": viz.BLUE, "B": viz.ORANGE, "C": viz.AQUA}

    _fig, _axd = plt.subplot_mosaic(
        [["A", "B", "C"], ["way", "way", "way"]],
        figsize=(10, 6.4),
        height_ratios=[1.1, 1],
    )
    for _name, (_r, _c) in _cells.items():
        _ax = _axd[_name]
        _ax.imshow(
            np.zeros((_n, _n)), cmap="Greys", vmin=0, vmax=1, interpolation="nearest"
        )
        _prev = _order[max(_t - 1, 0)]
        _pr, _pc = {"A": (0, 1), "B": (1, 2), "C": (0, 2)}[_name]
        _ax.add_patch(
            plt.Rectangle(
                (_prev[_pc] - 0.5, _prev[_pr] - 0.5),
                1,
                1,
                color=viz.COLORS["faint"],
            )
        )
        _ax.add_patch(plt.Rectangle((_c - 0.5, _r - 0.5), 1, 1, color=_colors[_name]))
        if _n <= 9:
            for _rr in range(_n):
                for _cc in range(_n):
                    _ax.text(
                        _cc,
                        _rr,
                        str(_index[_rr, _cc]),
                        ha="center",
                        va="center",
                        fontsize=9 if _n == 3 else 6,
                        color=viz.TEXT,
                    )
        _sub = {"A": f"a[{_i},{_k}]", "B": f"b[{_k},{_j}]", "C": f"c[{_i},{_j}]"}
        _ax.set_title(f"{_name}: {_sub[_name]} at {_index[_r, _c]}", fontsize=10)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.grid(False)
    # distance between the positions of consecutive updates, all three matrices
    _way = {
        _lab: np.r_[0, np.cumsum(sum(np.abs(np.diff(_p)) for _p in _pos))]
        for _lab, _pos in (("row by row", _row_pos), ("Peano curve", _peano_pos))
    }
    _ax = _axd["way"]
    for _lab, _role in (("row by row", "row_major"), ("Peano curve", "peano")):
        _ax.plot(_way[_lab], color=viz.COLORS[_role], linewidth=2, label=_lab)
        _ax.plot(_t, _way[_lab][_t], "o", color=viz.COLORS[_role], markersize=7)
    _ax.axvline(_t, color=viz.TEXT_SECONDARY, linestyle=":", linewidth=1)
    _ax.set(
        xlabel="update",
        ylabel="elements travelled",
        title="way through memory so far, A, B and C together",
    )
    _ax.legend(fontsize=9, loc="upper left", title="matrices stored")
    _fig.tight_layout()

    _total_pe, _total_rm = (int(_way[_k][-1]) for _k in ("Peano curve", "row by row"))
    _updates = len(_order)
    _max_pe = max(int(np.abs(np.diff(_p)).max()) for _p in _peano_pos)
    _max_rm = max(int(np.abs(np.diff(_p)).max()) for _p in _row_pos)
    _m = PEANO_MISSES
    _best = _m["Peano order, Peano layout"]
    _miss_rows = "\n".join(
        f"    | {_lab} | {_cnt:,} | {_cnt / PEANO_COMPULSORY:.1f}× |"
        for _lab, _cnt in _m.items()
    )
    _note = mo.md(rf"""
    Along the Peano curve the total way grows in a straight line, by exactly
    {_total_pe / (_updates - 1):g} elements per update: one index changes, so
    one finger rests and the other two move by {_max_pe} (faint: the step
    before). Stored row by row, the same {_updates} updates need a way of
    {_total_rm:,} instead of {_total_pe:,} elements,
    {_total_rm / _total_pe:.1f} times as much, because every change of a row
    index is a jump of {_max_rm} positions, a whole row.

    The cache simulator of 4.6 on ${PEANO_SETUP["n"]} \times {PEANO_SETUP["n"]}$
    matrices (leaf {PEANO_SETUP["leaf"]}, a {PEANO_SETUP["cache"] // 1024} KiB
    cache, {PEANO_SETUP["line"]}-byte lines) counts the misses; the
    unavoidable minimum
    is {PEANO_COMPULSORY:,} (every line of $A$, $B$, $C$ loaded once).

    | order, storage | misses | × minimum |
    |---|---|---|
{_miss_rows}

    The Peano order on Peano
    storage comes within {_best / PEANO_COMPULSORY:.1f}× of it, and beats
    the Peano order on row-major storage by
    {_m["Peano order, row-major"] / _best:.1f}×. The layout alone does not
    help: ikj on Peano storage misses
    {_m["ikj, Peano layout"] / _m["ikj, row-major"]:.1f}× as often as on
    row-major storage, because its row walks now jump. Order and storage
    have to follow the same curve.
    """)
    mo.vstack(
        [
            viz.experiment(
                [peano_size, peano_step],
                _fig,
                _note,
                readout=(
                    f"update {_t}: c[{_i},{_j}] += a[{_i},{_k}] · b[{_k},{_j}]",
                    f"way {_way['Peano curve'][_t]:,} (Peano), "
                    f"{_way['row by row'][_t]:,} (rows)",
                ),
            ),
            mo.callout(
                mo.md(
                    "**Key idea.** Compute along the curve you store along: "
                    "then every operand of the next update is the current one "
                    "or its neighbour in memory, at every level of the "
                    "recursion (with leaf 1, as here; larger leaves keep it "
                    "between leaf blocks)."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(SIZES, at, meta_int, mo, np):
    _orders = ("ijk", "ikj", "jki")
    _common = [
        _n
        for _n in SIZES.series("jki")[0]
        if all(at(_v, _n) is not None for _v in _orders)
    ]

    def _spread_at(n):
        _g = [at(_v, n) for _v in _orders]
        return max(_g) / min(_g)

    _spread, _n_spread = max((_spread_at(_n), _n) for _n in _common)
    # L1 sets that the n elements of one column fall into (as in 4.3)
    _l1, _ways, _line = (meta_int(k) for k in ("l1d_bytes", "l1d_ways", "line_bytes"))
    _qual = ""
    if None not in (_l1, _ways, _line):
        _sets = _l1 // (_ways * _line)

        def _hit(n):
            return len(np.unique((np.arange(n) * n * 8 // _line) % _sets))

        _free = [_n for _n in _common if _hit(_n) == min(_n, _sets)]
        if _hit(_n_spread) < min(_n_spread, _sets) and _free:
            _near = min(_free, key=lambda _n: abs(_n - _n_spread))
            _qual = (
                f" At $n = {_n_spread}$ every column also falls into only"
                f" {_hit(_n_spread)} of the {_sets} L1 sets (4.3), which makes"
                f" the column walks worse still; at $n = {_near}$, where a column"
                f" uses all the sets it can, the spread is {_spread_at(_near):.1f}×."
            )
    mo.md(rf"""
    ## 5. Three takeaways

    1. **Data movement, not flops, sets the speed.** The same $2n^3$ flops
       ran up to {_spread:.0f}× apart at $n = {_n_spread}$ just by
       reordering the three loops, because the innermost loop either walks
       along rows or down columns.{_qual}
    2. **Blocking and recursion buy back reuse, but only if the compiler
       can still vectorise the inner loop.** A first version of the blocked
       kernel, with an inner loop `range(jj, je)`, ran clearly slower
       than plain ikj; with a 0-based loop over row views it ends ahead, by a
       modest factor, since ikj is already prefetch-friendly. The remaining
       gap to BLAS is register blocking, packing and SIMD. Measure, don't
       assume.
    3. **Benchmarks need a protocol.** Warm-up (compilation), median of
       several samples, a pinned core, a fixed number of BLAS threads, a
       documented machine, and sizes that are not all powers of two: at
       $n = 512$ and $1024$ all lines of a column compete for a single L1
       cache set.
    """)
    return


@app.cell(hide_code=True)
def _(hw, mo, np):
    # the five timed kernels against each other, the Peano kernel and BLAS,
    # on one random product; small leaves so that both recursions split
    _nc = 27
    _rng = np.random.default_rng(1)
    _A, _B = _rng.standard_normal((_nc, _nc)), _rng.standard_normal((_nc, _nc))
    _ref = hw.matmul_ikj(_A, _B)
    _five = {
        "ijk": hw.matmul_ijk(_A, _B),
        "jki": hw.matmul_jki(_A, _B),
        "blocked": hw.matmul_blocked(_A, _B, b=8),
        "recursive": hw.matmul_recursive(_A, _B, leaf=4),
    }
    _same = [_k for _k, _C in _five.items() if np.array_equal(_C, _ref)]
    _diff = {
        "Peano": float(np.abs(hw.matmul_peano(_A, _B, leaf=3) - _ref).max()),
        "BLAS": float(np.abs(_A @ _B - _ref).max()),
    }
    if len(_same) == len(_five):
        _bits = (
            "The five timed kernels (ijk, ikj, jki, blocked, recursive) add"
            " the products of one $c_{ij}$ in the same order"
            r" $k = 0, 1, \dots$, so they agree bit for bit"
        )
    else:
        _bits = (
            "The timed kernels add the products of one $c_{ij}$ in the same"
            r" order $k = 0, 1, \dots$; here ikj agrees bit for bit with "
            + (", ".join(_same) if _same else "none of the others")
        )
    _peano = (
        "the Peano kernel, whose walk visits the $k$-blocks of a $c_{ij}$ in"
        " serpentine order, "
        + (
            f"differs by up to {_diff['Peano']:.0e}"
            if _diff["Peano"]
            else "happens to agree on this product"
        )
    )
    _blas = (
        "`A @ B` (BLAS sums in yet another order, several partial sums at"
        " once) "
        + (
            f"by up to {_diff['BLAS']:.0e}"
            if _diff["BLAS"]
            else "happens to agree on this product"
        )
    )
    mo.md(rf"""
    ## 6. Connections to other chapters

    - **Chapter 4, direct solvers.** The runtime plot of its
      [bonus notebook](../04_bonus_direct_solvers/) times the same
      $O(n^3)$ elimination as Python loops, as one vectorised update per
      step and through LAPACK, at very different speeds. The bonus of this
      chapter explains the first gap (interpreter overhead, section 1):
      the vectorised update pays it once per step instead of once per
      flop. This chapter explains the second: LAPACK spends its time in
      blocked, BLAS-backed matrix products (and on a machine with several
      cores runs them on several threads, which this chapter, timing one
      core, does not measure).
    - **Chapter 6, iterative methods.** Jacobi updates every unknown from
      the old vector, so all updates are independent and parallelise (one
      `numba.prange` away); red-black Gauss–Seidel does the same per
      colour, while lexicographic Gauss–Seidel is sequential in this loop
      order (only a wavefront along the anti-diagonals could run in
      parallel). A
      matrix-free stencil also needs O(n) memory instead of O(n²).
    - **Chapter 2, FFT.** The recursive FFT splits the problem in halves
      like the recursive matmul splits quadrants, and gets a similar
      locality without any cache parameter (though not the optimal miss
      count of the recursive matmul).
    - **Chapter 7, eigenvalues.** A QR step applies plane rotations to
      pairs of rows and columns: little arithmetic per element loaded, the
      opposite of a matrix product. Where LAPACK reaches matmul speed in
      eigenvalue codes, it is in the blocked reduction to tridiagonal or
      Hessenberg form, and, for nonsymmetric matrices, in multishift QR,
      which collects many rotations into matrix products.
    - **Chapter 1, floating point.** {_bits}. Checked in this cell on
      random ${_nc} \times {_nc}$ matrices: {_peano}, and {_blas}. The
      tests therefore compare on integer-valued matrices, where every order
      is exact.
    - **[Bonus: Parallelism and Performance Models](../08_bonus_hardware/).**
      It covers interpreter overhead, parallel Jacobi and Gauss–Seidel
      sweeps with Amdahl and Karp–Flatt, and the roofline, ECM and ccNUMA
      models (the background of the ECM exercise in the practice section).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(8),
        value=exercises.names(8)[0],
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
    typical mistake (a column walk counted like a row, the Z-order taken
    for the Hilbert curve, $BA$ instead of $AB$, ...) gets a hint instead
    of just a cross.
    "Printable worksheet" downloads a PDF with six exercises and a
    separate solution page, ready to print.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([8], count=6, seed=practice_new.value),
        filename="worksheet_chapter_8.pdf",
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
