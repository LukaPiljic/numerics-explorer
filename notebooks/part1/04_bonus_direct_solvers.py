import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 4 - Bonus: Speed of Elimination",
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
    from numprog.part1.ch04_direct_solvers import linear_direct as ld

    return ld, mo, viz


@app.cell
def _(viz):
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    return np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 4 · Bonus: Speed of Elimination

    [Chapter 4](../04_direct_solvers/) counts the cost of Gaussian
    elimination in flops (floating-point operations $+, -, \cdot, /$):
    $\tfrac{2}{3}n^3$ for the factorisation, $2n^2$
    per further right-hand side. This companion goes beyond the course core
    and asks how long those flops take on a real machine. It times the
    chapter's own `lu_partial_pivot` against LAPACK, which is hardware
    material that Chapter 8 continues.
    """)
    return


@app.cell(hide_code=True)
def _(ld, mo, np, plt, time, viz):
    def _per_call(fn, min_time=0.02):
        # repeat fn until min_time has passed: seconds per call
        calls, start = 0, time.perf_counter()
        while True:
            fn()
            calls += 1
            elapsed = time.perf_counter() - start
            if elapsed >= min_time:
                return elapsed / calls

    _rng = np.random.default_rng(11)
    _sizes = {
        "loops": [16, 32, 64, 128],
        "vectorized": [16, 32, 64, 128, 256, 512],
        "numpy": [16, 32, 64, 128, 256, 512, 1024],
    }
    _fns = {}
    for _key, _ns in _sizes.items():
        for _n in _ns:
            _A = _rng.standard_normal((_n, _n))
            _b = _rng.standard_normal(_n)
            if _key == "loops":
                _fn = lambda A=_A: ld.lu_partial_pivot(A, vectorized=False)  # noqa: E731
            elif _key == "vectorized":
                _fn = lambda A=_A: ld.lu_partial_pivot(A)  # noqa: E731
            else:
                _fn = lambda A=_A, b=_b: np.linalg.solve(A, b)  # noqa: E731
                _fn()  # the first LAPACK call per size starts threads, untimed
            _fns[_key, _n] = _fn
    # interleaved rounds over all codes and sizes, best of the rounds: a busy
    # moment spoils one round of one point, not a whole curve
    _rounds = 1 if viz.fast_mode() else 3
    _best = dict.fromkeys(_fns, np.inf)
    for _round in range(_rounds):
        for _point, _fn in _fns.items():
            _best[_point] = min(_best[_point], _per_call(_fn))
    _times = {_key: [_best[_key, _n] for _n in _ns] for _key, _ns in _sizes.items()}

    # what the prose claims is read off these numbers. A curve is steady if
    # every doubling of n changes its time by a factor between 2^-0.15 and
    # 2^4; LAPACK must also beat our vectorised code at the largest common
    # n. A busy machine breaks this (LAPACK's threads suffer most).
    _n_common = _sizes["vectorized"][-1]
    _lapack_ratio = _times["vectorized"][-1] / _times["numpy"][-2]
    _steady = {
        _key: bool(np.all(np.abs(np.diff(np.log2(_t)) - 1.925) <= 2.075))
        for _key, _t in _times.items()
    }
    _steady["numpy"] = _steady["numpy"] and _lapack_ratio > 1
    _slopes = {
        _key: viz.empirical_order(np.array(_ns[-3:]), np.array(_times[_key][-3:]))
        for _key, _ns in _sizes.items()
    }
    # the prose below explains slopes up to about 3; a steeper one is noise
    for _key in ("vectorized", "numpy"):
        _steady[_key] = _steady[_key] and _slopes[_key] <= 3.3

    _labels = {
        "loops": "own LU, Python loops",
        "vectorized": "own LU, vectorised",
        "numpy": "np.linalg.solve (LAPACK)",
    }
    _fig, _ax = plt.subplots(figsize=(7, 4.5))
    for _key, _ns in _sizes.items():
        _ax.loglog(
            _ns,
            _times[_key],
            "o-",
            markersize=4,
            color=viz.COLORS[_key],
            label=_labels[_key]
            + (
                f" (slope {_slopes[_key]:.1f})" if _steady[_key] else " (disturbed run)"
            ),
        )
    viz.loglog_reference(
        _ax, [16, 1024], 3, (128, _times["vectorized"][3]), label="slope 3"
    )
    _ax.set(xlabel="n", ylabel="time [s]", title="Runtime of Gaussian elimination")
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    loop_ratio = _times["loops"][-1] / _times["vectorized"][3]
    _n_big = _sizes["numpy"][-1]
    _gflops = 2 / 3 * _n_big**3 / _times["numpy"][-1] / 1e9
    _at_128 = [_times[_key][3] for _key in _sizes]
    _span = max(_at_128) / min(_at_128)

    def _times_str(r):
        return f"{r:.0f}×" if r >= 10 else f"{r:.1f}×"

    _apart = (
        f"at $n = 128$ the slowest code takes {_times_str(_span)} as long as "
        "the fastest"
    )
    if _steady["numpy"]:
        _apart += (
            f", and at $n = {_n_common}$ LAPACK is still "
            f"{_times_str(_lapack_ratio)} faster than the vectorised code"
        )
    _names = {"loops": "loop", "vectorized": "vectorised", "numpy": "LAPACK"}
    _ok = [_key for _key in _sizes if _steady[_key]]
    _bad = [_names[_key] for _key in _sizes if not _steady[_key]]
    _slope_text = (
        "Over the last three sizes the measured slopes are "
        + ", ".join(f"{_slopes[_key]:.1f} ({_names[_key]})" for _key in _ok)
        + "."
        if _ok
        else ""
    )
    _vec, _lap = _slopes["vectorized"], _slopes["numpy"]
    _notes = []
    if _steady["vectorized"] and _vec < 2.7:
        _notes.append(
            "The vectorised version pays the overhead once per step, $n$ "
            "times, so at these sizes part of its time still grows only like "
            "$n$ and its slope stays below 3."
        )
    elif _steady["vectorized"]:
        _notes.append(
            "The vectorised version already reaches a slope near 3: its "
            "arithmetic outweighs the overhead per step."
        )
    if _steady["numpy"] and _lap < 2.7:
        _notes.append(
            f"LAPACK runs at {_gflops:.1f} GFlop/s at $n = {_n_big}$ and gets "
            "faster per flop as $n$ grows (more of the work runs as blocked "
            "matrix-matrix products, and on a desktop on several cores), so "
            "its slope stays below 3 too."
        )
    elif _steady["numpy"]:
        _notes.append(
            f"LAPACK runs at {_gflops:.1f} GFlop/s at $n = {_n_big}$ and its "
            "slope is near 3: its time is the arithmetic."
        )
    if _bad:
        _notes.append(
            f"The {' and '.join(_bad)} timings are disturbed in this run "
            "(they do not grow steadily with $n$, or LAPACK is not faster "
            "than our own code), a sign that the machine was busy: their "
            "slopes mean nothing, so run the cell again when it is idle."
        )
    _notes_text = " ".join(_notes)
    _how = (
        "once"
        if _rounds == 1
        else f"in {_rounds} interleaved rounds, best of the rounds"
    )
    mo.vstack(
        [
            mo.md(rf"""
    ## 1. Same algorithm, same $O(n^3)$, very different speed

    Three implementations of the same elimination, timed live: our LU as a
    Python triple loop, our LU with one vectorised rank-1 update per step,
    and NumPy's `np.linalg.solve`, which calls LAPACK. Every point is
    measured {_how}, each measurement repeating the call for at least
    20 ms. A busy machine can still disturb the timings, most of all the
    short LAPACK calls.
    """),
            viz.experiment(
                [],
                _fig,
                mo.md(rf"""
    At $n = 128$ the loop version is {loop_ratio:.0f}× slower than the
    vectorised one, with exactly the same arithmetic. All three have the
    same complexity, but {_apart}. The loop pays interpreter overhead for
    every single flop, the vectorised version pays it once per step, and
    LAPACK additionally blocks the work for the cache and, in a desktop
    NumPy, may use several cores (the browser version runs on one).
    {_slope_text} {_notes_text} Chapter 8 is about where the remaining
    factor comes from.
    """),
                readout=("loops / vectorised at n = 128", f"{loop_ratio:.0f}×"),
            ),
        ]
    )
    return (loop_ratio,)


@app.cell(hide_code=True)
def _(loop_ratio, mo):
    mo.md(rf"""
    ## 2. Takeaways

    1. **The flop count does not fix the runtime.** Three codes with the
       same $O(n^3)$ elimination take very different times: at $n = 128$
       the Python loops alone are {loop_ratio:.0f}× slower than one
       vectorised update per step.
    2. **In Python the overhead per operation dominates.** One vectorised
       rank-1 update per step pays the interpreter once per step instead of
       once per flop; LAPACK adds cache blocking and, outside the
       browser, often several cores on top.
    """)
    return


if __name__ == "__main__":
    app.run()
