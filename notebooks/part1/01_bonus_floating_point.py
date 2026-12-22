import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 1 - Bonus: Low Precision and Rounding",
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
    from numprog.part1.ch01_floating_point import floating_point as fp

    return fp, mo, viz


@app.cell
def _(viz):
    import math

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    return math, np, plt


@app.cell(hide_code=True)
def _(fp, mo):
    mo.md(rf"""
    # Chapter 1 · Bonus: Low Precision and Rounding

    The course core of [Chapter 1](../01_floating_point/) works in double
    precision and rounds to nearest. This notebook goes beyond it: it sums
    in 16-bit formats such as bfloat16, which keeps only
    $t = {fp.FORMAT_BITS["bfloat16"]}$ mantissa bits, and uses the other
    rounding modes on purpose. It builds on the unit roundoff, the toy
    number system with its four rounding modes, and the summation methods
    of the chapter.

    *Move the sliders and change the formats, all plots update live.*
    """)
    return


@app.cell
def _(fp, mo, np):
    _eps = {
        "float16": float(fp.machine_epsilon_of(np.float16)),
        "bfloat16": 2.0 ** (1 - fp.FORMAT_BITS["bfloat16"]),
        "float32": float(fp.machine_epsilon_of(np.float32)),
    }
    mp_format = mo.ui.dropdown(
        options=["bfloat16", "float16", "float32"], value="bfloat16", label="format"
    )
    mo.vstack(
        [
            mo.md(rf"""
    ## 1. Mixed precision: summing in bfloat16

    Machine learning trains in 16-bit formats because they halve memory and
    double throughput. They differ in how the 16 bits are split:

    | format | mantissa bits $t$ (with hidden bit) | exponent bits | eps |
    |---|---|---|---|
    | float16 | 11 | 5 | {_eps["float16"]:.1e} |
    | bfloat16 | 8 | 8 (same range as float32) | {_eps["bfloat16"]:.1e} |
    | float32 | 24 | 8 | {_eps["float32"]:.1e} |

    Data: $10^4$ uniform random numbers in $[0, 1)$, reference `math.fsum`
    of the rounded inputs.
    """),
            mo.accordion(
                {
                    "How the 16-bit sums are computed": mo.md(r"""
    eps of float16 and float32 is measured with the halving loop of chapter
    1 in that dtype (`machine_epsilon_of`).

    NumPy has no bfloat16, so the sums below simulate $t$-bit arithmetic:
    every input and every single addition is rounded to $t$ bits
    (`sum_in_precision`).
    """)
                }
            ),
            mp_format,
        ]
    )
    return (mp_format,)


@app.cell(hide_code=True)
def _(fp, math, mo, mp_format, np, plt, viz):
    _t = fp.FORMAT_BITS[mp_format.value]
    _data = fp.round_to_format(np.random.default_rng(1).random(10_000), mp_format.value)
    _ns = np.unique(np.logspace(1, 4, 12).astype(int))
    _labels = {"naive": "naive loop", "pairwise": "pairwise", "kahan": "Kahan"}
    _roles = {"naive": "naive", "pairwise": "pairwise", "kahan": "stable"}
    _err = {_m: [] for _m in _labels}
    for _n in _ns:
        _exact = math.fsum(_data[:_n])
        for _m in _labels:
            _val = fp.sum_in_precision(_data[:_n], _t, _m)
            _err[_m].append(max(abs(_val - _exact) / _exact, 2.0**-60))

    # the three curves coincide for small n: different line styles and
    # markers, the naive loop on top, keep all three visible
    _styles = {
        "naive": ("o-", 5, 3),
        "pairwise": ("s--", 6, 2),
        "kahan": ("^:", 7, 1),
    }
    _fig, _ax = plt.subplots()
    for _m, _e in _err.items():
        _fmt, _size, _z = _styles[_m]
        _ax.loglog(_ns, _e, _fmt, color=viz.COLORS[_roles[_m]], label=_labels[_m],
                   markersize=_size, markerfacecolor="none", zorder=_z)  # fmt: skip
    _u = 2.0**-_t
    # labelled in the legend: a text label on the line would collide with
    # the data points of some format
    _ax.axhline(_u, color=viz.COLORS["level"], linestyle=":", linewidth=1,
                label="unit roundoff 2^-t")  # fmt: skip
    _ax.set(
        xlabel="number of terms n",
        ylabel="relative error",
        ylim=(_u / 1000, 2),
        title=f"Summation in {mp_format.value} (t = {_t})",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    _final = {_m: _e[-1] for _m, _e in _err.items()}
    # The note talks about bfloat16 and float16 whatever the dropdown shows.
    _stall = {_f: 2 ** fp.FORMAT_BITS[_f] for _f in ("bfloat16", "float16")}
    _bf = fp.round_to_format(np.random.default_rng(1).random(10_000), "bfloat16")
    _bf_err = abs(
        fp.sum_in_precision(_bf, fp.FORMAT_BITS["bfloat16"], "naive") - math.fsum(_bf)
    ) / math.fsum(_bf)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Relative error for $n = 10^4$: naive {_final["naive"]:.1e}, pairwise
    {_final["pairwise"]:.1e}, Kahan {_final["kahan"]:.1e}.

    **What to notice:** in bfloat16 the naive loop does not just get less
    accurate, it **stops adding**: once the running sum is about $2^t$
    times larger than the summands (here around {_stall["bfloat16"]}), every
    new term is smaller than half a unit in the last place and is rounded
    away. The result for $n = 10^4$ is off by {100 * _bf_err:.0f} %
    (float16 stalls the same way, later, near {_stall["float16"]}).
    Pairwise and Kahan summation stay within a few units of $2^{{-t}}$.

    This is why mixed-precision training
    keeps a float32 "master copy" of the weights and accumulates in float32:
    millions of tiny gradient updates would otherwise vanish exactly like
    these terms. Switch to float32 and the same three curves look like the
    double precision plot of chapter 1 (4.3), just shifted up.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    sr_k = mo.ui.slider(
        10, 16, step=1, value=13, label="update size 2^-k, k =", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Stochastic rounding: updates that are too small to count

    A weight $w = 1$ in bfloat16 receives $10^4$ updates of size $2^{-k}$.
    The next bfloat16 number above 1 is $1 + 2^{-7}$, so every update below
    half of that gap ($k \ge 9$) is rounded away: with rounding to nearest,
    $w$ never moves.

    **Stochastic rounding** (`round_stochastic`) rounds up with a probability
    equal to the distance to the lower neighbour in units of the gap, here
    $2^{-k} / 2^{-7}$ as long as $w < 2$ (the gap doubles at every power of
    two), and down otherwise. A single addition is then wrong
    by up to one gap, but right *on average*, so the errors of $10^4$
    updates largely cancel instead of adding up.

    Left: the running value of $w$ for rounding to nearest
    (`cumsum_in_precision`) and five stochastic runs. Right: the final $w$
    of 100 stochastic runs.
    """),
            mo.accordion(
                {
                    "Aside: hardware and random numbers": mo.md(r"""
    Some AI accelerators (Graphcore's IPU, for example) can round this way
    in hardware.

    The 100 runs are computed side by side as one array. The coin flips
    need their own random generator: if they are correlated with random
    data, a sum can stall again.
    """)
                }
            ),
            sr_k,
        ]
    )
    return (sr_k,)


@app.cell(hide_code=True)
def _(fp, mo, np, plt, sr_k, viz):
    _t, _n = fp.FORMAT_BITS["bfloat16"], 10_000
    _delta = 2.0**-sr_k.value
    _updates = np.concatenate([[1.0], np.full(_n, _delta)])
    _exact = 1.0 + _n * _delta
    _steps = np.arange(_n + 1)
    _nearest = fp.cumsum_in_precision(_updates, _t)
    # 100 stochastic runs side by side: w holds one weight per run
    _rng = np.random.default_rng(0)
    _w = np.ones(100)
    _history = np.empty((_n + 1, 100))
    _history[0] = _w
    for _k in range(1, _n + 1):
        _w = fp.round_stochastic(_w + _delta, _t, _rng)
        _history[_k] = _w
    _runs = _history.T
    _finals = _w

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=[1.4, 1])
    _ax1.plot(
        _steps,
        1.0 + _steps * _delta,
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.5,
        label="exact",
    )
    for _i, _r in enumerate(_runs[:5]):
        _ax1.plot(
            _steps,
            _r,
            color=viz.COLORS["stochastic"],
            linewidth=1,
            alpha=0.7,
            label="stochastic rounding" if _i == 0 else None,
        )
    _ax1.plot(
        _steps,
        _nearest,
        color=viz.COLORS["nearest"],
        linewidth=2,
        label="round to nearest",
    )
    _ax1.set(xlabel="update", ylabel="w", title=f"w = w + 2^-{sr_k.value} in bfloat16")
    _ax1.legend(loc="upper left")
    # every final w is a bfloat16 number: bins of a power-of-two width, with
    # edges halfway between grid points, hold equally many possible values
    _g_min, _g_max = np.ldexp(1.0, np.frexp([_finals.min(), _finals.max()])[1] - _t)
    _width = max(_g_max, 2.0 ** np.ceil(np.log2(max(np.ptp(_finals), _g_max) / 15)))
    _edges = (
        np.arange(np.floor(_finals.min() / _width), _finals.max() / _width + 2) * _width
        - _g_min / 2
    )
    _ax2.hist(_finals, bins=_edges, color=viz.COLORS["stochastic"], alpha=0.75)
    _ax2.axvline(_exact, color=viz.COLORS["reference"], linewidth=2, label="exact")
    _ax2.axvline(
        np.mean(_finals),
        color=viz.COLORS["stochastic_mean"],
        linestyle="--",
        label="mean of 100 runs",
    )
    _ax2.axvline(
        _nearest[-1], color=viz.COLORS["nearest"], linewidth=2, label="round to nearest"
    )
    _ax2.set(xlabel="final w", ylabel="runs", title="Final value, 100 runs")
    _ax2.legend(loc="upper left", fontsize=9)
    _fig.tight_layout()

    _rel_noise = np.std(_finals) / (_exact - 1.0)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Exact final value {_exact:.4f}; round to nearest {_nearest[-1]:.4f};
    stochastic rounding {np.mean(_finals):.4f} on average, spread (standard
    deviation) {np.std(_finals):.4f}, that is {100 * _rel_noise:.0f} % of
    the total change.

    **What to notice:** rounding to nearest has a *bias*: every update is
    rounded the same way, down to zero, and the errors add up to the whole
    change. Stochastic rounding turns the bias into noise with mean zero,
    so the runs scatter around the exact line instead of lying flat.

    The noise is not free: the smaller the updates (larger $k$), the fewer of
    them round up, and the larger the spread relative to the change. For
    one plain sum, pairwise or Kahan summation from section 1 are more accurate;
    stochastic rounding helps where the order of operations is fixed, as in
    $10^4$ training steps that each update the same weight once.
    """),
        ]
    )
    return


@app.cell
def _(fp, mo):
    iv_format = mo.ui.dropdown(
        options=list(fp.FORMAT_BITS), value="float32", label="format"
    )
    mo.md(r"""
    ## 3. Rounding both ways: an error bound the computer proves itself

    The directed modes of chapter 1 (2.1) give a guarantee that rounding to
    nearest cannot: $\mathrm{down}(x) \le x \le \mathrm{up}(x)$. Add up the
    numbers once rounding every input and every partial sum down, and once
    rounding everything up. Each step can only lower (raise) the result, so
    the exact sum is trapped between the two: this is *interval arithmetic*
    (`interval_sum`).

    Same data as section 1, $10^4$ uniform random numbers in
    $[0, 1)$ rounded to the format, reference `math.fsum`. The plot shows
    how far each bound and the round-to-nearest loop lie from the exact sum.
    """)
    return (iv_format,)


@app.cell(hide_code=True)
def _(fp, iv_format, math, mo, np, plt, viz):
    _fmt = iv_format.value
    _t = fp.FORMAT_BITS[_fmt]
    _u = fp.unit_roundoff(_t)
    _data = fp.round_to_format(np.random.default_rng(1).random(10_000), _fmt)
    _ns = np.unique(np.logspace(1, 4, 13).astype(int))
    _lower, _upper, _near, _inside = [], [], [], []
    for _n in _ns:
        _exact = math.fsum(_data[:_n])
        _iv = fp.interval_sum(_data[:_n], _fmt)
        _val = fp.sum_in_precision(_data[:_n], _t, "naive")
        _inside.append(_exact in _iv)
        # an exact bound or sum (distance 0) is drawn at 2^-60, below the axis
        _lower.append(max((_exact - _iv.lower) / _exact, 2.0**-60))
        _upper.append(max((_iv.upper - _exact) / _exact, 2.0**-60))
        _near.append(max(abs(_val - _exact) / _exact, 2.0**-60))
    _lower, _upper, _near = map(np.array, (_lower, _upper, _near))

    _fig, _ax = plt.subplots()
    # the two bounds nearly coincide: the lower one dashed with open squares
    for _vals, _role, _style, _label in [
        (_upper, "series_2", "o-", "upper bound (round up)"),
        (_lower, "series_4", "s--", "lower bound (round down)"),
        (_near, "naive", "o-", "round to nearest"),
    ]:
        _ax.loglog(_ns, _vals, _style, color=viz.COLORS[_role], label=_label,
                   markerfacecolor="none" if _style == "s--" else None,
                   markersize=7 if _style == "s--" else 5)  # fmt: skip
    _ax.loglog(
        _ns,
        _ns * 2 * _u,
        "--",
        color=viz.COLORS["guide"],
        label="first-order worst case n · 2^(1-t)",
    )
    # labelled in the legend: a text label would sit on the data in bfloat16
    _ax.axhline(1.0, color=viz.COLORS["guide"], linestyle=":", linewidth=1,
                label="100 %")  # fmt: skip
    _ax.set(
        xlabel="number of terms n",
        ylabel="relative distance to exact sum",
        ylim=(_u / 100, max(1e2, 10 * _upper.max())),
        title=f"Interval sum in {_fmt} (t = {_t})",
    )
    # framed: the dotted 100 % line runs behind the legend, not through it
    _ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.9,
               facecolor=viz.SURFACE, edgecolor="none")  # fmt: skip
    _fig.tight_layout()

    _iv = fp.interval_sum(_data, _fmt)
    _exact = math.fsum(_data)
    _width = _iv.width / _exact
    _useless = (
        _ns[np.argmax(_upper + _lower > 1.0)] if (_upper + _lower > 1.0).any() else None
    )
    if _useless is None:
        _story = (
            f"In {_fmt} the interval stays narrow: for $n = 10^4$ its relative "
            f"width is {_width:.1e}, while the round-to-nearest sum is off by "
            f"{_near[-1]:.1e}. The width grows roughly like $n$, in line with the "
            "first-order worst case $n\\,2^{1-t}$ per bound (valid while "
            "$n\\,2^{1-t} \\ll 1$); the true error of rounding to nearest is "
            "usually much smaller, because its errors have both signs and partly "
            "cancel. "
            "Switch to bfloat16 to see the bound break down."
        )
    else:
        _story = (
            f"In {_fmt} the interval is wider than the sum itself from about "
            f"$n = {_useless}$ on, and for $n = 10^4$ the upper bound is "
            f"{_iv.upper:.3g} against an exact sum of {_exact:.6g}. Rounding up "
            "adds at least one unit in the last place per step, and that unit "
            "grows with the bound, so the upper bound runs away; rounding down "
            "stalls like the round-to-nearest loop of section 1, only earlier. The "
            "interval is still correct, it honestly reports that this "
            "summation has lost all digits."
        )
    if all(_inside):
        _hits = (
            f"The exact sum lies inside the interval for all {len(_ns)} values "
            "of $n$, whatever the rounding errors are."
        )
    else:
        _hits = (
            f"The exact sum lies inside the interval for only {sum(_inside)} "
            f"of the {len(_ns)} values of $n$: an enclosure that misses is a "
            "bug in the outward rounding."
        )
    viz.experiment(
        [iv_format],
        _fig,
        mo.md(f"""
    {_hits}

    {_story}

    Interval arithmetic gives a rigorous
    bound with no analysis by hand, but it is pessimistic: it assumes every
    error goes the same way.
    """),
        readout=(
            f"{_fmt} sum of 10^4 terms",
            f"[{_iv.lower:.6g}, {_iv.upper:.6g}]",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Takeaways

    1. **In a 16-bit format a plain loop can stop adding.** Once the running
       sum is about $2^t$ times larger than the terms, every new term is
       rounded away; pairwise and Kahan summation stay near the unit
       roundoff, and a wider accumulator postpones the stall, in float32 to
       sums about $2^{24}$ times larger than the terms.
    2. **Stochastic rounding turns bias into noise.** Updates below half a
       gap still count on average, at the price of a spread that grows,
       relative to the total change, as the updates shrink.
    3. **Rounding down and up encloses the exact result.** The interval sum
       is a guaranteed bound without any analysis by hand, but it assumes
       every error goes the same way, so it widens roughly like $n$ while
       $n\,2^{1-t} \ll 1$, and exponentially once the bound itself is
       rounded up (bfloat16).
    """)
    return


if __name__ == "__main__":
    app.run()
