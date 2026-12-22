import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 1 - Floating Point",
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
    from numprog.part1.ch01_floating_point import error_analysis as ea
    from numprog.part1.ch01_floating_point import floating_point as fp
    from numprog.part1.ch01_floating_point import formats as nf

    return ea, fp, mo, nf, viz


@app.cell
def _(fp, viz):
    import inspect
    import math
    from decimal import Decimal, localcontext
    from fractions import Fraction

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    eps = fp.machine_epsilon()
    return Decimal, Fraction, eps, inspect, localcontext, math, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 1 · Floating Point, Condition, Stability

    A computer can only store finitely many numbers, so almost every
    arithmetic operation rounds. This notebook shows where that rounding hides,
    when it hurts, and how to write algorithms that keep it small.

    **In this chapter**

    - why `0.1 + 0.2 != 0.3`: how a double stores a number, and the unit
      roundoff $u$ that every operation costs;
    - number formats on paper: integers, fixed point and floating point,
      and why the order of additions matters;
    - condition and stability: when the problem is to blame, and when the
      algorithm (forward and backward error, epsilon calculus);
    - repairs that work: rewriting a formula, choosing the step of a
      difference quotient, summing carefully;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(Decimal, mo):
    mo.md(f"""
    ## 1. Problem and intuition

    Ask Python whether `0.1 + 0.2 == 0.3`:

    | expression | Python shows | value actually stored |
    |---|---|---|
    | `0.1 + 0.2` | `{0.1 + 0.2!r}` | `{Decimal(0.1 + 0.2)}` |
    | `0.3` | `{0.3!r}` | `{Decimal(0.3)}` |
    | `0.1 + 0.2 == 0.3` | `{0.1 + 0.2 == 0.3}` | |

    Neither 0.1, 0.2 nor 0.3 can be stored exactly: in binary, 1/10 is a
    periodic fraction, just like 1/3 = 0.333… in decimal. The computer keeps
    53 significant bits (a leading 1 and 52 mantissa bits) and rounds the
    rest to the nearest such number.

    Type a number below to see its bits.
    """)
    return


@app.cell
def _(mo):
    number_input = mo.ui.text(value="0.1", label="Number:")
    number_input
    return (number_input,)


@app.cell(hide_code=True)
def _(Decimal, fp, mo, number_input, viz):
    try:
        _x = float(number_input.value)
    except ValueError:
        _out = mo.callout(
            mo.md(f"`{number_input.value}` is not a number."), kind="warn"
        )
    else:
        _p = fp.decompose(_x)
        _sign, _exp, _mant = _p.bitstring.split(" | ")
        _cls = fp.classify(_p)
        _exp_text = {
            "normal": f"minus the bias 1023 → $2^{{{_p.unbiased_exponent}}}$",
            "subnormal": "all zeros: a subnormal number, the exponent is fixed "
            "at $2^{-1022}$",
            "zero": "all zeros, like the mantissa: this encodes zero",
            "inf": "all ones with mantissa 0: this encodes infinity, not a "
            "power of two",
            "nan": "all ones with a non-zero mantissa: this encodes NaN",
        }[_cls]
        if _cls == "normal":
            _mant_text = "the 52 bits after the hidden leading `1.`"
        elif _cls in ("subnormal", "zero"):
            _mant_text = "the 52 bits after a leading `0.` (no hidden 1)"
        else:
            _mant_text = "the 52 mantissa bits (no number is formed from them)"
        # one grid column per field: the label sits under its own bits, in
        # the same colour, however long the label is
        _cells = "".join(
            f"<span style='color:{_c}'>{_b}</span>"
            for _b, _c in [
                (_sign, viz.COLORS["sign"]),
                (_exp, viz.COLORS["exponent"]),
                (_mant, viz.COLORS["mantissa"]),
            ]
        ) + "".join(
            f"<span style='color:{_c}'>{_label}</span>"
            for _label, _c in [
                ("sign", viz.COLORS["sign"]),
                ("exponent (11 bits)", viz.COLORS["exponent"]),
                ("mantissa (52 bits)", viz.COLORS["mantissa"]),
            ]
        )
        _bits = mo.Html(
            "<div style='display:inline-grid; justify-content:start;"
            " grid-template-columns:repeat(3, auto);"
            " column-gap:1.2em; font-family:var(--nx-font-mono, monospace);"
            f" font-size:0.95rem; line-height:1.6; white-space:pre'>{_cells}</div>"
        )

        def _field(word, bits):
            # the field name and its bits in the field's colour (role = name)
            color = viz.COLORS[word]
            _code = f" <code style='color:{color}'>{bits}</code>" if bits else ""
            return f"<b style='color:{color}'>{word}</b>{_code}"

        _out = mo.vstack(
            [
                _bits,
                mo.md(f"""
    - {_field("sign", _sign)} → {"negative" if _p.sign else "positive"}
    - {_field("exponent", _exp)} = {_p.exponent_bits}, {_exp_text}
    - {_field("mantissa", "")}: {_mant_text}
    - **class**: {_cls}
    - **exact stored value**: `{Decimal(_x)}`
    """),
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(fp, math, mo, nf, np, viz):
    _mono = "font-family:var(--nx-font-mono, monospace)"

    def _span(text, color):
        return f"<span style='color:{color}; {_mono}; white-space:nowrap'>{text}</span>"

    def _short(bits):
        return bits[:6] + "…" + bits[-3:]  # 52 mantissa bits do not fit a row

    # one 64-bit word as three blocks, widths in proportion to the field sizes
    _bar = mo.Html(
        "<div style='display:flex; gap:3px; max-width:46rem; margin:0.4rem 0 0.2rem;"
        f" {_mono}; font-size:0.85rem; color:white'>"
        f"<div style='flex:0 0 3.6rem; background:{viz.COLORS['sign']};"
        " padding:0.35rem; border-radius:4px; text-align:center'>sign<br>1 bit</div>"
        f"<div style='flex:11; background:{viz.COLORS['exponent']}; padding:0.35rem;"
        " border-radius:4px; text-align:center'>exponent E<br>11 bits</div>"
        f"<div style='flex:52; background:{viz.COLORS['mantissa']}; padding:0.35rem;"
        " border-radius:4px; text-align:center'>mantissa m<br>52 bits</div></div>"
    )

    # worked example: a normal number, bit by bit
    _x = -6.5
    _p = fp.decompose(_x)
    _s, _e, _m = _p.bitstring.split(" | ")
    _binary = str(nf.expansion(abs(_x)))  # 110.1
    _digits = _binary.replace(".", "")
    _normal = f"{_digits[0]}.{_digits[1:]}"  # 1.101
    _shift = _binary.index(".") - 1

    # spacing: every binade has 2^52 doubles, the gap doubles from one to the next
    _spacing = "\n    ".join(
        f"| {_lo:g} to {2 * _lo:g} | $2^{{{int(math.log2(np.spacing(_lo)))}}}$ "
        f"≈ {np.spacing(_lo):.1e} | {np.spacing(_lo) / _lo:.1e} |"
        for _lo in (1.0, 2.0, 1024.0)
    )

    # the special values, bit for bit, in a panel the reader opens on demand
    _special = [
        ("+0", 0.0),
        ("−0", -0.0),
        ("+∞", math.inf),
        ("−∞", -math.inf),
        ("NaN", math.nan),
    ]
    _cells = "".join(
        f"<span style='color:{_c}; font-weight:600'>{_h}</span>"
        for _h, _c in [
            ("value", "inherit"),
            ("sign", viz.COLORS["sign"]),
            ("exponent (11 bits)", viz.COLORS["exponent"]),
            ("mantissa (52 bits)", viz.COLORS["mantissa"]),
        ]
    )
    for _name, _v in _special:
        _bs, _be, _bm = fp.decompose(_v).bitstring.split(" | ")
        _cells += (
            f"<span>{_name}</span><span style='color:{viz.COLORS['sign']}'>{_bs}</span>"
            f"<span style='color:{viz.COLORS['exponent']}'>{_be}</span>"
            f"<span style='color:{viz.COLORS['mantissa']}'>{_bm}</span>"
        )
    _special_bits = mo.Html(
        "<div style='display:inline-grid; justify-content:start;"
        " grid-template-columns:repeat(4, auto);"
        f" column-gap:1em; row-gap:0.35em; {_mono}; font-size:0.8rem;"
        f" white-space:pre; overflow-x:auto; max-width:100%'>{_cells}</div>"
    )
    _special_panel = mo.accordion(
        {
            "Show the special values bit for bit: ±0, ±∞, NaN": mo.vstack(
                [
                    _special_bits,
                    mo.md("""
    - **zero**: exponent all 0 *and* mantissa all 0. The sign bit still
      counts, so there is a $+0$ and a $-0$; they compare equal.
    - **infinity**: exponent all 1, mantissa all 0. Overflow returns it
      (`1e308 * 10`), and so does $1/(\\pm 0)$.
    - **NaN**: exponent all 1, mantissa *not* all 0. It is the result of
      $0/0$, $\\infty - \\infty$ or $\\sqrt{-1}$, and it is not even equal
      to itself: `nan == nan` is `False`.

    *Divisions by zero follow IEEE in NumPy (`np.float64(1) / 0` is `inf`);
    plain Python raises `ZeroDivisionError` instead.*
    """),
                ]
            )
        }
    )

    mo.vstack(
        [
            mo.md(r"""
    ## 2. Mechanism

    **Machine numbers.** A double is one 64-bit word, cut into three fields:
    """),
            _bar,
            mo.md(f"""
    For $1 \\le E \\le 2046$ (a *normal* number)

    $$x = (-1)^s \\cdot (1.m_1 m_2 \\dots m_{{52}})_2 \\cdot 2^{{e}},
    \\qquad e = E - 1023.$$

    Two exponent patterns are reserved:

    - $E = 0$ = {_span("0" * 11, viz.COLORS["exponent"])} (all zeros): **zero**, and the
      **subnormal** numbers $(-1)^s (0.m_1 \\dots m_{{52}})_2 \\cdot 2^{{-1022}}$
      that fill the gap between 0 and the smallest normal number;
    - $E = 2047$ = {_span("1" * 11, viz.COLORS["exponent"])} (all ones): **±∞** if the
      mantissa is all zeros, **NaN** (not a number) otherwise.
    """),
            _special_panel,
            mo.md(f"""
    **Reading a normal number**, for example $x = {_x:g}$:

    1. sign {_span(_s, viz.COLORS["sign"])}: the number is negative;
    2. in binary, $|x| = {_binary}_2 = {_normal}_2 \\cdot 2^{{{_shift}}}$;
    3. the exponent is stored with a bias of 1023: $E = {_shift} + 1023 =
       {_p.exponent_bits}$ = {_span(_e, viz.COLORS["exponent"])};
    4. the leading 1 of ${_normal}$ is not stored (it is always there):
       mantissa {_span(_short(_m), viz.COLORS["mantissa"])}.

    **How dense are the doubles?** Between two powers of two there are
    always $2^{{52}}$ of them, evenly spaced. One power of two higher, the
    gap doubles:

    | range | gap between neighbours | gap / value |
    |---|---|---|
    {_spacing}

    The absolute gap grows with the numbers; the *relative* gap stays
    about {np.spacing(1.0):.1e}, so a double always carries about 16
    significant digits.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(eps, mo):
    mo.vstack(
        [
            mo.md(r"""
    **Rounding.** A real number that is not a machine number is rounded to the
    nearest one. With $t$ mantissa bits (counting the leading 1) the relative
    error is bounded by the *unit roundoff* $u$:

    $$\mathrm{fl}(x) = x\,(1+\delta), \qquad |\delta| \le u = 2^{-t}.$$

    For doubles $t = 53$, so $u = 2^{-53}$. Every arithmetic operation behaves
    as if it were computed exactly and then rounded. This holds as long as
    the result neither overflows nor falls into the subnormal range.
    """),
            mo.callout(
                mo.md(rf"""
    **Key idea.** $\mathrm{{fl}}(a \circ b) = (a \circ b)(1+\delta)$ with
    $|\delta| \le u = 2^{{-53}} \approx$ {eps / 2:.1e}: every operation is
    exact, then rounded.
    """),
                kind="info",
            ),
            mo.md(f"""
    **Machine epsilon** $\\varepsilon = 2u$ is the gap between 1 and the next
    double. The halving loop `machine_epsilon()` returns `{eps!r}` $= 2^{{-52}}$.

    **Condition is a property of the problem.** If the input changes by a
    relative amount $\\delta$, the output changes by about
    $\\kappa \\cdot \\delta$ (the condition number *times* $\\delta$) with

    $$\\kappa(x) = \\left|\\frac{{x\\, f'(x)}}{{f(x)}}\\right|.$$

    Not even a perfect algorithm can do better, because its input is already
    rounded.

    **Stability is a property of the algorithm.** An algorithm is stable if
    its result is about as accurate as the condition allows, i.e. its error is
    of the order $(1 + \\kappa)\\,u$: $\\kappa\\,u$ from the rounded input
    and $u$ from rounding the result.

    The usual way to lose stability is *cancellation*: subtracting two nearly
    equal rounded numbers leaves mostly rounding noise.
    """),
            mo.callout(
                mo.md(r"""
    **Key idea.** Condition belongs to the problem, stability to the
    algorithm: expect an error of about $(1 + \kappa)\,u$, and blame the
    algorithm only if it is much larger.
    """),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(Fraction, eps, math, mo, nf, np):
    _rows = []
    for _name, _dtype in (
        ("half (float16)", np.float16),
        ("single (float32)", np.float32),
        ("double (float64)", np.float64),
    ):
        _info = np.finfo(_dtype)
        _p = _info.nmant + 1  # stored fraction bits and the hidden 1
        _rows.append(
            f"| {_name} | {_p} | {_info.minexp} | {_info.maxexp - 1} "
            f"| $2^{{{-_p}}}$ | {float(_info.tiny):.3g} | {float(_info.max):.3g} |"
        )
    _table = "\n".join(
        [
            "| format | $p$ | $e_{\\min}$ | $e_{\\max}$ | $u$ "
            "| smallest normal | largest |",
            "|---|---|---|---|---|---|---|",
            *_rows,
        ]
    )

    # the same system with an integer mantissa, as FloatSystem stores it
    _dec = nf.FloatSystem(10, 4, -5, 5)
    _third = _dec.round(Fraction(1, 3))
    _e = math.floor(math.log10(_third))  # 1/3 = 3.33... * 10^e
    _E = _e - (_dec.t - 1)
    _M = _third / Fraction(10) ** _E
    assert _M.denominator == 1 and 10 ** (_dec.t - 1) <= _M < 10**_dec.t
    _dbl = nf.FloatSystem(2, 53, -1022 - 52, 1023 - 52)
    _same = float(_dbl.largest) == float(np.finfo(float).max)

    # the midpoint of two neighbours-to-be: safe in base 2, not in base 10
    _three = nf.FloatSystem(10, 3, -5, 5)
    _lo, _hi = Fraction("5.01"), Fraction("5.03")
    _mid = _three.round(_three.round(_lo + _hi) / 2)

    # the standard model, checked on random single precision products
    _rng = np.random.default_rng(1)
    _a, _b = (_rng.uniform(1, 2, 20_000).astype(np.float32) for _ in range(2))
    _true = _a.astype(float) * _b.astype(float)  # exact: 24 + 24 < 53 bits
    _delta = np.max(np.abs((_a * _b).astype(float) - _true) / _true) / 2.0**-24

    # subtraction that cuts the smaller operand to the digits of the larger
    _x, _y = Fraction(10), Fraction("9.998")
    _cut = Fraction("9.99")
    _bad = (_x - _cut) / (_x - _y) - 1

    with np.errstate(over="ignore", invalid="ignore"):
        _big = np.float64(1e308) * 10
        _nan = _big - _big
    _tiny = 5e-324  # smallest subnormal double
    mo.accordion(
        {
            "Floating point formats in any base: four integers": mo.md(rf"""
    The standard IEEE 754-2019 describes a format by its base $b$, its
    precision $p$ (the number of digits) and its exponent range. The
    normalised numbers are

    $$x = \pm\, (d_0.d_1 d_2 \dots d_{{p-1}})_b \cdot b^{{e}}, \qquad
    d_0 \ne 0, \quad e_{{\min}} \le e \le e_{{\max}} .$$

    The condition $d_0 \ne 0$ makes the representation unique; in base 2 it
    is the reason for the hidden 1. NumPy's `finfo` supplies the numbers of
    the three binary formats:

    {_table}

    The number after 1 is $1 + b^{{1-p}}$. This gap is the machine epsilon
    $\varepsilon$ ({eps:.3g} for a double), and it is
    the largest relative gap anywhere in the normal range. Rounding to
    nearest errs by at most half of it, $u = \tfrac12 b^{{1-p}}$, the other
    modes by less than all of it. Part of the literature gives the name
    "machine epsilon" to $u$, so check the factor 2 before comparing.

    **The same numbers with an integer mantissa.** Exact arithmetic is
    easier without a point in the mantissa, so the module `formats` and the
    practice exercise on $F(B, t, \alpha, \beta)$ write $x = M \cdot B^E$
    with an integer $M$ of $t$ digits and $\alpha \le E \le \beta$. Moving
    the point $t - 1$ places translates one form into the other:

    $$B = b, \quad t = p, \quad e = E + t - 1, \quad
    e_{{\min}} = \alpha + t - 1, \quad e_{{\max}} = \beta + t - 1 .$$

    `FloatSystem(B, t, α, β)` takes the bounds of $E$: its fields are
    named `e_min` and `e_max`, but they hold $\alpha$ and $\beta$, not the
    $e_{{\min}}$ and $e_{{\max}}$ of the table. In
    `FloatSystem(10, 4, -5, 5)` the number 1/3 rounds to
    ${_M} \cdot 10^{{{_E}}}$, which is
    ${float(_M) / 10 ** (_dec.t - 1):.3f} \cdot 10^{{{_e}}}$. Double
    precision is `FloatSystem(2, 53, {_dbl.e_min}, {_dbl.e_max})`: its
    `largest` equals NumPy's largest double (`{_same}`).
    """),
            "Overflow, underflow and NaN": mo.md(f"""
    A result can leave the range of the format:

    - **overflow**: `1e308 * 10` gives `{_big}` (infinity), which keeps
      computing (`inf - inf` gives `{_nan}`, not a number);
    - **underflow**: below the smallest normal number $2^{{-1022}}$ the
      subnormal numbers take over, down to `{_tiny!r}` $= 2^{{-1074}}$;
      `{_tiny!r} / 2` is `{_tiny / 2}`;
    - **NaN** marks an undefined result: `nan == nan` is
      `{bool(_nan == _nan)}`, so a NaN can be found with `x != x`.

    Thanks to the subnormal numbers, `a - b == 0` holds only if `a == b`.
    A format without them (or hardware that flushes tiny results to zero)
    can turn the difference of two different tiny numbers into 0, so a test
    like `a - b < 0` can then give the wrong answer.
    """),
            "Rounding never jumps over a machine number": mo.md(rf"""
    All four modes of section 2.1 leave a machine number unchanged and keep
    the order: $x \le y$ implies $\mathrm{{fl}}(x) \le \mathrm{{fl}}(y)$.
    More is not needed to locate the result. If $x$ lies between two
    neighbouring machine numbers $a$ and $b$, then
    $a = \mathrm{{fl}}(a) \le \mathrm{{fl}}(x) \le \mathrm{{fl}}(b) = b$, so
    $\mathrm{{fl}}(x)$ is one of the two.

    This settles, for example, whether the computed midpoint
    $\mathrm{{fl}}(\mathrm{{fl}}(a + b)/2)$ of a bisection step can leave the
    interval $[a, b]$. In base 2 it cannot (barring overflow and
    underflow): $2a$ and $2b$ are machine numbers, so
    $2a \le \mathrm{{fl}}(a + b) \le 2b$, and halving is exact. In base 10
    the number $2a$ may need one digit more, and the argument breaks down.
    With three digits, $a = {float(_lo):.2f}$ and $b = {float(_hi):.2f}$ give
    the "midpoint" {float(_mid):.2f}, below $a$.
    """),
            "The standard model of floating point arithmetic": mo.md(rf"""
    Error analysis rarely looks at digits. It uses one inequality for every
    operation $\circ \in \{{+, -, \cdot, /\}}$ on machine numbers, the
    **standard model** (N. J. Higham, *Accuracy and Stability of Numerical
    Algorithms*, SIAM 2002):

    $$\mathrm{{fl}}(a \circ b) = (a \circ b)(1 + \delta), \qquad
    |\delta| \le u .$$

    IEEE 754 guarantees it in the default mode, rounding to nearest, because
    it prescribes the correctly rounded result for these operations and for
    the square root (barring overflow and underflow). With a directed
    rounding the same holds with $|\delta| < 2u$. In {len(_a):,} random
    products in single precision the largest $|\delta|$ was {_delta:.3f} $u$.

    The model is a property of the hardware, not a law. Suppose a machine
    cuts the smaller operand of a subtraction to the digit positions of the
    larger one before subtracting. With four decimal digits,
    $10.00 - {float(_y):.3f}$ becomes $10.00 - {float(_cut):.2f} =
    {float(_x - _cut):.2f}$ instead of {float(_x - _y):.3f}, an error of
    {float(_bad):.0%}. The result is still the exact difference of two
    slightly changed numbers, so a backward analysis (section 4.6) survives,
    but $\delta$ is no longer of the size of $u$. IEEE hardware avoids this by
    carrying extra digits during the subtraction.
    """),
        }
    )
    return


@app.cell
def _(fp, mo):
    t_slider = mo.ui.slider(2, 6, value=3, label="mantissa bits t", show_value=True)
    x_slider = mo.ui.slider(
        0.25, 3.95, step=0.01, value=1.3, label="number x", show_value=True
    )
    round_mode = mo.ui.dropdown(
        options=list(fp.ROUNDING_MODES), value="nearest", label="rounding mode"
    )
    mo.md(r"""
    ### 2.1 See it: a toy number system

    A double has $2^{64}$ bit patterns, far too many to look at. So shrink it:
    the same recipe, but with only $t$ mantissa bits and four exponents.

    **The recipe.** Every positive toy number is

    $$(0.1\,m_2 \dots m_t)_2 \cdot 2^{e}, \qquad e \in \{-1, 0, 1, 2\}.$$

    - The first mantissa bit is always 1, like the hidden 1 of a double, so
      the mantissa lies in $[0.5, 1)$. (Writing $0.1m_2\dots$ instead of
      $1.m\dots$ only shifts the exponent by one.)
    - Each exponent $e$ gives one *band* from $2^{e-1}$ to $2^{e}$ with
      $2^{t-1}$ evenly spaced numbers.
    - The four bands together cover $[0.25, 4)$.

    **Rounding.** A number $x$ that is not in the system lies between two
    neighbours. IEEE 754 requires these four rules for picking one in binary
    arithmetic (since 2008 it also names a fifth, ties away from zero,
    optional in binary):

    | mode | picks | in short |
    |---|---|---|
    | *nearest* | the closer neighbour | ties go to a last bit 0 (default) |
    | *zero* | the neighbour closer to 0 | cuts off the extra bits ("chopping") |
    | *up* | the larger neighbour | toward $+\infty$ |
    | *down* | the smaller neighbour | toward $-\infty$ |

    **Try it.** Move $x$ and watch which neighbour each mode picks; the filled
    dot is $\mathrm{fl}(x)$ in the chosen mode. Push $x$ close to 4: above
    the largest toy number there is no upper neighbour left.
    """)
    return round_mode, t_slider, x_slider


@app.cell(hide_code=True)
def _(fp, math, mo, np, plt, round_mode, t_slider, viz, x_slider):
    _t = t_slider.value
    _x = x_slider.value
    _mode = round_mode.value
    _modes = list(fp.ROUNDING_MODES)
    _nums = fp.toy_number_system(_t, -1, 2)
    _u = fp.unit_roundoff(_t)
    _picks = {_m: float(fp.round_to_bits(_x, _t, _m)) for _m in _modes}
    _picks_neg = {_m: float(fp.round_to_bits(-_x, _t, _m)) for _m in _modes}
    _xr = _picks[_mode]
    _lo, _hi = _picks["down"], _picks["up"]
    _m, _e = math.frexp(_xr)
    _bits = f"{round(_m * 2**_t):0{_t}b}"
    _bound = _u if _mode == "nearest" else 2 * _u

    _fig, (_ax1, _ax2) = plt.subplots(
        2, 1, figsize=(8, 5.0), sharex=True, height_ratios=[1.2, 1]
    )
    # shade every other binade [2^k, 2^(k+1)): inside one band the spacing is constant
    for _ax in (_ax1, _ax2):
        for _band in (0.25, 1.0):
            _ax.axvspan(
                _band, 2 * _band, color=viz.COLORS["shade"], zorder=0, linewidth=0
            )
    _ax1.vlines(
        _nums,
        0,
        1,
        color=viz.COLORS["machine_number"],
        linewidth=1.2 if _t <= 4 else 0.7,
    )
    _ax1.axvline(_x, color=viz.COLORS["rounding"], linewidth=1.5)
    _ax1.text(_x, 1.03, "x", ha="center", va="bottom", color=viz.TEXT, clip_on=False)
    # the two neighbours (one point if x is a machine number), each labelled
    # with the modes that pick it, as round_to_bits returns them
    for _cand in sorted({_lo, _hi}):
        _chosen = _cand == _xr
        # lower neighbour labelled below its dot, upper one above: the two
        # labels never collide, however close the neighbours are
        _above = _cand == _hi and _lo != _hi
        _ax1.plot(
            [_cand],
            [0.5],
            "o",
            color=viz.COLORS["rounding"] if _chosen else viz.SURFACE,
            markersize=10,
            markeredgecolor=viz.COLORS["rounding"] if _chosen else viz.COLORS["guide"],
            markeredgewidth=2,
            zorder=3,
        )
        _ax1.text(
            _cand,
            0.64 if _above else 0.36,
            "\n".join(_m for _m in _modes if _picks[_m] == _cand),
            ha="center",
            va="bottom" if _above else "top",
            color=viz.TEXT if _chosen else viz.TEXT_SECONDARY,
            fontweight="bold" if _chosen else "normal",
            fontsize=9,
            bbox={"facecolor": viz.SURFACE, "edgecolor": "none", "pad": 1.5},
        )
    _ax1.set(yticks=[], ylim=(0, 1))
    _ax1.set_title(f"{len(_nums)} machine numbers with t = {_t} mantissa bits", pad=16)
    _ax1.grid(False)

    _gap = np.diff(_nums) / _nums[:-1]
    # repeat the last value so the final gap is drawn up to the last number
    _ax2.step(
        _nums, np.append(_gap, _gap[-1]), where="post", color=viz.COLORS["spacing"]
    )
    for _level, _name, _va in [
        (2.0 ** (1 - _t), "eps = 2^(1-t)", "bottom"),
        (_u, "u = 2^(-t)", "top"),  # the curve never goes below u
    ]:
        _ax2.axhline(_level, color=viz.COLORS["level"], linestyle="--", linewidth=1.2)
        _ax2.text(4.0, _level, _name, ha="right", va=_va, color=viz.TEXT_SECONDARY)
    _ax2.set(
        xlabel="value",
        ylabel="relative gap\nto next number",
        xlim=(0.2, 4.1),
        ylim=(0, 2.0 ** (1 - _t) * 1.3),
    )
    _fig.tight_layout()

    _rows = "\n".join(
        f"| {'**' + _m + '**' if _m == _mode else _m} | {_picks[_m]:g} "
        f"| {abs(_picks[_m] - _x) / _x:.2e} | {_picks_neg[_m]:g} |"
        for _m in _modes
    )
    # the rows are joined without indentation, so the header is not indented either
    _table = mo.md(
        "| mode | $\\mathrm{fl}(x)$ | relative error | $\\mathrm{fl}(-x)$ |\n"
        "|---|---|---|---|\n" + _rows + "\n\n"
        f"""$\\mathrm{{fl}}(x) = (0.{_bits})_2 \\cdot 2^{{{_e}}}$ in mode {_mode},
    bound {"$u = 2^{-t}$" if _mode == "nearest" else "$2u = 2^{1-t}$"}
    $=$ {_bound:.2e}.
    """
    )

    if _lo == _hi:
        _where = (
            f"Right now $x = {_x:g}$ is itself a machine number, so all four modes "
            "return it unchanged."
        )
    else:
        _where = (
            f"Right now the neighbours are {_lo:g} and {_hi:g}: "
            + ", ".join(
                f"{' and '.join(_m for _m in _modes if _picks[_m] == _c)} "
                f"pick{'s' if sum(_picks[_m] == _c for _m in _modes) == 1 else ''} "
                f"{_c:g}"
                for _c in (_lo, _hi)
            )
            + ". "
            f"For $-x$ the roles swap: zero picks {_picks_neg['zero']:g}, the "
            f"same as up, while down goes to {_picks_neg['down']:g}."
        )
        if _hi > _nums[-1]:
            _over = [_m for _m in _modes if _picks[_m] == _hi]
            _where += (
                f" Above the largest toy number {_nums[-1]:g} there is no upper "
                f"neighbour: the {_hi:g} that {' and '.join(_over)} "
                f"pick{'s' if len(_over) == 1 else ''} is not in the system, "
                f"and neither is the {-_hi:g} of down for $-x$. A real format "
                "returns $\\pm\\infty$ there (overflow)."
            )
    viz.experiment(
        [t_slider, x_slider, round_mode],
        [_fig, _table],
        mo.md(f"""
    Inside each band (from one power of two to the next) the ticks are
    evenly spaced, and the spacing doubles at every power of two. The
    relative gap (bottom) jumps between about $2^{{-t}}$ and $2^{{1-t}}$ but
    never grows: floating point has constant *relative* precision.

    Rounding to nearest is off by at most half a gap, so its relative error
    is at most $u$; the three directed modes can be off by a whole gap, up
    to $2u$. {_where}

    Rounding down and rounding up bracket $x$ from both sides, which the
    [bonus notebook](../01_bonus_floating_point/) uses to compute
    guaranteed error bounds.
    """),
        readout=(f"fl(x), {_mode}", f"{_xr:g}"),
    )
    return


@app.cell(hide_code=True)
def _(fp, mo, np, plt, t_slider, viz):
    _t = t_slider.value
    _u = fp.unit_roundoff(_t)

    def _r(v):
        """One operation of the toy machine: round the result to t bits."""
        return fp.round_to_bits(v, _t)

    # x is the exact input, only operation results are rounded; float64 is the reference
    _x = np.logspace(-2, np.log10(2.0), 400)
    _ref = fp.one_minus_cos_stable(_x)
    _den = _r(_x * _x)
    _naive = _r(_r(1.0 - _r(np.cos(_x))) / _den)
    _s = _r(np.sin(_x / 2))  # x / 2 is exact in binary
    _stable = _r(2.0 * _r(_s * _s) / _den)  # factor 2 is exact as well

    # an error of exactly 0 cannot be drawn on a log axis, so it is left out
    _err_naive = np.abs(_naive - _ref) / _ref
    _err_stable = np.abs(_stable - _ref) / _ref
    _err_naive[_err_naive == 0] = np.nan
    _err_stable[_err_stable == 0] = np.nan

    _fig, _ax = plt.subplots()
    # dots instead of lines: the rounding errors jump from one x to the next
    for _err, _role, _label in [
        (_err_naive, "naive", "naive (1 - cos x) / x²"),
        (_err_stable, "stable", "stable 2 sin²(x/2) / x²"),
    ]:
        _ax.loglog(_x, _err, ".", markersize=3, color=viz.COLORS[_role], label=_label)
    viz.loglog_reference(_ax, _x, -2, (1.0, 2 * _u), label="∝ u / x²")
    _ax.axhline(_u, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.text(_x[0], _u * 1.15, "u = 2^(-t)", ha="left", color=viz.TEXT_SECONDARY)
    _ax.axvline(np.sqrt(_u), color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.set(
        xlabel="x",
        ylabel="relative error",
        ylim=(_u / 100, 10),
        title=f"(1 - cos x) / x² computed with t = {_t} mantissa bits",
    )
    _ax.legend(loc="upper right")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 2.2 Cancellation with t bits

    The same toy machine computes $(1 - \cos x)/x^2$, rounding after every
    single operation. The slider for $t$ above controls this plot too.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** $\\cos x$ is rounded with an error of about
    $u = 2^{{-{_t}}}$, but $1 - \\cos x \\approx x^2/2$ is tiny, so that error
    gets amplified by $2/x^2$. Below $x \\approx \\sqrt{{u}} = {np.sqrt(_u):.2g}$
    (dotted line) $\\cos x$ rounds to exactly 1 and the naive result is 0,
    an error of 100 %.

    An extra mantissa bit only
    moves that point by a factor $\\sqrt{{2}}$, while the stable formula stays
    within a few $u$ for every $t$. Section 4.1 shows the same effect in
    float64.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    format_choice = mo.ui.dropdown(
        options=[
            "fixed point 1 | 4 | 3",
            "float 1 | 4 | 3 (bias 7)",
            "float 1 | 5 | 2 (bias 15)",
        ],
        value="float 1 | 4 | 3 (bias 7)",
        label="format",
    )
    format_x = mo.ui.text(value="2.9", label="number x (decimal or p/q)")
    mo.md(r"""
    ### 2.3 The same eight bits, three formats

    Eight bits allow 256 bit patterns. How they are spent decides which
    numbers exist:

    - **fixed point** 1 | 4 | 3: a sign, 4 bits before and 3 after the binary
      point, so every number is a multiple of $2^{-3}$;
    - **float** 1 | 4 | 3: a sign, a 4-bit exponent with bias 7 and 3 mantissa
      bits after a hidden 1, with the IEEE rules (subnormals, $\infty$, NaN);
    - **float** 1 | 5 | 2: one exponent bit more, one mantissa bit less.

    Choose a format and type a number; the dot marks $\mathrm{rd}(x)$.
    """)
    return format_choice, format_x


@app.cell(hide_code=True)
def _(Fraction, format_choice, format_x, math, mo, nf, np, plt, viz):
    _formats = {
        "fixed point 1 | 4 | 3": nf.FixedPoint(4, 3),
        "float 1 | 4 | 3 (bias 7)": nf.BinaryFormat(4, 3),
        "float 1 | 5 | 2 (bias 15)": nf.BinaryFormat(5, 2),
    }

    def _positive(f):
        values = f.numbers() if isinstance(f, nf.FixedPoint) else f.finite_values()
        return np.array([float(v) for v in values if v > 0])

    _fmt = _formats[format_choice.value]
    _text = format_x.value.strip().replace(",", ".")
    try:
        _x = Fraction(_text)
    except (ValueError, ZeroDivisionError):
        _x = None
    # float(x) overflows for inputs like 1e400, which the formats still round
    _xf, _shown = None, ""
    if _x is not None:
        try:
            _xf = float(_x)
        except OverflowError:
            _xf = math.inf if _x > 0 else -math.inf
        _shown = f"{_xf:g}" if math.isfinite(_xf) else _text

    _rd, _bits = None, ""
    if _x is not None:
        if isinstance(_fmt, nf.FixedPoint):
            try:
                _rd = _fmt.round(_x)
                _k = int(abs(_rd) / _fmt.step)
                _mag = f"{_k:07b}"
                _bits = f"{int(_rd < 0)} | {_mag[:4]} | {_mag[4:]}"
            except OverflowError:
                _rd = None
                _bits = "overflow: beyond the largest number"
        else:
            # a Fraction has no -0: pass a typed "-0" on as the float -0.0
            _neg_zero = _x == 0 and _text.startswith("-")
            _enc = _fmt.encode(-0.0 if _neg_zero else _x)
            _rd, _bits = _enc.value, _enc.bits

    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    for _row, (_name, _f) in enumerate(_formats.items()):
        _chosen = _f is _fmt
        _ax.vlines(
            _positive(_f),
            _row - 0.32,
            _row + 0.32,
            color=viz.COLORS["machine_number"] if _chosen else viz.COLORS["faint"],
            linewidth=0.9,
        )
    _sel = list(_formats.values()).index(_fmt)
    if _x is not None and _x > 0:
        if 0 < _xf < math.inf:
            _ax.axvline(_xf, color=viz.COLORS["rounding"], linewidth=1.3)
        if _rd is not None and 0 < _rd < float("inf"):
            _ax.plot(
                [float(_rd)], [_sel], "o", color=viz.COLORS["rounding"], markersize=8
            )
    _ax.set_xscale("log", base=2)
    _ax.set(
        yticks=range(len(_formats)),
        yticklabels=[n.split(" (")[0] for n in _formats],
        xlim=(2.0**-17, 2.0**17),
        ylim=(-0.6, len(_formats) - 0.4),
        xlabel="positive value (log scale)",
    )
    _ax.grid(False)
    _fig.tight_layout()

    if _x is None:
        _table = mo.callout(mo.md(f"`{format_x.value}` is not a number."), kind="warn")
        _readout = "—"
    elif _rd is None:
        _table = mo.md(f"$x = {_shown}$: {_bits}.")
        _readout = "overflow"
    else:
        _rel = (
            "—"
            if _x == 0 or not np.isfinite(float(_rd))
            else f"{float(abs(_rd - _x) / abs(_x)):.3g}"
        )
        _table = mo.md(
            "| bits | rd(x) | relative error |\n|---|---|---|\n"
            f"| `{_bits}` | {float(_rd):g} | {_rel} |"
        )
        _readout = f"{float(_rd):g}"

    _fix, _f43, _f52 = _formats.values()

    def _log2(v):
        return 1 - v.denominator.bit_length()  # v = 1 / 2^k = 2^-k

    viz.experiment(
        [format_choice, format_x],
        [_fig, _table],
        mo.md(f"""
    On the log scale the fixed point numbers crowd to the right: they are
    evenly spaced, {float(_fix.step):g} apart from {float(_fix.step):g} up to
    {float(_fix.largest):g}, so small numbers get few of them and large
    numbers do not exist. The floats spread their numbers evenly per power of
    two: 1 | 4 | 3 reaches from $2^{{{_log2(_f43.min_subnormal)}}}$ to
    {float(_f43.max_finite):g}, 1 | 5 | 2 from
    $2^{{{_log2(_f52.min_subnormal)}}}$ to {float(_f52.max_finite):g}, paid
    for with a coarser relative spacing
    ($u$ = {float(_f43.unit_roundoff):g} against {float(_f52.unit_roundoff):g}).

    Exponent bits buy range, mantissa bits buy precision. The fixed point
    error is at most half a step, {float(_fix.step / 2):g}, everywhere: for
    small $x$ that is a large *relative* error.
    """),
        readout=("rd(x)", _readout),
    )
    return


@app.cell(hide_code=True)
def _(fp, mo, t_slider):
    _t = t_slider.value
    _big = 2.0**_t
    _small = [1.0, 1.0, 1.0, 1.0]
    _first = fp.sum_in_precision([_big, *_small], _t, "naive")
    _last = fp.sum_in_precision([*_small, _big], _t, "naive")
    _below = float(fp.round_to_bits(_big - 0.75, _t))  # 0.75 < u * 2^t = 1
    mo.md(f"""
    ### 2.4 Order matters

    Floating point addition is **not associative**. With $t = {_t}$ bits (the
    slider of 2.1) add $2^{{{_t}}} = {_big:g}$ and four ones:

    | order | computed | exact |
    |---|---|---|
    | $(((2^{{{_t}}} + 1) + 1) + 1) + 1$ | {_first:g} | {_big + 4:g} |
    | $(((1 + 1) + 1) + 1) + 2^{{{_t}}}$ | {_last:g} | {_big + 4:g} |

    Above $2^{{{_t}}}$ the numbers are 2 apart, so $2^{{{_t}}} + 1$ lies
    exactly between two of them and rounds to the even one, $2^{{{_t}}}$
    itself: each 1 is **absorbed**. Added to each other first, the ones
    reach 4, which survives. Adding the small numbers first keeps them
    here. In general it lowers the error bound, though a single sum can
    still come out closer the other way.

    **When is $b$ absorbed?** With rounding to nearest,
    $\\mathrm{{fl}}(a + b) = a$ whenever $|b|$ is less than half the gap
    next to $a$ on the side $b$ points to. Above a power of two such as
    $a = 2^{{{_t}}}$ that half gap is $u\\,|a|$; at $|b| = u\\,|a|$, as here,
    the tie decides, and it keeps $a$. Below a power of two the numbers are
    twice as dense: $2^{{{_t}}} - 0.75$ rounds to {_below:g}, although
    $0.75 < u \\cdot 2^{{{_t}}} = 1$. The half gap is never smaller than
    $\\tfrac{{u}}{{2}}|a|$, so in general $\\mathrm{{fl}}(a + b) = a$ whenever
    $|b| < \\tfrac{{u}}{{2}}|a|$.
    """)
    return


@app.cell(hide_code=True)
def _(ea, fp, inspect, mo, nf):
    _names = [
        (fp, "decompose"),
        (fp, "round_to_bits"),
        (nf, "BinaryFormat.encode"),
        (fp, "relative_condition"),
        (fp, "one_minus_cos_stable"),
        (fp, "quadratic_roots_stable"),
        (fp, "sum_kahan"),
        (fp, "forward_difference"),
        (ea, "horner"),
        (ea, "epsilon_analysis"),
    ]

    def _source(module, name):
        obj = module
        for part in name.split("."):
            obj = getattr(obj, part)
        return inspect.getsource(obj)

    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch01_floating_point/`) and tested in
    `tests/part1/ch01_floating_point/`.
    """),
            mo.accordion(
                {
                    f"`{_m.__name__.rsplit('.', 1)[-1]}.{_n}`": mo.md(
                        f"```python\n{_source(_m, _n)}```"
                    )
                    for _m, _n in _names
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fp, mo):
    _kappa = fp.relative_condition(fp.one_minus_cos_stable, 1e-3)
    mo.md(f"""
    ## 4. Experiments

    ### 4.1 Cancellation: same function, two formulas

    $$g(x) = \\frac{{1 - \\cos x}}{{x^2}} \\;\\longrightarrow\\; \\frac{{1}}{{2}}
    \\qquad (x \\to 0).$$

    The *problem* is harmless: its condition number is about $x^2/6$, numerically
    $\\kappa(10^{{-3}}) =$ {_kappa:.1e}.

    Still, the direct formula fails. For small $x$, $\\cos x$ rounds to a
    number very close to 1, and the subtraction $1 - \\cos x$ cancels almost
    all correct digits.

    The identity $1 - \\cos x = 2\\sin^2(x/2)$ computes the same value
    without subtracting.
    """)
    return


@app.cell(hide_code=True)
def _(Decimal, eps, fp, localcontext, mo, np, plt, viz):
    def _reference(x: float) -> float:
        """Taylor series of (1 - cos x) / x^2 with 40 significant digits."""
        with localcontext() as ctx:
            ctx.prec = 40
            x2 = Decimal(float(x)) ** 2
            total, term, k = Decimal(0), Decimal(1) / 2, 1
            while abs(term) > Decimal(10) ** -36:
                total += term
                term = -term * x2 / ((2 * k + 1) * (2 * k + 2))
                k += 1
            return float(total)

    _x = np.logspace(-10, 0, 300)
    _ref = np.array([_reference(v) for v in _x])
    _floor = eps / 10
    _err_naive = np.maximum(np.abs(fp.one_minus_cos_naive(_x) - _ref) / _ref, _floor)
    _err_stable = np.maximum(np.abs(fp.one_minus_cos_stable(_x) - _ref) / _ref, _floor)

    _fig, _ax = plt.subplots()
    _ax.loglog(
        _x, _err_naive, color=viz.COLORS["naive"], label="naive (1 - cos x) / x²"
    )
    _ax.loglog(
        _x, _err_stable, color=viz.COLORS["stable"], label="stable 2 sin²(x/2) / x²"
    )
    viz.loglog_reference(
        _ax, np.logspace(-7.6, -1, 2), -2, (1e-4, eps / 1e-8), label="∝ eps / x²"
    )
    _ax.axhline(eps, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.text(2e-10, eps * 1.6, "eps", ha="left", color=viz.TEXT_SECONDARY)
    _ax.set(
        xlabel="x",
        ylabel="relative error",
        ylim=(_floor / 2, 10),
        title="Relative error of (1 - cos x) / x²",
    )
    _ax.legend(loc="upper right")
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** the naive error grows like eps/x² and reaches 100 %
    below x ≈ 10⁻⁸, where the result is exactly 0. The stable variant stays
    within {np.max(_err_stable) / eps:.1f} eps over the whole range shown.
    *(Errors that are exactly 0 are drawn at eps/10.)*
    """),
            mo.callout(
                mo.md("""
    **Key idea.** For a well-conditioned function, cancellation is a property
    of the formula, not of the function: rewrite the formula so that it never
    subtracts nearly equal numbers.
    """),
                kind="info",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    function_choice = mo.ui.dropdown(
        options=["sin(x) at x = 1", "exp(x) at x = 1", "x³ at x = 2"],
        value="sin(x) at x = 1",
        label="function",
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.2 Smaller is not always better: the step size of a difference quotient

    The forward difference
    $D_h f(x) = \dfrac{f(x+h) - f(x)}{h}$
    approximates $f'(x)$ with a truncation error of about
    $\tfrac{|f''(x)|}{2}\,h$, so a smaller $h$ should be better.

    But $f(x+h)$
    and $f(x)$ are rounded and nearly equal: their difference carries an error
    of about $\varepsilon\,|f(x)|$, which is then divided by $h$.
    """),
            function_choice,
        ]
    )
    return (function_choice,)


@app.cell(hide_code=True)
def _(eps, fp, function_choice, math, mo, np, plt, viz):
    # f, x0, f'(x0), |f''(x0)|
    _cases = {
        "sin(x) at x = 1": (np.sin, 1.0, math.cos(1.0), math.sin(1.0)),
        "exp(x) at x = 1": (np.exp, 1.0, math.e, math.e),
        "x³ at x = 2": (lambda v: v**3, 2.0, 12.0, 12.0),
    }
    _f, _x0, _df, _d2f = _cases[function_choice.value]
    _h = np.logspace(-16, 0, 400)
    _err = np.maximum(np.abs(fp.forward_difference(_f, _x0, _h) - _df), eps / 10)
    _best = int(np.argmin(_err))
    _err_sqrt = abs(float(fp.forward_difference(_f, _x0, math.sqrt(eps))) - _df)

    _fig, _ax = plt.subplots()
    _ax.loglog(_h, _err, color=viz.COLORS["forward_difference"], linewidth=1.6)
    _trunc = viz.loglog_reference(_ax, np.logspace(-9, 0, 2), 1, (1.0, _d2f / 2))
    _round = viz.loglog_reference(
        _ax, np.logspace(-16, -6, 2), -1, (1.0, eps * abs(float(_f(_x0))))
    )
    _ax.text(2e-4, _d2f / 2 * 2e-4 / 6, "truncation ∝ h", color=viz.TEXT_SECONDARY)
    _ax.text(
        1e-14,
        eps * abs(float(_f(_x0))) / 1e-14 / 3e4,
        "rounding ∝ eps / h",
        color=viz.TEXT_SECONDARY,
        ha="center",
        va="top",
    )
    _ax.axvline(math.sqrt(eps), color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.text(
        math.sqrt(eps) * 1.5, 1e-14, "h = √eps", color=viz.TEXT_SECONDARY, rotation=90
    )
    _ax.plot(_h[_best], _err[_best], "o", color=viz.COLORS["best_h"], markersize=8)
    _ax.set(
        xlabel="step size h",
        ylabel="|error of the derivative|",
        ylim=(1e-15, 1e2),
        title=f"Forward difference error for {function_choice.value}",
    )
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** the error forms a V. Truncation (∝ h) dominates on
    the right, rounding (∝ eps/h) on the left. The best step leaves only
    about 8 correct digits: at h = √eps the error is {_err_sqrt:.1e}. The
    orange dot marks the smallest error on the plotted grid
    ({_err[_best]:.1e} at h ≈ {_h[_best]:.0e}); in the rounding regime the
    error jumps from one h to the next, so a single lucky h can do better,
    but it cannot be predicted.

    This is why gradient checks in machine learning with forward
    differences use a step near √eps ≈ {math.sqrt(eps):.1e}, and why
    central differences (error ∝ h², best h ≈ eps^(1/3) ≈ {eps ** (1 / 3):.0e})
    are preferred.
    """),
            mo.callout(
                mo.md(f"""
    **Key idea.** Truncation and rounding compete: the best forward
    difference step is

    $$h \\approx \\sqrt{{\\frac{{2\\varepsilon\\,|f|}}{{|f''|}}}},$$

    which is about √eps ≈ {math.sqrt(eps):.1e} when f and f'' have similar size,
    not the smallest h.
    """),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Summing many numbers

    Every addition rounds. Adding $n$ numbers one after another can accumulate
    up to $n$ rounding errors. Two remedies:

    - *Pairwise* summation adds in a balanced tree, so each number takes part
      in only about $\log_2 n$ additions.
    - *Kahan* summation carries a correction term with the low-order bits
      that each addition throws away.

    Data: $2\cdot 10^5$ uniform random numbers in $[0, 1)$ (seed 0), exact
    reference `math.fsum`.
    """)
    return


@app.cell(hide_code=True)
def _(eps, fp, math, mo, np, plt, viz):
    _data = np.random.default_rng(0).random(200_000)
    _ns = np.unique(np.logspace(1, np.log10(len(_data)), 16).astype(int))
    _methods = {
        "naive": fp.sum_naive,
        "pairwise": fp.sum_pairwise,
        "stable": fp.sum_kahan,
    }
    _errors = {_name: [] for _name in _methods}
    for _n in _ns:
        _xs = _data[:_n]
        _exact = math.fsum(_xs)
        for _name, _summer in _methods.items():
            _errors[_name].append(max(abs(_summer(_xs) - _exact) / _exact, eps / 10))
    # errors of exactly 0 were stored as eps / 10
    _pair_max = max(_errors["pairwise"]) / eps
    _kahan_exact = sum(_e == eps / 10 for _e in _errors["stable"])
    _kahan_where = (
        "every n"
        if _kahan_exact == len(_ns)
        else f"{_kahan_exact} of the {len(_ns)} values of n"
    )

    _fig, _ax = plt.subplots()
    _labels = {"naive": "naive loop", "pairwise": "pairwise", "stable": "Kahan"}
    for _name, _errs in _errors.items():
        _ax.loglog(
            _ns,
            _errs,
            "o-",
            color=viz.COLORS[_name],
            label=_labels[_name],
            markersize=5,
        )
    _ax.axhline(eps, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.text(_ns[-1], eps * 1.4, "eps", ha="right", color=viz.TEXT_SECONDARY)
    _ax.set(
        xlabel="number of terms n",
        ylabel="relative error",
        ylim=(eps / 20, 1e-11),
        title="Summation error",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** the naive error drifts upward with n. Pairwise
    summation stays at or below {_pair_max:.2g} eps here (its bound grows
    only like log n), and Kahan returns the correctly rounded sum for
    {_kahan_where}: its error there is exactly 0.

    NumPy's
    `np.sum` uses pairwise summation internally, one reason why it is more
    accurate than a Python loop. *(Errors that are exactly 0 are drawn at
    eps/10.)*
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(eps, fp, math, mo, np, plt, viz):
    _x = np.linspace(0.5, 40.0, 160)
    _exact = np.exp(-_x)
    _naive = np.array([fp.exp_series(-v) for v in _x])
    _stable = np.array([fp.exp_series_stable(-v) for v in _x])
    _err_naive = np.maximum(np.abs(_naive - _exact) / _exact, eps / 10)
    _err_stable = np.maximum(np.abs(_stable - _exact) / _exact, eps / 10)

    _x_demo = 18.0
    _k_max = int(_x_demo)  # x^k / k! is largest at k = floor(x)
    _largest = _x_demo**_k_max / math.factorial(_k_max)
    _demo = fp.exp_series(-_x_demo)
    _demo_err = abs(_demo - math.exp(-_x_demo)) / math.exp(-_x_demo)
    _hopeless = float(_x[np.argmax(_err_naive >= 1)])
    _ratio_digits = math.log10(_largest / math.exp(-_x_demo))

    _fig, _ax = plt.subplots()
    _ax.semilogy(
        _x, _err_naive, color=viz.COLORS["naive"], label="sum of the terms of e^(−x)"
    )
    _ax.semilogy(
        _x,
        _err_stable,
        color=viz.COLORS["stable"],
        label="1 / (sum of the terms of e^x)",
    )
    _guide = _x[_x < 19]
    _ax.semilogy(
        _guide,
        eps * np.exp(2 * _guide),
        "--",
        color=viz.COLORS["guide"],
        linewidth=1.2,
        label="eps · e^(2x)",
    )
    _ax.axhline(1.0, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.set(
        xlabel="x",
        ylabel="relative error of e^(−x)",
        ylim=(eps / 20, 1e20),
        title="e^(−x) from its Taylor series",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    **When the terms cancel.** The Taylor series

    $$e^{x} = \sum_{k=0}^{\infty} \frac{x^k}{k!}$$

    converges for every $x$, and a loop that adds terms until the sum stops
    changing looks like a safe way to compute it. For $x < 0$ the terms
    alternate in sign.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** at $x = {_x_demo:g}$ the terms grow to
    {_largest:.3g} before they shrink, while the result is
    $e^{{-{_x_demo:g}}} \\approx$ {math.exp(-_x_demo):.3g}. Every large term
    carries a rounding error of about eps times its size, and the
    alternating sum cancels down to a number $10^{{{_ratio_digits:.0f}}}$
    times smaller. The loop returns {_demo:.3g}, off by {100 * _demo_err:.0f} %,
    and from about $x = {_hopeless:.0f}$ on not one digit is right. Summing
    the positive series of $e^{{x}}$ and taking $1/e^{{x}}$ avoids every
    subtraction and stays within {np.max(_err_stable) / eps:.0f} eps over
    the whole range shown.

    No sum order helps here: the cancellation is in the data, not in the
    order. The problem $x \\mapsto e^{{-x}}$ itself is well conditioned
    ($\\kappa = |x|$); the algorithm is not.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 The quadratic formula

    For $x^2 + bx + 1 = 0$ with large $b$ the roots are about $-b$ and $-1/b$.
    The textbook formula computes the small root as
    $\left(-b + \sqrt{b^2 - 4}\right)/2$: two nearly equal numbers are
    subtracted.

    The stable variant first computes the large root, where both
    terms have the same sign, and then gets the small one from Vieta's rule
    $x_1 x_2 = c/a$.
    """)
    return


@app.cell(hide_code=True)
def _(Decimal, eps, fp, localcontext, mo, np, plt, viz):
    def _small_root(b: float) -> float:
        """Small root of x^2 + b x + 1 with 50 digits, cancellation-free form."""
        with localcontext() as ctx:
            ctx.prec = 50
            db = Decimal(b)
            return float(-2 / (db + (db * db - 4).sqrt()))

    _bs = np.logspace(1, 9, 80)
    _ref = np.array([_small_root(b) for b in _bs])
    _naive = np.array([fp.quadratic_roots_naive(1.0, b, 1.0)[1] for b in _bs])
    _stable = np.array([fp.quadratic_roots_stable(1.0, b, 1.0)[1] for b in _bs])
    _err_naive = np.maximum(np.abs(_naive - _ref) / np.abs(_ref), eps / 10)
    _err_stable = np.maximum(np.abs(_stable - _ref) / np.abs(_ref), eps / 10)

    _fig, _ax = plt.subplots()
    _ax.loglog(_bs, _err_naive, color=viz.COLORS["naive"], label="textbook formula")
    _ax.loglog(_bs, _err_stable, color=viz.COLORS["stable"], label="stable (Vieta)")
    viz.loglog_reference(
        _ax, np.logspace(1, 8.2, 2), 2, (1e4, eps * 1e8 / 4), label="∝ eps · b²"
    )
    _ax.axhline(eps, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.text(_bs[-1], eps * 1.4, "eps", ha="right", color=viz.TEXT_SECONDARY)
    _ax.set(
        xlabel="b",
        ylabel="relative error of the small root",
        ylim=(eps / 20, 10),
        title="Small root of x² + bx + 1 = 0",
    )
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    # from b = 2/sqrt(eps) on, b - 2/b lies within half a gap of b; from twice
    # that on, b^2 - 4 rounds to the rounded b^2, whose square root is b
    _b1 = 2 / np.sqrt(eps)
    _b2 = 2 * _b1
    _mid = np.linspace(_b1, _b2, 2001)[:-1]
    _zero = np.mean([fp.quadratic_roots_naive(1.0, b, 1.0)[1] == 0 for b in _mid])

    def _power(b):
        return f"$2^{{{round(np.log2(b))}}} \\approx {b / 1e8:.1f} \\cdot 10^8$"

    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** the naive error grows like eps·b², two digits lost
    per decade of b. From $b = 2/\\sqrt{{\\varepsilon}}$ = {_power(_b1)} on,
    $\\sqrt{{b^2 - 4}} \\approx b - 2/b$ lies within half a gap of $b$, and
    the rounding errors decide: for {100 * _zero:.0f} % of the $b$ up to
    {_power(_b2)} the small root comes out as exactly 0, an error of 100 %.
    From there on it always does: subtracting 4 no longer changes the
    rounded $b^2$, and the square root returns $b$ itself.

    The stable version stays at machine precision. Both formulas are
    algebraically equivalent; they differ in the operations they perform,
    and the stable one never subtracts two nearly equal numbers.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.5 Condition: when no algorithm can help

    The relative condition number $\kappa(x) = |x f'(x) / f(x)|$ of three
    functions, estimated numerically with `relative_condition`.
    """)
    return


@app.cell(hide_code=True)
def _(fp, math, mo, np, plt, viz):
    _x = np.linspace(0.5, 2.0, 601)
    _x = _x[np.abs(_x - 1.0) > 2e-3]  # kappa is infinite at the root x = 1
    _funcs = [
        ("x − 1", lambda v: v - 1.0, viz.COLORS["x_minus_1"]),
        ("x² − 1", lambda v: v * v - 1.0, viz.COLORS["x_squared_minus_1"]),
        ("√x", math.sqrt, viz.COLORS["sqrt_x"]),
    ]
    _fig, _ax = plt.subplots()
    for _label, _f, _color in _funcs:
        _kappa = [fp.relative_condition(_f, float(v)) for v in _x]
        _ax.semilogy(_x, _kappa, color=_color, label=_label)
    _ax.axhline(1.0, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.set(
        xlabel="x",
        ylabel="condition number κ(x)",
        ylim=(0.1, 2e3),
        title="Relative condition number",
    )
    _ax.legend(loc="upper right")
    _fig.tight_layout()

    _x_demo = 1.001
    _k_demo = fp.relative_condition(lambda v: v - 1.0, _x_demo)
    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** near x = 1, both x − 1 and x² − 1 become
    ill-conditioned. The result is close to 0, so a tiny relative change of
    x is a huge relative change of f(x).

    At x = {_x_demo}: κ(x − 1) ≈ {_k_demo:.0f}, so about
    {math.log10(_k_demo):.0f} of the 16 significant digits are lost before
    any algorithm runs. √x has κ = 1/2 everywhere.
    """),
            mo.callout(
                mo.md("""
    **Key idea.** Compare with 4.1: there the *problem* was harmless and only
    the *algorithm* was bad. Here the problem itself loses the digits, and no
    algorithm can win them back.
    """),
                kind="info",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    horner_degree = mo.ui.slider(3, 13, value=9, label="degree n", show_value=True)
    mo.md(r"""
    ### 4.6 Forward and backward error: Horner's scheme near a multiple root

    Horner's scheme evaluates $p(x) = a_0 + a_1 x + \dots + a_n x^n$ as
    $(\dots(a_n x + a_{n-1})x + \dots)x + a_0$: $n$ multiplications and $n$
    additions. Two ways to judge the computed value $\tilde y$:

    - **forward error**: how far is $\tilde y$ from $p(x)$?
    - **backward error**: by how much must the coefficients change so that
      $\tilde y$ is the *exact* value of the changed polynomial?

    Each rounding of the scheme can be pushed back onto a coefficient, so
    $\tilde y = \sum \tilde a_i x^i$ with $|\tilde a_i - a_i| \le \gamma_{2n} |a_i|$,
    $\gamma_{2n} = 2nu / (1 - 2nu)$: a tiny backward error, for every $x$.
    The forward error is the smallest such backward error times the
    condition number $\sum |a_i x^i| / |p(x)|$, so it is at most
    $\gamma_{2n}$ times the condition number.

    Here $p(x) = (x - 2)^n$ with its coefficients expanded, close to its
    $n$-fold root.
    """)
    return (horner_degree,)


@app.cell(hide_code=True)
def _(ea, eps, horner_degree, mo, np, plt, viz):
    _n = horner_degree.value
    _a = np.polynomial.polynomial.polyfromroots([2.0] * _n)
    _x = np.linspace(1.94, 2.06, 300)  # even count: x = 2 itself (p = 0) is left out
    _y = ea.horner(_a, _x)
    _exact = (_x - 2.0) ** _n  # x - 2 is exact here, the power costs only n roundings
    _forward = np.abs(_y - _exact) / np.abs(_exact)
    _backward = ea.polynomial_backward_error(_a, _x, _y)
    _u = eps / 2
    _gamma = 2 * _n * _u / (1 - 2 * _n * _u)
    _bound = _gamma * ea.polynomial_condition(_a, _x)
    _floor = _u / 100
    # sign changes between nonzero computed values (an exact 0 is no change)
    _flips = int(np.sum(np.diff(np.sign(_y[_y != 0])) != 0))
    _flips_text = {0: "never", 1: "once"}.get(_flips, f"{_flips} times")
    _wrong = int(np.sum(_forward > 1))
    _ftop = max(1e18, 10 * np.nanmax(_forward), 10 * np.nanmax(_bound))

    _fig, (_ax1, _ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    _ax1.plot(_x, _y, ".", markersize=3, color=viz.COLORS["naive"], label="Horner")
    _ax1.plot(_x, _exact, color=viz.COLORS["stable"], label="(x − 2)^n")
    _ax1.set(ylabel="p(x)", title=f"(x − 2)^{_n}, expanded, evaluated by Horner")
    # framed legends: the data under them moves with the degree
    _frame = {"frameon": True, "framealpha": 0.9, "facecolor": viz.SURFACE,
              "edgecolor": "none"}  # fmt: skip
    _ax1.legend(loc="upper center", **_frame)
    _ax2.semilogy(
        _x,
        np.maximum(_forward, _floor),
        ".",
        markersize=3,
        color=viz.COLORS["naive"],
        label="forward error (relative)",
    )
    _ax2.semilogy(
        _x,
        np.maximum(_backward, _floor),
        ".",
        markersize=3,
        color=viz.COLORS["stable"],
        label="backward error",
    )
    _ax2.semilogy(_x, _bound, color=viz.COLORS["guide"], label="γ₂ₙ · condition")
    _ax2.axhline(_gamma, color=viz.COLORS["level"], linestyle="--", linewidth=1.2)
    _ax2.text(_x[0], _gamma * 2, "γ₂ₙ", color=viz.TEXT_SECONDARY)
    _ax2.set(xlabel="x", ylabel="error", ylim=(_floor / 2, _ftop))
    _ax2.legend(loc="upper left", **_frame)
    _fig.tight_layout()

    if _wrong == 0:
        _story = (
            "All forward errors (bottom) stay at or below 100 % (the largest is "
            f"{np.nanmax(_forward):.1e}): at this degree the computed values "
            "follow the curve."
        )
    elif 2 * _wrong <= _forward.size:
        _story = (
            f"{_wrong} of the {_forward.size} forward errors (bottom) exceed "
            "100 %: close to the root the computed values are noise, further "
            "out they still follow the curve."
        )
    else:
        _story = (
            "They scatter around zero instead of following the smooth "
            f"curve: {_wrong} of the {_forward.size} forward errors "
            "(bottom) exceed 100 %."
        )

    viz.experiment(
        [horner_degree],
        _fig,
        mo.md(f"""
    The computed values (top) change sign {_flips_text} on this grid, the
    true polynomial {"once" if _n % 2 else "never"}. {_story}

    Yet the backward error stays below $\\gamma_{{2n}} =$ {_gamma:.1e} at
    every point (its largest value is {_backward.max():.1e}): every computed
    value is the exact value of a polynomial whose coefficients differ from
    the true ones only in the last bits. Horner's scheme is backward stable;
    the problem is ill-conditioned near a multiple root, with a condition
    number up to {np.nanmax(_bound) / _gamma:.1e} here. Forward error
    $=$ condition × backward error $\\le$ condition × $\\gamma_{{2n}}$ (the
    grey curve).
    """),
        readout=("max backward error", f"{_backward.max():.1e}"),
    )
    return


@app.cell
def _(mo):
    eps_pair = mo.ui.dropdown(
        options=["1/x − 1/(x+1)", "√(x+1) − √x"],
        value="1/x − 1/(x+1)",
        label="function",
    )
    eps_bits = mo.ui.slider(10, 30, value=16, label="mantissa bits t", show_value=True)
    mo.md(r"""
    ### 4.7 Predicting the error: epsilon calculus

    Section 2 gave every operation an error factor $(1 + \delta_i)$ with
    $|\delta_i| \le u$. Carry these factors through an algorithm and
    drop all products $\delta_i \delta_j$ (they are of order
    $u^2$): the computed result is

    $$f(x)\,\bigl(1 + c_0 \delta_0 + c_1 \delta_1 + \dots +
    c_n \delta_n\bigr),$$

    where $\delta_0$ is the rounding of the input. Rules for computed
    values $a(1 + r_a)$, $b(1 + r_b)$:

    - $a \cdot b$: $r_a + r_b + \delta$; $\ a / b$: $r_a - r_b + \delta$;
    - $a \pm b$: $\dfrac{a\,r_a \pm b\,r_b}{a \pm b} + \delta$, large when
      $a \pm b$ is much smaller than $a$ and $b$ (cancellation);
    - $g(a)$: $\kappa_g(a)\, r_a + \delta$ with
      $\kappa_g = a g'(a) / g(a)$.

    $c_0$ is the condition number of the problem (the same for every
    algorithm), $c_1, \dots, c_n$ belong to the algorithm.
    `epsilon_analysis` does the bookkeeping exactly; the plot compares its
    bound $(|c_0| + \sum |c_i|)\,u$ with the error measured in $t$-bit
    arithmetic.
    """)
    return eps_bits, eps_pair


@app.cell(hide_code=True)
def _(Fraction, ea, eps_bits, eps_pair, mo, np, plt, viz):
    _pairs = {
        "1/x − 1/(x+1)": (
            ("1/x − 1/(x+1)", lambda x, ops: 1 / x - 1 / (x + 1)),
            ("1/(x(x+1))", lambda x, ops: 1 / (x * (x + 1))),
        ),
        "√(x+1) − √x": (
            ("√(x+1) − √x", lambda x, ops: ops.sqrt(x + 1) - ops.sqrt(x)),
            ("1/(√(x+1) + √x)", lambda x, ops: 1 / (ops.sqrt(x + 1) + ops.sqrt(x))),
        ),
    }
    _t = eps_bits.value
    _u = 2.0**-_t
    _xs = [Fraction(round(v * 8), 8) for v in np.geomspace(1.5, 3e4, 70)]

    _fig, _ax = plt.subplots()
    _rows = {}
    for (_label, _alg), _role in zip(
        _pairs[eps_pair.value], ("naive", "stable"), strict=True
    ):
        _measured, _predicted = [], []
        for _x in _xs:
            _an = ea.epsilon_analysis(_alg, _x)
            _value = float(_an.value)
            _computed = ea.evaluate_in_precision(_alg, _x, _t)
            _measured.append(max(abs(_computed - _value) / _value, _u / 100))
            _predicted.append(float(_an.condition + _an.amplification) * _u)
        _xf = [float(v) for v in _xs]
        _ax.loglog(
            _xf, _measured, ".", color=viz.COLORS[_role], label=f"{_label}: measured"
        )
        _ax.loglog(
            _xf, _predicted, "-", color=viz.COLORS[_role], label=f"{_label}: bound"
        )
        _sample = ea.epsilon_analysis(_alg, Fraction(100))
        _rows[_label] = _sample
    _ax.axhline(_u, color=viz.COLORS["level"], linestyle=":", linewidth=1)
    _ax.text(_xf[0], _u * 1.3, "u", color=viz.TEXT_SECONDARY)
    _ax.set(
        xlabel="x",
        ylabel="relative error",
        ylim=(_u / 200, 1),
        title=f"{eps_pair.value} in {_t}-bit arithmetic",
    )
    _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()

    def _table(analysis):
        lines = ["| step | value | factor $c_i$ |", "|---|---|---|"]
        for _s, _v, _c in zip(
            analysis.steps, analysis.values, analysis.factors, strict=True
        ):
            lines.append(f"| ${_s}$ | {float(_v):.6g} | {float(_c):.4g} |")
        lines.append(
            f"| input $x$ | 100 | $c_0$ = {float(analysis.input_factor):.4g} |"
        )
        return mo.md("\n".join(lines))

    (_n_label, _n_an), (_s_label, _s_an) = _rows.items()
    viz.experiment(
        [eps_pair, eps_bits],
        [
            _fig,
            mo.accordion(
                {
                    f"Factors at x = 100: {_n_label}": _table(_n_an),
                    f"Factors at x = 100: {_s_label}": _table(_s_an),
                }
            ),
        ],
        mo.md(f"""
    Both formulas solve the same, well-conditioned problem: at $x = 100$
    the condition number is {float(_n_an.condition):.3g} for both. The
    subtraction makes the difference: its factors grow with $x$, and at
    $x = 100$ the first formula can lose up to
    {float(_n_an.amplification):.3g} $u$, the second only
    {float(_s_an.amplification):.3g} $u$.

    The measured errors stay under the bound, which follows their growth:
    first-order bookkeeping is enough to tell a stable algorithm from an
    unstable one, before running it.
    """),
        readout=(
            "amplification at x = 100",
            f"{float(_n_an.amplification):.3g} vs {float(_s_an.amplification):.3g}",
        ),
    )
    return


@app.cell
def _(mo):
    comp_k = mo.ui.slider(
        1, 17, step=0.5, value=10, label="x = 10^-k, k", show_value=True
    )
    mo.md(r"""
    ### 4.8 Condition of a composition

    Take $p(x) = \ln(1 + x)$ for a small $x > 0$. The problem could not be
    more harmless: $\ln(1 + x) \approx x$, so a relative change of $x$ passes
    to the result unchanged, $\kappa_p \approx 1$. A program computes it in
    two steps,

    $$z = q(x) = 1 + x, \qquad r(z) = \ln z .$$

    By the chain rule the relative condition numbers of the steps multiply
    to that of the whole:

    $$\kappa_p(x) = \kappa_r(z)\,\kappa_q(x), \qquad
    \kappa_q = \frac{x}{1 + x}, \qquad \kappa_r = \frac{1}{\ln z} .$$

    For small $x$ the first factor is about $x$, the second about $1/x$. In
    exact arithmetic they cancel. In floating point $z$ is rounded between
    the steps, and this new error of size $u$ meets only $\kappa_r$: the
    result is wrong by about $\kappa_r\,u \approx u/x$, although
    $\kappa_p \approx 1$.
    """)
    return (comp_k,)


@app.cell(hide_code=True)
def _(Decimal, localcontext, np):
    def comp_errors(x):
        """Relative errors of ln(1 + x): via z = 1 + x, and with the same z reused."""
        with localcontext() as ctx:
            ctx.prec = 40
            exact = (1 + Decimal(float(x))).ln()
            z = 1.0 + float(x)
            plain = float(np.log(z))
            reuse = float(x) if z == 1.0 else float(x) * plain / (z - 1.0)
            return tuple(
                float(abs((Decimal(v) - exact) / exact)) for v in (plain, reuse)
            )

    comp_xs = 10.0 ** -np.linspace(1, 17, 129)
    comp_curves = np.array([comp_errors(_x) for _x in comp_xs])
    return comp_curves, comp_errors, comp_xs


@app.cell(hide_code=True)
def _(comp_curves, comp_errors, comp_k, comp_xs, eps, mo, np, plt, viz):
    _x = 10.0**-comp_k.value
    _kq, _kr = _x / (1 + _x), 1 / np.log1p(_x)
    _plain, _reuse = comp_errors(_x)
    _u = eps / 2

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    _q, _r = comp_xs / (1 + comp_xs), 1 / np.log1p(comp_xs)
    _ax1.loglog(comp_xs, _r, color=viz.COLORS["naive"], label="step 2: κ of ln z")
    _ax1.loglog(comp_xs, _q * _r, color=viz.COLORS["condition"], label="whole problem")
    _ax1.loglog(comp_xs, _q, color=viz.COLORS["pairwise"], label="step 1: κ of 1 + x")
    _ax1.set(xlabel="x", ylabel="relative condition number", title="condition")
    _ax2.loglog(
        comp_xs, _r * _u, "--", color=viz.COLORS["reference"], label="κ of step 2 · u"
    )
    _ax2.loglog(
        comp_xs,
        np.maximum(comp_curves[:, 0], 1e-18),
        ".",
        color=viz.COLORS["naive"],
        label="ln(z), z = 1 + x",
    )
    _ax2.loglog(
        comp_xs,
        np.maximum(comp_curves[:, 1], 1e-18),
        ".",
        color=viz.COLORS["stable"],
        label="x · ln(z) / (z − 1)",
    )
    _ax2.set(xlabel="x", ylabel="relative error", ylim=(3e-19, 30), title="error")
    for _ax in (_ax1, _ax2):
        _ax.axvline(_x, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
        _ax.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    if 1.0 + _x == 1.0:
        _state = "$1 + x$ rounds to 1 and its logarithm to 0, so nothing is left of $x$"
    else:
        _state = (
            "$1 + x$ keeps only the digits of $x$ that fit behind the leading "
            f"1, and the result is wrong by a relative {_plain:.1e}"
        )
    viz.experiment(
        [comp_k],
        _fig,
        mo.md(f"""
    At $x = 10^{{{-comp_k.value:g}}}$ the steps have $\\kappa_q$ = {_kq:.1e} and
    $\\kappa_r$ = {_kr:.1e}, the whole problem $\\kappa_p$ = {_kq * _kr:.3f}.
    Yet {_state}.

    The rounded $z$ is not lost work, though: $z - 1$ is computed exactly, so
    it is the number whose logarithm we really have. The quotient
    $\\ln(z)/(z - 1)$ hardly changes when $z$ moves a little, and multiplying
    it by the true $x$ gives an error of {_reuse:.1e} with the same $z$ (for
    $z = 1$ the formula returns $x$). `numpy.log1p` provides this function
    ready made. The condition of the problem says what is possible; the split
    decides whether a program gets there.
    """),
        readout=(
            "error: ln(z) vs x·ln(z)/(z − 1)",
            f"{_plain:.1e} vs {_reuse:.1e}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(Fraction, eps, mo, np):
    _true = np.linspace(1.0, 2.0, 16)
    _n = _true.size
    _q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((_n, _n)))
    _matrix = _q @ np.diag(_true) @ _q.T
    _direct = np.max(np.abs(np.linalg.eigvalsh(_matrix) - _true))
    _coeffs = np.poly(_true)  # multiplied out in double precision
    _exact = [Fraction(1)]
    for _v in _true:  # the same coefficients without rounding
        _shifted = [Fraction(0)] + [Fraction(float(_v)) * _c for _c in _exact]
        _exact = [_a - _b for _a, _b in zip([*_exact, 0], _shifted, strict=True)]
    _coeff_err = max(
        abs(float((Fraction(float(_c)) - _e) / _e))
        for _c, _e in zip(_coeffs, _exact, strict=True)
    )
    _roots = np.roots(_coeffs)
    _complex = int(np.sum(np.abs(_roots.imag) > 1e-8))
    _far = np.max(np.min(np.abs(_roots[:, None] - _true), axis=1))
    mo.accordion(
        {
            "The same mistake in linear algebra: eigenvalues via a polynomial": mo.md(
                f"""
    Eigenvalues of a symmetric matrix can also be computed in two steps:
    first the coefficients of the characteristic polynomial, then its roots.
    The problem as a whole is well conditioned (changing the matrix by $E$
    moves no eigenvalue by more than $\\|E\\|_2$), but the second step is
    not.

    Take a symmetric {_n} × {_n} matrix whose eigenvalues are {_n} equally
    spaced numbers from {_true[0]:g} to {_true[-1]:g}, a distance of
    {_true[1] - _true[0]:.3f} apart. `numpy.linalg.eigvalsh` works on the
    matrix itself and returns them with an error of {_direct:.1e}. For the
    detour we even start from the exact eigenvalues and multiply out
    $\\prod_i (\\lambda - \\lambda_i)$ in double precision. Every coefficient
    is correct to a relative error of at most {_coeff_err:.1e}, that is
    {_coeff_err / (eps / 2):.1f} $u$. Still, {_complex} of the {_n} roots of
    this polynomial come out complex, and one of them is {_far:.2f} away
    from the nearest eigenvalue. [Chapter 7](../07_eigenvalues/) therefore never forms
    the polynomial.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **Floating point has constant relative precision.** Every number and
       every operation rounded to nearest carries a relative error of up to
       $u = 2^{-53} \approx 1.1 \cdot 10^{-16}$ (without overflow or
       underflow).
    2. **Condition belongs to the problem, stability to the algorithm.**
       Forward error ≤ condition × backward error: a backward stable
       algorithm (Horner) is as good as the problem allows, and epsilon
       calculus predicts how much an algorithm adds. An
       ill-conditioned problem cannot be rescued by a better algorithm. An
       unstable algorithm can be replaced: Vieta instead of the textbook
       formula, $2\sin^2(x/2)$ instead of $1 - \cos x$. A merely inaccurate
       one can be improved: Kahan instead of a plain loop.
    3. **Smaller is not always better.** In a difference quotient, truncation
       and rounding error compete; the optimal step of the forward difference
       is $h \approx \sqrt{\varepsilon}$ when $f$ and $f''$ have similar size.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections

    - **Ch. 2 Interpolation:** the Vandermonde matrix of the monomial basis
      becomes extremely ill-conditioned already for moderate degrees.
    - **Ch. 4 Direct solvers:** pivoting in Gaussian elimination is a
      stability fix of the same kind as Vieta's rule here.
    - **Ch. 5 ODEs:** a method can be consistent and still unstable, so
      errors grow without bound.
    - **Machine learning:** gradient checking (h ≈ √eps for forward
      differences, h ≈ eps^(1/3) for central differences).
    - **[Bonus: Low Precision and Rounding](../01_bonus_floating_point/).**
      It sums in the 16-bit formats of mixed-precision training, where a
      plain loop stops adding, rounds updates too small to count
      stochastically, and computes interval sums that bound their own error
      by rounding down and up.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(1),
        value=exercises.names(1)[0],
        label="exercise",
    )
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 7. Practice

    Solve the exercise on paper, then type your results into the boxes.

    - Answers are checked as you type (integers and fractions like `3/4`
      exactly, decimals rounded to at least four significant digits).
    - The answers come from the same tested functions this notebook uses,
      and a typical mistake (the bias 128 instead of 127, chopping instead
      of rounding, ...) gets a hint instead of just a cross.
    - "New numbers" draws a fresh exercise of the same kind.
    - "Printable worksheet" downloads a PDF with six exercises and a
      separate solution page, ready to print.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([1], count=6, seed=practice_new.value),
        filename="worksheet_chapter_1.pdf",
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
