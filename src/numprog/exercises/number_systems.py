"""Practice exercises for chapter 1: number systems, rounding, condition, stability.

Every generator takes a seed and returns an Exercise; GENERATORS maps the
chapter to its exercises in display order (see numprog.exercises). Split
off from foundations (chapters 1, 3 and 5) when chapter 1 grew.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _pr,
    _show,
)
from numprog.part1.ch01_floating_point import error_analysis as ea
from numprog.part1.ch01_floating_point import floating_point as fp
from numprog.part1.ch01_floating_point import formats as nf

# --------------------------------------------------------------------------
# Chapter 1: Floating point, condition, stability
# --------------------------------------------------------------------------


def _dyadic(rng: np.random.Generator) -> float:
    """A number +-k / 2^m with odd k < 256: exact in single precision."""
    k = int(rng.integers(1, 128)) * 2 + 1
    m = int(rng.integers(0, 7))
    return float(rng.choice([-1, 1]) * k / 2**m)


def _exact(x: float) -> str:
    """Shortest exact decimal of a dyadic number (no rounding like :g)."""
    text = repr(float(x))
    return text[:-2] if text.endswith(".0") else text


def _binary_steps(x: float) -> list[str]:
    a = abs(x)
    e = math.floor(math.log2(a))
    frac_bits = format(int(a * 2**10), "b").zfill(11)
    whole, fraction = frac_bits[:-10], frac_bits[-10:].rstrip("0") or "0"
    if e == 0:
        shift = "|x| is already of the form 1.m, no shift"
    else:
        places = f"{abs(e)} place{'s' if abs(e) != 1 else ''}"
        shift = f"shift the binary point {places} to the {'left' if e > 0 else 'right'}"
    return [
        f"Sign: x is {'negative' if x < 0 else 'positive'}, so the sign bit is "
        f"{int(x < 0)}.",
        f"Binary: |x| = {_exact(a)} = {whole}.{fraction}₂.",
        f"Normalise to 1.m · 2^e: {shift}, so e = {e}.",
        f"Biased exponent: e + 127 = {e + 127} = {e + 127:08b}₂.",
        "Mantissa: the bits after the leading 1, padded with zeros to 23 bits "
        "(the leading 1 is the hidden bit and is not stored).",
    ]


def ieee_encode(seed: int) -> Exercise:
    """Decimal -> IEEE 754 single precision bit fields and hex word."""
    rng = np.random.default_rng(seed)
    x = _dyadic(rng)
    p = fp.decompose(x, precision="single")
    steps = _binary_steps(x) + [
        f"Hex: group the 32 bits {p.bitstring} into nibbles: {p.hex}."
    ]
    return Exercise(
        kind="ieee_encode",
        title="IEEE 754 single precision: encode",
        data={"x": x},
        question=f"Write $x = {_exact(x)}$ as an IEEE 754 single precision number "
        "(1 sign bit, 8 exponent bits with bias 127, 23 mantissa bits).",
        fields=(
            Field(
                "sign",
                "sign bit",
                Fraction(p.sign),
                mistakes=((1 - p.sign, "The sign bit is 1 for negative numbers."),),
            ),
            Field(
                "exponent",
                "biased exponent (decimal)",
                Fraction(p.exponent_bits),
                mistakes=(
                    (p.exponent_bits + 1, "The bias is 127 = 2⁷ − 1, not 128."),
                    (
                        p.exponent_bits - 127,
                        "Store e + 127, not the exponent e itself.",
                    ),
                ),
            ),
            Field(
                "mantissa",
                "23 mantissa bits",
                format(p.mantissa_bits, "023b"),
                "bits",
                mistakes=(
                    (
                        format((1 << 23 | p.mantissa_bits) >> 1, "023b"),
                        "The leading 1 is hidden: store only the bits after it.",
                    ),
                ),
            ),
            Field("hex", "hex word", p.hex, "hex"),
        ),
        steps=tuple(steps),
        seed=seed,
    )


def ieee_decode(seed: int) -> Exercise:
    """IEEE 754 single precision hex word -> decimal value."""
    rng = np.random.default_rng(seed)
    x = _dyadic(rng)
    p = fp.decompose(x, precision="single")
    e = p.exponent_bits - 127
    m = Fraction(p.mantissa_bits, 2**23)
    steps = (
        f"Bits of {p.hex}: {p.bitstring}.",
        f"Sign bit {p.sign}: the number is {'negative' if p.sign else 'positive'}.",
        f"Exponent bits {p.exponent_bits:08b}₂ = {p.exponent_bits}, minus the bias "
        f"127 gives e = {e}.",
        f"Mantissa 1.m = 1 + {_show(m)} = {_show(1 + m)} (hidden leading 1).",
        f"Value: {'-' if p.sign else ''}{_show(1 + m)} · 2^{e} = {_show(_frac(x))}.",
    )
    return Exercise(
        kind="ieee_decode",
        title="IEEE 754 single precision: decode",
        question=f"Which number has the single precision bit pattern `{p.hex}`?",
        fields=(
            Field(
                "value",
                "the value x",
                _frac(x),
                mistakes=(
                    (
                        (-1) ** p.sign * m * Fraction(2) ** e,
                        "Add the hidden leading 1: the mantissa is 1.m, not 0.m.",
                    ),
                    (_frac(x) / 2, "The bias is 127, not 128."),
                    (-_frac(x), "Check the sign bit."),
                ),
            ),
        ),
        steps=steps,
        seed=seed,
    )


_SPECIAL_HINTS = {
    ("subnormal", "zero"): "Exponent bits all 0 but mantissa ≠ 0: subnormal, not zero.",
    ("zero", "subnormal"): "Exponent and mantissa both 0: that is zero.",
    ("nan", "infinity"): "Exponent bits all 1 and mantissa ≠ 0: NaN, not infinity.",
    ("infinity", "nan"): "Exponent bits all 1 and mantissa = 0: infinity.",
    ("normal", "subnormal"): "The exponent bits are neither all 0 nor all 1: normal.",
}


def ieee_special(seed: int) -> Exercise:
    """Classify a single precision bit pattern: zero, subnormal, normal, inf, NaN."""
    rng = np.random.default_rng(seed)
    kind = ["zero", "subnormal", "normal", "inf", "nan"][seed % 5]
    sign = int(rng.integers(0, 2))
    mantissa = int(rng.integers(1, 2**23))
    exponent, mant = {
        "zero": (0, 0),
        "subnormal": (0, mantissa),
        "normal": (int(rng.integers(1, 255)), mantissa),
        "inf": (255, 0),
        "nan": (255, mantissa),
    }[kind]
    p = fp.FloatParts(sign, exponent, mant, precision="single")
    cls = fp.classify(p)
    answer = "infinity" if cls == "inf" else cls
    options = ("zero", "subnormal", "normal", "infinity", "nan")
    mistakes = tuple(
        (wrong, hint)
        for (right, wrong), hint in _SPECIAL_HINTS.items()
        if right == answer
    )
    return Exercise(
        kind="ieee_special",
        title="IEEE 754 single: special values",
        question=f"What kind of number is the single precision bit pattern "
        f"`{p.hex}`? Answer with one word: zero, subnormal, normal, infinity or "
        "nan. Also give its sign bit.",
        fields=(
            Field("class", "kind of number", answer, "choice", mistakes, options),
            Field("sign", "sign bit", Fraction(sign)),
        ),
        steps=(
            f"Bits: {p.bitstring}.",
            f"Exponent bits {exponent:08b}, mantissa "
            f"{'zero' if mant == 0 else 'non-zero'}.",
            "Rules: exponent all 0 → zero (mantissa 0) or subnormal; exponent all "
            "1 → infinity (mantissa 0) or NaN; anything else → normal. "
            f"Here: {answer}, sign bit {sign}.",
        ),
        seed=seed,
    )


def round_to_t_bits(seed: int) -> Exercise:
    """Round a fraction to t mantissa bits (round to nearest, ties to even)."""
    rng = np.random.default_rng(seed)
    t = int(rng.integers(3, 6))
    while True:
        q = int(rng.choice([3, 5, 7, 9, 11, 13]))
        p_ = int(rng.integers(1, 4 * q))
        if p_ % q:
            break
    x = p_ / q  # never a tie: x · 2^k has the odd factor q in its denominator
    r = float(fp.round_to_bits(x, t))
    e = math.frexp(x)[1]
    shown = _show(Fraction(p_, q))  # reduced: 24/9 is shown as 8/3
    steps = (
        f"Write x = {shown} ≈ {x:.6f} as m · 2^e with m in [1/2, 1): e = {e}, "
        f"m = x / 2^{e} ≈ {x / 2**e:.6f}.",
        f"Keep t = {t} bits: m · 2^t ≈ {x / 2**e * 2**t:.4f} rounds to the integer "
        f"{round(x / 2**e * 2**t)} (to nearest, ties to even).",
        f"Back: {round(x / 2**e * 2**t)} · 2^({e} - {t}) = {_show(_frac(r))}.",
        f"Relative error {abs(r - x) / x:.4f}, at most 2^-t = {2.0**-t:g}.",
    )
    return Exercise(
        kind="round_to_t_bits",
        title="Rounding to t mantissa bits",
        data={"x": Fraction(p_, q), "t": t},
        question=f"Round $x = {shown}$ to the nearest number with $t = {t}$ "
        "mantissa bits (counting the leading 1). Give the result as a fraction.",
        fields=(
            Field(
                "rounded",
                f"x rounded to {t} bits",
                _frac(r),
                mistakes=(
                    (
                        Fraction(math.floor(x / 2**e * 2**t)) * Fraction(2) ** (e - t),
                        "That is truncation (rounding down); round to the nearest.",
                    ),
                ),
            ),
        ),
        steps=steps,
        seed=seed,
    )


def toy_system(seed: int) -> Exercise:
    """Size, range and machine epsilon of a binary toy number system."""
    rng = np.random.default_rng(seed)
    t = int(rng.integers(2, 5))
    e_min = int(rng.integers(-3, 1))
    e_max = int(rng.integers(1, 4))
    numbers = fp.toy_number_system(t, e_min, e_max)
    count, lo, hi = len(numbers), _frac(numbers[0]), _frac(numbers[-1])
    eps = _frac(numbers[np.searchsorted(numbers, 1.0) + 1] - 1.0)
    E = e_max - e_min + 1
    return Exercise(
        kind="toy_system",
        title="A toy number system",
        data={"args": (t, e_min, e_max)},
        question=rf"A binary toy system stores numbers $m \cdot 2^e$ with a "
        rf"normalised mantissa $m = 0.1b_2 \dots b_t$ (so $\tfrac12 \le m < 1$, "
        f"$t = {t}$ bits including the leading 1) and exponents "
        rf"${e_min} \le e \le {e_max}$. How many positive numbers does it have, "
        "what are the smallest and the largest, what is its machine "
        "epsilon (the gap between 1 and the next number), and what is its "
        r"unit roundoff $u = \max\{x : \mathrm{rd}(1 + x) = 1\}$ (rounding "
        "to nearest, ties to even)?",
        fields=(
            Field(
                "count",
                "number of positive numbers",
                Fraction(count),
                mistakes=(
                    (2**t * E, "The leading bit is always 1: only 2^(t−1) mantissas."),
                    (
                        2 ** (t - 1) * (E - 1),
                        f"Count the exponents inclusively: {e_max} − ({e_min}) + 1.",
                    ),
                ),
            ),
            Field(
                "lo",
                "smallest positive number",
                lo,
                mistakes=(
                    (
                        Fraction(2) ** e_min,
                        "The smallest mantissa is 1/2, not 1: (1/2) · 2^e_min.",
                    ),
                ),
            ),
            Field(
                "hi",
                "largest number",
                hi,
                mistakes=(
                    (
                        Fraction(2) ** e_max,
                        "m < 1: the largest mantissa is 1 − 2^(−t).",
                    ),
                ),
            ),
            Field(
                "eps",
                "machine epsilon",
                eps,
                mistakes=(
                    (
                        eps / 2,
                        "That is the unit roundoff u = ε/2, the largest relative "
                        "rounding error; ε is the full gap.",
                    ),
                ),
            ),
            Field(
                "u",
                "unit roundoff u",
                eps / 2,
                mistakes=(
                    (
                        eps,
                        "1 + ε is the next number, so rd(1 + ε) ≠ 1. Halfway, "
                        "1 + ε/2 is a tie and rounds to the even neighbour 1.",
                    ),
                ),
            ),
        ),
        steps=(
            f"Mantissas: the first bit is 1, the other t − 1 = {t - 1} are free, "
            f"so 2^{t - 1} = {2 ** (t - 1)} mantissas per exponent.",
            f"Exponents: {e_max} − ({e_min}) + 1 = {E}, so "
            f"{2 ** (t - 1)} · {E} = {count} positive numbers.",
            f"Smallest: (1/2) · 2^{e_min} = {_show(lo)}. Largest: "
            f"(1 − 2^−{t}) · 2^{e_max} = {_show(hi)}.",
            f"1 = (1/2) · 2^1; the next mantissa is 1/2 + 2^−{t}, so the next "
            f"number is 1 + 2^(1−{t}): ε = {_show(eps)}.",
            f"1 + x rounds back to 1 as long as x is at most half the gap: "
            f"u = ε/2 = {_show(eps / 2)}, the largest relative rounding error "
            "(some texts call u itself the machine epsilon or machine accuracy).",
        ),
        seed=seed,
    )


_ROUNDING_MODES = {
    "nearest": "to nearest",
    "zero": "toward zero (chopping)",
    "up": r"up (toward $+\infty$)",
    "down": r"down (toward $-\infty$)",
}


def rounding_mode_exercise(seed: int) -> Exercise:
    """Round a fraction to the 4-bit toy system in one of four rounding modes."""
    rng = np.random.default_rng(seed)
    t = 4
    mode = list(_ROUNDING_MODES)[int(rng.integers(len(_ROUNDING_MODES)))]
    while True:
        q = int(rng.choice([3, 5, 7, 9, 11, 13]))
        p_ = int(rng.integers(1, 6 * q))
        if p_ % q:
            break
    x = Fraction(int(rng.choice([-1, 1])) * p_, q)
    e = 0  # 2^(e-1) <= |x| < 2^e
    while Fraction(2) ** e <= abs(x):
        e += 1
    while Fraction(2) ** (e - 1) > abs(x):
        e -= 1
    gap = Fraction(2) ** (e - t)
    scaled = x / gap  # never an integer: q is odd and > 1
    lower, upper = math.floor(scaled) * gap, (math.floor(scaled) + 1) * gap
    nearest = lower if x - lower < upper - x else upper
    rounded = {
        "nearest": nearest,
        "zero": upper if x < 0 else lower,
        "up": upper,
        "down": lower,
    }[mode]
    other = upper if rounded == lower else lower
    hint = {
        "nearest": "Round to nearest picks the closer of the two neighbours.",
        "zero": "Toward zero keeps the neighbour of smaller magnitude: for "
        f"{'negative x that is the upper' if x < 0 else 'positive x the lower'} one.",
        "up": "Up means toward +∞: the larger neighbour, also for negative x.",
        "down": "Down means toward −∞: the smaller neighbour, also for negative x.",
    }[mode]
    return Exercise(
        kind="rounding_mode",
        title="Rounding modes in a toy system",
        data={"x": x, "t": t, "mode": mode},
        question=f"A binary toy system stores $\\pm 0.1b_2b_3b_4 \\cdot 2^e$ "
        f"($t = {t}$ mantissa bits including the leading 1; ignore the exponent "
        f"range). Find the two neighbours of $x = {_show(x)}$ in the system and "
        f"round $x$ {_ROUNDING_MODES[mode]}.",
        fields=(
            Field(
                "lower",
                "lower neighbour",
                lower,
                mistakes=((upper, "The lower neighbour is the one below x."),),
            ),
            Field(
                "upper",
                "upper neighbour",
                upper,
                mistakes=((lower, "The upper neighbour is the one above x."),),
            ),
            Field("rounded", f"x rounded ({mode})", rounded, mistakes=((other, hint),)),
        ),
        steps=(
            f"|x| ≈ {float(abs(x)):.4f} lies in [2^{e - 1}, 2^{e}), so e = {e} and "
            f"the numbers of the system there are spaced 2^(e − t) = {_show(gap)}.",
            f"x / ({_show(gap)}) = {_show(scaled)} ≈ {float(scaled):.4f} lies between "
            f"the integers {math.floor(scaled)} and {math.floor(scaled) + 1}: the "
            f"neighbours are {_show(lower)} and {_show(upper)}.",
            f"Rounding {mode} takes the "
            + {
                "nearest": "closer neighbour",
                "zero": "neighbour of smaller magnitude",
                "up": "larger neighbour",
                "down": "smaller neighbour",
            }[mode]
            + f": {_show(rounded)}.",
            "The directed modes bracket x: down(x) ≤ x ≤ up(x), one gap apart; "
            "interval arithmetic rounds lower bounds down and upper bounds up.",
        ),
        seed=seed,
    )


_CONDITION_CASES = (
    (
        "\\sqrt{x}",
        lambda x: math.sqrt(x),
        "x f'/f = x · 1/(2√x) / √x = 1/2",
        lambda x: 0.5,
    ),
    ("e^{x}", lambda x: math.exp(x), "x f'/f = x e^x / e^x = x", lambda x: abs(x)),
    (
        "\\ln x",
        lambda x: math.log(x),
        "x f'/f = x · (1/x) / ln x = 1 / ln x",
        lambda x: abs(1 / math.log(x)),
    ),
    (
        "\\frac{1}{1 - x}",
        lambda x: 1 / (1 - x),
        "x f'/f = x / (1 - x)",
        lambda x: abs(x / (1 - x)),
    ),
    ("x^{3}", lambda x: x**3, "x f'/f = x · 3x² / x³ = 3", lambda x: 3.0),
)


@dataclass(frozen=True)
class _RoundedField(Field):
    """A number box whose answer is irrational: the check uses a close
    fraction, the solution shows `shown`, a decimal, so that the fraction
    does not look like an exact value."""

    shown: str = ""

    @property
    def display(self) -> str:
        return self.shown or super().display


def condition_number(seed: int) -> Exercise:
    """Relative condition kappa(x) = |x f'(x) / f(x)| of a simple function."""
    rng = np.random.default_rng(seed)
    name, f, formula, kappa = _CONDITION_CASES[int(rng.integers(len(_CONDITION_CASES)))]
    x = float(rng.choice([2.0, 3.0, 4.0, 0.5, 0.75, 1.5, 5.0, 9.0]))
    if name == "\\ln x" and x == 1.0:
        x = 2.0
    value = kappa(x)
    answer = Fraction(value).limit_denominator(1000)
    exact = name != "\\ln x"  # 1/|ln x| is irrational for every x ≠ 1 here
    mistakes = ((-answer, "κ is an absolute value: |x f'(x) / f(x)| ≥ 0."),)
    field = (
        Field("kappa", "κ(x)", answer, mistakes=mistakes)
        if exact
        else _RoundedField(
            "kappa", "κ(x)", answer, mistakes=mistakes, shown=f"{value:.4g}"
        )
    )
    return Exercise(
        kind="condition_number",
        title="Relative condition number",
        question=f"Compute the relative condition number "
        f"$\\kappa(x) = |x f'(x) / f(x)|$ of $f(x) = {name}$ at $x = {x:g}$ "
        "(four significant digits are enough).",
        fields=(field,),
        steps=(
            f"General formula: {formula}.",
            f"At x = {x:g}: κ {'=' if exact else '≈'} "
            f"{_show(answer) if exact else f'{value:.4g}'}. "
            + (
                "κ > 1 amplifies relative input errors."
                if value > 1
                else "κ ≤ 1: the problem is well conditioned here."
            ),
        ),
        seed=seed,
        data={"f": f, "x": x, "case": name},
    )


# --------------------------------------------------------------------------
# Number formats computed exactly (formats module)
# --------------------------------------------------------------------------

# denominators whose binary expansion has a short period (at most 6 digits)
_PERIODIC_Q = (3, 5, 6, 7, 9, 10, 12)


def _periodic_fraction(
    rng: np.random.Generator, low: Fraction, high: Fraction
) -> Fraction:
    """A positive p/q in [low, high] whose binary expansion does not terminate."""
    while True:
        q = int(rng.choice(_PERIODIC_Q))
        p = int(rng.integers(max(1, math.ceil(low * q)), math.floor(high * q) + 1))
        x = Fraction(p, q)
        if x.denominator & (x.denominator - 1) and low <= x <= high:
            return x


def number_bases(seed: int) -> Exercise:
    """An integer in binary and hex, a fraction in binary with its period."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(40, 1000))
    x = _periodic_fraction(rng, Fraction(1, 20), Fraction(19, 20))
    e = nf.expansion(x)
    binary, hexa = nf.to_digits(n, 2), nf.to_digits(n, 16)
    fraction = str(e)
    fraction_mistakes = ()
    if e.preperiod:
        fraction_mistakes = (
            (
                f"0.({e.period})",
                "The digits before the period are part of the number: the "
                "remainder repeats only after them.",
            ),
        )
    remainders = []
    r = x
    for _ in range(len(e.preperiod) + len(e.period) + 1):
        r *= 2
        remainders.append(f"{_show(r)} → digit {int(r >= 1)}")
        r -= int(r >= 1)
    return Exercise(
        kind="number_bases",
        title="Number bases",
        data={"n": n, "x": x},
        question=f"Write the integer ${n}$ in binary and in hexadecimal, and the "
        f"fraction ${_show(x)}$ in binary. A binary fraction that does not end is "
        "periodic: write the repeating block once, in parentheses, as short as "
        r"possible (for example $1/14 = 0.0(001)_2$).",
        fields=(
            Field(
                "binary",
                f"{n} in binary",
                binary,
                "bits",
                mistakes=((binary[::-1], "The first remainder is the LAST digit."),),
            ),
            Field("hex", f"{n} in hex", hexa, "hex"),
            Field(
                "fraction",
                f"{_show(x)} in binary",
                fraction,
                "bits",
                mistakes=fraction_mistakes,
            ),
        ),
        steps=(
            f"Integer: divide by 2 and keep the remainders; read them from the "
            f"last to the first: {n} = {binary}₂.",
            f"Hex: group the bits in fours from the right, each group is one hex "
            f"digit: {n} = {hexa}₁₆.",
            "Fraction: double it; the integer part is the next binary digit, "
            "keep the rest: " + "; ".join(remainders) + ".",
            "As soon as a remainder comes back, the digits repeat from there: "
            f"{_show(x)} = {fraction}₂.",
        ),
        seed=seed,
    )


def ieee_round(seed: int) -> Exercise:
    """IEEE 754 single precision of a fraction that has to be rounded."""
    rng = np.random.default_rng(seed)
    x = _periodic_fraction(rng, Fraction(1, 12), Fraction(60))
    x = x if rng.integers(2) else -x
    enc = nf.FLOAT32.encode(x)
    chopped = nf.FLOAT32.encode(x, "zero")
    e = enc.exponent_field - 127
    if enc.exponent_field != chopped.exponent_field:  # carry into the next binade
        e = chopped.exponent_field - 127
    m = nf.expansion(abs(x) / Fraction(2) ** e)
    digits = m.digits_after_point(32)
    kept, rest = digits[:23], digits[23:]
    up = enc.mantissa_field != chopped.mantissa_field
    return Exercise(
        kind="ieee_round",
        title="IEEE 754 single precision: encode with rounding",
        data={"x": x},
        question=f"Write $x = {_show(x)}$ as an IEEE 754 single precision number "
        "(1 sign bit, 8 exponent bits with bias 127, 23 mantissa bits). The "
        "binary expansion does not end, so round the mantissa to nearest.",
        fields=(
            Field("sign", "sign bit", Fraction(enc.sign)),
            Field(
                "exponent",
                "biased exponent (decimal)",
                Fraction(enc.exponent_field),
                mistakes=(
                    (enc.exponent_field - 127, "Store e + 127, not e itself."),
                    (enc.exponent_field + 1, "The bias is 127 = 2⁷ − 1, not 128."),
                ),
            ),
            Field(
                "mantissa",
                "23 mantissa bits",
                format(enc.mantissa_field, "023b"),
                "bits",
                mistakes=(
                    (
                        format(chopped.mantissa_field, "023b"),
                        "These bits are chopped: look at the bits after the 23rd "
                        "and round to nearest.",
                    ),
                ),
            ),
            Field("hex", "hex word", enc.hex, "hex"),
        ),
        steps=(
            f"Sign: x is {'negative' if x < 0 else 'positive'}, sign bit {enc.sign}.",
            f"Binary: |x| = {nf.expansion(abs(x))}₂ (period in parentheses).",
            f"Normalise: |x| = {m}₂ · 2^{e}, so the biased exponent is "
            f"{e} + 127 = {e + 127} = {e + 127:08b}₂.",
            f"The first 23 bits after the point are {kept}; then follow "
            f"{rest}… The next bit is {rest[0]} and the rest is "
            f"{'not all zero' if '1' in rest[1:] else 'zero so far'}, so the "
            f"mantissa is rounded {'up' if up else 'down'}: "
            f"{format(enc.mantissa_field, '023b')}.",
            f"Hex: {enc.bits} → {enc.hex}.",
        ),
        seed=seed,
    )


def _floor_log(x: Fraction, base: int) -> int:
    """The integer k with base^k <= |x| < base^(k+1), computed exactly."""
    x, b, k = abs(Fraction(x)), Fraction(base), 0
    while b**k > x:
        k -= 1
    while b ** (k + 1) <= x:
        k += 1
    return k


_SMALL_FORMATS = (nf.BinaryFormat(4, 3), nf.BinaryFormat(5, 2), nf.BinaryFormat(3, 4))


def small_format(seed: int) -> Exercise:
    """Round a fraction into an 8-bit format with IEEE rules; relative error."""
    rng = np.random.default_rng(seed)
    fmt = _SMALL_FORMATS[seed % len(_SMALL_FORMATS)]
    k, m, bias = fmt.exponent_bits, fmt.mantissa_bits, fmt.bias
    while True:
        x = _periodic_fraction(rng, fmt.min_normal * 2, min(fmt.max_finite / 2, 60))
        x = x if rng.integers(2) else -x
        enc = nf.BinaryFormat(k, m).encode(x)
        rel = abs(enc.value - x) / abs(x)
        exam_like = (k, m) == (4, 3) and abs(x) == Fraction(24, 5)
        if rel.denominator <= 1000 and enc.value.denominator <= 1000 and not exam_like:
            break
    chopped = fmt.encode(x, "zero")
    e = _floor_log(x, 2)  # of x itself: rounding up may carry into 2^(e+1)
    digits = nf.expansion(abs(x) / Fraction(2) ** e).digits_after_point(m + 6)
    kept, dropped = digits[:m], digits[m]
    up = dropped == "1"  # x never terminates in binary: no tie, the rest is ≠ 0
    carry = enc.exponent_field != e + bias
    if up:
        rounded = f"1.{kept}₂ + 0.{'0' * (m - 1)}1₂ = " + (
            f"10.{'0' * m}₂, and 10.{'0' * m}₂ · 2^{e} = 1.{'0' * m}₂ · 2^{e + 1}: "
            f"the carry raises the exponent to e + 1 = {e + 1}"
            if carry
            else f"1.{format(enc.mantissa_field, f'0{m}b')}₂"
        )
    else:
        rounded = f"round down, the mantissa stays 1.{kept}₂"
    e_stored = enc.exponent_field - bias
    return Exercise(
        kind="small_format",
        title="An 8-bit floating point format",
        data={"x": x, "format": (k, m)},
        question=f"An 8-bit format follows the IEEE 754 rules with 1 sign bit, "
        f"{k} exponent bits (bias {bias}) and {m} mantissa bits (hidden leading "
        f"1). Round $x = {_show(x)}$ to nearest. Give the stored exponent field, "
        "the mantissa bits, the rounded value and its relative error "
        r"$|\mathrm{rd}(x) - x| / |x|$.",
        fields=(
            Field(
                "exponent",
                "exponent field (decimal)",
                Fraction(enc.exponent_field),
                mistakes=((e_stored, f"Add the bias {bias} to the exponent."),),
            ),
            Field(
                "mantissa",
                f"{m} mantissa bits",
                format(enc.mantissa_field, f"0{m}b"),
                "bits",
                mistakes=(
                    (
                        format(chopped.mantissa_field, f"0{m}b"),
                        "Chopped, not rounded: look at the first bit you drop.",
                    ),
                ),
            ),
            Field(
                "value",
                "rounded value rd(x)",
                enc.value,
                mistakes=((chopped.value, "That is x chopped, not rounded."),),
            ),
            Field("rel", "relative error", rel),
        ),
        steps=(
            f"Binary: |x| = {nf.expansion(abs(x))}₂.",
            f"Normalise to 1.m · 2^e: 2^{e} ≤ |x| < 2^{e + 1}, so e = {e} and "
            f"|x| = 1.{digits}…₂ · 2^{e}.",
            f"Keep {m} bits after the point: 1.{kept}₂. The first dropped bit is "
            f"{dropped}, and the expansion never ends, so x is no tie: "
            + (f"round up, {rounded}." if up else f"{rounded}."),
            f"Stored exponent field: {_pr(e_stored)} + {bias} = {enc.exponent_field} "
            f"= {enc.exponent_field:0{k}b}₂; the bits are {enc.bits}, the value "
            f"{_show(enc.value)}.",
            f"Relative error |{_show(enc.value)} − {_pr(x)}| / {_pr(abs(x))} = "
            f"{_show(rel)} ≈ {float(rel):.4f}, at most u = 2^−{m + 1} = "
            f"{_show(fmt.unit_roundoff)}.",
        ),
        seed=seed,
    )


def fixed_point_exercise(seed: int) -> Exercise:
    """Range, step and rounding of a sign-and-magnitude fixed point format."""
    rng = np.random.default_rng(seed)
    i, f = int(rng.integers(2, 5)), int(rng.integers(1, 5))
    fmt = nf.FixedPoint(i, f)
    x = _periodic_fraction(rng, Fraction(1, 2), fmt.largest - 1)
    x = x if rng.integers(2) else -x
    rd = fmt.round(x)
    return Exercise(
        kind="fixed_point",
        title="Fixed point numbers",
        data={"x": x, "format": (i, f)},
        question=f"A fixed point format stores 1 sign bit, {i} bits before and "
        f"{f} bits after the binary point. What is the largest number, what is "
        f"the distance between neighbours, and what are rd(x) (to nearest) and "
        f"the absolute error |rd(x) − x| for $x = {_show(x)}$?",
        fields=(
            Field(
                "largest",
                "largest number",
                fmt.largest,
                mistakes=(
                    (
                        2**i,
                        f"All {i + f} magnitude bits set give 2^{i} − 2^−{f}, "
                        f"just below 2^{i}.",
                    ),
                ),
            ),
            Field("step", "distance between neighbours", fmt.step),
            Field(
                "rd",
                "rd(x)",
                rd,
                mistakes=((fmt.round(x, "zero"), "Chopped, not rounded to nearest."),),
            ),
            Field("err", "absolute error", abs(rd - x)),
        ),
        steps=(
            f"All magnitude bits 1: {'1' * i}.{'1' * f}₂ = 2^{i} − 2^−{f} = "
            f"{_show(fmt.largest)}.",
            f"Neighbours differ in the last bit: 2^−{f} = {_show(fmt.step)}, "
            "the same everywhere (unlike floating point).",
            f"x · 2^{f} = {_show(x * 2**f)} rounds to {nf.round_integer(x * 2**f)}, "
            f"so rd(x) = {_show(rd)}; the error {_show(abs(rd - x))} is at most "
            f"half a step, {_show(fmt.step / 2)}.",
        ),
        seed=seed,
    )


_SYSTEMS = (
    (10, 2, (-2, -1), (0, 1)),
    (2, 3, (-4, -2), (0, 2)),
    (2, 4, (-5, -3), (0, 2)),
    (3, 2, (-3, -1), (0, 2)),
)


def float_system_exercise(seed: int) -> Exercise:
    """Resolution, range, size and rounding of F(B, t, alpha, beta)."""
    rng = np.random.default_rng(seed)
    base, t, (a_lo, a_hi), (b_lo, b_hi) = _SYSTEMS[seed % len(_SYSTEMS)]
    system = nf.FloatSystem(
        base, t, int(rng.integers(a_lo, a_hi + 1)), int(rng.integers(b_lo, b_hi + 1))
    )
    while True:
        q = int(rng.choice((7, 11, 13)))
        x = Fraction(int(rng.integers(1, 40 * q)), q)
        # x not an integer: then x / B^E keeps the factor q (coprime to B) in
        # its denominator and is never halfway between two integers (no tie)
        if x.denominator > 1 and system.smallest < x < system.largest:
            break
    rd = system.round(x)
    b = Fraction(base)
    e = _floor_log(x, base) - (t - 1)  # of x itself, not of rd(x)
    M = x / b**e
    k_rounded = nf.round_integer(M)
    if k_rounded == base**t:  # rounding carries into the next exponent
        rounding = (
            f"M rounds up to {base}^{t} = {base}^{t - 1} · {base}, one digit too "
            f"many: rd(x) = {base}^{t - 1} · {base}^{_pr(e + 1)} = {_show(rd)}."
        )
    else:
        rounding = (
            f"round M to {k_rounded}, so rd(x) = {k_rounded} · {base}^{_pr(e)} = "
        )
        rounding += f"{_show(rd)}."
    return Exercise(
        kind="float_system",
        title="A floating point system F(B, t, α, β)",
        data={"system": system, "x": x},
        question=f"The system stores $x = M \\cdot {base}^E$ with an integer "
        f"mantissa ${base}^{{{t - 1}}} \\le |M| < {base}^{{{t}}}$ (t = {t} digits "
        f"in base {base}) and exponents ${system.e_min} \\le E \\le "
        f"{system.e_max}$. Give its resolution (the largest relative distance "
        "between neighbours), its smallest positive and its largest number, "
        f"the number of positive numbers, and rd(x) for $x = {_show(x)}$ "
        "(round to nearest).",
        fields=(
            Field(
                "rho",
                "resolution",
                system.resolution,
                mistakes=(
                    (
                        system.resolution / 2,
                        "That is the bound for rounding to nearest, half the "
                        "resolution.",
                    ),
                ),
            ),
            Field(
                "sigma",
                "smallest positive",
                system.smallest,
                mistakes=(
                    (
                        b**system.e_min,
                        f"M = 1 is not normalised: the smallest mantissa is "
                        f"{base}^{t - 1}.",
                    ),
                ),
            ),
            Field(
                "lam",
                "largest",
                system.largest,
                mistakes=(
                    (
                        b**t * b**system.e_max,
                        f"M < {base}^{t}: the largest mantissa is {base}^{t} − 1.",
                    ),
                ),
            ),
            Field("count", "number of positive numbers", Fraction(system.count)),
            Field("rd", "rd(x)", rd),
        ),
        steps=(
            f"Resolution: from M to M + 1 the relative step is 1/M, largest for "
            f"M = {base}^{t - 1}: {base}^(1−{t}) = {_show(system.resolution)}.",
            f"Smallest: {base}^{t - 1} · {base}^{system.e_min} = "
            f"{_show(system.smallest)}; largest: ({base}^{t} − 1) · "
            f"{base}^{system.e_max} = {_show(system.largest)}.",
            f"Count: {base**t - base ** (t - 1)} mantissas times "
            f"{system.e_max - system.e_min + 1} exponents = {system.count}.",
            f"x = {_show(x)} ≈ {float(x):.5f}: E = {e} puts M = x / {base}^{_pr(e)} "
            f"≈ {float(M):.4f} into [{base ** (t - 1)}, {base**t}); " + rounding,
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Arithmetic, condition and stability
# --------------------------------------------------------------------------


def associativity_exercise(seed: int) -> Exercise:
    """(a + b) + c and a + (b + c) in t-bit arithmetic give different results."""
    rng = np.random.default_rng(seed)
    t = int(rng.choice([3, 4]))
    system = nf.FloatSystem(2, t, -40, 40)

    def term(lo: int, hi: int) -> Fraction:
        mantissa = int(rng.integers(2 ** (t - 1), 2**t))
        return (
            int(rng.choice([-1, 1]))
            * mantissa
            * Fraction(2) ** int(rng.integers(lo, hi + 1))
        )

    while True:
        a, b, c = term(0, 3), term(-4, -1), term(-4, -1)
        exact = a + b + c
        ab = system.round(a + b)
        left = system.round(ab + c)
        bc = system.round(b + c)
        right = system.round(a + bc)
        course = {a, b, c} == {-8, 11, Fraction(3, 4)}
        if left != right and exact != 0 and not course:
            break
    err_left, err_right = abs(left - exact), abs(right - exact)
    errors = (
        f"Exact: {_show(exact)}; errors {_show(err_left)} for (a + b) + c and "
        f"{_show(err_right)} for a + (b + c). "
    )
    if err_right < err_left:
        verdict = (
            "Here adding the small numbers first is closer: b + c is rounded at "
            "their own fine spacing, while adding them to the large a one at a "
            "time rounds twice at the coarse spacing of a."
        )
    elif err_left < err_right:
        verdict = (
            "Here the large-first order happens to be closer. A single rounding "
            "can go either way; adding the small numbers first only improves the "
            "error bound, not every instance."
        )
    else:
        verdict = (
            "Both orders are equally far from the exact sum, on opposite sides: "
            "the order changes the result, not necessarily its accuracy."
        )
    return Exercise(
        kind="associativity",
        title="Order matters: floating point addition",
        data={"abc": (a, b, c), "t": t},
        question=f"Binary floating point numbers with t = {t} significant bits "
        "(exponent range unlimited) round every result to nearest, ties to even. "
        f"With $a = {_show(a)}$, $b = {_show(b)}$, $c = {_show(c)}$, compute "
        "$(a + b) + c$ and $a + (b + c)$, rounding after each addition.",
        fields=(
            Field(
                "left",
                "(a + b) + c",
                left,
                mistakes=((exact, "Round after every addition, not only at the end."),),
            ),
            Field(
                "right",
                "a + (b + c)",
                right,
                mistakes=((exact, "Round after every addition, not only at the end."),),
            ),
        ),
        steps=(
            f"All three inputs already have at most {t} significant bits.",
            f"a + b = {_show(a + b)} = {nf.expansion(a + b)}₂ rounds to "
            f"{_show(ab)}; adding c gives {_show(ab + c)}, rounded {_show(left)}.",
            f"b + c = {_show(b + c)} rounds to {_show(bc)}; a + that = "
            f"{_show(a + bc)}, rounded {_show(right)}.",
            errors + verdict,
        ),
        seed=seed,
    )


def _sum_minus(x, ops):
    return 1 / x - 1 / (x + 1)


def _square_difference(x, ops):
    return (x + 1) ** 2 - x**2


def _square_minus_one(x, ops):
    return x**2 - 1


def _product_form(x, ops):
    return (x - 1) * (x + 1)


def _ratio(x, ops):
    return x / (x + 1)


def _reciprocal_minus_one(x, ops):
    return 1 / (1 - x) - 1


_EPSILON_CASES = (
    (r"\frac{1}{x} - \frac{1}{x + 1}", _sum_minus),
    (r"(x + 1)^2 - x^2", _square_difference),
    (r"x^2 - 1", _square_minus_one),
    (r"(x - 1)(x + 1)", _product_form),
    (r"\frac{x}{x + 1}", _ratio),
    (r"\frac{1}{1 - x} - 1", _reciprocal_minus_one),
)


def epsilon_exercise(seed: int) -> Exercise:
    """First-order error factors of an algorithm (epsilon calculus)."""
    rng = np.random.default_rng(seed)
    tex, algorithm = _EPSILON_CASES[seed % len(_EPSILON_CASES)]
    while True:
        x = Fraction(int(rng.integers(1, 13)), int(rng.choice([1, 2, 3])))
        try:
            a = ea.epsilon_analysis(algorithm, x)
        except (ValueError, ZeroDivisionError):
            continue
        numbers = (*a.factors, a.condition)
        if all(v.denominator <= 1000 and abs(v) < 1000 for v in numbers):
            break
    steps_text = ", ".join(f"${s}$" for s in a.steps)
    unsigned = tuple(abs(c) for c in a.factors)
    return Exercise(
        kind="epsilon_calculus",
        title="Epsilon calculus",
        data={"algorithm": algorithm, "x": x},
        question=f"The algorithm computes $f(x) = {tex}$ in the order "
        f"{steps_text}; each step returns its exact result times "
        r"$(1 + \varepsilon_i)$, and the input is $x(1 + \varepsilon_0)$. To "
        r"first order the result is "
        r"$f(x)(1 + c_0\varepsilon_0 + c_1\varepsilon_1 + \dots)$. "
        f"At $x = {_show(x)}$, give the factors "
        r"$c_1, c_2, \dots$ (in step order) and the condition number "
        r"$\kappa = |c_0|$.",
        fields=(
            Field(
                "factors",
                "c₁, c₂, …",
                a.factors,
                "vector",
                mistakes=(
                    (
                        unsigned,
                        "Keep the signs: an error of a subtracted (or divided by) "
                        "value enters with a minus.",
                    ),
                ),
            ),
            Field("kappa", "κ = |c₀|", a.condition),
        ),
        steps=(
            "Rules (products of ε dropped): a·b → r_a + r_b + ε; a/b → r_a − r_b "
            "+ ε; a ± b → (a r_a ± b r_b)/(a ± b) + ε; a^k → k r_a + ε.",
            *(f"{s}: value {_show(v)}" for s, v in zip(a.steps, a.values, strict=True)),
            "Collecting the factors of ε_1, ε_2, …: "
            f"({', '.join(_show(c) for c in a.factors)}).",
            f"The factor of ε_0 is x f'(x)/f(x) = {_show(a.input_factor)}, the "
            f"condition number κ = {_show(a.condition)}, the same for every "
            f"algorithm. The algorithm adds up to {_show(a.amplification)} u.",
        ),
        seed=seed,
    )


def intersection_exercise(seed: int) -> Exercise:
    """Intersection of two lines and its condition with respect to a slope."""
    rng = np.random.default_rng(seed)
    slopes = [Fraction(n, d) for n in range(-6, 7) for d in (1, 2, 4) if n]
    while True:
        a, c = _pick_two(rng, slopes)
        b, d = int(rng.integers(-5, 6)), int(rng.integers(-5, 6))
        if b != d and a != c:
            break
    x, _ = ea.line_intersection(a, Fraction(b), c, Fraction(d))
    kappa = ea.intersection_slope_condition(a, c)
    return Exercise(
        kind="intersection_condition",
        title="Condition of an intersection point",
        data={"abcd": (a, b, c, d)},
        question=f"The lines $y = {_tex_line(a, b)}$ and $y = {_tex_line(c, d)}$ "
        r"meet at $\bar x$. Compute $\bar x$ and the relative condition "
        r"$\kappa = |a\,\bar x'(a) / \bar x|$ of $\bar x$ with respect to the "
        f"first slope $a = {_show(a)}$.",
        fields=(
            Field("x", "x̄", x),
            Field(
                "kappa",
                "κ",
                kappa,
                mistakes=(
                    (
                        abs(c / (a - c)),
                        "That is the condition with respect to the other slope.",
                    ),
                ),
            ),
        ),
        steps=(
            f"a x + b = c x + d gives x̄ = (d − b)/(a − c) = {_pr(d - b)} / "
            f"{_pr(a - c)} = {_show(x)}.",
            "x̄'(a) = −(d − b)/(a − c)² = −x̄/(a − c), so κ = |a/(a − c)| = "
            f"|{_pr(a)} / {_pr(a - c)}| = {_show(kappa)}.",
            "κ grows without bound as the lines become parallel (a → c): a tiny "
            "turn of one line moves the intersection far.",
        ),
        seed=seed,
    )


def _tex_line(slope: Fraction, intercept: int) -> str:
    """'\\tfrac{1}{2}x - 3' for y = slope x + intercept, in TeX."""
    sign = "-" if slope < 0 else ""
    m = abs(slope)
    if m.denominator == 1:
        coef = "" if m == 1 else str(m.numerator)
    else:
        coef = rf"\tfrac{{{m.numerator}}}{{{m.denominator}}}"
    text = f"{sign}{coef}x"
    if intercept:
        text += f" {'+' if intercept > 0 else '-'} {abs(intercept)}"
    return text


def _pick_two(rng: np.random.Generator, options: list) -> tuple:
    i, j = rng.choice(len(options), size=2, replace=False)
    return options[int(i)], options[int(j)]


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    1: {
        "number bases": number_bases,
        "IEEE 754 single: encode": ieee_encode,
        "IEEE 754 single: encode with rounding": ieee_round,
        "IEEE 754 single: decode": ieee_decode,
        "IEEE 754 single: special values": ieee_special,
        "an 8-bit format": small_format,
        "fixed point": fixed_point_exercise,
        "floating point system F(B, t, α, β)": float_system_exercise,
        "toy number system": toy_system,
        "round to t bits": round_to_t_bits,
        "rounding modes": rounding_mode_exercise,
        "order of additions": associativity_exercise,
        "condition number": condition_number,
        "condition of an intersection": intersection_exercise,
        "epsilon calculus": epsilon_exercise,
    },
}
