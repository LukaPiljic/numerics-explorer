"""Further practice generators of chapter 3 (see the package docstring).

Hand calculations around quadrature: weights by undetermined coefficients
(also of the two-point Gauss rule), the degree and the error constant of a
rule that is simply handed over, the simple rules side by side on one cubic,
composite rules with their remainder, three rows of the Romberg tableau,
Archimedes' hierarchical levels, one combined rule for the readings of a
logger that changes its sampling interval, an endpoint with a removable
singularity, and telling rules apart by their error tables.

The numbers are drawn so every answer is a small exact fraction. Where the
package has a routine for the task, the answer is its result (converted with
_frac) and the worked steps are recomputed in exact Fraction arithmetic; the
tests check that both agree.
"""

from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import Exercise, Field, _frac, _near, _pick, _shift, _show
from numprog.exercises.foundations import _poly_tex, _published, _published_poly
from numprog.part1.ch03_quadrature import quadrature as qd

F = Fraction

# --------------------------------------------------------------------------
# exact helpers
# --------------------------------------------------------------------------


def _ftex(x) -> str:
    """A Fraction in LaTeX: 3, -3, \\frac{3}{4}, -\\frac{3}{4}."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return f"{sign}\\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def _ptex(x) -> str:
    """_ftex in parentheses when negative (after a plus or minus sign)."""
    text = _ftex(x)
    return f"({text})" if F(x) < 0 else text


def _ev(c, x) -> Fraction:
    """p(x) for p = sum c_k x^k, exactly."""
    x = F(x)
    return sum((F(ck) * x**k for k, ck in enumerate(c)), F(0))


def _integral(c, a, b) -> Fraction:
    a, b = F(a), F(b)
    return sum(
        (F(ck) * (b ** (k + 1) - a ** (k + 1)) / (k + 1) for k, ck in enumerate(c)),
        F(0),
    )


def _deriv(c) -> list[Fraction]:
    return [F(k) * F(c[k]) for k in range(1, len(c))] or [F(0)]


def _fn(c) -> Callable:
    """The polynomial as a vectorised float function for the package rules."""
    coeffs = [float(ck) for ck in c]

    def f(t):
        t = np.asarray(t, dtype=float)
        return sum(ck * t**k for k, ck in enumerate(coeffs))

    return f


def _draw_poly(rng: np.random.Generator, degree: int, lo: int = -2, hi: int = 2):
    """Integer coefficients in [lo, hi], leading one nonzero, at least two terms."""
    while True:
        c = [int(v) for v in rng.integers(lo, hi + 1, size=degree + 1)]
        if c[-1] == 0:
            c[-1] = int(_pick(rng, [-1, 1]))
        if sum(1 for v in c if v) >= 2:
            return c


def _list(values) -> str:
    return ", ".join(_show(F(v)) for v in values)


def _solve(A: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Gaussian elimination in exact arithmetic (small, nonsingular A)."""
    n = len(rhs)
    M = [[F(v) for v in row] + [F(r)] for row, r in zip(A, rhs, strict=True)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col] / M[col][col]
                M[r] = [x - factor * y for x, y in zip(M[r], M[col], strict=True)]
    return [M[i][n] / M[i][i] for i in range(n)]


# --------------------------------------------------------------------------
# deriving rules: undetermined coefficients
# --------------------------------------------------------------------------


def undetermined_coefficients(seed: int) -> Exercise:
    """Weights of an interpolatory rule from the moment equations, and its degree."""
    rng = np.random.default_rng(seed)
    while True:
        H = F(_pick(rng, [1, 2, 3, 4]))
        m = int(_pick(rng, [2, 3]))
        grid = int(_pick(rng, [2, 3, 4]))
        ks = sorted(int(k) for k in rng.choice(grid + 1, size=m, replace=False))
        nodes = [H * k / grid for k in ks]
        if _published("nodes", [H, *nodes]):
            continue
        moments = [H ** (k + 1) / (k + 1) for k in range(m)]
        A = [[x**k for x in nodes] for k in range(m)]
        w = _solve(A, moments)
        if all(v != 0 for v in w):  # a zero weight would drop its node
            break
    degree = m - 1
    while degree < m + 1:
        k = degree + 1
        if sum(wi * x**k for wi, x in zip(w, nodes, strict=True)) != H ** (k + 1) / (
            k + 1
        ):
            break
        degree += 1
    library = qd.interpolatory_weights([float(x) for x in nodes], 0.0, float(H))
    weights = tuple(_frac(v) for v in library)
    unit = _solve(A, [F(1, k + 1) for k in range(m)])  # moments of [0, 1]
    names = ", ".join(f"g_{i}" for i in range(m))
    eqs = []
    for k in range(m):
        terms = [
            (f"{_ftex(x**k)}\\,g_{i}" if x**k != 1 else f"g_{i}")
            for i, x in enumerate(nodes)
            if x**k != 0
        ]
        eqs.append(f"$k = {k}$: $" + " + ".join(terms) + f" = {_ftex(moments[k])}$.")
    check = degree + 1
    q_check = sum(wi * x**check for wi, x in zip(w, nodes, strict=True))
    if degree > m - 1:
        # x^m = omega + (degree < m) with the node polynomial omega, which
        # the rule maps to 0: E(x^m) is the integral of omega
        omega = [F(1)]
        for x in nodes:
            omega = [F(0), *omega]
            for k in range(len(omega) - 1):
                omega[k] -= x * omega[k + 1]
        assert _integral(omega, 0, H) == 0 and degree == m
        symmetric = all(H - x in nodes for x in nodes)
        # m = 3: symmetric nodes; m = 2: the Radau nodes (0, 2H/3), (H/3, H)
        assert (m == 3 and symmetric) or (m == 2 and (0 in nodes or H in nodes))
        why = (
            "the nodes lie symmetrically about the midpoint, so $\\omega$ is "
            "odd about it"
            if symmetric
            else "as in a Radau rule, which fixes one end point and places the "
            "other node to make this integral vanish"
        )
        extra = (
            f"The rule also integrates $x^{{{m}}}$ exactly. Write "
            f"$x^{{{m}}} = \\omega(x) + q(x)$ with $\\omega(x) = \\prod_i (x - x_i)$ "
            f"and $q$ of degree below {m}: the rule is exact for $q$, it gives 0 "
            "for $\\omega$, which vanishes at every node, and "
            f"$\\int_0^{{{_show(H)}}} \\omega(x)\\,dx = 0$ ({why}). It does not "
            f"integrate $x^{{{check}}}$ exactly: "
            f"$Q = {_ftex(q_check)} \\neq {_ftex(H ** (check + 1) / (check + 1))}$."
        )
    else:
        extra = (
            f"Test $x^{{{check}}}$: $Q = {_ftex(q_check)} \\neq "
            f"{_ftex(H ** (check + 1) / (check + 1))}$, so the degree is {degree}."
        )
    deg_hint = (
        "The moment equations only enforce degree m − 1; test the next power too."
        if degree > m - 1
        else "Check the next power: one more equation would be needed for it."
    )
    return Exercise(
        kind="undetermined_coefficients",
        title="Weights by undetermined coefficients",
        data={"H": H, "nodes": tuple(nodes), "exact": tuple(w), "degree": degree},
        question=f"A rule $\\int_0^{{{_show(H)}}} f(x)\\,dx \\approx "
        f"\\sum_i g_i\\,f(x_i)$ uses the {m} nodes ${_list(nodes)}$. Find the "
        f"weights ${names}$ from the condition that the rule integrates "
        f"${'1, x' if m == 2 else '1, x, x^2'}$ exactly, and give the rule's degree of "
        "exactness.",
        fields=(
            Field(
                "g",
                f"weights ${names}$",
                weights,
                "vector",
                mistakes=(
                    (
                        tuple(unit),
                        f"The right-hand sides are the moments of [0, {_show(H)}]: "
                        f"∫ x^k dx = {_show(H)}^(k+1)/(k+1), not 1/(k+1).",
                    ),
                    (
                        tuple(H / m for _ in range(m)),
                        "Equal weights only satisfy the first equation; solve the "
                        "whole system.",
                    ),
                ),
            ),
            Field(
                "degree",
                "degree of exactness",
                F(degree),
                mistakes=(
                    (F(m - 1) if degree != m - 1 else F(m), deg_hint),
                    (
                        F(2 * m - 1),
                        "2m − 1 needs free nodes (Gauss); here they are fixed.",
                    ),
                ),
            ),
        ),
        steps=(
            "The rule must be exact for $x^k$, $k = 0, \\dots, "
            f"{m - 1}$: $\\sum_i g_i x_i^k = \\int_0^{{{_show(H)}}} x^k\\,dx = "
            f"\\frac{{{_show(H)}^{{k+1}}}}{{k+1}}$.",
            *eqs,
            f"Solving gives $({names}) = ({', '.join(_ftex(v) for v in w)})$; "
            f"they add up to the length {_show(H)}.",
            extra,
        ),
        seed=seed,
    )


def gauss_from_moments(seed: int) -> Exercise:
    """Two-point Gauss rule on [-c, c] from the moment equations, then compared."""
    rng = np.random.default_rng(seed)
    while True:
        c = int(_pick(rng, [1, 2, 3]))
        p = _draw_poly(rng, 3)
        # c_2 = 0 would make the trapezoid rule exact as well
        if p[2] != 0 and not _published_poly(p, -c, c):
            break
    C = F(c)
    t2 = C**2 / 3  # node^2
    w = C
    gauss = _frac(qd.gauss_quad(_fn(p), -float(c), float(c), 2))
    trap = _frac(qd.trapezoid(_fn(p), -float(c), float(c)))
    exact = _integral(p, -C, C)
    even = F(p[0]) + F(p[2]) * t2
    return Exercise(
        kind="gauss_from_moments",
        title="The two-point Gauss rule from its moment equations",
        data={"c": c, "p": tuple(p)},
        question=f"Find the rule $\\int_{{-{c}}}^{{{c}}} f(x)\\,dx \\approx "
        "w\\,f(-t) + w\\,f(t)$ (symmetric nodes and weights) that integrates "
        "$1, x, x^2, x^3$ exactly: give $w$ and $t^2$. Then apply it and the "
        f"simple trapezoid rule to $f(x) = {_poly_tex(p)}$ and compute the "
        "exact integral.",
        fields=(
            Field(
                "w",
                "$w$",
                w,
                mistakes=((F(1), f"The weights add up to the length 2·{c}."),),
            ),
            Field(
                "t2",
                "$t^2$",
                t2,
                mistakes=(
                    (F(1, 3), f"The second moment of [−{c}, {c}] is 2·{c}³/3."),
                    (C / 3, "Divide 2c³/3 by 2w = 2c: t² = c²/3."),
                ),
            ),
            Field(
                "Q",
                "Gauss value",
                gauss,
                mistakes=((gauss / C, "Multiply the sum f(−t) + f(t) by w."),),
            ),
            Field(
                "T",
                "trapezoid value",
                trap,
                mistakes=((trap / C, "The trapezoid rule has weights (b − a)/2."),),
            ),
            Field("I", "exact integral", exact),
        ),
        steps=(
            f"Odd powers $x, x^3$ integrate to 0 on $[-{c}, {c}]$ and the rule "
            "gives 0 for them by symmetry.",
            f"$x^0$: $2w = {2 * c}$, so $w = {c}$.",
            f"$x^2$: $2w\\,t^2 = \\frac{{2 \\cdot {c}^3}}{{3}}$, so "
            f"$t^2 = {_ftex(t2)}$.",
            f"Gauss: the odd terms cancel, so $Q = 2w\\,(c_0 + c_2 t^2)$ with "
            f"$c_0 = {p[0]}$, $c_2 = {p[2]}$: $Q = {_ftex(2 * w * even)}$, the "
            "exact integral of this cubic.",
            f"Trapezoid: ${c}\\,(f(-{c}) + f({c})) = {_ftex(trap)}$, off by "
            f"${_ftex(trap - exact)}$ with the same two evaluations of $f$.",
        ),
        seed=seed,
    )


def _terms(weights, nodes) -> str:
    """w_0 f(x_0) + w_1 f(x_1) + ... in LaTeX, signs folded in."""
    out = ""
    for w, x in zip(weights, nodes, strict=True):
        coef = "" if abs(w) == 1 else _ftex(abs(w)) + "\\,"
        sign = ("-" if w < 0 else "") if not out else (" - " if w < 0 else " + ")
        out += f"{sign}{coef}f({_ftex(x)})"
    return out


def _draw_rule(rng: np.random.Generator, degree: int):
    """A rule on [0, H] with rational nodes and weights and the given degree.

    Degree 1: two nodes with their interpolatory weights, or three nodes
    whose middle weight is chosen freely. Degree 2: three interpolatory
    nodes. Degree 3: the same with nodes symmetric about the midpoint. The
    trapezoid rule and Simpson's rule are not used.
    """
    while True:
        H = F(_pick(rng, [1, 2, 3, 4]))
        grid = int(_pick(rng, [3, 4, 5, 6]))
        if degree == 3:
            k = int(rng.integers(1, (grid + 1) // 2))
            nodes = [H * k / grid, H / 2, H * (grid - k) / grid]
        else:
            m = int(_pick(rng, [2, 3])) if degree == 1 else 3
            ks = sorted(int(k) for k in rng.choice(grid + 1, size=m, replace=False))
            nodes = [H * k / grid for k in ks]
        if nodes == [0, H]:
            continue
        m = len(nodes)
        moments = [H ** (k + 1) / (k + 1) for k in range(m)]
        if degree == 1 and m == 3:
            mid = H * int(_pick(rng, [-1, 1, 2, 3, 4, 5])) / 6
            ends = _solve(
                [[F(1), F(1)], [nodes[0], nodes[2]]],
                [moments[0] - mid, moments[1] - mid * nodes[1]],
            )
            w = [ends[0], mid, ends[1]]
        else:
            w = _solve([[x**k for x in nodes] for k in range(m)], moments)
        if any(v == 0 or v.denominator > 24 or abs(v) > 6 for v in w):
            continue
        found = qd.degree_of_exactness(
            [float(x) for x in nodes], [float(v) for v in w], 0.0, float(H)
        )
        if found == degree:
            return H, nodes, w


def rule_error_constant(seed: int) -> Exercise:
    """A finished rule: its degree d, its error for x^(d+1), and what follows."""
    rng = np.random.default_rng(seed)
    d = int(_pick(rng, [1, 1, 2, 2, 3]))
    while True:
        H, nodes, w = _draw_rule(rng, d)
        lead = F(int(_pick(rng, [-6, -5, -4, -3, -2, 2, 3, 4, 5, 6])))
        integrals = [H ** (k + 1) / (k + 1) for k in range(d + 2)]
        sums = [
            sum((wi * x**k for wi, x in zip(w, nodes, strict=True)), F(0))
            for k in range(d + 2)
        ]
        const = integrals[-1] - sums[-1]
        err = lead * const
        halves = err / 2 ** (d + 1)
        if all(v.denominator <= 1000 for v in (const, err, halves)):
            break
    m = len(nodes)
    h = _show(H)
    rows = "; ".join(
        f"$x^{{{k}}}$: ${_ftex(integrals[k])}$ and ${_ftex(sums[k])}$"
        if k > 1
        else f"${'x' if k else '1'}$: ${_ftex(integrals[k])}$ and ${_ftex(sums[k])}$"
        for k in range(d + 2)
    )
    return Exercise(
        kind="rule_error_constant",
        title="Degree and error of a given rule",
        data={"H": H, "nodes": tuple(nodes), "weights": tuple(w), "lead": lead},
        question=f"You find the rule $Q(f) = {_terms(w, nodes)}$ for "
        f"$\\int_0^{{{h}}} f(x)\\,dx$ in an old program, without a comment. "
        f"Let $E(f) = \\int_0^{{{h}}} f(x)\\,dx - Q(f)$ be its error. Find its "
        "degree of exactness $d$ and the error $E(x^{d+1})$ of the first power it "
        f"misses. Then let $p(x) = {_ftex(lead)}\\,x^{{d+1}} + q(x)$, where all you "
        "know about the polynomial $q$ is that its degree is at most $d$. Give "
        f"$E(p)$, and the error that remains for $p$ when $[0, {h}]$ is cut into "
        "two halves and the rule, scaled to the half length, is used on each.",
        fields=(
            Field(
                "degree",
                "degree of exactness $d$",
                F(d),
                mistakes=(
                    (F(d + 1), "That is the first power the rule misses; d is below."),
                    (
                        F(m - 1),
                        "The number of nodes alone does not fix the degree: test "
                        "the powers one by one.",
                    ),
                    (
                        F(2 * m - 1),
                        "2m − 1 is the degree of the Gauss rule; test the powers.",
                    ),
                ),
            ),
            Field(
                "const",
                "$E(x^{d+1})$",
                const,
                mistakes=((-const, "E is the integral minus the rule."),),
            ),
            Field(
                "err",
                "$E(p)$ on the whole interval",
                err,
                mistakes=(
                    (const, "E is linear: the leading coefficient multiplies it."),
                    (-err, "E is the integral minus the rule."),
                ),
            ),
            Field(
                "halves",
                "error for $p$ with two halves",
                halves,
                mistakes=(
                    (halves / 2, "That is the error of one half; there are two."),
                    (
                        err / 2,
                        "Each half has error E(p) / 2^(d+2): the length enters "
                        "with the power d + 2.",
                    ),
                ),
            ),
        ),
        steps=(
            f"Integral over $[0, {h}]$ and rule, power by power: {rows}. The last "
            f"pair is the first one that differs, so $d = {d}$.",
            f"$E(x^{{{d + 1}}}) = {_ftex(integrals[-1])} - {_ptex(sums[-1])} = "
            f"{_ftex(const)}$.",
            f"$E$ is linear and $E(q) = 0$, whatever $q$ is: $E(p) = "
            f"{_ftex(lead)} \\cdot {_ptex(const)} = {_ftex(err)}$.",
            f"On a half, $x = \\mathrm{{const}} + \\frac{{t}}{{2}}$ with $t$ in "
            f"$[0, {h}]$: the leading coefficient shrinks by $2^{{{d + 1}}}$, the "
            f"length $dx$ by another 2, and the lower powers do not matter. Each "
            f"half has the error $E(p) / 2^{{{d + 2}}}$, both together "
            f"$E(p) / 2^{{{d + 1}}} = {_ftex(halves)}$.",
            f"So the composite rule has order {d + 1}: halving the step divides "
            f"its error by about {2 ** (d + 1)}.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# the simple and composite rules
# --------------------------------------------------------------------------


def simple_rules_on_a_cubic(seed: int) -> Exercise:
    """Midpoint, trapezoid, trapezoid sum and Simpson on one cubic, vs. exact."""
    rng = np.random.default_rng(seed)
    while True:
        H = int(_pick(rng, [1, 2]))
        a = int(_pick(rng, [-1, 0, 1])) if H == 2 else int(_pick(rng, [-1, 0]))
        p = _draw_poly(rng, 3)
        if _published_poly(p, a, a + H):
            continue
        f2m = _ev(_deriv(_deriv(p)), F(2 * a + H, 2))
        if f2m != 0:  # f''(m) = 0: all three rules would be exact
            break
    b = a + H
    f = _fn(p)
    M = _frac(qd.midpoint(f, a, b))
    T = _frac(qd.trapezoid(f, a, b))
    T2 = _frac(qd.composite_trapezoid(f, a, b, 2))
    S = _frac(qd.simpson(f, a, b))
    exact = _integral(p, a, b)
    mid = F(a + b, 2)
    fa, fm, fb = _ev(p, a), _ev(p, mid), _ev(p, b)
    # Taylor about m: for a cubic these error formulas hold exactly
    assert exact - M == H**3 * f2m / 24 and exact - T == -(H**3) * f2m / 12
    assert exact - T2 == -(H**3) * f2m / 48
    return Exercise(
        kind="simple_rules_on_a_cubic",
        title="The simple rules on one cubic",
        data={"p": tuple(p), "a": a, "b": b},
        question=f"For $f(x) = {_poly_tex(p)}$ on $[{a}, {b}]$ compute the "
        "midpoint rule, the trapezoid rule, the trapezoid sum with two "
        "subintervals, Simpson's rule (Kepler's barrel rule) and the exact "
        "integral.",
        fields=(
            Field(
                "M",
                "midpoint",
                M,
                mistakes=((fm, f"Multiply f(m) by the width {H}."),),
            ),
            Field("T", "trapezoid", T, mistakes=((fa + fb, "The weights are H/2."),)),
            Field(
                "T2",
                "trapezoid sum, n = 2",
                T2,
                mistakes=(
                    (
                        F(H, 2) * (fa + fm + fb),
                        "The end points get h/2, the midpoint h.",
                    ),
                ),
            ),
            Field(
                "S",
                "Simpson",
                S,
                mistakes=(
                    (F(H, 3) * (fa + 4 * fm + fb), "Simpson uses H/6, not H/3."),
                ),
            ),
            Field("I", "exact integral", exact),
        ),
        steps=(
            f"Values: $f({a}) = {_ftex(fa)}$, $f({_ftex(mid)}) = {_ftex(fm)}$, "
            f"$f({b}) = {_ftex(fb)}$; $H = {H}$.",
            f"Midpoint $H f(m) = {_ftex(M)}$; trapezoid "
            f"$\\frac{{H}}{{2}}(f(a) + f(b)) = {_ftex(T)}$; trapezoid sum "
            f"$\\frac{{H}}{{4}}(f(a) + 2f(m) + f(b)) = {_ftex(T2)}$.",
            f"Simpson $\\frac{{H}}{{6}}(f(a) + 4f(m) + f(b)) = {_ftex(S)} = I$: "
            "exact for cubics. It is also $(2M + T)/3$.",
            f"Errors $I - Q$: midpoint ${_ftex(exact - M)}$, trapezoid "
            f"${_ftex(exact - T)}$, trapezoid sum ${_ftex(exact - T2)}$. For a "
            "cubic these are exactly $\\frac{H^3}{24} f''(m)$, "
            "$-\\frac{H^3}{12} f''(m)$ and $-\\frac{H^3}{48} f''(m)$, here with "
            f"$f''(m) = {_ftex(f2m)}$: one evaluation of the midpoint rule beats "
            "the two of the trapezoid rule, with half the error and the opposite "
            "sign.",
        ),
        seed=seed,
    )


def composite_remainder(seed: int) -> Exercise:
    """A trapezoid or Simpson sum, the exact integral and the remainder term."""
    rng = np.random.default_rng(seed)
    variant = int(rng.integers(0, 3))
    while True:
        if variant == 0:  # trapezoid sum on a quadratic: the formula is exact
            p = _draw_poly(rng, 2)
            n = int(_pick(rng, [4, 8]))
        elif variant == 1:  # trapezoid sum on a cubic: a bound
            p = _draw_poly(rng, 3)
            n = int(_pick(rng, [4, 8]))
        else:  # Simpson sum on a quartic: the formula is exact
            p = _draw_poly(rng, 4)
            n = int(_pick(rng, [2, 4]))
        h = F(_pick(rng, [1, 2]), 2) if n == 8 or variant == 2 else F(1)
        a = F(int(_pick(rng, [-2, -1, 0])))
        b = a + n * h
        if not _published_poly(p, a, b):
            break
    f = _fn(p)
    simpson = variant == 2
    rule = qd.composite_simpson if simpson else qd.composite_trapezoid
    Q = _frac(rule(f, float(a), float(b), n))
    exact = _integral(p, a, b)
    L = b - a
    xs = [a + i * h for i in range(n + 1)]
    name = "Simpson sum" if simpson else "trapezoid sum"
    if variant == 1:
        d2 = _deriv(_deriv(p))  # linear: its maximum modulus sits at an end
        m2 = max(abs(_ev(d2, a)), abs(_ev(d2, b)))
        target = L * h**2 * m2 / 12
        third = Field(
            "B",
            "bound for $|I - Q|$",
            target,
            mistakes=(
                (L**3 * m2 / 12, "Use the step h, not the length H, in h²."),
                (L * h**2 * m2, "The trapezoid remainder carries 1/12."),
            ),
        )
        ask = (
            "and the bound $\\frac{(b-a)\\,h^2}{12}\\max|f''|$ for the error "
            "(the maximum over the interval)."
        )
        last = (
            f"$f''(x) = {_poly_tex(d2)}$ is linear, so $\\max|f''| = {_ftex(m2)}$ "
            f"at an end point. Bound: $\\frac{{{_ftex(L)} \\cdot {_ftex(h)}^2}}{{12}}"
            f" \\cdot {_ftex(m2)} = {_ftex(target)}$; indeed "
            f"$|I - Q| = {_ftex(abs(exact - Q))}$."
        )
    else:
        order, const = (4, 180) if simpson else (2, 12)
        dk = F(24) * F(p[4]) if simpson else F(2) * F(p[2])
        target = -L * h**order * dk / const
        sym = "f^{(4)}" if simpson else "f''"
        third = Field(
            "E",
            "error $I - Q$",
            target,
            mistakes=(
                (
                    -target,
                    "The error I − Q has the opposite sign of "
                    + ("f⁽⁴⁾." if simpson else "f''."),
                ),
                (
                    -(L ** (order + 1)) * dk / const,
                    "Use the step h, not the length H = b − a.",
                ),
            ),
        )
        ask = (
            f"and the error $I - Q$ from the remainder term "
            f"$-\\frac{{(b-a)\\,h^{order}}}{{{const}}}\\,{sym}(\\xi)$."
        )
        last = (
            f"${sym} = {_ftex(dk)}$ is constant, so the remainder is exact: "
            f"$I - Q = -\\frac{{{_ftex(L)} \\cdot {_ftex(h)}^{order}}}{{{const}}}"
            f" \\cdot ({_ftex(dk)}) = {_ftex(target)}$, which agrees with "
            f"${_ftex(exact)} - ({_ftex(Q)})$. (With the remainder written as "
            "$R = Q - I$ the sign flips.)"
        )
    values = [_ev(p, x) for x in xs]
    weights = "1, 4, 2, ..., 4, 1" if simpson else "1/2, 1, ..., 1, 1/2"
    factor = "h/3" if simpson else "h"
    return Exercise(
        kind="composite_remainder",
        title=f"The {name} and its remainder",
        data={"p": tuple(p), "a": a, "b": b, "n": n, "variant": variant},
        question=f"For $f(x) = {_poly_tex(p)}$ on $[{_ftex(a)}, {_ftex(b)}]$ "
        f"compute the {name} $Q$ with $n = {n}$ subintervals "
        f"($h = {_ftex(h)}$), the exact integral $I$, " + ask,
        fields=(
            Field(
                "Q",
                name,
                Q,
                mistakes=(
                    (
                        3 * Q / h if simpson else Q / h,
                        f"Multiply the weighted sum by {factor}.",
                    ),
                ),
            ),
            Field("I", "exact integral $I$", exact),
            third,
        ),
        steps=(
            f"Nodes ${_list(xs)}$ with values ${_list(values)}$.",
            f"{name.capitalize()}: {factor} times the sum with weights "
            f"{weights}: $Q = {_ftex(Q)}$. Exact: $I = {_ftex(exact)}$.",
            last,
        ),
        seed=seed,
    )


def romberg_tableau(seed: int) -> Exercise:
    """Three trapezoid sums and the full Romberg tableau up to R22."""
    rng = np.random.default_rng(seed)
    a = int(_pick(rng, [-2, -1]))
    degree = int(_pick(rng, [4, 5, 6])) if a == -2 else int(_pick(rng, [4, 5]))
    p = _draw_poly(rng, degree)
    b = a + 4
    R = qd.romberg(_fn(p), float(a), float(b), 3)
    T0, T1, T2 = (_frac(R[k, 0]) for k in range(3))
    R11, R21, R22 = _frac(R[1, 1]), _frac(R[2, 1]), _frac(R[2, 2])
    exact = _integral(p, a, b)
    fv = {x: _ev(p, x) for x in range(a, b + 1)}
    tail = (
        f"$R_{{22}}$ combines three trapezoid sums and is exact up to degree 5: "
        f"$I = {_ftex(exact)}$."
        if degree <= 5
        else f"$R_{{22}}$ is exact up to degree 5 only; here $I = {_ftex(exact)}$."
    )
    return Exercise(
        kind="romberg_tableau",
        title="The Romberg tableau",
        data={"p": tuple(p), "a": a, "b": b},
        question=f"For $\\int_{{{a}}}^{{{b}}} f(x)\\,dx$ with $f(x) = {_poly_tex(p)}$ "
        "compute the trapezoid sums $T_0, T_1, T_2$ with $h = 4, 2, 1$ and the "
        "extrapolated values $R_{11}, R_{21}, R_{22}$ of the Romberg tableau "
        "($R_{k0} = T_k$).",
        fields=(
            Field("T0", "$T_0$", T0),
            Field(
                "T1",
                "$T_1$",
                T1,
                mistakes=(
                    (T0 + 2 * fv[a + 2], "Halve the old sum: T₁ = T₀/2 + h₁ f(mid)."),
                ),
            ),
            Field(
                "T2",
                "$T_2$",
                T2,
                mistakes=((T1 + fv[a + 1] + fv[a + 3], "Halve the old sum first."),),
            ),
            Field(
                "R11",
                "$R_{11}$",
                R11,
                mistakes=(
                    (T1 + (T1 - T0) / 4, "Halving h divides h² by 4: divide by 3."),
                ),
            ),
            Field(
                "R21",
                "$R_{21}$",
                R21,
                mistakes=(
                    (T2 + (T2 - T1) / 4, "Halving h divides h² by 4: divide by 3."),
                ),
            ),
            Field(
                "R22",
                "$R_{22}$",
                R22,
                mistakes=(
                    (
                        R21 + (R21 - R11) / 3,
                        "The second column removes h⁴: divide by 4² − 1 = 15.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$T_0 = \\frac{{4}}{{2}}(f({a}) + f({b})) = {_ftex(T0)}$.",
            f"$T_1 = \\frac{{T_0}}{{2}} + 2 f({a + 2}) = {_ftex(T1)}$; "
            f"$T_2 = \\frac{{T_1}}{{2}} + 1 \\cdot (f({a + 1}) + f({a + 3})) = "
            f"{_ftex(T2)}$.",
            f"$R_{{11}} = T_1 + \\frac{{T_1 - T_0}}{{3}} = {_ftex(R11)}$, "
            f"$R_{{21}} = T_2 + \\frac{{T_2 - T_1}}{{3}} = {_ftex(R21)}$ (Simpson).",
            f"$R_{{22}} = R_{{21}} + \\frac{{R_{{21}} - R_{{11}}}}{{15}} = "
            f"{_ftex(R22)}$ (Boole). " + tail,
        ),
        seed=seed,
    )


def archimedes_levels(seed: int) -> Exercise:
    """Archimedes' hierarchical sum: start trapezoid and two levels of triangles."""
    rng = np.random.default_rng(seed)
    while True:
        L = int(_pick(rng, [2, 4]))
        a = int(_pick(rng, [-2, -1, 0]))
        p = _draw_poly(rng, int(_pick(rng, [2, 3])))
        b = a + L
        if not _published_poly(p, a, b):
            break
    res = qd.archimedes(_fn(p), float(a), float(b), 2)
    A0, A1, A2 = (_frac(v) for v in res.contributions)
    total = _frac(res.value)
    fa, fb = _ev(p, a), _ev(p, b)
    m = F(a + b, 2)
    fm = _ev(p, m)
    s1 = fm - (fa + fb) / 2
    q1, q3 = F(a) + F(L, 4), F(a) + F(3 * L, 4)
    s21 = _ev(p, q1) - (fa + fm) / 2
    s22 = _ev(p, q3) - (fm + fb) / 2
    height_hint = "The height is the surplus over the chord, not f(m)."
    half_hint = "A triangle's area is base · height / 2."
    if fm * F(L, 2) == 2 * A1:  # f(m) = f(a) + f(b): both slips give 2 A1
        both = f"Either slip gives this value here. {height_hint} {half_hint}"
        level1 = ((2 * A1, both),)
    else:
        level1 = ((fm * F(L, 2), height_hint), (2 * A1, half_hint))
    return Exercise(
        kind="archimedes_levels",
        title="Archimedes' hierarchical quadrature",
        data={"p": tuple(p), "a": a, "b": b},
        question=f"Integrate $f(x) = {_poly_tex(p)}$ over $[{a}, {b}]$ "
        "hierarchically. Level 0 is the trapezoid under the chord from "
        "$(a, f(a))$ to $(b, f(b))$. Each level halves the intervals and adds, "
        "at every new midpoint, a triangle whose height is the surplus "
        "$s = f(\\mathrm{mid}) - \\frac{f(\\mathrm{left}) + f(\\mathrm{right})}{2}$. "
        "Give the area of level 0, the contributions of levels 1 and 2, and "
        "the total.",
        fields=(
            Field("A0", "level 0 (trapezoid)", A0),
            Field("A1", "level 1", A1, mistakes=level1),
            Field("A2", "level 2", A2, mistakes=((2 * A2, half_hint),)),
            Field("total", "total", total),
        ),
        steps=(
            f"Level 0: $\\frac{{{L}}}{{2}}(f({a}) + f({b})) = {_ftex(A0)}$.",
            f"Level 1: surplus at ${_ftex(m)}$: $s = {_ftex(fm)} - "
            f"\\frac{{{_ftex(fa)} + {_ptex(fb)}}}{{2}} = {_ftex(s1)}$; the triangle "
            f"over the base {L} has area ${_ftex(s1)} \\cdot {L}/2 = {_ftex(A1)}$.",
            f"Level 2: surpluses ${_ftex(s21)}$ at ${_ftex(q1)}$ and ${_ftex(s22)}$ "
            f"at ${_ftex(q3)}$, base ${_ftex(F(L, 2))}$: "
            f"${_ftex(A2)}$ together.",
            f"Total ${_ftex(total)}$: the trapezoid sum with 4 subintervals, but "
            "every value was computed once and every level only adds. "
            + (
                "For a parabola each level adds exactly a quarter of the previous one."
                if len(p) == 3
                else "Refining further adds ever smaller levels."
            ),
        ),
        seed=seed,
    )


# lengths of the runs of equally wide intervals; a run has an even length
# (all of it is paired) or is a single interval, so the pairing is unique
_RUNS = (
    (2, 1, 2),
    (1, 2, 2),
    (2, 2, 1),
    (1, 4),
    (4, 1),
    (2, 4),
    (4, 2),
    (1, 4, 1),
    (2, 1, 2, 1),
    (1, 2, 1, 2),
)


def tabulated_data(seed: int) -> Exercise:
    """One combined rule for a logger that changes its sampling interval."""
    rng = np.random.default_rng(seed)
    runs = _pick(rng, _RUNS)
    pool = [F(int(k), 2) for k in rng.choice([1, 2, 3, 4], size=3, replace=False)]
    widths: list[Fraction] = []  # one per run, neighbours differ
    for _ in runs:
        widths.append(_pick(rng, [w for w in pool if not widths or w != widths[-1]]))
    ts = [F(int(_pick(rng, [0, 1, 2, 7, 8, 9])))]
    for length, width in zip(runs, widths, strict=True):
        ts += [ts[-1] + width * (k + 1) for k in range(length)]
    n = len(ts)
    steps = [ts[i + 1] - ts[i] for i in range(n - 1)]
    trap = [
        ((steps[i - 1] if i else F(0)) + (steps[i] if i < n - 1 else F(0))) / 2
        for i in range(n)
    ]
    # the weights of the combined rule (per piece: its local weights)
    weights, last_only = [F(0)] * n, [F(0)] * n
    pieces, blocks = [], []
    start = 0
    for length, width in zip(runs, widths, strict=True):
        stop = start + length
        if length == 1:
            local, rule = [width / 2] * 2, qd.trapezoid_data
        else:
            inner = [F(4 if k % 2 else 2) for k in range(1, length)]
            local = [width / 3 * c for c in (F(1), *inner, F(1))]
            rule = qd.simpson_data
        pieces.append((start, stop, rule, 1 if length == 1 else 2))
        for k, g in enumerate(local):
            weights[start + k] += g
            last_only[start + k] = g
        blocks.append(
            f"${_ftex(ts[start])}$ to ${_ftex(ts[stop])}$ (width "
            f"{_show(width)}): " + ("trapezoid" if length == 1 else "Simpson") + ", "
            f"weights ${', '.join(_ftex(g) for g in local)}$"
        )
        start = stop
    while True:
        ys = [F(int(v)) for v in rng.integers(2, 16, size=n)]
        # the energy from the library, and the two listed mistakes of it
        value, wide = 0.0, F(0)
        for start, stop, rule, factor in pieces:
            fx = [float(v) for v in ts[start : stop + 1]]
            fy = [float(v) for v in ys[start : stop + 1]]
            part = rule(fx, fy)
            value += part
            wide += _frac(part) * factor
        trap_sum = sum(g * y for g, y in zip(trap, ys, strict=True))
        # neither mistake may pass for the energy when typed as a decimal
        if not any(_near(m, _frac(value)) for m in (trap_sum, wide)):
            break
    delta = _pick(rng, [F(1, 10), F(1, 5), F(1, 4), F(3, 10), F(1, 2)])
    span = ts[-1] - ts[0]
    table = ", ".join(
        f"$P({_ftex(t)}) = {_show(y)}$" for t, y in zip(ts, ys, strict=True)
    )
    return Exercise(
        kind="tabulated_data",
        title="Quadrature of tabulated data",
        data={"x": tuple(ts), "y": tuple(ys), "delta": delta},
        question="A logger records the power $P$ of a pump in kW, but it changes "
        f"its sampling interval on the way: {table}, with the time in hours. The "
        "energy $\\int P\\,dt$ (in kWh) is to be computed with one rule "
        f"$\\sum_i g_i\\,P(t_i)$ over all {n} readings. Use Simpson's rule on pairs "
        "of neighbouring intervals of equal width, so that as many intervals as "
        "possible are covered, each once, and the trapezoid rule on every "
        f"interval left over. Give the weights $g_0, \\ldots, g_{n - 1}$ and the "
        f"energy. Each reading may be wrong by up to {_show(delta)} kW in either "
        "direction: by how much can this change the energy at most?",
        fields=(
            Field(
                "g",
                f"weights $g_0, \\ldots, g_{n - 1}$",
                tuple(weights),
                "vector",
                mistakes=(
                    (
                        tuple(last_only),
                        "A reading where two pieces meet gets a weight from both: "
                        "add them.",
                    ),
                    (
                        tuple(trap),
                        "These are the trapezoid weights; two neighbouring "
                        "intervals of equal width allow Simpson's rule.",
                    ),
                ),
            ),
            Field(
                "energy",
                "energy in kWh",
                _frac(value),
                mistakes=(
                    (
                        trap_sum,
                        "That is the trapezoid sum; use Simpson on the equal pairs.",
                    ),
                    (
                        wide,
                        "Simpson's factor is h/3 with h the width of ONE interval.",
                    ),
                ),
            ),
            Field(
                "change",
                "largest change in kWh",
                delta * span,
                mistakes=(
                    (
                        delta * n,
                        "The errors enter with the weights g_i, not with weight 1.",
                    ),
                    (delta, "Multiply by the sum of the weights."),
                ),
            ),
        ),
        steps=(
            "Widths: "
            + ", ".join(_show(v) for v in steps)
            + ". Only neighbours of equal width can be paired.",
            "The pieces are " + "; ".join(blocks) + ".",
            "Where two pieces meet, their weights add up: "
            f"$g = ({', '.join(_ftex(g) for g in weights)})$. The sum is "
            f"{_show(span)}, the length of the whole time span.",
            f"Energy: $\\sum_i g_i\\,P(t_i) = {_ftex(_frac(value))}$.",
            "All weights are positive, so the worst case is that every reading is "
            f"wrong in the same direction: ${_ftex(delta)} \\cdot {_ftex(span)} = "
            f"{_ftex(delta * span)}$. A rule with negative weights would do worse, "
            "because then $\\sum |g_i|$ exceeds the length.",
        ),
        seed=seed,
    )


def removable_singularity(seed: int) -> Exercise:
    """An integrand 0/0 at an end point: fill in the limit, then Simpson."""
    rng = np.random.default_rng(seed)
    while True:
        p = _draw_poly(rng, 3)
        r = int(_pick(rng, [-1, 0, 1, 2]))
        if _ev(_deriv(p), r) != 0:  # a limit 0 would make filling in 0 right
            break
    left = bool(rng.integers(0, 2))  # singular point at the left end?
    a, b = (r, r + 2) if left else (r - 2, r)
    num = [F(v) for v in p]
    num[0] -= _ev(p, r)  # p(x) - p(r) vanishes at r
    # q = num / (x - r) by synthetic division (degree 2)
    q = [F(0)] * 3
    carry = F(0)
    for k in range(3, 0, -1):
        carry = num[k] + carry * r
        q[k - 1] = carry
    limit = _ev(_deriv(p), r)
    assert _ev(q, r) == limit
    den = "x" if r == 0 else (f"x - {r}" if r > 0 else f"x + {-r}")
    vals = {x: (limit if x == r else _ev(q, x)) for x in (a, a + 1, b)}
    S = _frac(qd.simpson(_fn(q), float(a), float(b)))
    zero_end = F(1, 3) * sum(
        (0 if x == r else c) * v
        for x, c, v in zip((a, a + 1, b), (1, 4, 1), vals.values(), strict=True)
    )
    return Exercise(
        kind="removable_singularity",
        title="An end point where f is 0/0",
        data={"p": tuple(p), "r": r, "a": a, "b": b},
        question=f"Approximate $\\int_{{{a}}}^{{{b}}} f(x)\\,dx$ for "
        f"$f(x) = \\frac{{{_poly_tex(num)}}}{{{den}}}$ with Simpson's rule on "
        f"the nodes ${a}, {a + 1}, {b}$. The formula gives $0/0$ at $x = {r}$: "
        "use the limit there. Give that limit and the Simpson value.",
        fields=(
            Field(
                "lim",
                f"limit of $f$ at ${r}$",
                limit,
                mistakes=(
                    (F(0), "0/0 is not 0: take the limit (l'Hôpital or divide)."),
                ),
            ),
            Field(
                "S",
                "Simpson value",
                S,
                mistakes=(
                    (zero_end, "Fill in the limit, not 0, at the singular end."),
                ),
            ),
        ),
        steps=(
            f"The numerator vanishes at ${r}$, so it contains the factor "
            f"${_shift('x', r, '-')}$: $f(x) = {_poly_tex(q)}$ for $x \\neq {r}$.",
            f"The limit is the value of this quadratic (or, by l'Hôpital, the "
            f"derivative of the numerator) at ${r}$: ${_ftex(limit)}$.",
            f"Simpson: $\\frac{{1}}{{3}}(f({a}) + 4 f({a + 1}) + f({b})) = "
            f"{_ftex(S)}$, exact since $f$ is a quadratic.",
            "If the numerator did not vanish, f would have a pole at the end "
            "point and the integral would diverge: no rule can fix that by "
            "moving the node.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# reading error tables
# --------------------------------------------------------------------------

_RULES = ("trapezoid", "Simpson", "Gauss")


def which_rule(seed: int) -> Exercise:
    """Match three error tables to the trapezoid sum, the Simpson sum and Gauss."""
    rng = np.random.default_rng(seed)
    ns = (2, 4, 8)
    while True:
        degree = int(_pick(rng, [4, 5, 6, 7]))
        p = _draw_poly(rng, degree, -3, 3)
        if _published_poly(p, 0, 2):
            continue
        f, exact = _fn(p), float(_integral(p, 0, 2))
        errors = {
            "trapezoid": [abs(qd.composite_trapezoid(f, 0, 2, n) - exact) for n in ns],
            "Simpson": [abs(qd.composite_simpson(f, 0, 2, n) - exact) for n in ns],
            "Gauss": [abs(qd.gauss_quad(f, 0, 2, n) - exact) for n in ns],
        }
        t, s = errors["trapezoid"], errors["Simpson"]
        if min(t) == 0 or min(s) < 1e-12:
            continue
        # both doublings show the ratios the solution names: about 4 and 16
        if not all(2.5 < t[i] / t[i + 1] < 6 for i in (0, 1)):
            continue
        if not all(10 < s[i] / s[i + 1] < 25 for i in (0, 1)):
            continue
        # fewer Gauss nodes than (degree + 2) // 2 must miss this f, or the
        # smallest exact n the question asks for would be a coincidence
        fewer = range(1, (degree + 2) // 2)
        if all(abs(qd.gauss_quad(f, 0, 2, n) - exact) > 1e-9 for n in fewer):
            break
    order = [str(r) for r in rng.permutation(_RULES)]
    labels = "ABC"

    def fmt(e: float) -> str:
        return "0" if e < 1e-12 else f"{e:.1e}"

    rows = "; ".join(
        f"{labels[i]}: " + ", ".join(fmt(e) for e in errors[rule])
        for i, rule in enumerate(order)
    )
    first_exact = (degree + 2) // 2  # smallest n with 2n - 1 >= degree
    hints = {
        "trapezoid": "The trapezoid error falls by about 4 per doubling of n.",
        "Simpson": "Simpson's error falls by about 16 per doubling of n (order 4).",
        "Gauss": "n Gauss nodes are exact up to degree 2n − 1: the error drops to 0.",
    }
    fields = tuple(
        Field(
            labels[i],
            f"rule {labels[i]}",
            rule,
            "choice",
            mistakes=tuple((other, hints[rule]) for other in _RULES if other != rule),
            options=_RULES,
        )
        for i, rule in enumerate(order)
    )
    return Exercise(
        kind="which_rule",
        title="Which error table belongs to which rule?",
        data={"p": tuple(p), "order": tuple(order)},
        question=f"$\\int_0^2 f(x)\\,dx$ for $f(x) = {_poly_tex(p)}$ was "
        "computed with the trapezoid sum, the Simpson sum (both with n "
        "subintervals) and Gauss–Legendre (n nodes), for n = 2, 4, 8. The "
        f"absolute errors are {rows}. Assign each table to its rule "
        "(trapezoid, Simpson or Gauss), and give the smallest number of Gauss "
        "nodes that integrates this f exactly.",
        fields=(
            *fields,
            Field(
                "n",
                "smallest exact n (Gauss)",
                F(first_exact),
                mistakes=(
                    (
                        F(degree),
                        "n nodes give degree 2n − 1, so about half the degree.",
                    ),
                    (
                        F(degree + 1),
                        "n nodes give degree 2n − 1, so about half the degree.",
                    ),
                ),
            ),
        ),
        steps=(
            "Doubling n divides the error by $2^p$ for a rule of order $p$: "
            "about 4 for the trapezoid sum, 16 for the Simpson sum.",
            "The Gauss errors fall much faster and vanish once "
            f"$2n - 1 \\geq {degree}$.",
            "So "
            + ", ".join(f"{labels[i]} = {rule}" for i, rule in enumerate(order))
            + f"; Gauss is exact from $n = {first_exact}$ on.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    3: {
        "the simple rules on one cubic": simple_rules_on_a_cubic,
        "composite rule and remainder": composite_remainder,
        "weights by undetermined coefficients": undetermined_coefficients,
        "Gauss rule from the moment equations": gauss_from_moments,
        "degree and error of a given rule": rule_error_constant,
        "Romberg tableau": romberg_tableau,
        "Archimedes' hierarchical levels": archimedes_levels,
        "tabulated data": tabulated_data,
        "an end point where f is 0/0": removable_singularity,
        "which error table is which rule": which_rule,
    }
}
