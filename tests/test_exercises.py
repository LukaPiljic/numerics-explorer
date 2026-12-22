"""Tests for numprog.exercises (practice mode)."""

import math
import re
from fractions import Fraction

import numpy as np
import pytest

from numprog import exercises as ex

ALL = [
    (name, gen) for chapter in ex.GENERATORS.values() for name, gen in chapter.items()
]
SEEDS = range(40)


def _typed(f: ex.Field) -> str:
    """How a student would type the correct answer."""
    if f.kind == "permutation":
        return " ".join(map(str, f.answer))
    return f.display


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_correct_answers_pass_and_numbers_are_nice(name, gen) -> None:
    for seed in SEEDS:
        e = gen(seed)
        assert e.fields and e.steps and e.question
        responses = {f.name: _typed(f) for f in e.fields}
        assert all(e.check(responses).values()), (name, seed, responses)
        for f in e.fields:
            if f.kind == "number":
                assert isinstance(f.answer, Fraction)
                assert f.answer.denominator <= 1000, (name, seed, f)
                assert abs(f.answer) < 1e4
        assert "All correct" in e.feedback_markdown(responses)


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_wrong_and_empty_answers(name, gen) -> None:
    e = gen(3)
    assert all(v is None for v in e.check({}).values())
    wrong = {f.name: "12345" for f in e.fields}
    assert not any(e.check(wrong).values())
    assert "Type your answers" in e.feedback_markdown({})


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_generators_are_deterministic_and_vary(name, gen) -> None:
    assert gen(5).question == gen(5).question
    questions = {gen(seed).question for seed in range(12)}
    assert len(questions) >= 4


def test_parse_number_formats() -> None:
    assert ex.parse_number("3/4") == Fraction(3, 4)
    assert ex.parse_number(" -0.75 ") == Fraction(-3, 4)
    assert ex.parse_number("−1,5") == Fraction(-3, 2)
    assert ex.parse_number("1e-3") == Fraction(1, 1000)
    assert ex.parse_number("\u20130.5") == Fraction(-1, 2)  # en dash as minus
    assert ex.parse_number("3 / 4") == Fraction(3, 4)
    assert ex.parse_number("1.5e1/3e0") == 5
    # a space between digits: '1 1/2' was read as 11/2; now it is refused
    for bad in ("", "abc", "1/0", "3/", "1.2.3", "1 1/2", "-1 1/2", "1 000"):
        assert ex.parse_number(bad) is None, bad


def test_check_field_kinds() -> None:
    num = ex.Field("x", "x", Fraction(1, 3))
    assert ex.check_field(num, "1/3")
    assert ex.check_field(num, "0.3333")
    assert not ex.check_field(num, "0.33")
    cpx = ex.Field("z", "z", complex(2, -3), "complex")
    for ok in ("2-3i", "2 - 3i", "2-3j"):
        assert ex.check_field(cpx, ok)
    assert ex.check_field(ex.Field("z", "z", complex(0, 1), "complex"), "i")
    assert ex.check_field(ex.Field("z", "z", complex(-4, 0), "complex"), "-4")
    assert not ex.check_field(cpx, "2+3i")
    bits = ex.Field("b", "b", "0101", "bits")
    assert ex.check_field(bits, "01 01") and ex.check_field(bits, "0_1|01")
    hexf = ex.Field("h", "h", "0x41A40000", "hex")
    assert ex.check_field(hexf, "41a40000") and not ex.check_field(hexf, "41A4")
    perm = ex.Field("p", "p", (3, 1, 2), "permutation")
    assert ex.check_field(perm, "3 1 2") and ex.check_field(perm, "3,1,2")
    assert not ex.check_field(perm, "1 2 3") and not ex.check_field(perm, "a b c")


def test_common_notations_are_understood() -> None:
    perm = ex.Field("p", "p", (3, 1, 2), "permutation")
    for ok in ("(3,1,2)", "[3 1 2]", "3;1;2", "(3, 1, 2)", " 3 1 2 "):
        assert ex.check_field(perm, ok), ok
    assert not ex.check_field(perm, "(3, 2, 1)")
    cpx = ex.Field("z", "z", complex(2, -3), "complex")
    for ok in ("-3i+2", "(2-3i)", "2 − 3i", "2 \u2013 3i", "-3*i + 2", "2.0-3.0i"):
        assert ex.check_field(cpx, ok), ok
    for bad in ("2+3i", "2-3i+1", "2i-3i", "2-3", "(2-3i", "i i"):
        assert not ex.check_field(cpx, bad), bad
    small = ex.Field("z", "z", complex(0.001, 1), "complex")
    for ok in ("1e-3+i", "0.001 + i", "i + 1e-3", "1/1000+1i", "1E-3+1.0i"):
        assert ex.check_field(small, ok), ok
    assert ex.check_field(ex.Field("z", "z", complex(0, -1), "complex"), "-i")
    hexf = ex.Field("h", "h", "0x41A40000", "hex")
    for ok in ("0x41 A4 00 00", "41a4 0000", "0X41A40000", "41a4_0000"):
        assert ex.check_field(hexf, ok), ok


def test_complex_answers_ignore_floating_point_noise() -> None:
    f = ex.Field(
        "z", "z", complex(3.0000000000000004, -2.220446049250313e-16), "complex"
    )
    assert f.display == "3"
    assert ex.check_field(f, "3") and ex.check_field(f, "3 + 0i")
    assert not ex.check_field(f, "3.001")  # an integer answer needs the integer


def test_unreadable_answers_get_a_format_hint() -> None:
    e = ex.lu_with_pivoting(1)
    number = next(f for f in e.fields if f.kind == "number")
    perm = next(f for f in e.fields if f.kind == "permutation")
    for f, typed in ((number, "1 1/2"), (number, "abc"), (perm, "3, 1, x")):
        assert ex.check_field(f, typed) is False
        hint = f.diagnose(typed)
        assert hint and hint.startswith("Format not understood"), (f.kind, typed)
        assert "Format not understood" in e.feedback_markdown({f.name: typed})
    # a readable wrong value is just wrong: no format hint
    assert number.diagnose("12345") is None
    assert number.diagnose(number.display) is None
    for kind, f in ex.core.FORMAT_HINTS.items():
        assert f.startswith("Format not understood"), kind


def test_answers_agree_with_independent_references() -> None:
    # IEEE: the hex word reproduces the number in NumPy
    for seed in range(20):
        e = ex.ieee_encode(seed)
        word = int(next(f for f in e.fields if f.kind == "hex").answer, 16)
        assert np.array(word, dtype=">u4").view(">f4") == np.float32(e.data["x"])
        assert repr(e.data["x"]).removesuffix(".0") in e.question
    # Newton: p(x*) agrees with numpy.polyfit through the same points
    for seed in range(20):
        e = ex.newton_scheme(seed)
        x, y, xs = e.data["x"], e.data["y"], e.data["xs"]
        p = next(f for f in e.fields if f.name == "p").answer
        assert float(p) == pytest.approx(np.polyval(np.polyfit(x, y, 3), xs), abs=1e-8)
    # condition number: the analytic kappa of each case. The stored fraction
    # is within 2.5e-6 of it; rel=1e-5 still catches an answer off by 1e-3
    # (which the 1e-3 answer check would then reject for correct digits)
    for seed in range(300):
        e = ex.condition_number(seed)
        kappa = float(e.fields[0].answer)
        assert kappa == pytest.approx(_analytic_kappa(e), rel=1e-5), seed


def _analytic_kappa(e: ex.Exercise) -> float:
    """|x f'(x) / f(x)| of the condition_number cases, by hand."""
    x = e.data["x"]
    return float(
        {
            "\\sqrt{x}": lambda: 0.5,
            "e^{x}": lambda: abs(x),
            "\\ln x": lambda: 1 / abs(np.log(x)),
            "\\frac{1}{1 - x}": lambda: abs(x / (1 - x)),
            "x^{3}": lambda: 3.0,
        }[e.data["case"]]()
    )


def test_registry() -> None:
    from numprog import chapters

    # every chapter has exercises, in ascending order
    assert list(ex.GENERATORS) == sorted(c.number for c in chapters.CHAPTERS)
    for chapter in ex.GENERATORS:
        assert ex.names(chapter) == list(ex.GENERATORS[chapter])
        assert ex.names(chapter), f"chapter {chapter} has no exercise"
    e = ex.make(ex.names(2)[0], seed=7)
    assert e.seed == 7
    with pytest.raises(KeyError):
        ex.make("nope")


def test_solution_lists_every_answer() -> None:
    e = ex.lu_with_pivoting(1)
    text = e.solution_markdown()
    for f in e.fields:
        assert f.display in text


# --------------------------------------------------------------------------
# Practice mode 2.0: new generators, mistake hints, worksheets
# --------------------------------------------------------------------------


def test_every_chapter_has_at_least_three_exercises() -> None:
    # the README promises at least three per chapter
    for chapter in ex.GENERATORS:
        assert len(ex.names(chapter)) >= 3, chapter


def test_parse_vector_formats() -> None:
    assert ex.parse_vector("1, 0, -1") == [1, 0, -1]
    assert ex.parse_vector(" [1/2; 3/4] ") == [Fraction(1, 2), Fraction(3, 4)]
    assert ex.parse_vector("0.5 −2") == [Fraction(1, 2), -2]
    for bad in ("", "[]", "1, a", "1/0 2"):
        assert ex.parse_vector(bad) is None


def test_vector_fields_compare_entrywise_and_need_the_right_length() -> None:
    f = ex.Field("v", "v", (1, Fraction(1, 2), 0.25), "vector")
    assert f.answer == (1, Fraction(1, 2), Fraction(1, 4))
    # commas: '1 1/2 1/4' reads as the mixed number 1 1/2 and then 1/4
    assert f.display == "1, 1/2, 1/4"
    assert ex.check_field(f, "1, 0.5, 1/4") and ex.check_field(f, "[1 1/2 0.25]")
    assert not ex.check_field(f, "1 1/2") and not ex.check_field(f, "1 1/2 1/4 0")
    assert not ex.check_field(f, "1 1/2 1/3")
    hinted = ex.Field("v", "v", (0, 2, 5), "vector", mistakes=(((2, 5), "hint"),))
    assert hinted.diagnose("2 5") == "hint" and hinted.diagnose("0 2 5") is None


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_typical_mistakes_are_wrong_and_get_their_hint(name, gen) -> None:
    for seed in range(25):
        e = gen(seed)
        for f in e.fields:
            for value, hint in f.mistakes:
                typed = f._typed(value)
                assert ex.check_field(f, typed) is False, (name, seed, f.name, typed)
                assert f.diagnose(typed) == hint
                feedback = e.feedback_markdown({f.name: typed})
                assert "💡" in feedback and hint in feedback
            # the right answer never triggers a hint
            assert f.diagnose(f.display) is None


def test_most_generators_of_chapters_1_to_8_know_a_typical_mistake() -> None:
    first = [
        (name, gen)
        for chapter in range(1, 9)
        for name, gen in ex.GENERATORS[chapter].items()
    ]
    with_hints = [
        name
        for name, gen in first
        if any(f.mistakes for seed in range(10) for f in gen(seed).fields)
    ]
    assert len(with_hints) >= len(first) - 2


def test_choice_fields_accept_aliases_and_case() -> None:
    f = ex.Field("c", "c", "infinity", "choice", options=("zero", "infinity"))
    assert ex.check_field(f, "Infinity") and ex.check_field(f, "inf")
    assert not ex.check_field(f, "zero")
    yes = ex.Field("s", "s", "yes", "choice", options=("yes", "no"))
    assert ex.check_field(yes, " Y ") and not ex.check_field(yes, "no")


def test_new_generators_agree_with_independent_references() -> None:
    from numprog.part1.ch01_floating_point import floating_point as fp

    for seed in range(20):
        # Cholesky: G G^T is the A of the question (exactly), G is numpy's
        e = ex.cholesky_exercise(seed)
        g = {f.name: f.answer for f in e.fields}
        G = [
            [g["g11"], 0, 0],
            [g["g21"], g["g22"], 0],
            [g["g31"], g["g32"], g["g33"]],
        ]
        A = e.data["A"]
        GGt = [[sum(G[i][k] * G[j][k] for k in range(3)) for j in range(3)]
               for i in range(3)]  # fmt: skip
        assert GGt == A, (seed, G, A)
        assert all(G[i][i] > 0 for i in range(3))
        assert ex.core._mat(A) in e.question
        np.testing.assert_allclose(
            np.array(G, dtype=float), np.linalg.cholesky(np.array(A, float)), atol=1e-12
        )
        # parabola: numpy.polyfit
        e = ex.quadratic_fit(seed)
        x = np.arange(-2.0, 3.0)
        pts = [
            s.split("$")[0].strip("()").split(", ") for s in e.question.split("$(")[1:]
        ]
        y = np.array([float(p[1].rstrip(")")) for p in pts])
        c2, c1, c0 = np.polyfit(x, y, 2)
        got = {f.name: float(f.answer) for f in e.fields}
        assert got["a"] == pytest.approx(c0) and got["b"] == pytest.approx(c1)
        assert got["c"] == pytest.approx(c2)
        # Givens: [[c, s], [-s, c]] (a, b)^T = (r, 0)^T exactly, r > 0
        e = ex.givens_exercise(seed)
        c, s, r = (f.answer for f in e.fields)
        a, b = e.data["a"], e.data["b"]
        assert f"\\begin{{pmatrix}} {a} \\\\ {b} \\end{{pmatrix}}" in e.question
        assert (c * a + s * b, -s * a + c * b) == (r, 0), (seed, a, b)
        assert c * c + s * s == 1 and r > 0
        # Newton for x^2 = a: x_(k+1) = (x_k + a / x_k) / 2, exactly
        e = ex.newton_steps(seed)
        a, x0 = e.data["a"], e.data["x0"]
        assert f"\\sqrt{{{a}}}" in e.question and f"x_0 = {x0}$" in e.question
        x1, x2 = (f.answer for f in e.fields)
        assert x1 == (x0 + Fraction(a, x0)) / 2, seed
        assert x2 == (x1 + a / x1) / 2, seed
        # Heun: R = 1 + z + z^2 / 2 with z = lambda dt; yes/no matches |R| <= 1
        e = ex.heun_stability(seed)
        lam, dt = e.data["lam"], e.data["dt"]
        assert f"y' = {float(lam):g}" in e.question
        assert f"\\delta t = {float(dt):g}" in e.question
        z = lam * dt
        R = e.fields[0].answer
        assert R == 1 + z + z * z / 2, seed
        assert (e.fields[1].answer == "yes") == (abs(R) <= 1)
        # special values: classify agrees with numpy's view of the bits
        e = ex.ieee_special(seed)
        word = int(e.question.split("`")[1], 16)
        value = np.array(word, dtype=">u4").view(">f4").item()
        kind = e.fields[0].answer
        if kind == "nan":
            assert np.isnan(value)
        elif kind == "infinity":
            assert np.isinf(value)
        elif kind == "zero":
            assert value == 0
        elif kind == "subnormal":
            assert 0 < abs(value) < np.finfo(np.float32).tiny
        else:
            assert abs(value) >= np.finfo(np.float32).tiny
        # toy system: the count matches the enumeration of the library
        e = ex.toy_system(seed)
        assert e.fields[0].answer == len(fp.toy_number_system(*e.data["args"]))
        # ... and an enumeration with Fractions: m = k / 2^t, 2^(t-1) <= k < 2^t
        t, e_min, e_max = e.data["args"]
        numbers = sorted(
            Fraction(k, 2**t) * Fraction(2) ** ex_
            for ex_ in range(e_min, e_max + 1)
            for k in range(2 ** (t - 1), 2**t)
        )
        eps = next(v for v in numbers if v > 1) - 1
        got = {f.name: f.answer for f in e.fields}
        assert got == {
            "count": len(numbers),
            "lo": numbers[0],
            "hi": numbers[-1],
            "eps": eps,
            "u": eps / 2,
        }, (seed, got)


def test_gauss_and_romberg_values_are_exact_where_they_should_be() -> None:
    for seed in range(20):
        e = ex.gauss_two_point(seed)
        f, a, b = e.data["f"], e.data["a"], e.data["b"]
        xs = np.linspace(a, b, 2001)
        exact = np.trapezoid(f(xs), xs)  # fine grid, cubic: close enough
        assert float(e.fields[0].answer) == pytest.approx(exact, rel=1e-5, abs=1e-5)
        e = ex.romberg_step(seed)
        f, a, b = e.data["f"], e.data["a"], e.data["b"]
        simpson = (b - a) / 6 * (f(a) + 4 * f((a + b) / 2) + f(b))
        assert float(e.fields[2].answer) == pytest.approx(simpson)


def test_gershgorin_radii_match_numpy() -> None:
    for seed in range(200):
        e = ex.gershgorin_exercise(seed)
        A = e.data["A"]
        radii = np.sum(np.abs(A), axis=1) - np.abs(np.diag(A))
        got = [float(f.answer) for f in e.fields[:3]]
        np.testing.assert_allclose(got, radii)
        lo, hi = float(e.fields[3].answer), float(e.fields[4].answer)
        w = np.linalg.eigvalsh(A)
        assert lo <= w.min() + 1e-12 and w.max() <= hi + 1e-12
        # the ends of the union exactly: containment alone lets [lo - 1,
        # hi + 1] pass
        assert lo == np.min(np.diag(A) - radii) and hi == np.max(np.diag(A) + radii)


def test_power_iteration_step_in_exact_fractions() -> None:
    """y = A x0 and r(x0); never a diagonal A or an eigenvector x0, where
    y is just a multiple of x0."""
    for seed in range(1000):
        e = ex.power_iteration_step(seed)
        A = [[Fraction(v) for v in row] for row in e.data["A"]]
        x = [Fraction(v) for v in e.data["x0"]]
        assert np.array_equal(_parse_tex_matrix(e.question), A)
        y = [A[i][0] * x[0] + A[i][1] * x[1] for i in range(2)]
        get = {f.name: f.answer for f in e.fields}
        assert (get["y1"], get["y2"]) == tuple(y), seed
        assert get["rq"] == (x[0] * y[0] + x[1] * y[1]) / (x[0] ** 2 + x[1] ** 2)
        assert A[0][1] != 0 and x[0] * y[1] != x[1] * y[0], seed


def test_worksheet_is_deterministic_and_has_a_solution_page() -> None:
    sheet = ex.worksheet([2, 7], count=6, seed=1)
    assert sheet == ex.worksheet([2, 7], count=6, seed=1)
    assert sheet != ex.worksheet([2, 7], count=6, seed=2)
    head, solutions = sheet.split("# Solutions")
    assert head.count("## Exercise") == 6 and solutions.count("## Exercise") == 6
    assert "page-break-before" in head
    assert "**Answers**" in solutions and "**Answers**" not in head
    # the chapters take turns
    exs = ex.worksheet_exercises([2, 7], 4, seed=0)
    assert [e.kind for e in exs][:2] == ["newton_scheme", "power_iteration_step"]
    with pytest.raises(ValueError):
        ex.worksheet([99])
    with pytest.raises(ValueError):
        ex.worksheet([1], count=0)
    with pytest.raises(ValueError, match="seed must be 0 or larger"):
        ex.worksheet([1], seed=-5)
    with pytest.raises(ValueError):
        ex.worksheet([1], fmt="pdf")


def test_worksheet_html_keeps_the_script_block_intact() -> None:
    page = ex.worksheet([1, 4], count=4, seed=0, fmt="html")
    assert page.startswith("<!doctype html>")
    body = page.split('id="source">')[1].split("</script>")[0]
    assert "</" not in body  # every "</" is escaped inside the script
    assert "Exercise 4" in body
    # printing keeps the answer lines of an exercise together and with its
    # question, instead of leaving the last line alone on the next page
    css = page.split("@media print")[1].split("</style>")[0]
    assert "ul, ol { break-inside: avoid; }" in css
    assert "p + ul, p + ol { break-before: avoid; }" in css


def test_worksheet_command_line(tmp_path) -> None:
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "numprog.exercises", "--chapter", "3", "--count", "2"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.startswith("# Numerics practice sheet, chapter 3")
    target = tmp_path / "sheet.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "numprog.exercises",
            "--chapter",
            "8",
            "--format",
            "html",
            "-o",
            str(target),
        ],
        check=True,
    )
    assert target.read_text().startswith("<!doctype html>")
    bad = subprocess.run(
        [sys.executable, "-m", "numprog.exercises", "--chapter", "99"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and "unknown chapter" in bad.stderr


def test_jacobi_rotation_hints_only_where_they_are_wrong_answers() -> None:
    # theta = 0 (equal diagonal): t = +-1 are both roots of modulus 1, so -1/t
    # is not "the larger root" and must not trigger that hint
    seen = {True: False, False: False}
    for seed in range(60):
        e = ex.jacobi_rotation_exercise(seed)
        A = e.data["A"]
        equal_diagonal = A[0][0] == A[1][1]
        seen[equal_diagonal] = True
        t_field = next(f for f in e.fields if f.name == "t")
        assert bool(t_field.mistakes) is not equal_diagonal
        if not equal_diagonal:
            assert abs(1 / t_field.answer) > 1  # the larger root really is larger
    assert all(seen.values())


def test_curriculum_gap_exercises_agree_with_the_library() -> None:
    from numprog.part1.ch01_floating_point import floating_point as fp
    from numprog.part1.ch02_interpolation import interpolation as ip
    from numprog.part1.ch02_interpolation import least_squares as ls
    from numprog.part1.ch04_direct_solvers import linear_direct as la
    from numprog.part1.ch06_iterative_methods import multigrid as mg
    from numprog.part1.ch06_iterative_methods import roots as rt
    from numprog.part1.ch07_eigenvalues import jacobi as jc

    modes = set()
    for seed in range(40):
        # rounding modes: round_to_bits in the asked mode; the neighbours bracket x
        e = ex.rounding_mode_exercise(seed)
        x, t, mode = e.data["x"], e.data["t"], e.data["mode"]
        modes.add(mode)
        lower, upper, rounded = (f.answer for f in e.fields)
        assert lower < x < upper
        assert float(rounded) == fp.round_to_bits(float(x), t, mode)
        for m, ref in (("down", lower), ("up", upper)):
            assert float(ref) == fp.round_to_bits(float(x), t, m)

        # clamped spline: the library's moments s''(x_i)
        e = ex.clamped_spline_exercise(seed)
        s = ip.cubic_spline(e.data["x"], e.data["y"], bc="clamped", dydx=e.data["dydx"])
        M = [float(f.answer) for f in e.fields[1:]]
        np.testing.assert_allclose(
            s(np.array(e.data["x"], float), derivative=2), M, atol=1e-12
        )

        # Householder: R[0, 0] = alpha and V[:, 0] = v / ||v||
        e = ex.householder_exercise(seed)
        x = np.array(e.data["x"], dtype=float)
        alpha, v, beta = (f.answer for f in e.fields)
        V, R = ls.qr_householder(x[:, None])
        assert R[0, 0] == pytest.approx(float(alpha))
        v = np.array([float(c) for c in v])
        np.testing.assert_allclose(V[:, 0], v / np.linalg.norm(v), atol=1e-12)
        H = np.eye(len(x)) - float(beta) * np.outer(v, v)
        np.testing.assert_allclose(H @ x, float(alpha) * np.eye(len(x))[0], atol=1e-12)

        # complete pivoting: the first pivot, its position and multipliers
        e = ex.complete_pivot_exercise(seed)
        A = np.array(e.data["A"], dtype=float)
        P, Q, L, R = la.lu_complete_pivot(A)
        pivot, row, col, mult = (f.answer for f in e.fields)
        assert R[0, 0] == float(pivot)
        assert int(np.argmax(P[0])) + 1 == row and int(np.argmax(Q[:, 0])) + 1 == col
        by_row = {int(np.argmax(P[k])): L[k, 0] for k in (1, 2)}
        np.testing.assert_allclose(
            [by_row[r] for r in sorted(by_row)], [float(m) for m in mult]
        )

        # smoothing factor: local Fourier analysis of the library
        e = ex.smoothing_factor_exercise(seed)
        omega, d = e.data["omega"], e.data["d"]
        assert float(e.fields[2].answer) == pytest.approx(
            mg.smoothing_factor(float(omega), "jacobi", d), abs=1e-12
        )

        # regula falsi: the library's first point
        e = ex.regula_falsi_exercise(seed)
        n, p, k, a, b = (e.data[key] for key in ("n", "p", "k", "a", "b"))

        def f(z, n=n, p=p, k=k):
            return z**n + p * z - k

        c, fc, bracket = (f_.answer for f_ in e.fields)
        res = rt.regula_falsi(f, a, b, tol=0.0, maxiter=1)
        assert res.iterates[0] == pytest.approx(float(c))
        assert fc == f(c) and f(bracket[0]) * f(bracket[1]) < 0
        # the new bracket is [a, c] or [c, b], whichever keeps the sign change
        # (f(a) f(b) < 0 holds for the old bracket too, so check which one)
        assert tuple(bracket) == ((c, b) if f(a) * f(c) > 0 else (a, c)), seed

        # Broyden: the library's second iterate uses B1; secant equation holds
        e = ex.broyden_exercise(seed)
        x0, B0, g = (np.array(e.data[key], float) for key in ("x0", "B0", "g"))
        al, be = e.data["alpha"], e.data["beta"]

        def F(z, al=al, be=be, g=g):
            return np.array([z[0] ** 2 + al * z[1], be * z[0] + z[1] ** 2]) - g

        x1, y, r1, r2 = ([float(c) for c in f_.answer] for f_ in e.fields)
        B1 = np.array([r1, r2])
        res = rt.broyden(F, x0, J0=B0, tol=0.0, maxiter=2)
        np.testing.assert_allclose(res.iterates[1], x1, atol=1e-12)
        np.testing.assert_allclose(F(np.array(x1)) - F(x0), y, atol=1e-12)
        np.testing.assert_allclose(B1 @ (np.array(x1) - x0), y, atol=1e-12)
        x2 = np.array(x1) - np.linalg.solve(B1, F(np.array(x1)))
        np.testing.assert_allclose(res.iterates[2], x2, atol=1e-10)

        # Jacobi rotation: one rotation diagonalises; same values as the library
        e = ex.jacobi_rotation_exercise(seed)
        A = np.array(e.data["A"], dtype=float)
        theta, t, app, aqq = (float(f_.answer) for f_ in e.fields)
        assert t * t + 2 * theta * t - 1 == pytest.approx(0.0, abs=1e-12)
        assert abs(t) <= 1
        cs = 1 / np.hypot(t, 1.0)
        G = np.array([[cs, -t * cs], [t * cs, cs]])  # rows p, q as in the library
        D = G @ A @ G.T
        np.testing.assert_allclose(D, np.diag([app, aqq]), atol=1e-12)
        np.testing.assert_allclose(
            jc.jacobi_eigenvalue(A, sweeps=1).eigenvalues,
            sorted([app, aqq]),
            atol=1e-12,
        )
    assert modes == {"nearest", "zero", "up", "down"}


# the ECM kernels by hand: loop body -> flops, loads, stores per iteration,
# cache lines per unit, whether one of them is a write-allocate, and the
# arithmetic instructions per iteration. Lines: every array read is one
# line, every array written one write-back line, plus a write-allocate line
# if the written array is not read anyway. Instructions: an FMA counts once,
# a lone add or multiply too.
_ECM_BY_HAND = {
    "s += a[i]": (1, 1, 0, 1, False, 1),
    "a[i] = b[i]": (0, 1, 1, 3, True, 0),
    "a[i] = s * b[i]": (1, 1, 1, 3, True, 1),
    "y[i] = y[i] + s * x[i]": (2, 2, 1, 3, False, 1),
    "a[i] = b[i] + s * c[i]": (2, 2, 1, 4, True, 1),
}


def _hint(f: ex.Field, value: object) -> str | None:
    return f.diagnose(f._typed(f._exact(value)))


def test_ecm_exercise_agrees_with_the_question_and_the_library() -> None:
    """Everything from the question text and a hand table of the kernels,
    not from the generator's own kernel list; and the typical mistakes get
    their hints."""
    import math

    from numprog.part1.ch08_hardware import ecm

    for seed in range(300):
        e = ex.ecm_exercise(seed)
        a = {f.name: f.answer for f in e.fields}
        q = e.question
        body = q.split("`")[1]
        flops, loads, stores, lines, allocate, instr = _ECM_BY_HAND[body]
        assert f"moves {lines} cache line" in q, seed
        assert ("write-allocate included" in q) == allocate, seed
        assert ("no extra write-allocate" in q) == (stores > 0 and not allocate)
        t_ol = Fraction(re.search(r"T_\{OL\} = ([\d/]+)\$", q).group(1))
        t_nol = Fraction(re.search(r"T_\{nOL\} = ([\d/]+)\$", q).group(1))
        cyc = tuple(
            int(c)
            for c in re.search(
                r"(\d+) cycles? L1–L2, (\d+) cycles? L2–L3 and (\d+) cycles? "
                "L3–memory",
                q,
            ).groups()
        )
        assert cyc == tuple(e.data["cycles"])
        # units agree with the numbers: '= 1$ cycles' was printed
        assert not re.search(r"= 1\$ cycles", q), seed
        # the model as the question states it
        t_ecm = max(t_ol, t_nol + lines * sum(cyc))
        assert a["t_ecm"] == t_ecm, seed
        assert a["t_l3"] == max(t_ol, t_nol + lines * (cyc[0] + cyc[1])), seed
        assert int(a["n_s"]) == math.ceil(t_ecm / (lines * cyc[2])), seed
        # the library on the machine of the question and the hand kernel
        caches = (32768, 2**20, 2**25)
        machine = ecm.Machine("m", 2.0, 16, 16, 4, 2, 1, cyc, caches)
        kernel = ecm.EcmKernel("k", flops, loads, stores, (lines,) * 3, instr)
        pred = ecm.ecm_prediction(kernel, machine)
        # by hand, per unit of 8 iterations: 16 flops = 8 instruction slots
        # per cycle, so T_OL = 8 instr / 8; 4-wide loads (2 per cycle) and
        # stores (1 per cycle), so T_nOL = max(8 loads / 8, 8 stores / 4)
        assert t_ol == instr, seed
        assert t_nol == max(loads, 2 * stores), seed
        assert float(t_ol) == pytest.approx(pred.t_ol)
        assert float(t_nol) == pytest.approx(pred.t_nol)
        assert float(a["t_ecm"]) == pytest.approx(pred.t_ecm)
        assert int(a["n_s"]) == pred.saturation_cores
        assert ecm.ecm_scaling(pred, np.arange(1, 17)).saturation_cores == a["n_s"]
        # typical mistakes: overlapping everything; rounding n_s down
        f_ecm, f_ns = e.fields[1], e.fields[2]
        overlap = max(t_ol, t_nol, *(lines * c for c in cyc))
        if overlap != t_ecm:
            assert _hint(f_ecm, overlap).startswith("Here the transfers do not")
        floor = math.floor(t_ecm / (lines * cyc[2]))
        if floor != a["n_s"]:
            assert _hint(f_ns, floor).startswith("Round up")


def test_cache_lines_gflops_and_tile_size_from_the_question() -> None:
    """Recompute the answers from the numbers in the question, and feed the
    typical mistakes."""
    for seed in range(300):
        e = ex.cache_lines(seed)
        n = int(re.search(r"\$n = (\d+)\$", e.question).group(1))
        line = int(re.search(r"holds (\d+) bytes", e.question).group(1))
        b = int(re.search(r"aligned \$(\d+) \\times", e.question).group(1))
        get = {f.name: f for f in e.fields}
        assert get["row"].answer == 8 * n // line
        assert get["col"].answer == n  # every entry in its own line
        assert get["tile"].answer == b * math.ceil(8 * b / line)
        assert _hint(get["col"], 8 * n // line).startswith("Column entries")
        assert not re.search(r"\b1 lines", " ".join(e.steps)), seed

        e = ex.gflops_exercise(seed)
        n = int(re.search(r"two \$(\d+) \\times", e.question).group(1))
        sec = Fraction(re.search(r"took \$([\d.]+)\$ s", e.question).group(1))
        peak = int(re.search(r"peak of (\d+) GFLOP", e.question).group(1))
        rate = Fraction(2 * n**3) / sec / 10**9
        get = {f.name: f for f in e.fields}
        assert get["rate"].answer == rate and get["share"].answer == rate / peak
        assert rate < peak, seed  # a measured run is slower than the peak
        assert _hint(get["rate"], rate / 2).startswith("Each of the n³")
        assert "e+" not in " ".join(e.steps), seed

        e = ex.tile_size_exercise(seed)
        kib = int(re.search(r"in a (\d+) KiB", e.question).group(1))
        b = max(k for k in range(1, 2000) if 3 * 8 * k * k <= kib * 1024)
        pow2 = max(2**j for j in range(12) if 2**j <= b)
        get = {f.name: f for f in e.fields}
        assert (get["b"].answer, get["pow2"].answer) == (b, pow2), seed
        assert get["ai"].answer == Fraction(2 * pow2**3, 2 * 8 * pow2**2)
        one_byte = max(k for k in range(1, 2000) if 3 * k * k <= kib * 1024)
        assert _hint(get["b"], one_byte).startswith("A double needs 8 bytes")
        one_tile = max(k for k in range(1, 2000) if 8 * k * k <= kib * 1024)
        assert _hint(get["b"], one_tile).startswith("Three tiles")


def test_flop_counts_are_written_as_powers_of_ten() -> None:
    show = ex.linear_algebra_hardware._power_of_ten
    assert show(16 * 10**9) == "1.6 · 10¹⁰"
    assert show(2 * 10**9) == "2 · 10⁹"
    assert show(25 * 10**7) == "2.5 · 10⁸"
    assert show(10**6) == "10⁶"


def test_condition_number_accepts_the_precision_the_question_asks_for() -> None:
    """The stated number of significant digits, rounded either way at a tie,
    must be accepted for every seed."""
    import re
    from decimal import ROUND_HALF_DOWN, ROUND_HALF_UP, Decimal

    words = {"three": 3, "four": 4, "five": 5}
    for seed in range(300):
        e = ex.condition_number(seed)
        digits = words[re.search(r"\((\w+) significant digits", e.question)[1]]
        kappa = Decimal(repr(_analytic_kappa(e)))  # the true value, not the stored one
        for mode in (ROUND_HALF_UP, ROUND_HALF_DOWN):
            q = Decimal(1).scaleb(kappa.adjusted() - digits + 1)
            typed = str(kappa.quantize(q, rounding=mode))
            assert e.check({"kappa": typed})["kappa"], (seed, float(kappa), typed)


def test_lu_with_pivoting_has_a_unique_row_order() -> None:
    """With a tie in the pivot search two permutations are right, but only
    one would be accepted."""
    from numprog.part1.ch04_direct_solvers import linear_direct as la

    for seed in range(200):
        A = np.array(ex.lu_with_pivoting(seed).data["A"], dtype=float)
        for k, (M, _) in enumerate(la.elimination_stages(A, "partial")[:-1]):
            col = np.sort(np.abs(M[k:, k]))
            assert not np.isclose(col[-1], col[-2]), (seed, k, M)


def test_integer_answers_need_the_exact_integer() -> None:
    """The 1e-3 tolerance accepted 1023 for 1024 (an off-by-one slip), and
    decimals and fractions near an integer answer."""
    f = ex.Field("n", "n", Fraction(1024))
    assert ex.check_field(f, "1024") and ex.check_field(f, "1.024e3")
    assert ex.check_field(f, "1024.0") and ex.check_field(f, "2048/2")
    for wrong in ("1023", "1025", "1023.5", "1023.1", "1024.9", "2047/2"):
        assert not ex.check_field(f, wrong), wrong
    g = ex.Field("x", "x", Fraction(1, 3))
    assert ex.check_field(g, "0.3333") and not ex.check_field(g, "0.33")


def test_exact_input_must_equal_the_answer_exactly() -> None:
    """The tolerance is for decimals: typed as an integer or p/q, a near
    miss (often a listed typical mistake) is wrong."""
    cases = [  # answer, a near miss typed exactly, a decimal that passes
        (Fraction(2, 999), "1/500", "0.002002"),
        (Fraction(595, 128), "1191/256", "4.6484"),
        (Fraction(1601, 400), "4", "4.0025"),
        (Fraction(3527, 353), "10", "9.9915"),
        (Fraction(1604, 15), "107", "106.93"),
    ]
    for answer, near, decimal in cases:
        f = ex.Field("x", "x", answer, mistakes=((ex.parse_number(near), "hint"),))
        assert ex.check_field(f, f.display)
        assert ex.check_field(f, decimal), (answer, decimal)
        assert ex.check_field(f, near) is False, (answer, near)
        # the near miss is kept as a typical mistake and gets its hint
        assert f.mistakes and f.diagnose(near) == "hint"
    v = ex.Field("v", "v", (Fraction(2, 999), 1), "vector")
    assert ex.check_field(v, "0.002002, 1") and not ex.check_field(v, "1/500, 1")
    assert not ex.check_field(v, "2/999, 1.0001")


def test_huge_numbers_are_wrong_not_a_crash() -> None:
    import time

    f = ex.Field("x", "x", Fraction(3))
    for typed in ("1e309", "9" * 320, "-1e400"):
        assert ex.check_field(f, typed) is False
    # Fraction('1e20000000') builds a 20-million-digit integer (seconds)
    start = time.perf_counter()
    for typed in ("1e20000000", "1e-20000000", "1/1e20000000", "1e20000000i"):
        assert ex.parse_number(typed) is None
        assert ex.check_field(f, typed) is False
    big = ex.Field("z", "z", complex(1, 1), "complex")
    assert ex.check_field(big, "1e20000000 + i") is False
    assert ex.check_field(ex.Field("v", "v", (1,), "vector"), "1e-20000000") is False
    assert time.perf_counter() - start < 0.5
    # beyond the float range: a complex box says wrong instead of raising
    # OverflowError (in check, hints and feedback alike)
    dft = ex.dft_length_four(3)
    for typed in ("1e400", "1e309+1i", "-1e400i", "1e300 + 1e400i"):
        assert dft.check({"Y0": typed})["Y0"] is False, typed
        dft.hints({"Y0": typed})
        assert "❌" in dft.feedback_markdown({"Y0": typed})
    assert ex.parse_number("1e401") is None and ex.parse_number("1e300") == 10**300


def _exactly_equal(f: ex.Field, value: object) -> bool:
    if f.kind == "complex":
        return ex.core._exact_complex(value) == ex.core._exact_complex(f.answer)
    if f.kind in ("number", "vector"):
        return f._exact(value) == f.answer
    return bool(ex.check_field(f, f._typed(value)))  # strings: exact anyway


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_no_listed_mistake_is_accepted_and_answers_accept_their_own_forms(
    name, gen, monkeypatch
) -> None:
    """Every typical mistake a generator lists is either dropped because it
    equals the answer exactly, or typed exactly it is marked wrong and
    gets its hint. The answer itself passes as shown in the solution and
    as a decimal (non-integer answers to six significant digits)."""
    raw: dict[int, tuple] = {}
    post_init = ex.Field.__post_init__

    def record(self):
        # keyed by id: Fields made later while this one lives get other ids
        raw[id(self)] = self.mistakes
        post_init(self)

    monkeypatch.setattr(ex.Field, "__post_init__", record)
    for seed in range(100):
        raw.clear()
        e = gen(seed)
        for f in e.fields:
            for value, _ in raw[id(f)]:
                if _exactly_equal(f, value):
                    continue
                typed = f._typed(f._exact(value))
                assert ex.check_field(f, typed) is False, (name, seed, f.name, typed)
                assert f.diagnose(typed) is not None, (name, seed, f.name, typed)
            for value, _ in f.mistakes:  # a wrong value is never "unreadable"
                assert ex.core._parses(f, f._typed(value)), (name, seed, f.name)
            assert ex.check_field(f, f.display), (name, seed, f.name, f.display)
            assert ex.core._parses(f, f.display), (name, seed, f.name, f.display)
            if f.kind == "number":
                a = f.answer
                forms = [repr(float(a))]
                if a.denominator != 1:
                    forms.append(f"{float(a):.6g}")
                for typed in forms:
                    # an exact box (the question asks for a fraction) takes
                    # a decimal only if it is the exact value, and says so
                    exact = Fraction(typed) == a
                    ok = ex.check_field(f, typed)
                    assert ok is (exact or not f.exact), (name, seed, f.name, typed)
                    if not ok:  # a rounded form of the answer itself
                        assert f.diagnose(typed) == ex.core.EXACT_HINT


# --- regressions from the Part 1 audit ---


def test_jacobi_rotation_asks_for_the_root_of_smaller_modulus() -> None:
    # t^2 + 2 theta t - 1 = 0 has roots of opposite sign; the expected one is
    # the root of smaller modulus, which is often the numerically larger root
    for seed in range(60):
        e = ex.jacobi_rotation_exercise(seed)
        A = e.data["A"]
        theta = Fraction(A[1][1] - A[0][0], 2 * A[0][1])
        disc = float(theta * theta + 1) ** 0.5
        roots = (-float(theta) + disc, -float(theta) - disc)
        t = next(f for f in e.fields if f.name == "t")
        expected = 1.0 if theta == 0 else min(roots, key=abs)
        assert float(t.answer) == pytest.approx(expected)
        assert "smaller modulus" in e.question and "smaller root" not in e.question
        assert "θ = 0" in e.question or "theta = 0" in e.question
        for _, hint in t.mistakes:
            assert "smaller modulus" in hint


def _nearest(values, x):
    """All values of the list at the smallest distance from x."""
    best = min(abs(v - x) for v in values)
    return [v for v in values if abs(v - x) == best]


def test_chapter_1_format_exercises_agree_with_independent_references() -> None:
    from numprog.part1.ch01_floating_point.floating_point import round_to_bits

    for seed in range(30):
        # number bases: Python's own formatting, and the period reproduces x
        e = ex.number_bases(seed)
        n, x = e.data["n"], e.data["x"]
        answers = {f.name: f.answer for f in e.fields}
        assert answers["binary"] == format(n, "b")
        assert answers["hex"] == format(n, "X")
        whole, digits = answers["fraction"].split(".")
        pre, period = digits.split("(")[0], digits.split("(")[1].rstrip(")")
        p, r = len(pre), len(period)
        value = Fraction(int(pre or "0", 2), 2**p) + Fraction(
            int(period, 2), 2**p * (2**r - 1)
        )
        assert int(whole, 2) + value == x

        # IEEE single with rounding: NumPy's float32 of the same fraction
        e = ex.ieee_round(seed)
        x = e.data["x"]
        word = int(next(f for f in e.fields if f.kind == "hex").answer, 16)
        expected = np.array(float(x), dtype=np.float32).view(np.uint32)
        assert word == int(expected), (seed, x)

        # 8-bit format: the nearest of all its numbers (brute force)
        e = ex.small_format(seed)
        x = e.data["x"]
        from numprog.part1.ch01_floating_point.formats import BinaryFormat

        values = BinaryFormat(*e.data["format"]).finite_values()
        values = sorted(set(values + [-v for v in values]))
        value = next(f for f in e.fields if f.name == "value").answer
        assert _nearest(values, x) == [value]  # unique: never a tie

        # fixed point and F(B, t, alpha, beta): brute force as well
        e = ex.fixed_point_exercise(seed)
        rd = next(f for f in e.fields if f.name == "rd").answer
        i, f_bits = e.data["format"]
        grid = [
            Fraction(k, 2**f_bits)
            for k in range(-(2 ** (i + f_bits)) + 1, 2 ** (i + f_bits))
        ]
        assert _nearest(grid, e.data["x"]) == [rd]
        e = ex.float_system_exercise(seed)
        rd = next(f for f in e.fields if f.name == "rd").answer
        system = e.data["system"]
        assert _nearest(system.numbers(), e.data["x"]) == [rd], seed  # no tie

        # round to t bits: the nearest point of the t-bit grid (Fractions)
        e = ex.round_to_t_bits(seed)
        x, t = e.data["x"], e.data["t"]
        assert f"{x.numerator}/{x.denominator}" in e.question
        grid = {  # k / 2^t * 2^E with 2^(t-1) <= k <= 2^t covers [1/2, 1] * 2^E
            Fraction(k, 2**t) * Fraction(2) ** E
            for E in range(-3, 6)
            for k in range(2 ** (t - 1), 2**t + 1)
        }
        assert _nearest(grid, x) == [e.fields[0].answer], (seed, x, t)

        # associativity: the same sums with round_to_bits of floating_point
        e = ex.associativity_exercise(seed)
        a, b, c = (float(v) for v in e.data["abc"])
        t = e.data["t"]

        def rd2(v, t=t):
            return float(round_to_bits(v, t))

        left, right = (fl.answer for fl in e.fields)
        assert left == Fraction(rd2(rd2(a + b) + c))
        assert right == Fraction(rd2(a + rd2(b + c)))
        assert left != right


def test_chapter_1_condition_exercises_agree_with_numerical_estimates() -> None:
    from numprog.part1.ch01_floating_point.error_analysis import line_intersection
    from numprog.part1.ch01_floating_point.floating_point import relative_condition

    for seed in range(30):
        e = ex.epsilon_exercise(seed)
        alg, x = e.data["algorithm"], e.data["x"]
        kappa = next(f for f in e.fields if f.name == "kappa").answer
        estimate = relative_condition(lambda v, g=alg: float(g(v, None)), float(x))
        assert estimate == pytest.approx(float(kappa), rel=1e-5, abs=1e-9)

        e = ex.intersection_exercise(seed)
        a, b, c, d = (float(v) for v in e.data["abcd"])
        kappa = next(f for f in e.fields if f.name == "kappa").answer
        estimate = relative_condition(
            lambda s, b=b, c=c, d=d: line_intersection(s, b, c, d)[0], a
        )
        assert estimate == pytest.approx(float(kappa), rel=1e-5)


def test_chapter_2_interpolation_generators_agree_with_the_library() -> None:
    from numprog.part1.ch02_interpolation import fourier as ft
    from numprog.part1.ch02_interpolation import interpolation as ip

    for seed in range(40):
        # adding a node: c3 is the last divided difference, p3 the interpolant
        e = ex.newton_add_node(seed)
        x, y = (np.array(e.data[k], float) for k in ("x", "y"))
        c3, p3 = (float(f.answer) for f in e.fields)
        assert c3 == pytest.approx(ip.divided_differences(x, y)[-1])
        assert p3 == pytest.approx(ip.lagrange_eval(x, y, e.data["xs"]))

        # error bound: M/3! |omega(x*)|, and it holds for a cubic with |f'''| = M
        e = ex.error_bound_exercise(seed)
        x, xs, M = np.array(e.data["x"], float), float(e.data["xs"]), e.data["M"]
        omega, bound = (float(f.answer) for f in e.fields)
        assert omega == pytest.approx(float(ip.node_polynomial(x, xs)))
        assert bound == pytest.approx(float(ip.interpolation_error_bound(x, xs, M)))
        cubic = M / 6 * xs**3
        p = ip.lagrange_eval(x, M / 6 * x**3, xs)
        assert abs(cubic - p) == pytest.approx(bound)  # equality for x^3

        # Hermite piece: the library's cubic_hermite
        e = ex.hermite_cubic_exercise(seed)
        t, q = (float(f.answer) for f in e.fields)
        s = ip.cubic_hermite(e.data["x"], e.data["y"], e.data["s"])
        assert q == pytest.approx(float(s(np.array([float(e.data["xs"])]))[0]))

        # clamped and periodic slopes: spline_slopes
        e = ex.clamped_slopes_exercise(seed)
        ref = ip.spline_slopes(e.data["x"], e.data["y"], "clamped", e.data["dydx"])
        np.testing.assert_allclose([float(f.answer) for f in e.fields[1:]], ref[1:3])
        e = ex.periodic_slopes_exercise(seed)
        ref = ip.spline_slopes(e.data["x"], e.data["y"], "periodic")
        np.testing.assert_allclose([float(f.answer) for f in e.fields], ref[:3],
                                   atol=1e-12)  # fmt: skip

        # circular convolution: the FFT route
        e = ex.circular_convolution_exercise(seed)
        ref = ft.convolve_circular(e.data["a"], e.data["b"]).real
        np.testing.assert_allclose([float(v) for v in e.fields[0].answer], ref,
                                   atol=1e-12)  # fmt: skip


def test_chapter_2_generators_draw_again_on_published_instances() -> None:
    from numprog.exercises import interpolation_systems as isy

    # seeds whose first draw was one of those instances before the guard
    point_gens = {
        ex.newton_add_node: (181, 252, 1656, 3769),
        ex.clamped_slopes_exercise: (1555, 2020, 4198),
        ex.periodic_slopes_exercise: (1536, 1555, 1987),
        ex.clamped_spline_exercise: (638, 1160, 1604),
    }
    for gen, seeds in point_gens.items():
        for seed in (*seeds, *range(200)):
            d = gen(seed).data
            assert not isy._published_points(d["x"], d["y"]), (gen.__name__, seed)
    for seed in (70, 111, 129, *range(200)):
        d = ex.circular_convolution_exercise(seed).data
        assert not isy._published_vector(d["a"])
        assert not isy._published_vector(d["b"])


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_texts_have_no_doubled_signs(name, gen) -> None:
    # "x − -1", "1 + -3" or "15^2 + -8^2": a negative number needs brackets
    doubled = re.compile(r"[−+\-] ?[−\-]\d")
    for seed in SEEDS:
        e = gen(seed)
        for text in (e.question, *e.steps):
            assert not doubled.search(text), (seed, text)


# --- regressions from the audit of the chapter 1 and 2 exercises ---


def test_bits_boxes_accept_the_notation_of_the_question() -> None:
    # the question writes 0.0(001)_2; '_2' lost its '_' and became a digit 2
    e = ex.number_bases(0)
    binary, fraction = (f for f in e.fields if f.kind == "bits")
    assert (binary.answer, fraction.answer) == ("1101011000", "0.(100011)")
    for suffix in ("", "_2", "₂", "_{2}"):
        for prefix in ("", "0b", "0B") if suffix != "_{2}" else ("",):
            typed = prefix + binary.answer + suffix
            assert ex.check_field(binary, typed), typed
        assert ex.check_field(fraction, fraction.answer + suffix), suffix
    assert ex.check_field(binary, "0b11 0101 1000") and ex.check_field(
        binary, "11_0101_1000"
    )
    for wrong in ("11010110002", "1101011001_2", "0b1101011001", "2_1101011000"):
        assert ex.check_field(binary, wrong) is False, wrong
    assert ex.check_field(fraction, "0.(100011)2") is False


def _step_with(e: ex.Exercise, start: str) -> str:
    return next(s for s in e.steps if s.startswith(start))


def test_chapter_1_steps_name_the_exponent_of_x_and_explain_a_carry() -> None:
    from numprog.part1.ch01_floating_point.formats import BinaryFormat

    def floor_log(x: Fraction, base: int) -> int:
        k = 0
        while Fraction(base) ** k > abs(x):
            k -= 1
        while Fraction(base) ** (k + 1) <= abs(x):
            k += 1
        return k

    carries = {"small_format": 0, "float_system": 0}
    for seed in range(400):
        # 8-bit format: e = floor(log2 |x|) in the normalise step, then a carry
        # step exactly when the stored exponent is e + 1
        e = ex.small_format(seed)
        x, (k, m) = e.data["x"], e.data["format"]
        fmt = BinaryFormat(k, m)
        ee = floor_log(x, 2)
        normalise = _step_with(e, "Normalise")
        assert f"so e = {ee} and" in normalise, (seed, normalise)
        field = next(f for f in e.fields if f.name == "exponent").answer
        carry = field == ee + 1 + fmt.bias
        assert carry or field == ee + fmt.bias, seed
        carries["small_format"] += carry
        rounding = _step_with(e, "Keep")
        assert ("the carry raises the exponent" in rounding) == carry, seed
        # the mantissa the step arrives at is the stored one
        bits = next(f for f in e.fields if f.name == "mantissa").answer
        if carry:
            assert bits == "0" * m and f"= 1.{'0' * m}₂ · 2^{ee + 1}" in rounding
        else:
            assert rounding.endswith(f"1.{bits}₂."), (seed, bits, rounding)
        # the denominator of the relative error is bracketed when it is a fraction
        rel = _step_with(e, "Relative error")
        den = rel.split(" / ")[1].split(" = ")[0]
        assert den == (f"({abs(x)})" if x.denominator > 1 else str(abs(x))), rel

        # F(B, t, alpha, beta): E puts x / B^E into [B^(t-1), B^t); the carry
        # to B^t is spelled out
        e = ex.float_system_exercise(seed)
        x, system = e.data["x"], e.data["system"]
        B, t = system.base, system.t
        # no tie: the nearest number of the system is unique (by brute force)
        rd = next(f.answer for f in e.fields if f.name == "rd")
        assert _nearest(system.numbers(), x) == [rd], (seed, x)
        step = e.steps[-1]
        E = int(re.search(r"E = (-?\d+) puts", step)[1])
        assert E == floor_log(x, B) - (t - 1), (seed, step)
        M = x / Fraction(B) ** E
        assert B ** (t - 1) <= M < B**t, (seed, step)
        carry = rd == Fraction(B) ** (t + E)
        carries["float_system"] += carry
        assert ("rounds up to" in step) == carry, (seed, step)
        assert step.endswith(f"= {ex.core._show(rd)}."), (seed, step)
    assert all(carries.values()), carries  # both kinds of step occur


def test_order_of_additions_explains_the_instance_at_hand() -> None:
    seen = set()
    for seed in range(300):
        e = ex.associativity_exercise(seed)
        a, b, c = e.data["abc"]
        exact = a + b + c
        left, right = (f.answer for f in e.fields)
        dl, dr = abs(left - exact), abs(right - exact)
        last = e.steps[-1]
        case = "right" if dr < dl else "left" if dl < dr else "equal"
        seen.add(case)
        assert ("small numbers first is closer" in last) == (case == "right"), seed
        assert ("large-first order happens to be closer" in last) == (case == "left")
        assert ("equally far" in last) == (case == "equal"), seed
    assert seen == {"left", "right", "equal"}


def test_ieee_encode_shifts_the_point_by_a_positive_number_of_places() -> None:
    for seed in range(200):
        e = ex.ieee_encode(seed)
        step = _step_with(e, "Normalise")
        x = abs(e.data["x"])
        ee = int(np.floor(np.log2(x)))
        assert step.endswith(f"so e = {ee}.")
        assert "by -" not in step
        if ee:
            places = f"{abs(ee)} place{'s' if abs(ee) != 1 else ''}"
            side = "left" if ee > 0 else "right"
            assert f"point {places} to the {side}" in step, (seed, step)


def test_condition_number_shows_an_irrational_kappa_as_a_decimal() -> None:
    for seed in range(200):
        e = ex.condition_number(seed)
        f = e.fields[0]
        shown = e.solution_markdown().split("**")[-2]
        assert shown == f.display
        if e.data["case"] == "\\ln x":  # 1/|ln x|: irrational
            assert "/" not in shown and shown == f"{_analytic_kappa(e):.4g}"
            assert ex.check_field(f, shown)
        else:
            assert Fraction(shown) == f.answer


def _divided_differences(x, y) -> list[Fraction]:
    col = [Fraction(v) for v in y]
    top = [col[0]]
    for k in range(1, len(x)):
        col = [
            (col[i + 1] - col[i]) / Fraction(x[i + k] - x[i])
            for i in range(len(col) - 1)
        ]
        top.append(col[0])
    return top


def _lagrange(x, y, at) -> Fraction:
    total = Fraction(0)
    for j, yj in enumerate(y):
        term = Fraction(yj)
        for m, xm in enumerate(x):
            if m != j:
                term *= Fraction(at - xm) / Fraction(x[j] - xm)
        total += term
    return total


def test_chapter_2_generators_agree_with_independent_references() -> None:
    for seed in range(60):
        # Newton: coefficients by an exact divided-difference table, p(x*)
        e = ex.newton_scheme(seed)
        x, y, xs = (
            [Fraction(int(v)) for v in e.data["x"]],
            e.data["y"],
            Fraction(int(e.data["xs"])),
        )
        got = {f.name: f.answer for f in e.fields}
        assert [got[f"c{k}"] for k in range(4)] == _divided_differences(x, y), seed
        assert got["p"] == _lagrange(x, y, xs)

        # Neville: column 1 holds the lines through x_i, x_(i+1) at x*
        e = ex.neville_scheme(seed)
        x, y = [Fraction(int(v)) for v in e.data["x"]], e.data["y"]
        xs = Fraction(int(e.data["xs"]))
        lines = [_lagrange(x[i : i + 2], y[i : i + 2], xs) for i in range(3)]
        got = [f.answer for f in e.fields]
        assert got == [*lines, _lagrange(x, y, xs)], seed
        assert "x_i, \\dots, x_{i+k}" in e.question  # P_{i,k} is defined

        # Lagrange basis: numpy.polyfit through the unit vector e_j
        e = ex.lagrange_basis(seed)
        x, j, xs = e.data["x"], e.data["j"], e.data["xs"]
        unit = np.eye(len(x))[j]
        ref = np.polyval(np.polyfit(x, unit, len(x) - 1), xs)
        assert float(e.fields[0].answer) == pytest.approx(ref, abs=1e-9)

        # Hermite on repeated nodes: the Newton form meets all four conditions
        e = ex.hermite_scheme(seed)
        (x0, x1), (f0, f1), (d0, d1) = e.data["x"], e.data["f"], e.data["d"]
        c0, c1, c2, c3, p = (f.answer for f in e.fields)
        poly = (
            np.polynomial.Polynomial([float(c0)])
            + float(c1) * np.polynomial.Polynomial([-x0, 1])
            + float(c2) * np.polynomial.Polynomial([-x0, 1]) ** 2
            + float(c3)
            * np.polynomial.Polynomial([-x0, 1]) ** 2
            * np.polynomial.Polynomial([-x1, 1])
        )
        np.testing.assert_allclose(
            [poly(x0), poly.deriv()(x0), poly(x1), poly.deriv()(x1)],
            [f0, d0, f1, d1],
            atol=1e-9,
        )
        assert float(p) == pytest.approx(poly(e.data["xs"]), abs=1e-9)

        # natural spline moments: the 2 x 2 system 4M1 + M2 = r0, M1 + 4M2 = r1
        e = ex.spline_moments(seed)
        y = [Fraction(int(v)) for v in e.data["y"]]
        r0, r1 = (6 * (y[i + 1] - 2 * y[i] + y[i - 1]) for i in (1, 2))
        assert [f.answer for f in e.fields] == [(4 * r0 - r1) / 15, (4 * r1 - r0) / 15]

        # clamped spline system: r from the data, and A M = r exactly
        e = ex.clamped_spline_exercise(seed)
        x, y, (a, b) = e.data["x"], e.data["y"], e.data["dydx"]
        h0, h1 = x[1] - x[0], x[2] - x[1]
        s0, s1 = Fraction(y[1] - y[0], h0), Fraction(y[2] - y[1], h1)
        r = (6 * (s0 - a), 6 * (s1 - s0), 6 * (b - s1))
        got = [f.answer for f in e.fields]
        assert got[0] == r, seed
        M = got[1:]
        A = [[2 * h0, h0, 0], [h0, 2 * (h0 + h1), h1], [0, h1, 2 * h1]]
        assert tuple(sum(A[i][k] * M[k] for k in range(3)) for i in range(3)) == r
        assert "2h_0 M_0 + h_0 M_1 = r_0" in e.question  # the scaling is fixed

        # clamped slopes: r = 3/h (y2 - y0, y3 - y1) minus the known end slopes
        e = ex.clamped_slopes_exercise(seed)
        x, y, (a, b) = e.data["x"], e.data["y"], e.data["dydx"]
        h = x[1] - x[0]
        r = (Fraction(3 * (y[2] - y[0]), h) - a, Fraction(3 * (y[3] - y[1]), h) - b)
        r_got, s1, s2 = (f.answer for f in e.fields)
        assert r_got == r and (4 * s1 + s2, s1 + 4 * s2) == r, seed

        # least-squares line: numpy.polyfit
        e = ex.line_fit(seed)
        slope, intercept = np.polyfit(e.data["x"], e.data["y"], 1)
        a, b = (float(f.answer) for f in e.fields)
        assert (a, b) == (pytest.approx(intercept), pytest.approx(slope))

        # DFT: numpy.fft.fft
        e = ex.dft_length_four(seed)
        ref = np.fft.fft(e.data["y"])
        np.testing.assert_allclose(
            [complex(f.answer) for f in e.fields], ref, atol=1e-12
        )

        # cubic Hermite piece: t = (x - a) / h, defined in the question
        e = ex.hermite_cubic_exercise(seed)
        (lo, hi), xs = e.data["x"], e.data["xs"]
        assert e.fields[0].answer == (xs - lo) / (hi - lo), seed
        assert "$t = " in e.question and "/h$" in e.question

        # error bound: omega is a value at x*, not a polynomial set equal to one
        e = ex.error_bound_exercise(seed)
        assert "\\omega(x) = (x - x_0)(x - x_1)(x - x_2)" in e.question


def test_newton_and_neville_answers_are_small_fractions() -> None:
    for seed in range(500):
        for gen in (ex.newton_scheme, ex.neville_scheme):
            for f in gen(seed).fields:
                assert f.answer.denominator <= 60, (gen.__name__, seed, f)
                assert abs(f.answer) <= 100, (gen.__name__, seed, f)


def test_chapter_1_and_2_instances_are_never_all_zero() -> None:
    def numbers(f):
        if f.kind == "number":
            return [f.answer]
        if f.kind == "vector":
            return list(f.answer)
        if f.kind == "complex":
            return list(ex.core._exact_complex(f.answer))
        return [1]  # bits, hex, choice: not a number that can be 0

    for chapter in (1, 2):
        for name, gen in ex.GENERATORS[chapter].items():
            for seed in range(400):
                values = [v for f in gen(seed).fields for v in numbers(f)]
                assert any(values), (name, seed)


def test_chapter_1_and_2_labels_and_questions_are_formatted_alike() -> None:
    for chapter in (1, 2):
        for name, gen in ex.GENERATORS[chapter].items():
            for seed in range(40):
                e = gen(seed)
                for f in e.fields:
                    # labels go into Markdown and widgets as they are
                    assert "_" not in f.label, (name, seed, f.label)
    for seed in range(300):
        for gen in (ex.newton_scheme, ex.neville_scheme):
            q = gen(seed).question
            assert "$(" in q and not re.search(r"(?<!\$)\(-?\d+, -?\d+\)(?!\$)", q), q
        q = ex.newton_add_node(seed).question.split("p_2(x) = ")[1].split("$")[0]
        assert not re.search(r"\((?:0|1|-1)\)\(", q), q
        assert not re.search(r"(?<![\d}])1\(x", q), q


# --- regressions from the audit of the chapter 3 and 4 exercises ---


def test_rule_names_of_the_question_are_understood_in_choice_boxes() -> None:
    """The which-rule question says 'Gauss–Legendre', 'Simpson sum' and
    'trapezoid sum'; these forms name the rule too, and a word that names
    no rule gets the list of allowed words."""
    forms = {
        "trapezoid": ("trapezoidal", "Trapezoid rule", "trapezoid sum", " TRAPEZOID "),
        "Simpson": ("Simpson's rule", "Simpson’s rule", "simpson sum", "SIMPSON"),
        "Gauss": ("Gauss–Legendre", "gauss-legendre", "Gauss rule", "gauss"),
    }
    e = ex.which_rule(0)
    for f in e.fields[:3]:
        for rule, typed in forms.items():
            for t in typed:
                assert ex.check_field(f, t) is (rule == f.answer), (f.answer, t)
                if rule != f.answer:
                    assert f.diagnose(t) == dict(f.mistakes)[rule]
        hint = f.diagnose("midpoint")
        assert hint and all(o in hint for o in f.options)
    # the normal form keeps the rules apart: Gauss–Legendre is not
    # Gauss–Seidel, and 'gauss' alone names neither of Jacobi, Gauss–Seidel
    gs = ex.Field(
        "m", "m", "Gauss–Seidel", "choice", options=("Jacobi", "Gauss–Seidel")
    )
    assert ex.check_field(gs, "gauss-seidel") and ex.check_field(gs, "Gauss-Seidel")
    for typed in ("Gauss Seidel", "gauss - seidel", "Gauss–Seidel method"):
        assert ex.check_field(gs, typed), typed
    for wrong in ("Gauss–Legendre", "gauss", "Jacobi"):
        assert not ex.check_field(gs, wrong), wrong
    assert "Jacobi, Gauss–Seidel" in gs.diagnose("gauss")


def _decimal_forms(value: Fraction) -> list[str]:
    """How a student might type a number as a decimal: 4 to 6 significant
    digits (with a point, so 4181.3 to 4 digits is '4181.', not the exact
    integer '4181') and the full float."""
    x = float(value)
    return [f"{x:#.4g}", f"{x:#.5g}", f"{x:#.6g}", repr(x)]


CH34 = [
    (name, gen) for chapter in (3, 4) for name, gen in ex.GENERATORS[chapter].items()
]


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_listed_mistakes_typed_as_decimals_are_still_wrong(name, gen) -> None:
    """The decimal tolerance (relative 1e-3) must not accept a listed typical
    mistake typed with 4 or more significant digits: 0.002 passed for 2/999
    when 1/500 was the mistake 2 eps kappa, 3.042 for a spring constant
    70/23, 4.652 for the RK4 step 595/128 (the mistake 1191/256 with the
    weights 1/4) and -9.003 for a Rayleigh quotient -3392/377. Typed so,
    the mistake still gets a hint. Every chapter."""
    for seed in range(200):
        _check_decimal_mistakes(gen(seed), seed)


def _check_decimal_mistakes(e: ex.Exercise, seed: int) -> None:
    for f in e.fields:
        if f.kind not in ("number", "vector"):
            continue
        for value, _ in f.mistakes:
            values = [value] if f.kind == "number" else list(value)
            columns = [_decimal_forms(v) for v in values]
            for typed in (", ".join(t) for t in zip(*columns, strict=True)):
                assert ex.check_field(f, typed) is False, (seed, f.name, typed)
                assert f.diagnose(typed) is not None, (seed, f.name, typed)


# seeds (below 2000) whose first draw had a listed mistake that passed as a
# decimal; the generators now draw again there
_NEAR_MISS_SEEDS = {
    "paying off a loan as Euler's method": (1156, 1197, 1534),
    "tabulated data": (372,),
    "one classical Runge–Kutta step": (25, 88, 113, 149, 162, 185, 188, 230),
    "two steps of conjugate gradients": (33, 88, 577, 904, 1083, 1391, 1686),
    "Inverse iteration step": (40, 162, 296, 337, 401, 518, 664, 708),
}


@pytest.mark.parametrize("name", list(_NEAR_MISS_SEEDS))
def test_former_near_miss_seeds_now_reject_the_decimal_mistake(name) -> None:
    for seed in _NEAR_MISS_SEEDS[name]:
        _check_decimal_mistakes(ex.make(name, seed), seed)


def _parse_tex_matrix(text: str) -> np.ndarray:
    body = text.split(r"\begin{pmatrix}")[1].split(r"\end{pmatrix}")[0]
    rows = [r.split("&") for r in body.split(r"\\")]
    return np.array([[float(Fraction(v.strip())) for v in row] for row in rows])


def test_forward_substitution_and_lu_with_pivoting_against_scipy() -> None:
    import scipy.linalg

    for seed in range(200):
        # forward substitution: L and b as printed in the question
        e = ex.forward_substitution_exercise(seed)
        L = _parse_tex_matrix(e.question)
        b = [
            float(Fraction(v))
            for v in e.question.split("b = (")[1].split(")")[0].split(", ")
        ]
        assert np.allclose(L, np.tril(L)) and np.all(np.diag(L) != 0)
        y = scipy.linalg.solve_triangular(L, b, lower=True)
        got = [float(f.answer) for f in e.fields]
        assert got == pytest.approx(y, abs=1e-12), seed

        # LU with partial pivoting: SciPy's A = P L U, so P^T A = L U
        e = ex.lu_with_pivoting(seed)
        A = np.array(e.data["A"], dtype=float)
        assert np.array_equal(_parse_tex_matrix(e.question), A)
        P, L, U = scipy.linalg.lu(A)
        get = {f.name: f.answer for f in e.fields}
        order = tuple(int(np.argmax(P[:, i])) + 1 for i in range(3))
        assert get["perm"] == order, seed
        assert [float(get[k]) for k in ("l21", "l31", "l32")] == pytest.approx(
            [L[1, 0], L[2, 0], L[2, 1]], abs=1e-12
        )
        assert [float(get[k]) for k in ("r11", "r22", "r33")] == pytest.approx(
            np.diag(U), abs=1e-12
        )


def test_divisions_and_products_by_negative_numbers_have_brackets() -> None:
    """'a_r2 / -8' in the complete-pivoting step: a negative divisor or
    factor needs brackets, which test_texts_have_no_doubled_signs misses;
    and '13 / 29/8' (13/(29/8) in the Newton square root) a fraction
    divisor. Every chapter ('(2 · -1)' in the Jacobi rotation)."""
    bare = re.compile(
        r"(?:[/·×]|\\cdot) ?[−\-]\d|(?<![\d)])\d+ / \d+/\d+"
    )  # '4 \cdot -4^2' (eigenvector sensitivity) reads as -64
    for name, gen in ALL:
        for seed in range(100):
            e = gen(seed)
            for text in (e.question, *e.steps):
                assert not bare.search(text), (name, seed, text)


# --- regressions from the chapter 5 and 6 audit ---


def test_euler_heun_and_ab2_steps_against_exact_formulas() -> None:
    """Euler, Heun (with its predictor) and AB2 in exact fractions, and no
    instance where the answers or the listed mistakes collapse."""
    zero_k1 = 0
    for seed in range(1000):
        e = ex.ode_one_step(seed)
        lam, g, y0, dt = (e.data[k] for k in ("lam", "g", "y0", "dt"))

        def f(t, y, lam=lam, g=g):
            return lam * y + g * t

        k1 = f(0, y0)
        k2 = f(dt, y0 + dt * k1)
        get = {fl.name: fl for fl in e.fields}
        assert get["euler"].answer == y0 + dt * k1, seed
        assert get["heun"].answer == y0 + dt / 2 * (k1 + k2), seed
        # k1 = 0 made Euler trivial and the predictor mistake the answer;
        # k2 = k1 made Heun's step Euler's
        assert k1 != 0 and k2 != k1, seed
        predictor = y0 + dt / 2 * (k1 + f(dt, y0))  # k2 taken at y0
        assert get["heun"].mistakes[0][0] == predictor != get["heun"].answer
        zero_k1 += y0 == 0

        e = ex.ab2_step(seed)
        lam, g, y0, dt, y1 = (e.data[k] for k in ("lam", "g", "y0", "dt", "y1"))
        f0, f1 = f(0, y0, lam, g), f(dt, y1, lam, g)
        assert f"y_1 = {ex.core._show(y1)}" in e.question
        assert e.fields[0].answer == y1 + dt * (3 * f1 - f0) / 2, seed
        assert f0 != f1, seed  # else AB2, the average and swapped weights agree
        assert len(e.fields[0].mistakes) == 2, seed
    assert zero_k1 == 0


def test_one_sweep_of_jacobi_and_gauss_seidel_and_one_cg_step_exactly() -> None:
    for seed in range(300):
        e = ex.jacobi_gauss_seidel(seed)
        A = [[Fraction(v) for v in row] for row in e.data["A"]]
        b = [Fraction(v) for v in e.data["b"]]
        assert np.array_equal(_parse_tex_matrix(e.question.split("$A =$ ")[1]), A)
        # from x = 0: Jacobi divides b by the diagonal; Gauss-Seidel is
        # forward substitution with the lower triangle
        jac = [b[i] / A[i][i] for i in range(3)]
        gs: list[Fraction] = []
        for i in range(3):
            gs.append((b[i] - sum(A[i][j] * gs[j] for j in range(i))) / A[i][i])
        get = {f.name: f.answer for f in e.fields}
        assert [get[f"J{i}"] for i in range(3)] == jac, seed
        assert [get[f"G{i}"] for i in range(3)] == gs, seed

        e = ex.cg_step(seed)
        A = [[Fraction(v) for v in row] for row in e.data["A"]]
        b = [Fraction(v) for v in e.data["b"]]
        Ab = [A[i][0] * b[0] + A[i][1] * b[1] for i in range(2)]
        alpha = (b[0] ** 2 + b[1] ** 2) / (b[0] * Ab[0] + b[1] * Ab[1])
        get = {f.name: f.answer for f in e.fields}
        assert get["alpha"] == alpha, seed
        assert (get["x1"], get["x2"]) == (alpha * b[0], alpha * b[1]), seed


def test_newton_square_root_wants_the_fraction_not_the_calculator_value() -> None:
    """The decimal tolerance accepted sqrt(a) itself as x2 (and for a = 17
    as x1): both boxes take only the exact fraction."""
    for seed in range(300):
        e = ex.newton_steps(seed)
        a, x0 = e.data["a"], Fraction(e.data["x0"])
        x1 = (x0 + a / x0) / 2
        x2 = (x1 + a / x1) / 2
        f1, f2 = e.fields
        assert (f1.answer, f2.answer) == (x1, x2), seed
        root = f"{math.sqrt(a):.10g}"
        for f in (f1, f2):
            if f.answer.denominator > 1:
                assert ex.check_field(f, root) is False, (seed, root)
                # the hint only if a normal box would have taken it
                near = ex.core._close(Fraction(root), f.answer)
                assert f.diagnose(root) == (ex.core.EXACT_HINT if near else None)
                assert f.diagnose(f"{float(f.answer) + 0.1234:.6f}") is None
                # its own decimal digits too, unless they are the exact value
                typed = f"{float(f.answer):.10g}"
                assert ex.check_field(f, typed) is (Fraction(typed) == f.answer)
            assert ex.check_field(f, ex.core._show(f.answer))
        # the divisor x1 in brackets: '13 / 29/8' read as 13/232
        assert f"{a} / {ex.core._pr(x1)})" in e.steps[2], e.steps[2]
        if x1.denominator > 1:
            assert f"{a} / ({ex.core._show(x1)})" in e.steps[2]


def test_a_rounded_value_typed_exactly_gets_a_hint() -> None:
    """'1741' for 8704/5 is wrong (only decimals get the tolerance) while
    '1741.0' passes; the integer gets a hint that it is rounded."""
    f = ex.Field("v", "v", (1664, Fraction(8704, 5), Fraction(45824, 25)), "vector")
    assert ex.check_field(f, "1664, 1741.0, 1833.0")
    assert ex.check_field(f, "1664, 1741, 1833") is False
    assert f.diagnose("1664, 1741, 1833") == ex.core.ROUNDED_HINT
    assert f.diagnose("1664, 1700, 1833") is None  # just wrong
    n = ex.Field("x", "x", Fraction(1601, 400), mistakes=((Fraction(4), "hint"),))
    assert n.diagnose("4") == "hint"  # a listed mistake keeps its own hint
    assert ex.Field("x", "x", Fraction(2001, 500)).diagnose("4") == (
        ex.core.ROUNDED_HINT
    )
    # every chapter-5 loan: the payments rounded to whole numbers
    hinted = 0
    for seed in range(200):
        e = ex.make("paying off a loan as Euler's method", seed)
        ys = next(f for f in e.fields if f.name == "ys")
        rounded = [round(v) for v in ys.answer]
        typed = ", ".join(str(v) for v in rounded)
        if any(r != v for r, v in zip(rounded, ys.answer, strict=True)):
            assert ex.check_field(ys, typed) is False
            pairs = zip(rounded, ys.answer, strict=True)
            if all(abs(r - v) <= v / 1000 for r, v in pairs):
                assert ys.diagnose(typed) == ex.core.ROUNDED_HINT, (seed, typed)
                hinted += 1
    assert hinted > 20


def test_vector_answers_are_shown_with_commas() -> None:
    """'3 30/7 165/28' read as the mixed number 3 30/7: every vector answer
    of every generator is shown with commas, and reads back as itself."""
    for name, gen in ALL:
        for seed in range(10):
            for f in gen(seed).fields:
                if f.kind == "vector" and len(f.answer) > 1:
                    assert f.display == ", ".join(ex.core._show(v) for v in f.answer), (
                        name,
                        seed,
                    )
                    assert ex.parse_vector(f.display) == list(f.answer)


def test_worksheets_spread_over_every_exercise_type() -> None:
    """The types of a chapter used to start at the first one whatever the
    seed, so a 6-exercise sheet never showed the later ones."""
    for chapter, gens in ex.GENERATORS.items():
        kinds = [gen(0).kind for gen in gens.values()]
        n = len(kinds)
        for count in (1, 3, 6):
            seen = set()
            for seed in range(n):
                sheet = [e.kind for e in ex.worksheet_exercises([chapter], count, seed)]
                assert sheet == [
                    e.kind for e in ex.worksheet_exercises([chapter], count, seed)
                ]
                assert len(set(sheet)) == min(count, n), (chapter, count, seed)
                seen.update(sheet)
                # the sheet samples the whole list: its types are spread
                # out, not a run of neighbours (gaps differ by at most 1)
                idx = sorted(kinds.index(k) for k in sheet)
                if 1 < count < n:
                    gaps = [
                        (j - i) % n for i, j in zip(idx, idx[1:] + idx[:1], strict=True)
                    ]
                    assert max(gaps) - min(gaps) <= 1, (chapter, count, seed, idx)
            assert seen == set(kinds), (chapter, count)  # seeds 0..n-1: all
        # a sheet with as many exercises as types has every type once
        assert sorted(e.kind for e in ex.worksheet_exercises([chapter], n, 5)) == (
            sorted(kinds)
        )
    # two chapters take turns; each chapter spreads its own exercises
    exs = ex.worksheet_exercises([5, 6], 12, seed=3)
    for chapter, part in ((5, exs[0::2]), (6, exs[1::2])):
        alone = ex.worksheet_exercises([chapter], 6, seed=3)
        assert [e.kind for e in part] == [e.kind for e in alone]
