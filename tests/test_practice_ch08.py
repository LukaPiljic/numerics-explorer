"""Tests for numprog.exercises.practice_ch08 (further chapter 8 generators).

The references rebuild the curves and orders from the rules the questions
state, independently of numprog.part1.ch08_hardware.
"""

from fractions import Fraction

import numpy as np
import pytest

from numprog.exercises import practice_ch08 as p8

SEEDS = range(300)


def _hilbert_by_rule(level: int) -> list[tuple[int, int]]:
    """The Hilbert curve exactly as the question describes it."""
    cells = [(0, 0), (1, 0), (1, 1), (0, 1)]
    s = 2
    for _ in range(level - 1):
        cells = (
            [(c, r) for r, c in cells]
            + [(r + s, c) for r, c in cells]
            + [(r + s, c + s) for r, c in cells]
            + [(s - 1 - c, s - 1 - r + s) for r, c in cells]
        )
        s *= 2
    return cells


def _peano_by_rule() -> list[tuple[int, int]]:
    """The level-2 Peano curve exactly as the question describes it."""
    level1 = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1), (0, 2), (1, 2), (2, 2)]
    cells = []
    for br, bc in level1:
        for r, c in level1:
            r = 2 - r if bc % 2 else r
            c = 2 - c if br % 2 else c
            cells.append((3 * br + r, 3 * bc + c))
    return cells


def _peano_steps_by_rule() -> list[tuple[int, int, int]]:
    out = []
    for j in range(3):
        for k in range(3) if j % 2 == 0 else range(2, -1, -1):
            for i in range(3) if (j + k) % 2 == 0 else range(2, -1, -1):
                out.append((i, k, j))
    return out


_LAYOUT = np.array([[0, 5, 6], [1, 4, 7], [2, 3, 8]])
_FLIPS = {"P": (0, 0), "Q": (0, 1), "R": (1, 0), "S": (1, 1)}


def _type_at(r: int, c: int) -> str:
    flips = (c % 2, r % 2)
    return next(k for k, v in _FLIPS.items() if v == flips)


def test_the_rules_in_the_questions_are_permutations_and_unit_steps() -> None:
    for cells, n in ((_hilbert_by_rule(3), 8), (_peano_by_rule(), 9)):
        assert sorted(cells) == [(r, c) for r in range(n) for c in range(n)]
        steps = np.abs(np.diff(np.array(cells), axis=0)).sum(axis=1)
        assert (steps == 1).all()


def test_sfc_position_agrees_with_the_stated_rule() -> None:
    kinds = set()
    for seed in SEEDS:
        e = p8.sfc_position(seed)
        level, (r, c), d = e.data["level"], e.data["cell"], e.data["d"]
        cells = (
            _hilbert_by_rule(level)
            if e.data["curve"] == "hilbert"
            else (_peano_by_rule())
        )
        assert cells[d] == (r, c)
        assert r != c and d > 1  # no trivial draw
        f = e.fields[0]
        if f.kind == "vector":
            assert f.answer == (Fraction(r), Fraction(c))
            assert str(d) in e.question
        else:
            assert f.answer == d
            assert f"({r}, {c})" in e.question
        assert all(isinstance(x, Fraction) for x in np.atleast_1d(f.answer))
        kinds.add((e.data["curve"], level, f.kind))
    assert kinds == {
        ("hilbert", 2, "number"),
        ("hilbert", 2, "vector"),
        ("hilbert", 3, "number"),
        ("hilbert", 3, "vector"),
        ("peano", 2, "number"),
        ("peano", 2, "vector"),
    }


def _morton(r: int, c: int, level: int) -> int:
    """Z-order position by hand: interleave the bits, the row bit high."""
    return sum(
        (((r >> b) & 1) << (2 * b + 1)) | (((c >> b) & 1) << (2 * b))
        for b in range(level)
    )


def test_sfc_position_knows_the_z_order_mistake() -> None:
    """The Morton value is computed here from the bits, and it gets its
    hint; when it coincides with the row/column swap or an off-by-one, the
    hint names both (the first listed mistake used to win alone)."""
    hits = 0
    for seed in range(1000):
        e = p8.sfc_position(seed)
        if e.data["curve"] != "hilbert":
            continue
        level, (r, c), d = e.data["level"], e.data["cell"], e.data["d"]
        cells = _hilbert_by_rule(level)
        f = e.fields[0]
        if f.kind == "number":
            others = {
                "row comes first": cells.index((c, r)),
                "count from 0": d + 1,
            }
            z = _morton(r, c, level)
        else:
            others = {"Row first": (c, r), "count from 0": cells[d - 1]}
            z = next(
                (rr, cc)
                for rr in range(2**level)
                for cc in range(2**level)
                if _morton(rr, cc, level) == d
            )
        if z == f.answer:
            continue
        hint = f.diagnose(f._typed(f._exact(z)))
        assert hint and "Morton" in hint, (seed, z)
        hits += 1
        for words, value in others.items():
            got = f.diagnose(f._typed(f._exact(value)))
            assert got and words in got, (seed, words, value, got)
            if value == z:
                assert "Morton" in got
    assert hits > 300


def test_hilbert_cell_steps_follow_the_announced_order() -> None:
    """The steps read the base-4 digits from the right and build the cell
    from a grid of side 1 up, showing each transform, as announced."""
    for seed in range(1000):
        e = p8.sfc_position(seed)
        if e.data["curve"] != "hilbert" or e.fields[0].kind != "vector":
            continue
        level, d = e.data["level"], e.data["d"]
        digits = [(d // 4**k) % 4 for k in range(level)]  # from the right
        assert "read the digits from the right" in e.steps[0]
        for k, (q, step) in enumerate(zip(digits, e.steps[1:], strict=True)):
            assert step.startswith(f"Digit {q} (") and f"side {2 ** (k + 1)}" in step
            if q == 0:
                assert "transpose" in step
            if q == 3:
                assert "(s−1−c, s−1−r)" in step
        r, c = e.data["cell"]
        assert e.steps[-1].endswith(f"({r}, {c}).")


def test_block_product_agrees_with_numpy() -> None:
    for seed in SEEDS:
        e = p8.block_product(seed)
        A, B = np.array(e.data["A"]), np.array(e.data["B"])
        P, Q = e.data["block"]
        C = A @ B
        block = C[2 * P - 2 : 2 * P, 2 * Q - 2 : 2 * Q].ravel()
        field = e.fields[0]
        assert field.answer == tuple(Fraction(int(x)) for x in block)
        assert np.count_nonzero(block) >= 3
        # the hint for B A is only kept where B A gives a different block
        BA = (B @ A)[2 * P - 2 : 2 * P, 2 * Q - 2 : 2 * Q].ravel()
        assert not np.array_equal(BA, block)
        n, leaf = e.data["n"], e.data["leaf"]
        assert e.fields[1].answer == (n // leaf) ** 3
        assert np.abs(A).max() <= 3 and np.abs(B).max() <= 3


def test_peano_product_step_agrees_with_the_stated_rule() -> None:
    steps = _peano_steps_by_rule()
    # the stated order is a unit-step walk with unit steps in every layout
    walk = np.array(steps)
    assert (np.abs(np.diff(walk, axis=0)).sum(axis=1) == 1).all()
    for a, b in ((0, 1), (1, 2), (0, 2)):
        pos = _LAYOUT[walk[:, a], walk[:, b]]
        assert set(np.diff(pos)) <= {-1, 0, 1}
    seen = set()
    for seed in SEEDS:
        e = p8.peano_product_step(seed)
        t = e.data["t"]
        i, k, j = steps[t]
        assert e.fields[0].answer == (i, k, j)
        assert e.fields[1].answer == (_LAYOUT[i, k], _LAYOUT[k, j], _LAYOUT[i, j])
        seen.add(t)
    assert seen == set(range(1, 27))


def test_peano_block_types_agree_with_the_stated_rule() -> None:
    variants = set()
    for seed in SEEDS:
        e = p8.peano_block_types(seed)
        answers = {f.name: f.answer for f in e.fields}
        if e.data["variant"] == "positions":
            bi, bk, bj = e.data["blocks"]
            assert answers == {
                "a": _type_at(bi, bk),
                "b": _type_at(bk, bj),
                "c": _type_at(bi, bj),
            }
        else:
            a, b = e.data["types"]
            found = {
                _type_at(bi, bj)
                for bi in range(3)
                for bk in range(3)
                for bj in range(3)
                if _type_at(bi, bk) == a and _type_at(bk, bj) == b
            }
            assert found == {answers["c"]}  # the pair occurs, C's type is unique
        variants.add(e.data["variant"])
    assert variants == {"positions", "rule"}


_INTEGER_GENERATORS = [
    g for g in p8.GENERATORS[8].values() if g is not p8.matvec_matmul_intensity
]


@pytest.mark.parametrize("gen", _INTEGER_GENERATORS)
def test_answers_are_small_integers_or_types(gen) -> None:
    for seed in SEEDS:
        e = gen(seed)
        for f in e.fields:
            if f.kind == "choice":
                assert f.answer in "PQRS" and f.options == ("P", "Q", "R", "S")
                continue
            values = f.answer if f.kind == "vector" else (f.answer,)
            for v in values:
                assert isinstance(v, Fraction) and v.denominator == 1
                assert abs(v) < 1000
        responses = {g.name: g.display for g in e.fields}
        assert all(e.check(responses).values())


def test_sparse_block_products_agree_with_a_count_by_hand() -> None:
    lefts, zeros = set(), set()
    for seed in SEEDS:
        e = p8.sparse_block_products(seed)
        pa, pb = e.data["A"], e.data["B"]
        # the rule of the question: an update is left when both blocks are 1
        left = sum(
            pa[i][k] * pb[k][j] for i in range(3) for k in range(3) for j in range(3)
        )
        zero = sum(
            all(pa[i][k] * pb[k][j] == 0 for k in range(3))
            for i in range(3)
            for j in range(3)
        )
        answers = {f.name: f.answer for f in e.fields}
        assert answers == {"left": left, "zero": zero}
        # the patterns are shown in the question, row by row
        for pattern in (pa, pb):
            assert " \\\\ ".join(" & ".join(map(str, r)) for r in pattern) in e.question
        # some update is skipped for a zero in A and in B at once
        assert left > 27 - 3 * (9 - sum(map(sum, pa))) - 3 * (9 - sum(map(sum, pb)))
        lefts.add(left)
        zeros.add(zero)
    assert len(lefts) >= 8 and len(zeros) >= 3


def test_sparse_block_products_knows_the_hidden_zero_block() -> None:
    # a zero block of C with neither row i of A nor column j of B all zero
    hits = 0
    for seed in SEEDS:
        e = p8.sparse_block_products(seed)
        zero_field = e.fields[1]
        hints = [h for _, h in zero_field.mistakes]
        if any("even if neither" in h for h in hints):
            hits += 1
            wrong = zero_field.mistakes[0][0]
            assert e.hints({"zero": str(wrong)})["zero"].startswith("$C_{ij}$")
    assert hits >= 20


def test_matvec_matmul_intensity_agrees_with_closed_forms() -> None:
    kinds = set()
    for seed in SEEDS:
        e = p8.matvec_matmul_intensity(seed)
        n, peak, bw = e.data["n"], e.data["peak"], e.data["bw"]
        iv = Fraction(2 * n * n, 8 * (n * n + 2 * n))
        im = Fraction(2 * n**3, 24 * n * n)
        answers = {f.name: f.answer for f in e.fields}
        assert answers == {
            "iv": iv,
            "im": im,
            "rv": min(Fraction(peak), iv * bw),
            "rm": min(Fraction(peak), im * bw),
        }
        assert iv < Fraction(1, 4) and iv == Fraction(n, 4 * (n + 2))
        assert all(f.answer.denominator <= 1000 for f in e.fields)
        kinds.add(im * bw >= peak)
    assert kinds == {True, False}  # matmul is compute-bound in some draws only
