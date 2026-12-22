"""Further practice generators of chapter 8 (see the package docstring).

Hand calculations around space-filling curves and the block-recursive
matrix product: the position of a cell on the Hilbert or Peano curve (and
the cell at a position), one block of a 2 x 2 block product and the number
of block products of the recursion, the update order of the Peano product
on 3 x 3 matrices stored along the Peano curve, the block types of the
Peano product, the block products a block-sparse product can skip, and
the arithmetic intensity of a matrix-vector against a matrix-matrix
product on a roofline.

All numbers are small integers, except the intensities and roofline
values of the last exercise (small exact fractions). The answers come
from the package (hilbert_index, hilbert_coords, peano_curve,
peano_curve_3d, peano_block_type, peano_product_type, matmul_recursive,
recursive_leaf_order, matmul_peano, kernel_counts, roofline); the worked
steps redo the calculation by hand, and the tests check that both agree.
"""

from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import Exercise, Field, _pick, _show, _tex_mat
from numprog.part1.ch08_hardware import hardware as hw
from numprog.part1.ch08_hardware import sfc

F = Fraction

_QUADRANTS = ("top left", "bottom left", "bottom right", "top right")


def _vec_text(v) -> str:
    return "(" + ", ".join(str(int(x)) for x in v) + ")"


# --------------------------------------------------------------------------
# Position on a space-filling curve
# --------------------------------------------------------------------------

_HILBERT_RULE = (
    "The Hilbert curve of level 1 visits the cells (0, 0), (1, 0), (1, 1), "
    "(0, 1) of a $2 \\times 2$ grid (row, column; rows counted from the top, "
    "both from 0). The curve of level $L + 1$ on a grid of side $2s$, "
    "$s = 2^L$, runs through the quadrants top left, bottom left, bottom "
    "right, top right, each holding a copy of level $L$: transposed in the "
    "top left, $(r, c) \\to (c, r)$, shifted unchanged in the two bottom "
    "quadrants, and transposed across the other diagonal in the top right, "
    "$(r, c) \\to (s-1-c, s-1-r)$, before shifting."
)

_PEANO_RULE = (
    "The Peano curve of level 1 numbers a $3 \\times 3$ grid down the first "
    "column, up the second and down the third: "
    "$\\begin{pmatrix} 0 & 5 & 6 \\\\ 1 & 4 & 7 \\\\ 2 & 3 & 8 \\end{pmatrix}$. "
    "Level 2 cuts the $9 \\times 9$ grid into $3 \\times 3$ blocks, visits "
    "the blocks in the same order and numbers each block like level 1, "
    "but with its rows reversed when its block column is odd and its "
    "columns reversed when its block row is odd (rows and columns counted "
    "from 0, rows from the top)."
)


def _hilbert_index_steps(r: int, c: int, level: int) -> tuple[int, list[str]]:
    """Position of (r, c) on the Hilbert curve, quadrant by quadrant."""
    steps, d = [], 0
    s = 2 ** (level - 1)
    while s >= 1:
        bottom, right = r >= s, c >= s
        q = (1 if not right else 2) if bottom else (0 if not right else 3)
        lr, lc = r - s * bottom, c - s * right
        if q == 0:
            nr, nc = lc, lr
        elif q == 3:
            nr, nc = s - 1 - lc, s - 1 - lr
        else:
            nr, nc = lr, lc
        d += q * s * s
        tail = (
            f"; inside it the cell is ({lr}, {lc}), which is cell ({nr}, {nc}) "
            f"of the copy of the curve of side {s}"
            if s > 1
            else ""
        )
        steps.append(
            f"Grid of side {2 * s}: ({r}, {c}) lies in the {_QUADRANTS[q]} "
            f"quadrant, number {q}, so add {q} · {s * s} = {q * s * s}{tail}."
        )
        r, c, s = nr, nc, s // 2
    return d, steps


def _hilbert_cell_steps(d: int, level: int) -> tuple[tuple[int, int], list[str]]:
    """Cell at position d on the Hilbert curve: base-4 digits, then back up."""
    digits = [(d // 4**e) % 4 for e in range(level - 1, -1, -1)]
    steps = [
        f"Write {d} in base 4: {''.join(map(str, digits))}. Each digit names a "
        "quadrant (0 top left, 1 bottom left, 2 bottom right, 3 top right), "
        "the first one of the whole grid. Build the cell from the smallest "
        "grid up: read the digits from the right, starting at (0, 0) on a "
        "grid of side 1, and apply the transform of each quadrant."
    ]
    r, c = 0, 0  # the cell on a grid of side 1
    s = 1
    for q in reversed(digits):
        rows, cols = f"{s} row{'s' * (s > 1)}", f"{s} column{'s' * (s > 1)}"
        if q == 0:
            nr, nc = c, r
            how = f"transpose: (r, c) → (c, r) gives ({nr}, {nc})"
        elif q == 1:
            nr, nc = r + s, c
            how = f"shift {rows} down: ({nr}, {nc})"
        elif q == 2:
            nr, nc = r + s, c + s
            how = f"shift {rows} down and {cols} right: ({nr}, {nc})"
        else:
            tr, tc = s - 1 - c, s - 1 - r
            nr, nc = tr, tc + s
            how = (
                f"(r, c) → (s−1−c, s−1−r) with s = {s} gives ({tr}, {tc}), then "
                f"shift {cols} right: ({nr}, {nc})"
            )
        steps.append(
            f"Digit {q} ({_QUADRANTS[q]}) on the grid of side {2 * s}: "
            f"from ({r}, {c}), {how}."
        )
        r, c, s = nr, nc, 2 * s
    return (r, c), steps


def _peano_position(r: int, c: int) -> tuple[int, list[str]]:
    """Position of (r, c) on the level-2 Peano curve, with the steps."""
    br, bc, lr, lc = r // 3, c // 3, r % 3, c % 3
    q = 3 * bc + (br if bc % 2 == 0 else 2 - br)
    rr = 2 - lr if bc % 2 else lr
    cc = 2 - lc if br % 2 else lc
    p = 3 * cc + (rr if cc % 2 == 0 else 2 - rr)
    flips = [w for w, f in (("rows", bc % 2), ("columns", br % 2)) if f]
    how = "reversed " + " and ".join(flips) if flips else "no reversal"
    return 9 * q + p, [
        f"Block ({br}, {bc}) is number {q} in the level-1 order: positions "
        f"{9 * q} to {9 * q + 8}.",
        f"Inside the block the cell is ({lr}, {lc}); the block has {how}, so "
        f"it sits where level 1 has ({rr}, {cc}), number {p}.",
        f"Position: 9 · {q} + {p} = {9 * q + p}.",
    ]


def _merged(*mistakes):
    """Typical mistakes with equal values joined into one hint: Field keeps
    only the first hint of a value, and a student who swapped row and
    column must not be told only about the Z-order curve."""
    out: dict[object, str] = {}
    for value, hint in mistakes:
        key = tuple(F(v) for v in value) if isinstance(value, tuple) else F(value)
        out[key] = f"{out[key]} Or: {hint}" if key in out else hint
    return tuple(out.items())


def sfc_position(seed: int) -> Exercise:
    """Position of a cell on the Hilbert or Peano curve, or the cell at a position."""
    rng = np.random.default_rng(seed)
    curve = _pick(rng, ["hilbert", "hilbert", "peano"])
    ask_index = bool(rng.integers(0, 2))
    if curve == "hilbert":
        level = int(_pick(rng, [2, 3]))
        N = 2**level
        rule, name = _HILBERT_RULE, "Hilbert"
    else:
        level, N = 2, 9
        rule, name = _PEANO_RULE, "Peano"
    index = (
        hw.visit_index(hw.peano_curve(2))
        if curve == "peano"
        else hw.visit_index(hw.hilbert_curve(level))
    )
    while True:  # a cell away from the start, not on the main diagonal
        r, c = (int(x) for x in rng.integers(0, N, 2))
        if r != c and index[r, c] > 1:
            break
    d = int(index[r, c])
    if curve == "hilbert":
        d_lib = int(hw.hilbert_index(r, c, level))
        cell_lib = tuple(int(x) for x in hw.hilbert_coords(d, level))
        wrong_d = int(hw.morton_index(r, c, level))
        wrong_cell = tuple(int(x) for x in hw.morton_coords(d, level))
        d_hand, d_steps = _hilbert_index_steps(r, c, level)
        cell_hand, cell_steps = _hilbert_cell_steps(d, level)
        lost = "That is the Z-order (Morton) position: the Hilbert curve turns "
        lost += "its top quadrants, so transform the cell into each copy."
    else:
        d_lib = d
        cell_lib = tuple(int(x) for x in hw.peano_curve(2)[d])
        q, p = divmod(d, 9)
        plain = sfc.peano_curve(1)
        br, bc = (int(x) for x in plain[q])
        lr, lc = (int(x) for x in plain[p])
        wrong_d = 9 * q + int(sfc.visit_index(plain)[r % 3, c % 3])
        wrong_cell = (3 * br + lr, 3 * bc + lc)
        d_hand, d_steps = _peano_position(r, c)
        rr = 2 - lr if bc % 2 else lr
        cc = 2 - lc if br % 2 else lc
        cell_hand = (3 * br + rr, 3 * bc + cc)
        cell_steps = [
            f"{d} = 9 · {q} + {p}: block number {q}, which is block ({br}, {bc}), "
            f"and number {p} inside it, which is ({lr}, {lc}) in level 1.",
            f"Block ({br}, {bc}) reverses "
            + (
                "nothing"
                if not (bc % 2 or br % 2)
                else " and ".join(
                    w for w, f in (("its rows", bc % 2), ("its columns", br % 2)) if f
                )
            )
            + f", so the cell inside it is ({rr}, {cc}).",
            f"Cell: ({3 * br} + {rr}, {3 * bc} + {cc}) = {_vec_text(cell_hand)}.",
        ]
        lost = "Inside a block the numbering is reversed in the rows when the "
        lost += "block column is odd and in the columns when the block row is odd."
    assert d_hand == d_lib and cell_hand == cell_lib == (r, c)
    grid = f"{N} \\times {N}"
    if ask_index:
        question = (
            f"{rule} Give the position (counted from 0) of the cell $({r}, {c})$ "
            f"on the {name} curve of the ${grid}$ grid."
        )
        fields = (
            Field(
                "d",
                f"position of $({r}, {c})$",
                F(d_lib),
                mistakes=_merged(
                    (
                        F(int(index[c, r])),
                        "That is the position of $(c, r)$: the row comes first.",
                    ),
                    (F(d_lib + 1), "Positions count from 0: the first cell is 0."),
                    (F(wrong_d), lost),
                ),
            ),
        )
        steps: tuple[str, ...] = tuple(d_steps)
        if curve == "hilbert":
            steps += (f"Position: the sum of the offsets, {d_lib}.",)
    else:
        question = (
            f"{rule} Which cell (row, column) has position {d} (counted from 0) "
            f"on the {name} curve of the ${grid}$ grid?"
        )
        fields = (
            Field(
                "cell",
                f"cell at position {d}",
                cell_lib,
                "vector",
                mistakes=_merged(
                    ((c, r), "Row first, then column; rows count from the top."),
                    (
                        tuple(
                            int(x)
                            for x in (
                                hw.peano_curve(2)
                                if curve == "peano"
                                else hw.hilbert_curve(level)
                            )[d - 1]
                        ),
                        "Positions count from 0: position 0 is the first cell.",
                    ),
                    (wrong_cell, lost),
                ),
            ),
        )
        steps = tuple(cell_steps)
    return Exercise(
        kind="sfc_position",
        title="Position on a space-filling curve",
        data={"curve": curve, "level": level, "cell": (r, c), "d": d},
        question=question,
        fields=fields,
        steps=steps,
        seed=seed,
    )


# --------------------------------------------------------------------------
# The 2 x 2 block product and the size of the recursion
# --------------------------------------------------------------------------


def _blk(M, p: int, q: int):
    return M[2 * p : 2 * p + 2, 2 * q : 2 * q + 2]


def block_product(seed: int) -> Exercise:
    """One block of C = AB from 2 x 2 blocks, and the leaf count of the recursion."""
    rng = np.random.default_rng(seed)
    while True:
        A = rng.integers(-3, 4, (4, 4))
        B = rng.integers(-3, 4, (4, 4))
        p, q = (int(x) for x in rng.integers(0, 2, 2))
        C = hw.matmul_recursive(A, B, leaf=1).astype(np.int64)
        block = _blk(C, p, q)
        reverse = _blk(B @ A, p, q)
        first = _blk(A, p, 0) @ _blk(B, 0, q)
        if (
            np.count_nonzero(block) >= 3
            and not np.array_equal(block, reverse)
            and not np.array_equal(block, first)
        ):
            break
    depth = int(_pick(rng, [2, 3]))
    leaf = int(_pick(rng, [2, 4, 8]))
    n = leaf * 2**depth
    leaves = len(hw.recursive_leaf_order(n, leaf))
    P, Q = p + 1, q + 1
    terms = [(_blk(A, p, s), _blk(B, s, q)) for s in (0, 1)]
    prods = [a @ b for a, b in terms]

    def vec(M) -> tuple[int, ...]:
        return tuple(int(x) for x in np.asarray(M).ravel())

    blocks_hint = (
        "That counts the blocks of C. Each of them also needs every block of "
        "the k range: 8 products per split."
    )
    add_hint = "Every split multiplies the number of products by 8, it does not add 8."
    if 4**depth == 8 * depth:  # depth 2: both wrong counts are 16
        leaf_mistakes = ((F(4**depth), f"{blocks_hint} {add_hint}"),)
    else:
        leaf_mistakes = ((F(4**depth), blocks_hint), (F(8 * depth), add_hint))

    return Exercise(
        kind="block_product",
        title="A block of a block product",
        data={"A": A.tolist(), "B": B.tolist(), "block": (P, Q), "n": n, "leaf": leaf},
        question=(
            f"Split $A = {_tex_mat(A.tolist())}$ and "
            f"$B = {_tex_mat(B.tolist())}$ into $2 \\times 2$ blocks "
            "$A_{11}, A_{12}, A_{21}, A_{22}$ (and the same for $B$). (a) Compute "
            f"the block $C_{{{P}{Q}}}$ of $C = AB$; type its entries row by row. "
            f"(b) A recursive product of two ${n} \\times {n}$ matrices splits "
            "every matrix into $2 \\times 2$ blocks and recurses on the block "
            f"products until the blocks have side {leaf}. How many products of "
            f"${leaf} \\times {leaf}$ blocks does it perform?"
        ),
        fields=(
            Field(
                "block",
                f"(a) $C_{{{P}{Q}}}$, row by row",
                vec(block),
                "vector",
                mistakes=(
                    (
                        vec(reverse),
                        "Block products do not commute: "
                        f"$C_{{{P}{Q}}} = A_{{{P}1}} B_{{1{Q}}} + "
                        f"A_{{{P}2}} B_{{2{Q}}}$, A on the left.",
                    ),
                    (
                        vec(first),
                        "Each block of C is a sum of two block products, one "
                        "for each block of the k range.",
                    ),
                ),
            ),
            Field(
                "leaves",
                "(b) number of block products",
                F(leaves),
                mistakes=leaf_mistakes,
            ),
        ),
        steps=(
            f"$C_{{{P}{Q}}} = A_{{{P}1}} B_{{1{Q}}} + A_{{{P}2}} B_{{2{Q}}}$, the "
            "2 × 2 product rule with blocks in place of numbers (A stays on the "
            "left).",
            f"$A_{{{P}1}} B_{{1{Q}}} = {_tex_mat(terms[0][0].tolist())} "
            f"{_tex_mat(terms[0][1].tolist())} = {_tex_mat(prods[0].tolist())}$.",
            f"$A_{{{P}2}} B_{{2{Q}}} = {_tex_mat(terms[1][0].tolist())} "
            f"{_tex_mat(terms[1][1].tolist())} = {_tex_mat(prods[1].tolist())}$.",
            f"Sum: $C_{{{P}{Q}}} = {_tex_mat(block.tolist())}$.",
            f"(b) Each split turns one product into 8 block products (4 blocks "
            f"of C, 2 of the k range each). From side {n} to side {leaf} takes "
            f"{depth} splits: $8^{{{depth}}} = {leaves}$ products, the same "
            f"$({n}/{leaf})^3$ as a blocked loop with tiles of side {leaf}.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# The Peano product on 3 x 3 matrices
# --------------------------------------------------------------------------

_PEANO_LAYOUT = (
    "$\\begin{pmatrix} 0 & 5 & 6 \\\\ 1 & 4 & 7 \\\\ 2 & 3 & 8 \\end{pmatrix}$"
)


def peano_product_step(seed: int) -> Exercise:
    """Indices and Peano addresses of one update of the 3 x 3 Peano product."""
    rng = np.random.default_rng(seed)
    t = int(rng.integers(1, 27))
    order = hw.peano_curve_3d(1)
    index = hw.visit_index(hw.peano_curve(1))
    i, k, j = (int(x) for x in order[t])
    pos = (int(index[i, k]), int(index[k, j]), int(index[i, j]))
    rowmajor = (3 * i + k, 3 * k + j, 3 * i + j)
    prev = (int(x) for x in order[t - 1])
    pi_, pk, pj = prev
    ppos = (int(index[pi_, pk]), int(index[pk, pj]), int(index[pi_, pj]))
    k_dir = "up (0, 1, 2)" if j % 2 == 0 else "down (2, 1, 0)"
    i_dir = "up" if (k + j) % 2 == 0 else "down"
    return Exercise(
        kind="peano_product_step",
        title="Peano order of a small product",
        data={"t": t},
        question=(
            "Three $3 \\times 3$ matrices $A$, $B$, $C$ are stored along the Peano "
            "curve: element $(r, c)$ of each (indices from 0) sits at the "
            f"position given by entry $(r, c)$ of {_PEANO_LAYOUT}. The 27 updates "
            "$c_{ij} \\leftarrow c_{ij} + a_{ik} b_{kj}$ of $C = AB$ run in "
            "Peano order: $j$ is the slowest index and counts 0, 1, 2; for each "
            "$j$, $k$ counts up 0, 1, 2 when $j$ is even and down 2, 1, 0 when "
            "$j$ is odd; for each $(j, k)$, $i$ counts up when $j + k$ is even "
            "and down "
            f"when it is odd. Steps are counted from 0. (a) Which $(i, k, j)$ "
            f"does step {t} use? (b) At which positions are its $a_{{ik}}$, "
            "$b_{kj}$ and $c_{ij}$ stored?"
        ),
        fields=(
            Field(
                "ikj",
                f"(a) $(i, k, j)$ of step {t}",
                (i, k, j),
                "vector",
                mistakes=(
                    ((i, j, k), "Give the indices in the order i, k, j."),
                    (
                        tuple(int(x) for x in order[t - 1]),
                        "Steps count from 0: step 0 is (0, 0, 0).",
                    ),
                ),
            ),
            Field(
                "pos",
                "(b) positions of $a_{ik}$, $b_{kj}$, $c_{ij}$",
                pos,
                "vector",
                mistakes=(
                    (
                        rowmajor,
                        "Those are row-major positions $3r + c$; the matrices "
                        "are stored along the Peano curve.",
                    ),
                    (
                        (pos[0], pos[2], pos[1]),
                        "B is indexed $(k, j)$ and C $(i, j)$.",
                    ),
                ),
            ),
        ),
        steps=(
            f"Each value of j takes 9 steps: {t} = 9 · {t // 9} + {t % 9}, so "
            f"j = {j}, and step {t} is step {t % 9} of the 9 steps of j = {j}.",
            f"For j = {j}, k counts {k_dir}; each value of k takes 3 steps: "
            f"{t % 9} = 3 · {(t % 9) // 3} + {t % 3}, the k value number "
            f"{(t % 9) // 3} (from 0), so k = {k}.",
            f"For (j, k) = ({j}, {k}), $j + k$ is {'even' if i_dir == 'up' else 'odd'}"
            f" and i counts {i_dir}; step {t % 3} of the three gives i = {i}. "
            f"(i, k, j) = ({i}, {k}, {j}).",
            f"Positions from the table: $a_{{{i}{k}}}$ at {pos[0]}, "
            f"$b_{{{k}{j}}}$ at {pos[1]}, $c_{{{i}{j}}}$ at {pos[2]}. The step "
            f"before used {_vec_text(ppos)}: every matrix moved by at most one "
            "position, the point of storing and computing along the same curve.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Block types of the Peano product
# --------------------------------------------------------------------------

_TYPES = ("P", "Q", "R", "S")
_TYPE_RULE = (
    "A matrix stored along the Peano curve of side 9 consists of $3 \\times 3$ "
    "blocks, each a copy of the level-1 numbering of type P (as it is), Q "
    "(columns reversed), R (rows reversed) or S (both). The block at block "
    "position $(r, c)$ (from 0) reverses its rows when $c$ is odd and its "
    "columns when $r$ is odd."
)


def _swap_qr(x: str) -> str:
    return {"Q": "R", "R": "Q"}.get(x, x)


def peano_block_types(seed: int) -> Exercise:
    """Types of the A, B and C blocks of one block update of the Peano product."""
    rng = np.random.default_rng(seed)
    if bool(rng.integers(0, 2)):
        while True:
            bi, bk, bj = (int(x) for x in rng.integers(0, 3, 3))
            if len({bi, bk, bj}) > 1:
                break
        a = hw.peano_block_type(bi, bk)
        b = hw.peano_block_type(bk, bj)
        c = hw.peano_block_type(bi, bj)
        assert hw.peano_product_type(a, b) == c

        def why(r: int, col: int, name: str) -> str:
            rows = "rows reversed" if col % 2 else "rows kept"
            cols = "columns reversed" if r % 2 else "columns kept"
            return f"{name} block ({r}, {col}): {rows}, {cols}"

        fields = tuple(
            Field(
                key,
                f"type of the {key.upper()} block",
                ans,
                "choice",
                mistakes=(
                    (
                        _swap_qr(ans),
                        "Rows are reversed when the block *column* is odd, "
                        "columns when the block *row* is odd.",
                    ),
                ),
                options=_TYPES,
            )
            for key, ans in (("a", a), ("b", b), ("c", c))
        )
        return Exercise(
            kind="peano_block_types",
            title="Block types of the Peano product",
            data={"variant": "positions", "blocks": (bi, bk, bj)},
            question=(
                f"{_TYPE_RULE} The Peano product of two such matrices performs "
                "the block update $C_{ij} \\leftarrow C_{ij} + A_{ik} B_{kj}$ with "
                f"block indices $(i, k, j) = ({bi}, {bk}, {bj})$. Give the types "
                "(P, Q, R or S) of the $A$, $B$ and $C$ blocks involved."
            ),
            fields=fields,
            steps=(
                why(bi, bk, "A") + f": type {a}.",
                why(bk, bj, "B") + f": type {b}.",
                why(bi, bj, "C") + f": type {c}.",
                "Check with the rule of the product: A's rows and B's columns "
                f"are both {'reversed' if bk % 2 else 'kept'} (block index "
                f"k = {bk}), C takes its rows from B and its columns from A: "
                f"{a}{b} → {c}.",
            ),
            seed=seed,
        )
    # admissible pairs: A's row reversal equals B's column reversal
    rules = [
        (a, b)
        for a in _TYPES
        for b in _TYPES
        if hw.PEANO_TYPES[a][0] == hw.PEANO_TYPES[b][1]
    ]
    a, b = rules[int(rng.integers(0, len(rules)))]
    c = hw.peano_product_type(a, b)
    a_rows, a_cols = hw.PEANO_TYPES[a]
    b_rows, b_cols = hw.PEANO_TYPES[b]
    swapped = next(k for k, v in hw.PEANO_TYPES.items() if v == (a_rows, b_cols))

    def words(rows: bool, cols: bool) -> str:
        return (
            f"rows {'reversed' if rows else 'kept'}, "
            f"columns {'reversed' if cols else 'kept'}"
        )

    return Exercise(
        kind="peano_block_types",
        title="Block types of the Peano product",
        data={"variant": "rule", "types": (a, b)},
        question=(
            f"{_TYPE_RULE} In a block update $C_{{ij}} \\leftarrow C_{{ij}} + "
            f"A_{{ik}} B_{{kj}}$ of the Peano product, the $A$ block has type {a} "
            f"and the $B$ block type {b}. Which type does the $C$ block have?"
        ),
        fields=(
            Field(
                "c",
                "type of the C block",
                c,
                "choice",
                mistakes=(
                    (
                        swapped,
                        "C shares the index i with A, but A's rows are reversed "
                        "by the block column k, C's by the block column j: C "
                        "reverses its rows like B and its columns like A.",
                    ),
                ),
                options=_TYPES,
            ),
        ),
        steps=(
            f"A ({a}): {words(a_rows, a_cols)}. B ({b}): {words(b_rows, b_cols)}.",
            "A block at block position (r, c) reverses its rows when c is odd "
            "and its columns when r is odd. A at (i, k): rows by k, columns by "
            "i. B at (k, j): rows by j, columns by k. C at (i, j): rows by j, "
            "columns by i.",
            f"So C reverses its rows like B ({'yes' if b_rows else 'no'}) and its "
            f"columns like A ({'yes' if a_cols else 'no'}): type {c}. (A's rows "
            "and B's columns both follow k, which is why they agree.)",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Zero blocks: which block products a block-sparse product skips
# --------------------------------------------------------------------------


def sparse_block_products(seed: int) -> Exercise:
    """Surviving block products and zero blocks of C = AB from block patterns."""
    rng = np.random.default_rng(seed)
    while True:
        pa = rng.random((3, 3)) < 0.6
        pb = rng.random((3, 3)) < 0.6
        za, zb = int((~pa).sum()), int((~pb).sum())
        both = int(sum((~pa[:, k]).sum() * (~pb[k, :]).sum() for k in range(3)))
        work = pa.astype(int) @ pb.astype(int)  # products left per block of C
        if 2 <= za <= 5 and 2 <= zb <= 5 and both > 0 and 1 <= (work == 0).sum() <= 4:
            break
    side = int(_pick(rng, [2, 3]))
    # numbers in the non-zero blocks: positive, so nothing cancels
    A = np.kron(pa, np.ones((side, side), dtype=np.int64)) * rng.integers(
        1, 5, (3 * side, 3 * side)
    )
    B = np.kron(pb, np.ones((side, side), dtype=np.int64)) * rng.integers(
        1, 5, (3 * side, 3 * side)
    )
    C = hw.matmul_peano(A, B, leaf=side)
    zero_c = C.reshape(3, side, 3, side).any(axis=(1, 3)) == 0
    assert np.array_equal(zero_c, work == 0)
    left = int(work.sum())
    n_zero_c = int(zero_c.sum())
    col_a = [int(pa[:, k].sum()) for k in range(3)]
    row_b = [int(pb[k, :].sum()) for k in range(3)]
    assert left == sum(x * y for x, y in zip(col_a, row_b, strict=True))
    # C_ij is zero because row i of A or column j of B is all zero ...
    obvious = int(
        sum(
            1
            for i in range(3)
            for j in range(3)
            if not pa[i].any() or not pb[:, j].any()
        )
    )
    zero_list = ", ".join(
        f"$C_{{{i + 1}{j + 1}}}$" for i in range(3) for j in range(3) if zero_c[i, j]
    )
    return Exercise(
        kind="sparse_block_products",
        title="Skipping zero blocks",
        data={"A": pa.astype(int).tolist(), "B": pb.astype(int).tolist()},
        question=(
            "Two matrices are split into $3 \\times 3$ blocks of side "
            f"{side}. In the patterns below a 1 marks a block that holds "
            "non-zero numbers and a 0 a block that is entirely zero: "
            f"$A: {_tex_mat(pa.astype(int).tolist())}$, "
            f"$B: {_tex_mat(pb.astype(int).tolist())}$. The block product "
            "$C = AB$ performs the 27 block updates "
            "$C_{ij} \\leftarrow C_{ij} + A_{ik} B_{kj}$ but skips every "
            "update in which $A_{ik}$ or $B_{kj}$ is a zero block. "
            "(a) How many block updates are left? (b) How many blocks of "
            "$C$ are zero blocks (assume no cancellation)?"
        ),
        fields=(
            Field(
                "left",
                "(a) block updates left",
                F(left),
                mistakes=(
                    (
                        F(27 - 3 * za - 3 * zb),
                        "An update with a zero block in A *and* in B was "
                        "subtracted twice; count, for each k, the non-zero "
                        "blocks in column k of A times those in row k of B.",
                    ),
                    (
                        F(9 - n_zero_c),
                        "That counts the non-zero blocks of C; each of them "
                        "needs one update for every k whose two blocks are "
                        "non-zero.",
                    ),
                ),
            ),
            Field(
                "zero",
                "(b) zero blocks of $C$",
                F(n_zero_c),
                mistakes=(
                    (
                        F(obvious),
                        "$C_{ij}$ is also zero when every k has a zero block "
                        "in $A_{ik}$ or in $B_{kj}$, even if neither row i of "
                        "A nor column j of B is all zero.",
                    ),
                ),
            ),
        ),
        steps=(
            "The update $C_{ij} \\leftarrow C_{ij} + A_{ik} B_{kj}$ is left "
            "exactly when $A_{ik}$ and $B_{kj}$ are both non-zero. For a "
            "fixed k this pairs every non-zero block of column k of A with "
            "every non-zero block of row k of B.",
            "Column k of A has "
            + ", ".join(f"{x}" for x in col_a)
            + " non-zero blocks (k = 1, 2, 3), row k of B has "
            + ", ".join(f"{x}" for x in row_b)
            + ": "
            + " + ".join(f"{x} · {y}" for x, y in zip(col_a, row_b, strict=True))
            + f" = {left} updates left of 27.",
            "$C_{ij}$ is a zero block when no k has both $A_{ik}$ and "
            f"$B_{{kj}}$ non-zero: {zero_list}, {n_zero_c} block(s). This is "
            "the pattern of the Boolean product of the two patterns.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Matrix-vector against matrix-matrix product on a roofline
# --------------------------------------------------------------------------


def matvec_matmul_intensity(seed: int) -> Exercise:
    """Intensities of y = Ax and C = AB, and their roofline bounds."""
    rng = np.random.default_rng(seed)
    n = int(_pick(rng, [8, 18, 38, 48, 98, 198]))
    peak = int(_pick(rng, [32, 48, 64, 96, 128]))
    bw = int(_pick(rng, [8, 16, 20, 32]))
    fl_v, by_v = hw.kernel_counts("matvec", n)
    fl_m, by_m = hw.kernel_counts("matmul", n)
    i_v, i_m = F(int(fl_v), int(by_v)), F(int(fl_m), int(by_m))
    r_v, r_m = min(F(peak), i_v * bw), min(F(peak), i_m * bw)
    assert np.isclose(float(r_v), hw.roofline(float(i_v), peak, bw), rtol=1e-12)
    assert np.isclose(float(r_m), hw.roofline(float(i_m), peak, bw), rtol=1e-12)
    ridge = F(peak, bw)
    bound = {True: "memory-bound", False: "compute-bound"}
    return Exercise(
        kind="matvec_matmul_intensity",
        title="Matrix-vector against matrix-matrix product",
        data={"n": n, "peak": peak, "bw": bw},
        question=(
            f"A core reaches at most {peak} GFLOP/s, its memory delivers at most "
            f"{bw} GB/s. Count with doubles (8 bytes) and assume ideal caches: "
            "every input number is loaded from memory once and every output "
            f"number stored once. For $n = {n}$ give the arithmetic intensity "
            "(flops per byte) of (a) $y = Ax$ with an $n \\times n$ matrix $A$ "
            "and (b) $C = AB$ with $n \\times n$ matrices, and the attainable "
            "GFLOP/s $\\min(\\text{peak}, \\text{intensity} \\cdot "
            "\\text{bandwidth})$ of (c) $y = Ax$ and (d) $C = AB$."
        ),
        fields=(
            Field(
                "iv",
                "(a) intensity of $y = Ax$",
                i_v,
                mistakes=(
                    (
                        F(1, 4),
                        "x and y move too: $8(n^2 + 2n)$ bytes, not $8n^2$.",
                    ),
                    (
                        F(2 * n * n, 8 * n * n + 8 * n),
                        "Count the store of y as well as the load of x.",
                    ),
                ),
            ),
            Field(
                "im",
                "(b) intensity of $C = AB$",
                i_m,
                mistakes=(
                    (F(n, 8), "C has to be stored: $3n^2$ numbers move, not $2n^2$."),
                    (
                        F(2 * n**3, 8 * n**3),
                        "With ideal caches every number moves once: "
                        "$3n^2$ numbers, not one per multiply-add.",
                    ),
                ),
            ),
            Field(
                "rv",
                "(c) attainable GFLOP/s of $y = Ax$",
                r_v,
                mistakes=(
                    (
                        F(peak),
                        "The peak is only a ceiling: below the ridge the "
                        "bandwidth times the intensity is lower.",
                    ),
                ),
            ),
            Field(
                "rm",
                "(d) attainable GFLOP/s of $C = AB$",
                r_m,
                mistakes=(
                    (
                        i_m * bw,
                        "Intensity times bandwidth exceeds the peak here; the "
                        "core cannot compute faster than its peak.",
                    ),
                    (
                        F(peak),
                        "Below the ridge the memory is the limit: intensity "
                        "times bandwidth.",
                    ),
                ),
            ),
        ),
        steps=(
            f"(a) $y = Ax$: $2n^2 = {int(fl_v)}$ flops; $A$, $x$ and $y$ move "
            f"once, $8(n^2 + 2n) = {int(by_v)}$ bytes; intensity "
            f"$= n / (4(n + 2)) = {_show(i_v)}$, below 1/4 for every $n$.",
            f"(b) $C = AB$: $2n^3 = {int(fl_m)}$ flops; $A$, $B$, $C$ move once, "
            f"$24 n^2 = {int(by_m)}$ bytes; intensity $= n/12 = {_show(i_m)}$, "
            "growing with $n$.",
            f"The ridge, where the two roofs meet, is at peak / bandwidth = "
            f"{peak}/{bw} = {_show(ridge)} flop/byte.",
            f"(c) {_show(i_v)} · {bw} = {_show(i_v * bw)}, "
            f"{bound[i_v < ridge]}: {_show(r_v)} GFLOP/s.",
            f"(d) {_show(i_m)} · {bw} = {_show(i_m * bw)}, "
            f"{bound[i_m < ridge]}: {_show(r_m)} GFLOP/s.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    8: {
        "position on a space-filling curve": sfc_position,
        "a block of a block product": block_product,
        "Peano order of a small product": peano_product_step,
        "block types of the Peano product": peano_block_types,
        "skipping zero blocks": sparse_block_products,
        "matrix-vector against matrix-matrix product": matvec_matmul_intensity,
    }
}
