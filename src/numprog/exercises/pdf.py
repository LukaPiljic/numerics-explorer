"""Printable worksheets as PDF, typeset with matplotlib alone.

The HTML worksheet needs KaTeX from a CDN and a print dialog. This module
writes the same sheet straight to PDF bytes with nothing but matplotlib.
It is meant to work in the browser (Pyodide) too, where there is no LaTeX,
no subprocess and no network; it is tested natively only. A small layout
engine reads the worksheet Markdown (headings, paragraphs, bullet and
numbered lists, **bold**, `code`, inline $...$ math), breaks lines greedily
without ever splitting a formula, and fills A4 pages: answer blanks become
ruled lines, the solutions start on a new page, and every page carries its
number.

Formulas are drawn by matplotlib's mathtext. It knows most of LaTeX math
but no matrix environments and a few macros less (\\tfrac, \\le, \\lVert,
...). Those macros are rewritten to their mathtext spelling, and the
matrices are typeset here: cells as mathtext, centred columns, and the
delimiters drawn as curves scaled to the matrix height and centred on the
math axis. A piece that still does not parse is printed as raw TeX in a
monospace font and reported, and a formula wider than the text is scaled
down; nothing raises.

Contents:
    worksheet_pdf       the sheet of worksheet() as PDF bytes
    typeset_markdown    worksheet Markdown -> Typeset (PDF bytes, page count
                        and the problems met: fallbacks, overflows,
                        missing glyphs)
    Typeset             result of typeset_markdown

Conventions:
    Lengths are PostScript points (1/72 inch). During layout y grows
    downwards from the top of the page; the drawing step converts to
    matplotlib's figure coordinates. Text is measured with
    matplotlib.textpath (independent of any renderer) and drawn with
    Figure.text at the baseline, so measuring and drawing agree. The
    output is deterministic: the same Markdown gives the same bytes,
    whatever style or theme is active, because layout and drawing run on
    matplotlib's default rcParams plus a few settings of this module (inside
    rc_context, so the global rcParams are left untouched). Pages are white
    and the ink is that of the light theme.
"""

import contextlib
import functools
import io
import logging
import re
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.textpath import TextToPath

from numprog.exercises.worksheet import _worksheet_markdown
from numprog.viz import THEMES

# --- page geometry and type ------------------------------------------------

PAGE_W, PAGE_H = 595.276, 841.89  # A4 in points
MARGIN = 56.69  # 2 cm
TEXT_W = PAGE_W - 2 * MARGIN
TOP, BOTTOM = MARGIN, PAGE_H - MARGIN
FOOTER_Y = PAGE_H - 0.55 * MARGIN

BODY = 10.5
SIZES = {"h1": 17.0, "h2": 12.5, "h3": 11.0, "footer": 8.5}
SKIP = 1.45  # baseline skip in units of the font size
ANSWER_SKIP = 25.0  # baseline skip of ruled answer lines (room to write)
MIN_GAP = 3.0  # least white space between two lines with tall content
MIN_SCALE = 0.6  # a formula wider than the text shrinks at most this far
KEEP_BLANK = 0.35  # a section moves to a new page if this leaves at most
# this share of the page empty; otherwise it is split

_INK = THEMES["light"]
INK, MUTED = _INK["TEXT"], _INK["TEXT_SECONDARY"]
PAPER = _INK["SURFACE"]  # white pages, also under a dark notebook theme
RULE, FAINT = _INK["guide"], _INK["faint"]

_SERIF = ["DejaVu Serif", "DejaVu Sans"]  # Sans has the few glyphs Serif lacks
_MONO = ["DejaVu Sans Mono", "DejaVu Sans"]
_MATH_FONTSET = "dejavuserif"  # mathtext in the face of the body text

_RC = {
    "pdf.fonttype": 42,
    "pdf.compression": 6,
    "text.usetex": False,
    "mathtext.fontset": _MATH_FONTSET,
    "mathtext.fallback": "cm",
    "axes.unicode_minus": True,
    "figure.facecolor": PAPER,
    "figure.edgecolor": PAPER,
    "savefig.facecolor": PAPER,
    "savefig.edgecolor": PAPER,
    "savefig.transparent": False,
}


@contextlib.contextmanager
def _typesetting() -> Iterator[None]:
    """matplotlib's default rcParams plus _RC, restored afterwards, so a
    style set by a notebook (a dark theme, transparent figures, other fonts)
    cannot change the layout or the bytes. A missing glyph is reported in
    Typeset.problems, so matplotlib's warning about it is muted."""
    with mpl.rc_context(), warnings.catch_warnings():
        mpl.rcdefaults()
        mpl.rcParams.update(_RC)
        warnings.filterwarnings("ignore", r"Glyph \d+ .*missing from", UserWarning)
        yield


@dataclass(frozen=True)
class Typeset:
    """A typeset document: the PDF (None if not rendered), its page count
    and the problems met on the way (a formula printed as raw TeX, a line
    wider than the text, a character no font has). An empty problems tuple
    means every formula was typeset as math and everything fits."""

    pdf: bytes | None
    pages: int
    problems: tuple[str, ...]


# --- fonts and measuring ---------------------------------------------------


@functools.cache
def _font(style: str, size: float) -> font_manager.FontProperties:
    """style: 'serif', 'bold' or 'mono'."""
    family = _MONO if style == "mono" else _SERIF
    weight = "bold" if style == "bold" else "normal"
    return font_manager.FontProperties(
        family=family, weight=weight, size=size, math_fontfamily=_MATH_FONTSET
    )


_T2P = TextToPath()


@functools.cache
def _measure(text: str, style: str, size: float, math: bool) -> tuple[float, ...]:
    """(width, ascent, descent) in points; math is the content of $...$.

    Raises:
        ValueError: (from mathtext) if the math does not parse.
    """
    s = f"${text}$" if math else text
    w, h, d = _T2P.get_text_width_height_descent(s, _font(style, size), ismath=math)
    return w, h - d, d


@functools.cache
def _charmap(style: str) -> frozenset[int]:
    """Code points some font of the style's fallback list can draw."""
    codes: set[int] = set()
    for name in _MONO if style == "mono" else _SERIF:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=name), fallback_to_default=False
            )
        except ValueError:  # font not installed: its glyphs count as missing
            continue
        codes |= set(FT2Font(path).get_charmap())
    return frozenset(codes)


@functools.cache
def _axis_height(size: float) -> float:
    """Height of the math axis (the middle of the minus sign) above the
    baseline; matrices are centred on it as in TeX."""
    font = FT2Font(font_manager.findfont(_font("serif", size)))
    font.set_size(1000.0, 72)  # large, so hinting does not shift the outline
    _, ymin, _, ymax = font.load_char(0x2212).bbox
    return (ymin + ymax) / 2 / 64 * size / 1000.0


# --- math: macro rewriting and matrices -----------------------------------

_W = r"(?![A-Za-z])"
# an argument of one token, which TeX lets go without braces
_TOK = r"(\\[A-Za-z]+(?![A-Za-z])|[0-9A-Za-z])"
_ARG = r"(\{(?:[^{}]|\{[^{}]*\})*\}|" + _TOK[1:]  # braced or one token
_REWRITES = [
    (re.compile(r"\\[td]frac" + _W), r"\\frac"),
    # TeX lets one-token arguments go without braces: \frac12, \frac\pi2, \sqrt2
    (re.compile(r"\\frac\s*" + _TOK + r"\s*" + _TOK), r"\\frac{\1}{\2}"),
    (re.compile(r"\\frac\s*" + _TOK + r"\s*\{"), r"\\frac{\1}{"),
    (re.compile(r"\\frac\s*(\{[^{}]*\})\s*" + _TOK), r"\\frac\1{\2}"),
    (re.compile(r"\\sqrt\s*" + _TOK), r"\\sqrt{\1}"),
    (re.compile(r"\\le" + _W), r"\\leq"),
    (re.compile(r"\\ge" + _W), r"\\geq"),
    (re.compile(r"\\ne" + _W), r"\\neq"),
    (re.compile(r"\\[lr]Vert" + _W), r"\\Vert"),
    (re.compile(r"\\[lr]vert" + _W), "|"),
    (re.compile(r"\\bmod" + _W), r"\\,\\mathrm{mod}\\,"),
    (re.compile(r"\\pmod\{([^{}]*)\}"), r"\\ (\\mathrm{mod}\\ \1)"),
    (re.compile(r"\\operatorname\*?\{([^{}]*)\}"), r"\\mathrm{\1}"),
    (re.compile(r"\\(?:textbf|boldsymbol|bm)\{"), r"\\mathbf{"),
    (re.compile(r"\\(?:textit|emph)\{"), r"\\mathit{"),
    (re.compile(r"\\(?:textrm|textup|mbox)\{"), r"\\text{"),
    (re.compile(r"\\(?:big|Big|bigg|Bigg)[lrm]?" + _W), ""),
    (re.compile(r"\\(?:displaystyle|textstyle|scriptstyle|limits|nolimits)" + _W), ""),
    (re.compile(r"\\land" + _W), r"\\wedge"),
    (re.compile(r"\\lor" + _W), r"\\vee"),
    (re.compile(r"\\iff" + _W), r"\\Leftrightarrow"),
    (re.compile(r"\\implies" + _W), r"\\Rightarrow"),
    (re.compile(r"\\impliedby" + _W), r"\\Leftarrow"),
    (re.compile(r"\\ldotp" + _W), "."),
    (re.compile(r"\\cdotp" + _W), r"\\cdot"),
    # a brace with a label: the label set under (over) the braced part
    (re.compile(r"\\underbrace\{([^{}]*)\}\s*_\s*" + _ARG), r"\\underset{\2}{\1}"),
    (re.compile(r"\\overbrace\{([^{}]*)\}\s*\^\s*" + _ARG), r"\\overset{\2}{\1}"),
    (re.compile(r"\\(?:under|over)brace\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\&"), "&"),
    # a minus right after an opening bracket, comma or relation is a sign
    (re.compile(r"([,;(\[{=<>+]\s*)-"), r"\1{-}"),
]


def _rewrite(tex: str) -> str:
    """LaTeX math -> the mathtext spelling of the same symbols."""
    for pattern, repl in _REWRITES:
        tex = pattern.sub(repl, tex)
    return tex


# environment -> (left delimiter, right delimiter, column alignment, column
# gap in em)
_ENVS = {
    "pmatrix": ("(", ")", "c", 0.95),
    "bmatrix": ("[", "]", "c", 0.95),
    "Bmatrix": ("{", "}", "c", 0.95),
    "vmatrix": ("|", "|", "c", 0.95),
    "Vmatrix": ("||", "||", "c", 0.95),
    "matrix": ("", "", "c", 0.95),
    "smallmatrix": ("", "", "c", 0.6),
    "array": ("", "", "c", 0.95),
    "cases": ("{", "", "l", 1.0),
    "aligned": ("", "", "rl", 0.28),
    "align*": ("", "", "rl", 0.28),
}
_ENV = re.compile(r"\\begin\{([A-Za-z*]+)\}(\{[^{}]*\})?(.*?)\\end\{\1\}", re.S)
_ROW_SEP = re.compile(r"\\\\(?:\[[^\]]*\])?")
_CELL_SEP = re.compile(r"(?<!\\)&")
_RELATION = re.compile(r"(?:[=<>≤≥≈≠]|\\(?:leq?|geq?|neq?|approx|equiv|sim|to))$")


@dataclass(frozen=True)
class _Piece:
    """A box drawn at (x, baseline): kind 'text', 'math', 'mono', 'group'
    (a matrix: children and delimiter paths relative to its origin) or
    'rule' (an answer line)."""

    kind: str
    text: str
    style: str
    size: float
    width: float
    ascent: float
    descent: float
    children: tuple = ()  # ((dx, dy_up, _Piece), ...)
    paths: tuple = ()  # ((vertices, codes, filled, linewidth), ...)


def _text_piece(text: str, style: str, size: float, problems: list) -> _Piece:
    missing = sorted({c for c in text if ord(c) not in _charmap(style)})
    if missing:
        problems.append(f"no glyph for {''.join(missing)!r} in {text!r}")
    w, a, d = _measure(text, style, size, False)
    kind = "mono" if style == "mono" else "text"
    return _Piece(kind, text, style, size, w, a, d)


def _raw_piece(tex: str, size: float, why: str, problems: list) -> _Piece:
    """Fallback: the TeX source in monospace, recorded as a problem."""
    problems.append(f"math drawn as raw TeX ({why}): {tex}")
    return _text_piece(tex, "mono", 0.9 * size, [])


def _math_piece(tex: str, size: float, problems: list) -> _Piece:
    """One mathtext formula (no environments), or the raw fallback."""
    tex = tex.strip()
    if tex[:1] in "^_":  # a script after a matrix: give it an empty base
        tex = "{}" + tex
    try:
        w, a, d = _measure(tex, "serif", size, True)
    except Exception as err:  # mathtext raises ValueError or pyparsing errors
        reason = str(err).strip().splitlines()[-1] if str(err).strip() else "error"
        return _raw_piece(tex, size, reason[:80], problems)
    return _Piece("math", tex, "serif", size, w, a, d)


def _delimiter(
    kind: str, x: float, top: float, bottom: float, size: float, right: bool
):
    """Paths of one delimiter in a box [x, x + width] between bottom and top
    (y upwards); returns (paths, width)."""
    height = top - bottom
    kind = {")": "(", "]": "[", "}": "{"}.get(kind, kind)
    if kind == "":
        return (), 0.0
    if kind == "(":
        width = 0.3 * size + 0.055 * height
        thick = 0.09 * size + 0.012 * height  # stroke at the middle
        end = 0.4 * thick  # stroke at the tips
        x0, x1 = x, x + width  # outer curve: bulge at x0, tips at x1 - end
        a_out = (4 * x0 - (x1 - end)) / 3  # makes the bulge reach x0
        a_in = (4 * (x0 + thick) - x1) / 3
        s = height / 3  # evenly spaced controls: a parabolic arc
        verts = [
            (x1 - end, top),
            (a_out, top - s),
            (a_out, bottom + s),
            (x1 - end, bottom),
            (x1, bottom),
            (a_in, bottom + s),
            (a_in, top - s),
            (x1, top),
            (x1 - end, top),
        ]
        codes = [Path.MOVETO] + [Path.CURVE4] * 3 + [Path.LINETO]
        codes += [Path.CURVE4] * 3 + [Path.CLOSEPOLY]
        if right:
            verts = [(2 * x + width - vx, vy) for vx, vy in verts]
        return ((tuple(verts), tuple(codes), True, 0.0),), width
    lw = 0.06 * size + 0.005 * height
    if kind == "[":
        width = 0.3 * size
        xs, xe = (x + lw / 2, x + width) if not right else (x + width - lw / 2, x)
        verts = [(xe, top), (xs, top), (xs, bottom), (xe, bottom)]
        codes = [Path.MOVETO] + [Path.LINETO] * 3
        return ((tuple(verts), tuple(codes), False, lw),), width
    if kind in ("|", "||"):
        bars = 1 if kind == "|" else 2
        width = 0.15 * size + (bars - 1) * 0.18 * size
        paths = []
        for k in range(bars):
            bx = x + 0.075 * size + k * 0.18 * size
            paths.append(
                (((bx, top), (bx, bottom)), (Path.MOVETO, Path.LINETO), False, lw)
            )
        return tuple(paths), width
    if kind == "{":
        width = 0.45 * size + 0.02 * height
        xm, xe = (x, x + width) if not right else (x + width, x)
        xc = (xm + xe) / 2
        mid = (top + bottom) / 2
        r = min(0.25 * height, 0.6 * size)
        verts = [
            (xe, top),
            (xc, top),
            (xc, top - r),
            (xc, mid + r),
            (xc, mid),
            (xm, mid),
            (xc, mid),
            (xc, mid - r),
            (xc, bottom + r),
            (xc, bottom),
            (xe, bottom),
        ]
        codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO]
        codes += [Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        return ((tuple(verts), tuple(codes), False, lw),), width
    return (), 0.0


def _matrix_piece(env: str, body: str, size: float, problems: list) -> _Piece:
    """A matrix environment typeset from mathtext cells and drawn delimiters."""
    left, right, align, gap_em = _ENVS[env]
    if env == "smallmatrix":
        size *= 0.8
    rows = [r for r in _ROW_SEP.split(body)]
    if rows and not rows[-1].strip():
        rows.pop()
    grid = [
        [
            _math_piece(_rewrite(c), size, problems) if c.strip() else None
            for c in _CELL_SEP.split(r)
        ]
        for r in rows
    ]
    ncol = max((len(r) for r in grid), default=0)
    col_w = [
        max((r[j].width for r in grid if j < len(r) and r[j]), default=0.0)
        for j in range(ncol)
    ]
    strut_a, strut_d = 0.74 * size, 0.06 * size
    row_a = [max([strut_a] + [c.ascent for c in r if c]) for r in grid]
    row_d = [max([strut_d] + [c.descent for c in r if c]) for r in grid]
    row_gap, col_gap = 0.42 * size, gap_em * size
    total_h = sum(row_a) + sum(row_d) + row_gap * max(len(grid) - 1, 0)
    axis = _axis_height(size)
    top = axis + total_h / 2
    ext = 0.12 * size  # delimiters reach a little past the cells
    pad = 0.3 * size
    bearing = 0.08 * size  # white space outside a delimiter, as glyphs have
    paths: list = []
    lx = bearing if left else 0.0
    lp, lw_ = _delimiter(left, lx, top + ext, top - total_h - ext, size, False)
    paths += lp
    x0 = lx + lw_ + (pad if left else 0.0)
    children = []
    y = top
    for r, a, d in zip(grid, row_a, row_d, strict=True):
        y -= a
        x = x0
        for j, c in enumerate(r):
            if c is not None:
                mode = align[j % len(align)]
                if mode == "c":
                    dx = x + (col_w[j] - c.width) / 2
                elif mode == "r":
                    dx = x + col_w[j] - c.width
                else:
                    dx = x
                children.append((dx, y, c))
            x += col_w[j] + (col_gap if j < ncol - 1 else 0.0)
        y -= d + row_gap
    content_w = sum(col_w) + col_gap * max(ncol - 1, 0)
    x = x0 + content_w + (pad if right else 0.0)
    rp, rw = _delimiter(right, x, top + ext, top - total_h - ext, size, True)
    paths += rp
    return _Piece(
        "group",
        env,
        "serif",
        size,
        x + rw + (bearing if right else 0.0),
        top + ext,
        total_h - top + ext,
        tuple(children),
        tuple(paths),
    )


_SCRIPT = re.compile(r"\s*([\^_])\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\\[A-Za-z]+|[^\s{}\\])")
_RELATION_START = re.compile(
    r"\s*(?:[=<>≤≥≈≠]|\\(?:leq?|geq?|neq?|approx|equiv|sim|to)(?![A-Za-z]))"
)


@functools.cache
def _script_shift(size: float) -> tuple[float, float]:
    """How far mathtext raises a superscript and lowers a subscript of an
    empty base (baseline to baseline)."""
    plain = _measure("x", "serif", 0.7 * size, True)
    up = _measure("{}^{x}", "serif", size, True)[1] - plain[1]
    down = _measure("{}_{x}", "serif", size, True)[2] - plain[2]
    return up, down


def _attached_scripts(
    scripts: list[str], base: _Piece, size: float, problems: list
) -> _Piece:
    """The ^ and _ scripts after a matrix, placed as TeX places them on a
    boxed base: a superscript's baseline a little below the top of the
    matrix, a subscript just under its bottom, one above the other."""
    up, down = _script_shift(size)
    children = []
    for script in scripts:
        m = _math_piece(_rewrite("{}" + script), size, problems)
        if script.startswith("^"):
            shift = max(base.ascent - 0.3 * size - up, 0.0)
        else:
            shift = -max(base.descent + 0.035 * size - down, 0.0)
        children.append((0.0, shift if m.kind == "math" else 0.0, m))
    return _Piece(
        "group",
        "".join(scripts),
        "serif",
        size,
        max(c.width for _, _, c in children),
        max(max(c.ascent + dy for _, dy, c in children), 0.0),
        max(max(c.descent - dy for _, dy, c in children), 0.0),
        tuple(children),
    )


def _formula(tex: str, size: float, problems: list) -> list[_Piece]:
    """The pieces of one $...$ group: mathtext runs and typeset matrices,
    with the spacing TeX would put around a relation."""
    pieces: list[tuple[str, _Piece]] = []

    def run(src: str) -> None:
        """Math between (or after) matrices; a script right after a matrix
        is attached to it."""
        if pieces and pieces[-1][1].text in _ENVS:
            scripts: list[str] = []
            m = _SCRIPT.match(src)
            # at most one superscript and one subscript, in either order
            while m and m.group(1) not in [sc[0] for sc in scripts]:
                scripts.append(m.group(1) + m.group(2))
                src = src[m.end() :]
                m = _SCRIPT.match(src)
            if scripts:
                base = pieces[-1][1]
                script = "".join(scripts)
                pieces.append(
                    (script, _attached_scripts(scripts, base, size, problems))
                )
        if src.strip():
            if "\\begin" in src or "\\end" in src:
                pieces.append(
                    (src, _raw_piece(src, size, "unmatched environment", problems))
                )
            else:
                pieces.append((src, _math_piece(_rewrite(src), size, problems)))

    pos = 0
    for m in _ENV.finditer(tex):
        run(tex[pos : m.start()])
        env = m.group(1)
        if env in _ENVS and "\\begin" not in m.group(3):
            pieces.append(("", _matrix_piece(env, m.group(3), size, problems)))
        else:
            pieces.append(
                ("", _raw_piece(m.group(0), size, f"environment {env}", problems))
            )
        pos = m.end()
    run(tex[pos:])
    if not pieces:
        pieces.append((tex, _math_piece(_rewrite(tex), size, problems)))
    out = []
    for k, (src, p) in enumerate(pieces):
        if k > 0:
            prev_src, prev = pieces[k - 1]
            matrix_before, matrix_after = prev.text in _ENVS, p.text in _ENVS
            if prev.kind == "group" or p.kind == "group":
                if src[:1] in "^_" or src.lstrip()[:1] in ",.;":
                    glue = 0.03 * size
                elif matrix_before and matrix_after:
                    glue = 0.2 * size
                elif _RELATION.search(prev_src.rstrip()) or _RELATION_START.match(src):
                    # mathtext already puts about 0.19 em around a relation;
                    # this tops it up to TeX's thick space (5/18 em)
                    glue = 0.08 * size
                elif not (matrix_before or matrix_after):
                    glue = 0.0  # after a script: ordinary atoms touch
                else:
                    glue = 0.1 * size
                out.append(_Piece("space", "", "serif", size, glue, 0.0, 0.0))
        out.append(p)
    return out


# --- Markdown -> blocks -> words --------------------------------------------

_INLINE = re.compile(r"(\$[^$]+\$|\*\*|`[^`]+`)")


@dataclass
class _Word:
    """Unbreakable run of pieces; space is the glue after it."""

    segments: list  # (kind, text, style): kind 'text', 'math' or 'code'
    space_after: bool = False
    nobreak_after: bool = False


def _words(text: str, style: str = "serif") -> list[_Word]:
    """Inline Markdown -> words (a formula and the punctuation glued to it
    stay one word)."""
    words: list[_Word] = []
    current: list = []
    bold = style == "bold"

    def finish(space: bool) -> None:
        nonlocal current
        if current:
            words.append(_Word(current, space_after=space))
            current = []
        elif words and space:
            words[-1].space_after = True

    for token in _INLINE.split(text):
        if not token:
            continue
        if token == "**":
            bold = not bold
        elif token.startswith("$") and len(token) > 2:
            current.append(("math", token[1:-1], "serif"))
        else:
            code = token.startswith("`") and len(token) > 2
            kind, part_style = ("code", "mono") if code else ("text", "serif")
            if not code and bold:
                part_style = "bold"
            for part in re.split(r"(\s+)", token[1:-1] if code else token):
                if not part:
                    continue
                if part.isspace():
                    finish(True)
                else:
                    current.append((kind, part, part_style))
    finish(False)
    # a formula ending in a relation stays on the line of the formula after it
    for a, b in zip(words, words[1:], strict=False):
        last, first = a.segments[-1], b.segments[0]
        if (
            last[0] == "math"
            and first[0] == "math"
            and _RELATION.search(last[1].rstrip())
        ):
            a.nobreak_after = True
    return words


def _build_word(word: _Word, size: float, problems: list) -> list[_Piece]:
    pieces: list[_Piece] = []
    for kind, text, style in word.segments:
        if kind == "math":
            pieces += _formula(text, size, problems)
        elif kind == "code":
            pieces.append(_text_piece(text, "mono", 0.9 * size, problems))
        elif pieces and pieces[-1].kind == "text" and pieces[-1].style == style:
            merged = pieces.pop().text + text
            pieces.append(_text_piece(merged, style, size, problems))
        else:
            pieces.append(_text_piece(text, style, size, problems))
    return pieces


def _width(pieces: Sequence[_Piece]) -> float:
    return sum(p.width for p in pieces)


# --- lines ------------------------------------------------------------------


@dataclass
class _Line:
    """One line: pieces at x offsets, its extent around the baseline and how
    it joins the line before (baseline skip, extra space) and after."""

    items: list  # (x, _Piece) with x from the left margin
    ascent: float
    descent: float
    skip: float  # wanted baseline-to-baseline distance from the line before
    space_before: float = 0.0  # extra space, dropped at the top of a page
    glue_next: bool = False  # never break the page after this line
    heading: bool = False
    section: int = 0
    rules: list = field(default_factory=list)  # (x0, x1, dy, colour, lw)


def _fit(word: _Word, size: float, avail: float, problems: list) -> list[_Piece]:
    """A word's pieces, shrunk if wider than the text (down to MIN_SCALE)."""
    scratch: list = []
    pieces = _build_word(word, size, scratch)
    width = _width(pieces)
    if width > avail + 0.01:
        scale = 1.0
        for _ in range(4):
            scale = max(MIN_SCALE, scale * avail / width)
            pieces = _build_word(word, size * scale, [])
            width = _width(pieces)
            if width <= avail + 0.01 or scale == MIN_SCALE:
                break
        if width > avail + 0.01:
            text = " ".join(s[1] for s in word.segments)
            problems.append(f"too wide by {width - avail:.1f} pt: {text[:120]}")
    problems += scratch
    return pieces


def _set_lines(
    words: list[_Word],
    size: float,
    indent: float,
    avail: float,
    problems: list,
    skip: float | None = None,
) -> list[_Line]:
    """Greedy line breaking; a formula is never split and a relation at the
    end of a formula stays with the formula after it."""
    skip = SKIP * size if skip is None else skip
    space = {s: _measure(" ", s, size, False)[0] for s in ("serif", "bold")}
    space["mono"] = _measure(" ", "mono", 0.9 * size, False)[0]
    built = [_fit(w, size, avail, problems) for w in words]
    lines: list[list] = [[]]
    x = 0.0
    k = 0
    while k < len(words):
        # the run of words joined by no-break glue
        j = k
        while j < len(words) - 1 and words[j].nobreak_after:
            j += 1
        run = list(range(k, j + 1))
        gap = [space[words[i].segments[-1][2]] for i in run]
        run_w = sum(_width(built[i]) for i in run) + sum(gap[:-1])
        if run_w > avail and len(run) > 1:
            for i in run[:-1]:
                words[i].nobreak_after = False
            continue
        lead = (
            space[words[k - 1].segments[-1][2]]
            if lines[-1] and words[k - 1].space_after
            else 0.0
        )
        if lines[-1] and x + lead + run_w > avail:
            lines.append([])
            x, lead = 0.0, 0.0
        x += lead
        for n, i in enumerate(run):
            lines[-1].append((x, built[i]))
            x += _width(built[i])
            if n < len(run) - 1:
                x += gap[n] if words[i].space_after else 0.0
        k = j + 1
    out = []
    for line in lines:
        items = []
        for x0, pieces in line:
            x = x0
            for p in pieces:
                if p.kind != "space":
                    items.append((indent + x, p))
                x += p.width
        out.append(_line(items, size, skip))
    return out


def _line(items: list, size: float, skip: float) -> _Line:
    ascent = max([0.78 * size] + [p.ascent for _, p in items])
    descent = max([0.24 * size] + [p.descent for _, p in items])
    return _Line(_merge(items), ascent, descent, skip)


def _merge(items: list) -> list:
    """Join neighbouring text pieces of one font into one string (fewer
    text objects in the PDF; the gap between them is a space)."""
    out: list = []
    for x, p in items:
        if out and p.kind in ("text", "mono"):
            px, prev = out[-1]
            space = _measure(" ", p.style, p.size, False)[0]
            if (
                prev.kind == p.kind
                and prev.style == p.style
                and prev.size == p.size
                and abs(px + prev.width + space - x) < 0.01
            ):
                text = prev.text + " " + p.text
                merged = _Piece(
                    p.kind,
                    text,
                    p.style,
                    p.size,
                    x + p.width - px,
                    max(prev.ascent, p.ascent),
                    max(prev.descent, p.descent),
                )
                out[-1] = (px, merged)
                continue
        out.append((x, p))
    return out


# --- blocks -----------------------------------------------------------------

_ANSWER = re.compile(r"^(.*?)\s*:?\s*_{3,}\s*$")


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Markdown -> (kind, text): h1/h2/h3, para, bullet, number (text starts
    with 'k. '), answer (a blank to fill in) and pagebreak."""
    blocks: list[tuple[str, str]] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            blocks.append(("para", " ".join(para)))
            para.clear()

    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if "page-break" in line and line.startswith("<"):
            flush()
            blocks.append(("pagebreak", ""))
            continue
        head = re.match(r"^(#{1,3})\s+(.*)$", line)
        item = re.match(r"^[-*+]\s+(.*)$", line)
        number = re.match(r"^(\d+)[.)]\s+(.*)$", line)
        if head:
            flush()
            blocks.append((f"h{len(head.group(1))}", head.group(2)))
        elif item:
            flush()
            answer = _ANSWER.match(item.group(1))
            blocks.append(
                ("answer", answer.group(1)) if answer else ("bullet", item.group(1))
            )
        elif number:
            flush()
            blocks.append(("number", line))
        elif (
            raw[:1].isspace()
            and blocks
            and blocks[-1][0] in ("bullet", "number")
            and not para
        ):
            kind, text = blocks[-1]
            blocks[-1] = (kind, text + " " + line)
        else:
            para.append(line)
    flush()
    return blocks


def _block_lines(blocks: list[tuple[str, str]], problems: list) -> list[_Line | None]:
    """Blocks -> lines; None marks a page break."""
    out: list[_Line | None] = []
    em = BODY
    k = 0
    while k < len(blocks):
        kind, text = blocks[k]
        k += 1
        if kind == "pagebreak":
            out.append(None)
        elif kind in ("h1", "h2", "h3"):
            size = SIZES[kind]
            lines = _set_lines(_words(text, "bold"), size, 0.0, TEXT_W, problems)
            for ln in lines:
                ln.glue_next = ln.heading = True
                ln.skip = 1.25 * size
            lines[0].space_before = {"h1": 0.0, "h2": 14.0, "h3": 8.0}[kind]
            if kind == "h1":
                last = lines[-1]
                last.rules.append((0.0, TEXT_W, last.descent + 2.5, FAINT, 0.8))
                last.descent += 7.0
            out += lines
        elif kind == "answer":
            # a run of blanks: the labels, then rules that start in one column
            run = [text]
            while k < len(blocks) and blocks[k][0] == "answer":
                run.append(blocks[k][1])
                k += 1
            indent = 1.0 * em
            sets = [
                _set_lines(_words(t + ":"), BODY, indent, 0.5 * TEXT_W, problems)
                for t in run
            ]
            ends = [max(x + p.width for x, p in s[-1].items) for s in sets]
            column = max(ends) + 0.8 * em
            for n, (lines, end) in enumerate(zip(sets, ends, strict=True)):
                start = column if column <= 0.55 * TEXT_W else end + 0.8 * em
                stop = min(TEXT_W, start + 0.5 * TEXT_W)
                lines[-1].rules.append((start, stop, 2.0, RULE, 0.6))
                lines[0].skip = ANSWER_SKIP
                lines[0].space_before = 5.0 if n == 0 else 0.0
                for ln in lines[:-1] if n == len(sets) - 1 else lines:
                    ln.glue_next = True
                if n == 0 and out and out[-1] is not None:
                    out[-1].glue_next = True  # the question stays with its blanks
                out += lines
        elif kind == "bullet":
            indent = 1.6 * em
            lines = _set_lines(_words(text), BODY, indent, TEXT_W - indent, problems)
            bullet = _text_piece("•", "serif", BODY, problems)
            lines[0].items.insert(0, (0.6 * em, bullet))
            lines[0].space_before = 1.0
            _orphans(lines)
            out += lines
        elif kind == "number":
            label, body = re.match(r"^(\S+)\s+(.*)$", text).groups()
            mark = _text_piece(label, "serif", BODY, problems)
            indent = max(1.8 * em, mark.width + 0.45 * em)  # room for "10."
            lines = _set_lines(_words(body), BODY, indent, TEXT_W - indent, problems)
            lines[0].items.insert(0, (indent - 0.45 * em - mark.width, mark))
            lines[0].space_before = 4.0
            _orphans(lines)
            out += lines
        else:  # a paragraph; one that is all bold is a run-in heading
            lines = _set_lines(_words(text), BODY, 0.0, TEXT_W, problems)
            run_in = text.startswith("**") and text.endswith("**")
            run_in = run_in and text.count("**") == 2
            lines[0].space_before = 6.0
            if run_in:
                lines[-1].glue_next = True
            _orphans(lines)
            out += lines
    return out


def _orphans(lines: list[_Line]) -> None:
    """No page break after the first or before the last line of a block."""
    if len(lines) >= 2:
        lines[0].glue_next = True
        lines[-2].glue_next = True


def _keep_sections(lines: list[_Line | None]) -> None:
    """Number the sections (a heading and what follows it, up to the next
    heading or page break) and keep each heading with the next two lines."""
    section = 0
    k = 0
    while k < len(lines):
        if lines[k] is None:
            section += 1
            k += 1
            continue
        first = k == 0 or lines[k - 1] is None or not lines[k - 1].heading
        if lines[k].heading and first:
            section += 1
            j = k
            while j < len(lines) and lines[j] is not None and lines[j].heading:
                j += 1
            # the heading, its first line and (glued to that) its second
            for ln in lines[k : j + 1]:
                if ln is not None:
                    ln.glue_next = True
        lines[k].section = section
        k += 1


def _advance(prev: _Line, line: _Line) -> float:
    """Baseline-to-baseline distance from prev to line on one page."""
    return line.space_before + max(line.skip, prev.descent + line.ascent + MIN_GAP)


# --- pages ------------------------------------------------------------------


def _place(lines: Sequence[_Line], page: list) -> list | None:
    """page plus lines set below it, or None if they do not fit."""
    out = list(page)
    for ln in lines:
        y = TOP + ln.ascent if not out else out[-1][0] + _advance(out[-1][1], ln)
        out.append((y, ln))
    return out if out[-1][0] + lines[-1].descent <= BOTTOM else None


def _paginate(
    lines: list[_Line | None], problems: list
) -> list[list[tuple[float, _Line]]]:
    """Lines -> pages of (baseline y, line).

    A section that does not fit on the rest of the page starts a new page
    if that leaves at most KEEP_BLANK of the page empty; otherwise it is
    split, but never after a line marked glue_next (unless a glued run is
    taller than a page).
    """
    pages: list[list[tuple[float, _Line]]] = [[]]
    sections: list[list[list[_Line]] | None] = []  # section -> glued runs
    run: list[_Line] = []
    for ln in lines:
        if ln is None:
            if run:
                sections[-1].append(run)
                run = []
            sections.append(None)
            continue
        if not run and (
            not sections
            or sections[-1] is None
            or sections[-1][-1][-1].section != ln.section
        ):
            sections.append([])
        run.append(ln)
        if not ln.glue_next:
            sections[-1].append(run)
            run = []
    if run:
        sections[-1].append(run)

    for section in sections:
        if section is None:
            if pages[-1]:
                pages.append([])
            continue
        whole = [ln for chunk in section for ln in chunk]
        if pages[-1]:
            placed = _place(whole, pages[-1])
            if placed is not None:
                pages[-1] = placed
                continue
            used = pages[-1][-1][0] + pages[-1][-1][1].descent
            if BOTTOM - used <= KEEP_BLANK * (BOTTOM - TOP) and _place(whole, []):
                pages.append(_place(whole, []))
                continue
        for chunk in section:
            placed = _place(chunk, pages[-1])
            if placed is None and pages[-1]:
                pages.append([])
                placed = _place(chunk, [])
            if placed is not None:
                pages[-1] = placed
                continue
            for ln in chunk:  # a glued run taller than a page
                placed = _place([ln], pages[-1])
                if placed is None and pages[-1]:
                    pages.append([])
                    placed = _place([ln], [])
                if placed is None:
                    problems.append("a line is taller than the page")
                    placed = pages[-1] + [(TOP + ln.ascent, ln)]
                pages[-1] = placed
    if not pages[-1] and len(pages) > 1:
        pages.pop()
    return pages


# --- drawing ----------------------------------------------------------------


def _fig_xy(x: float, y: float) -> tuple[float, float]:
    """Page point (y down) -> figure fraction."""
    return x / PAGE_W, 1.0 - y / PAGE_H


def _draw_piece(fig: Figure, x: float, y: float, p: _Piece, color: str) -> None:
    if p.kind in ("text", "mono", "math"):
        s = f"${p.text}$" if p.kind == "math" else p.text
        fig.text(
            *_fig_xy(x, y),
            s,
            fontproperties=_font(p.style, p.size),
            color=color,
            va="baseline",
            ha="left",
            parse_math=p.kind == "math",
        )
    elif p.kind == "group":
        for dx, dy, child in p.children:
            _draw_piece(fig, x + dx, y - dy, child, color)
        for verts, codes, filled, lw in p.paths:
            pts = [_fig_xy(x + vx, y - vy) for vx, vy in verts]
            patch = PathPatch(
                Path(pts, codes),
                transform=fig.transFigure,
                facecolor=color if filled else "none",
                edgecolor="none" if filled else color,
                linewidth=lw,
                capstyle="butt",
                joinstyle="miter",
            )
            fig.add_artist(patch)


def _hline(fig: Figure, x0: float, x1: float, y: float, color: str, lw: float) -> None:
    (a, b), (c, d) = _fig_xy(x0, y), _fig_xy(x1, y)
    fig.add_artist(
        Line2D([a, c], [b, d], transform=fig.transFigure, color=color, linewidth=lw)
    )


def _render(pages: list, title: str) -> bytes:
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    # fontTools warns about the zero timestamps of the embedded font subsets
    font_log = logging.getLogger("fontTools")
    level = font_log.level
    font_log.setLevel(logging.ERROR)
    try:
        metadata = {"Title": title, "Creator": "numprog", "CreationDate": None}
        with _typesetting(), PdfPages(buf, metadata=metadata) as pdf:
            total = len(pages)
            for n, page in enumerate(pages, start=1):
                fig = Figure(
                    figsize=(PAGE_W / 72, PAGE_H / 72),
                    dpi=72,
                    facecolor=PAPER,
                    edgecolor=PAPER,
                )
                for y, ln in page:
                    for x, p in ln.items:
                        _draw_piece(fig, MARGIN + x, y, p, INK)
                    for x0, x1, dy, color, lw in ln.rules:
                        _hline(fig, MARGIN + x0, MARGIN + x1, y + dy, color, lw)
                label = f"{n} / {total}"
                w = _measure(label, "serif", SIZES["footer"], False)[0]
                fig.text(
                    *_fig_xy((PAGE_W - w) / 2, FOOTER_Y),
                    label,
                    fontproperties=_font("serif", SIZES["footer"]),
                    color=MUTED,
                    va="baseline",
                    parse_math=False,
                )
                pdf.savefig(fig)
    finally:
        font_log.setLevel(level)
    return buf.getvalue()


def typeset_markdown(markdown: str, *, render: bool = True) -> Typeset:
    """Typeset worksheet Markdown on A4 pages.

    Understands what the worksheets use: '#', '##' and '###' headings,
    paragraphs, '- ' bullets, '1. ' numbered steps, '- label: ____' answer
    blanks (drawn as rules), **bold**, `code`, inline $...$ math (with
    matrix environments) and the page-break div. With render=False only the
    layout runs (pages and problems, pdf=None), which is much faster.

    Never raises on unusual input: what cannot be typeset is drawn as
    raw text and listed in Typeset.problems.

    Cost: one text measurement per word and formula (cached), one
    matplotlib figure per page when rendering.
    """
    problems: list[str] = []
    with _typesetting():
        lines = _block_lines(_blocks(markdown), problems)
        _keep_sections(lines)
        pages = _paginate(lines, problems)
        for page in pages:
            for _, ln in page:
                right = max((x + p.width for x, p in ln.items), default=0.0)
                left = min((x for x, _ in ln.items), default=0.0)
                if right > TEXT_W + 0.5:
                    problems.append(f"line {right - TEXT_W:.1f} pt beyond the margin")
                if left < -0.5:
                    problems.append(f"line starts {-left:.1f} pt left of the margin")
    title = next((t for k, t in _blocks(markdown) if k == "h1"), "Worksheet")
    pdf = _render(pages, re.sub(r"[$*`]", "", title)) if render else None
    return Typeset(pdf, len(pages), tuple(dict.fromkeys(problems)))


def worksheet_pdf(chapters: Sequence[int], count: int = 6, seed: int = 0) -> bytes:
    """The worksheet of worksheet(chapters, count, seed) as PDF bytes.

    The same exercises in the same order: the questions with ruled answer
    lines, then the worked solutions on a new page, typeset on A4 with
    matplotlib alone (no LaTeX, no subprocess, no network), so that it can
    also run in the browser. The same arguments always give the same bytes,
    whatever matplotlib style is active.

    Raises:
        ValueError: for an unknown chapter, no chapter, or count < 1.

    Cost: well under a second for a sheet of six exercises.
    """
    chapters = list(chapters)  # once: an iterator would be used up
    return typeset_markdown(_worksheet_markdown(chapters, count, seed)).pdf
