"""Tests for numprog.exercises.pdf (worksheets typeset as PDF).

The renderer must cope with every exercise the generators produce, so the
main check lays out each generator's exercise alone over several seeds and
asks for no problems at all: no formula printed as raw TeX, nothing wider
than the text, no character without a glyph.
"""

import re
import subprocess
import sys
import time
import warnings

import matplotlib as mpl
import pytest

from numprog import exercises as ex
from numprog import viz
from numprog.exercises import pdf
from numprog.exercises.worksheet import _PAGE_BREAK, _worksheet_markdown

ALL = [
    (name, gen) for chapter in ex.GENERATORS.values() for name, gen in chapter.items()
]
SEEDS = range(6)


def _pages(data: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page\b", data))


def _alone(e: ex.Exercise) -> str:
    """One exercise as a worksheet section: question, blanks, solution."""
    blanks = "\n".join(f"- {f.label}: ______________" for f in e.fields)
    return (
        f"## Exercise 1: {e.title}\n\n{e.question}\n\n{blanks}\n\n"
        f"{e.solution_markdown()}\n"
    )


def test_worksheet_pdf_is_a_deterministic_pdf_with_a_solution_page() -> None:
    data = ex.worksheet_pdf([2, 7], count=6, seed=1)
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert _pages(data) >= 2
    assert data == ex.worksheet_pdf([2, 7], count=6, seed=1)
    assert data != ex.worksheet_pdf([2, 7], count=6, seed=2)
    assert b"CreationDate" not in data
    typeset = pdf.typeset_markdown(_worksheet_markdown([2, 7], 6, 1))
    assert typeset.pdf == data and typeset.pages == _pages(data)
    assert typeset.problems == ()


def test_solutions_start_on_a_new_page() -> None:
    markdown = _worksheet_markdown([4, 7], 6, 3)
    head, tail = markdown.split(_PAGE_BREAK)
    pages = [
        pdf.typeset_markdown(m, render=False).pages for m in (markdown, head, tail)
    ]
    assert pages[0] == pages[1] + pages[2]


def test_numbered_steps_stay_inside_the_margins() -> None:
    steps = "\n\n".join(f"{k}. Step number {k} of a long list." for k in range(1, 13))
    assert pdf.typeset_markdown(steps, render=False).problems == ()


def test_worksheet_pdf_validates_like_worksheet() -> None:
    with pytest.raises(ValueError, match="chapter"):
        ex.worksheet_pdf([99])
    with pytest.raises(ValueError, match="count"):
        ex.worksheet_pdf([1], count=0)
    with pytest.raises(ValueError, match="worksheet_pdf"):
        ex.worksheet([1], fmt="pdf")


def test_chapters_may_be_any_iterable() -> None:
    data = ex.worksheet_pdf(iter([2, 4]), count=2, seed=3)
    assert data == ex.worksheet_pdf([2, 4], count=2, seed=3)
    assert data == ex.worksheet_pdf((c for c in (2, 4)), count=2, seed=3)


def test_the_notebook_theme_does_not_change_the_pdf() -> None:
    reference = ex.worksheet_pdf([4], count=2, seed=0)
    with mpl.rc_context():
        try:
            for theme in ("dark", "auto"):
                viz.setup_style(theme)
                assert ex.worksheet_pdf([4], count=2, seed=0) == reference, theme
        finally:
            viz.setup_style("light")


def test_a_missing_glyph_is_reported_without_a_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = pdf.typeset_markdown("A sign \u4e2d with no glyph, and $x$.")
    assert result.pdf.startswith(b"%PDF-")
    assert any("no glyph" in problem for problem in result.problems)


def test_importing_the_exercises_does_not_load_matplotlib() -> None:
    code = (
        "import sys, numprog.exercises as ex; "
        "print('matplotlib' in sys.modules, callable(ex.worksheet_pdf), "
        "'matplotlib' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["False", "True", "True"]


def test_rc_params_are_left_alone() -> None:
    keys = ("pdf.fonttype", "mathtext.fontset", "figure.facecolor", "font.family")
    before = {k: mpl.rcParams[k] for k in keys}
    ex.worksheet_pdf([4], count=2, seed=0)
    assert {k: mpl.rcParams[k] for k in before} == before


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_every_generator_typesets_without_problems(name, gen) -> None:
    for seed in SEEDS:
        result = pdf.typeset_markdown(_alone(gen(seed)), render=False)
        assert result.problems == (), (name, seed, result.problems)
        assert result.pdf is None and result.pages >= 1


@pytest.mark.parametrize("chapter", list(ex.GENERATORS))
def test_full_worksheets_of_every_chapter(chapter) -> None:
    for seed in (0, 5):
        markdown = _worksheet_markdown([chapter], 8, seed)
        result = pdf.typeset_markdown(markdown, render=False)
        assert result.problems == (), (chapter, seed, result.problems)
        assert result.pages >= 2


def test_math_fallbacks_and_overflow_are_reported_not_raised() -> None:
    markdown = (
        "# Title\n\nBroken $\\frac{1}{$ and $\\begin{tabular}{c}x\\end{tabular}$.\n\n"
        "Wide $" + " + ".join(f"x_{{{k}}}" for k in range(150)) + "$.\n"
    )
    result = pdf.typeset_markdown(markdown)
    assert result.pdf.startswith(b"%PDF-")
    text = " ".join(result.problems)
    assert "raw TeX" in text and "tabular" in text and "too wide" in text


def test_unsupported_macros_and_matrices_become_mathtext() -> None:
    markdown = (
        "Here $A = \\begin{pmatrix}\\tfrac12 & -1 \\\\ 0 & 2\\end{pmatrix}"
        "\\begin{bmatrix}1 \\\\ 2\\end{bmatrix}^T$, $x \\le \\lVert y \\rVert$, "
        "$\\operatorname{sign}(a) \\ge 0$, $(k - m) \\bmod 4$ and "
        "$f = \\begin{cases} 1 & x \\ge 0 \\\\ 0 & x < 0 \\end{cases}$.\n"
    )
    assert pdf.typeset_markdown(markdown).problems == ()


def test_unbraced_arguments_and_labelled_braces_become_mathtext() -> None:
    markdown = (
        "$\\frac\\pi2 + \\frac\\alpha{x} + \\sqrt\\pi$, "
        "$\\underbrace{a + \\dots + a}_{n} = \\overbrace{b + b}^2$.\n"
    )
    assert pdf.typeset_markdown(markdown, render=False).problems == ()


def test_scripts_after_a_matrix_sit_at_its_corners() -> None:
    size = pdf.BODY
    with pdf._typesetting():
        pieces = pdf._formula(
            "\\begin{pmatrix}1 \\\\ 2 \\\\ 3\\end{pmatrix}^T_k x", size, []
        )
    matrix, glue, scripts = pieces[:3]
    assert matrix.text == "pmatrix" and glue.kind == "space"
    (_, up, sup), (_, down, sub) = scripts.children
    # the superscript reaches a little above the matrix, as in TeX; the
    # subscript hangs just below it
    assert matrix.ascent < up + sup.ascent < matrix.ascent + 0.5 * size
    assert matrix.descent <= sub.descent - down < matrix.descent + 0.5 * size
    assert scripts.width < size


def test_a_relation_after_a_matrix_gets_no_extra_gap() -> None:
    size = pdf.BODY
    with pdf._typesetting():
        pieces = pdf._formula(
            "\\begin{vmatrix}1 & 2 \\\\ 3 & 4\\end{vmatrix} = -2", size, []
        )
    gaps = [p.width for p in pieces if p.kind == "space"]
    assert len(gaps) == 1 and gaps[0] < 0.1 * size  # mathtext spaces the '='


def test_command_line_writes_a_pdf(tmp_path) -> None:
    target = tmp_path / "sheet.pdf"
    cmd = [sys.executable, "-m", "numprog.exercises", "--chapter", "6"]
    subprocess.run(
        [*cmd, "--count", "3", "--format", "pdf", "-o", str(target)], check=True
    )
    data = target.read_bytes()
    assert data.startswith(b"%PDF-") and _pages(data) >= 2
    assert data == ex.worksheet_pdf([6], count=3, seed=0)
    missing = subprocess.run([*cmd, "--format", "pdf"], capture_output=True, text=True)
    assert missing.returncode != 0 and "-o" in missing.stderr


def test_a_six_exercise_sheet_is_fast() -> None:
    ex.worksheet_pdf([3], count=6, seed=11)  # warm the font caches
    start = time.process_time()  # CPU time: robust against a busy machine
    ex.worksheet_pdf([2, 4], count=6, seed=12)
    assert time.process_time() - start < 2.0


def test_bold_text_has_no_modifier_letters() -> None:
    """DejaVu Serif Bold draws the superscript letter ᵀ (U+1D40) as an S, so
    the heading 'LDLᵀ' printed as 'LDLˢ'. Bold text (exercise titles in the
    headings, **...** in the texts) writes such scripts as $^T$ instead."""
    modifier = re.compile("[\u1d2c-\u1d6a]")
    bold = re.compile(r"\*\*(.+?)\*\*")
    for name, gen in ALL:
        for seed in range(3):
            e = gen(seed)
            assert not modifier.search(e.title), (name, e.title)
            for text in (e.question, *e.steps, e.solution_markdown()):
                for span in bold.findall(text):
                    assert not modifier.search(span), (name, seed, span)
    ldlt = ex.make("LDLᵀ factorisation", 0)
    assert ldlt.title.startswith("LDL$^T$")
    assert pdf.typeset_markdown(f"## {ldlt.title}\n", render=False).problems == ()


def test_command_line_reports_an_unwritable_file(tmp_path) -> None:
    cmd = [sys.executable, "-m", "numprog.exercises", "--chapter", "6"]
    for fmt in ("pdf", "markdown"):
        for target in (tmp_path / "missing" / "sheet.out", tmp_path):
            proc = subprocess.run(
                [*cmd, "--format", fmt, "-o", str(target)],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 1, (fmt, target)
            assert "Traceback" not in proc.stderr
            assert proc.stderr.startswith("python -m numprog.exercises: cannot write")
