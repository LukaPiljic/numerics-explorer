"""Printable worksheets and the ``python -m numprog.exercises`` command line.

A worksheet lists generated exercises with blank answer lines, then the
worked solutions on a new page, as Markdown or as a single HTML file that
loads marked and KaTeX from a CDN when opened (worksheet; it needs an internet
connection to show anything), or as a PDF typeset without LaTeX that needs no
network (worksheet_pdf in numprog.exercises.pdf; the command line writes it
with --format pdf -o).
"""

import argparse
import html
import sys
from collections.abc import Sequence
from typing import Literal

from numprog.exercises.core import Exercise
from numprog.exercises.registry import GENERATORS

_PAGE_BREAK = '<div style="page-break-before: always"></div>'


def worksheet_exercises(
    chapters: Sequence[int], count: int, seed: int = 0
) -> list[Exercise]:
    """The exercises of a worksheet, seeds seed + k.

    The chapters take turns, so a short sheet already covers every chapter
    asked for. Within a chapter the exercise types are spread evenly over
    its whole list (_spread), starting at an offset that moves with the
    seed: a sheet with fewer exercises than types samples the chapter from
    beginning to end, consecutive seeds show other types, and a sheet with
    at least as many exercises as types contains every type.

    Raises:
        ValueError: for an unknown chapter, no chapter, count < 1 or a
            negative seed.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    if seed < 0:
        raise ValueError(f"seed must be 0 or larger, got {seed}")
    if not chapters:
        raise ValueError("give at least one chapter")
    for chapter in chapters:
        if chapter not in GENERATORS:
            raise ValueError(
                f"unknown chapter {chapter}, use one of {list(GENERATORS)}"
            )
    out = []
    for k in range(count):
        position = k % len(chapters)
        kinds = list(GENERATORS[chapters[position]].values())
        # exercises of this chapter on the sheet, and the index of this one
        many = len(range(position, count, len(chapters)))
        out.append(kinds[_spread(k // len(chapters), many, len(kinds), seed)](seed + k))
    return out


def _spread(j: int, many: int, kinds: int, seed: int) -> int:
    """The type index of the j-th of `many` exercises from a chapter with
    `kinds` exercise types: evenly spaced over the list when many < kinds,
    else every type in turn; shifted by the seed (seed 0 starts at type 0)."""
    step = j * kinds // many if many < kinds else j
    return (seed + step) % kinds


def _worksheet_markdown(chapters: Sequence[int], count: int, seed: int) -> str:
    exs = worksheet_exercises(chapters, count, seed)
    which = ", ".join(str(c) for c in chapters)
    head = (
        f"# Numerics practice sheet, chapter{'s' if len(chapters) > 1 else ''} "
        f"{which}\n\n"
        f"Generated with seed {seed}: `python -m numprog.exercises "
        + " ".join(f"--chapter {c}" for c in chapters)
        + f" --count {count} --seed {seed}` prints the same sheet again. "
        "Fractions are welcome as answers.\n"
    )
    parts = [head]
    for k, e in enumerate(exs, start=1):
        blanks = "\n".join(f"- {f.label}: ______________" for f in e.fields)
        parts.append(f"## Exercise {k}: {e.title}\n\n{e.question}\n\n{blanks}\n")
    parts.append(_PAGE_BREAK + "\n\n# Solutions\n")
    for k, e in enumerate(exs, start=1):
        parts.append(f"## Exercise {k}: {e.title}\n\n{e.solution_markdown()}\n")
    return "\n".join(parts)


_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<style>
  body {{ font: 15px/1.55 Georgia, serif; max-width: 46em; margin: 2em auto;
         padding: 0 1em; color: #111; background: #fff; }}
  h1 {{ font-size: 1.6em; }} h2 {{ font-size: 1.15em; margin-top: 1.8em; }}
  li {{ margin: 0.5em 0; }} code {{ font-size: 0.95em; }}
  @media print {{
    body {{ margin: 0; }}
    h2 {{ break-after: avoid; }}
    /* keep the answer lines of an exercise together and with its question */
    ul, ol {{ break-inside: avoid; }}
    p + ul, p + ol {{ break-before: avoid; }}
  }}
</style>
</head>
<body>
<div id="sheet">Loading the worksheet (needs an internet connection for
the math fonts)...</div>
<script type="text/markdown" id="source">{source}</script>
<script>
  // protect the LaTeX from Markdown, render the Markdown, then the math
  // undo the escaping of "</" that keeps the script block intact
  const raw = document.getElementById("source").textContent
    .replace(/<\\\\\\//g, "</");
  const math = [];
  const pattern = /\\$\\$[\\s\\S]+?\\$\\$|\\$[^$\\n]+?\\$/g;
  const text = raw.replace(pattern, m => {{
    math.push(m);
    return "@@MATH" + (math.length - 1) + "@@";
  }});
  let out = marked.parse(text);
  out = out.replace(/@@MATH(\\d+)@@/g, (_, i) =>
    math[+i].replace(/&/g, "&amp;").replace(/</g, "&lt;"));
  const sheet = document.getElementById("sheet");
  sheet.innerHTML = out;
  renderMathInElement(sheet, {{
    delimiters: [
      {{left: "$$", right: "$$", display: true}},
      {{left: "$", right: "$", display: false}},
    ],
    throwOnError: false,
  }});
</script>
</body>
</html>
"""


def worksheet(
    chapters: Sequence[int],
    count: int = 6,
    seed: int = 0,
    fmt: Literal["markdown", "html"] = "markdown",
) -> str:
    """A printable practice sheet: the exercises, then the solutions on a new page.

    Every exercise lists its answer boxes as blank lines; the solution page
    repeats the worked steps and answers. The same chapters, count and seed
    always give the same sheet. "markdown" can be printed from any Markdown
    viewer with math support; "html" is a single HTML file that loads
    marked and KaTeX from a CDN when opened and renders the Markdown and
    LaTeX in the browser (so it needs an internet connection; offline use
    worksheet_pdf), and it prints with the solutions on a separate page.
    For a PDF (bytes, no network needed) use worksheet_pdf with the same
    arguments.

    Raises:
        ValueError: for an unknown chapter or format (fmt="pdf" points to
            worksheet_pdf), count < 1 or a negative seed.
    """
    source = _worksheet_markdown(list(chapters), count, seed)
    if fmt == "markdown":
        return source
    if fmt == "html":
        title = source.splitlines()[0].removeprefix("# ")
        # inside <script> only "</" could end the block early
        return _HTML.format(
            title=html.escape(title), source=source.replace("</", "<\\/")
        )
    if fmt == "pdf":
        raise ValueError(
            "fmt='pdf' gives bytes, not text: use worksheet_pdf(chapters, count, seed)"
        )
    raise ValueError(f"fmt must be 'markdown' or 'html', got {fmt!r}")


def write_worksheet(
    chapters: Sequence[int],
    count: int,
    seed: int,
    fmt: Literal["markdown", "html", "pdf"],
    output: str | None,
) -> None:
    """Write a worksheet to the file `output`, or print it (not a PDF).

    Raises:
        ValueError: for bad arguments, including a PDF without `output`.
        OSError: if the file cannot be written.
    """
    if fmt == "pdf":
        if not output:
            raise ValueError("--format pdf writes binary data: give a file with -o")
        from numprog.exercises.pdf import worksheet_pdf

        data = worksheet_pdf(chapters, count, seed)
        with open(output, "wb") as fh:
            fh.write(data)
        return
    text = worksheet(chapters, count, seed, fmt)
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
        sys.stdout.flush()  # a full disk shows up here, not at exit


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: print a worksheet, e.g. --chapter 2 --count 6 --seed 1
    (--format pdf -o sheet.pdf writes a PDF)."""
    parser = argparse.ArgumentParser(
        prog="python -m numprog.exercises",
        description="Print a practice worksheet with solutions on a separate page.",
    )
    parser.add_argument(
        "--chapter",
        type=int,
        action="append",
        required=True,
        help="chapter number (repeat for several chapters)",
    )
    parser.add_argument("--count", type=int, default=6, help="number of exercises")
    parser.add_argument("--seed", type=int, default=0, help="seed for the numbers")
    parser.add_argument(
        "--format",
        choices=("markdown", "html", "pdf"),
        default="markdown",
        dest="fmt",
        help="pdf needs -o",
    )
    parser.add_argument("-o", "--output", help="write to this file instead of stdout")
    args = parser.parse_args(argv)
    from numprog.cli import discard_stdout, use_utf8_stdout  # light: no numpy

    use_utf8_stdout()
    try:
        write_worksheet(args.chapter, args.count, args.seed, args.fmt, args.output)
    except ValueError as err:
        parser.error(str(err))
    except BrokenPipeError:
        # the reader closed the pipe early (`... | head`): stop quietly
        discard_stdout()
        parser.exit(1)
    except OSError as err:
        if not args.output:
            discard_stdout()
        parser.exit(1, f"{parser.prog}: {write_error(err, args.output)}\n")


def write_error(err: OSError, output: str | None) -> str:
    """'cannot write sheet.md: No such file or directory' (one line)."""
    where = output or "to standard output"
    return f"cannot write {where}: {err.strerror or err}"
