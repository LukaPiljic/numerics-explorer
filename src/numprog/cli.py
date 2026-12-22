"""The `numprog` command: find, open, test and practise a chapter.

    numprog list                 all chapters, grouped by part and section
    numprog list --part 1        only part 1
    numprog info 3               modules, tests, exercises, notebooks, website
    numprog open 3               open the notebook in marimo (editable)
    numprog open 3 --app         open it as an app, code hidden
    numprog open 3 --bonus       open the chapter's bonus notebook instead
    numprog test 3               run the chapter's tests (and --notebook: both
                                 notebooks of the chapter)
    numprog worksheet 3 2 -n 6   printable practice sheet (Markdown, HTML or,
                                 with -o, PDF)
    numprog coverage             outline topic codes and the chapters covering them

Run it with `uv run numprog ...` in the repository (or `python -m numprog`).
`open` and `test` need a repository checkout with the dev dependencies
(marimo, pytest); the other commands work from an installed wheel too.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from numprog import chapters as chs


def use_utf8_stdout() -> None:
    """Write UTF-8 to a redirected stdout (a file or a pipe).

    On Windows, Python before 3.15 writes redirected output in the ANSI code
    page, which has no α, ₂ or ⁹, so `numprog worksheet 2 > sheet.md` would
    stop with a UnicodeEncodeError. A console keeps its own encoding.
    """
    out = sys.stdout
    try:
        if out.isatty() or (out.encoding or "").lower().replace("-", "") == "utf8":
            return
        out.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass  # a replaced stdout without reconfigure: leave it as it is


def discard_stdout() -> None:
    """Point stdout at devnull after a failed write.

    The unwritten text stays in the buffer, and the interpreter's final
    flush would fail again with "Exception ignored ..." (see the Python
    docs on SIGPIPE).
    """
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (AttributeError, OSError, ValueError):
        pass  # no real file descriptor (a captured stdout): nothing to flush


def _chapter(number: int) -> chs.Chapter:
    try:
        return chs.get(number)
    except KeyError as err:
        raise SystemExit(f"numprog: {err.args[0]}") from None


def _bonus_path(ch: chs.Chapter) -> Path | None:
    """The chapter's bonus notebook NN_bonus_<name>.py, if the checkout has one."""
    if chs.repo_root() is None:
        return None
    number, name = ch.slug.split("_", 1)
    path = chs.notebook_path(ch).with_name(f"{number}_bonus_{name}.py")
    return path if path.is_file() else None


def _exercise_names(number: int) -> list[str]:
    from numprog import exercises

    return exercises.names(number) if number in exercises.GENERATORS else []


def cmd_list(args: argparse.Namespace) -> int:
    """numprog list: the chapters by part and section, with course numbers."""
    parts = [args.part] if args.part else list(chs.PARTS)
    for part in parts:
        print(f"\n{chs.PARTS[part]}")
        chapters = chs.by_part(part)
        # a part with one section is named after it: no heading
        several = len({ch.section for ch in chapters}) > 1
        section = None
        for ch in chapters:
            if several and ch.section != section:
                section = ch.section
                print(f"  {section}")
            courses = f"  [{', '.join(ch.courses)}]" if ch.courses else ""
            print(f"    {ch.number:>2}  {ch.title}{courses}")
    if any(ch.courses for part in parts for ch in chs.by_part(part)):
        print("\nIn brackets: TUM courses with overlapping topics (unofficial project)")
    print("\nOpen one with: numprog open <number>   (or numprog info <number>)")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """numprog info N: modules, tests, practice, notebook and web link of chapter N."""
    ch = _chapter(args.chapter)
    print(f"Chapter {ch.number}: {ch.title}")
    part = chs.PARTS[ch.part]
    named = part.endswith(ch.section)  # the section is the part's theme
    print(f"  part      {part}" + ("" if named else f" / {ch.section}"))
    print(f"  notebook  {ch.notebook}")
    bonus = _bonus_path(ch)
    if bonus is not None:
        print(f"  bonus     {bonus.relative_to(chs.repo_root()).as_posix()}")
    print(f"  website   {ch.url}")
    print(f"  modules   {', '.join('numprog.' + m for m in ch.modules)}")
    if ch.courses:
        print(f"  courses   {', '.join(ch.courses)}  (TUM module numbers)")
    if chs.repo_root() is not None:
        tests = [str(p.relative_to(chs.repo_root())) for p in chs.chapter_tests(ch)]
        print(f"  tests     {', '.join(tests) or '(shared test files)'}")
    names = _exercise_names(ch.number)
    if names:
        print("  practice  " + "\n            ".join(names))
    return 0


def _run_interruptible(cmd: list[str]) -> tuple[int, bool]:
    """Run cmd in the repository: its exit code, and whether Ctrl+C was pressed.

    Ctrl+C reaches the child too (same console), so numprog only waits: the
    child decides how to stop (marimo asks for confirmation). With
    subprocess.call numprog would print a KeyboardInterrupt traceback and
    kill the child after a quarter of a second.
    """
    print("$ " + " ".join(cmd), flush=True)
    try:
        proc = subprocess.Popen(cmd, cwd=chs.repo_root())
    except FileNotFoundError as err:  # pragma: no cover - interpreter missing
        raise SystemExit(f"numprog: {err}") from None
    interrupted = False
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:
            interrupted = True
    # ended by a signal (POSIX gives -N): report it as the shell does, 128 + N
    return (128 - code if code < 0 else code), interrupted


def _run(cmd: list[str]) -> int:
    """Run cmd in the repository and return its exit code (see above)."""
    return _run_interruptible(cmd)[0]


def cmd_open(args: argparse.Namespace) -> int:
    """numprog open N: open chapter N's notebook in marimo (edit or app mode)."""
    ch = _chapter(args.chapter)
    try:
        path = chs.notebook_path(ch)
    except FileNotFoundError as err:
        raise SystemExit(f"numprog: {err}") from None
    if args.bonus:
        path = _bonus_path(ch)
        if path is None:
            raise SystemExit(f"numprog: chapter {ch.number} has no bonus notebook")
    mode = "run" if args.app else "edit"
    cmd = [sys.executable, "-m", "marimo", mode, str(path)]
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    return _run(cmd)


def cmd_test(args: argparse.Namespace) -> int:
    """numprog test N: run the tests of chapter N's modules (and its notebook)."""
    ch = _chapter(args.chapter)
    try:
        tests = [str(p) for p in chs.chapter_tests(ch)]
    except FileNotFoundError as err:
        raise SystemExit(f"numprog: {err}") from None
    cmds = [[sys.executable, "-m", "pytest", "-q", *tests]]
    if args.notebook:
        nb_test = str(chs.repo_root() / "tests" / "test_notebooks.py")
        bonus = _bonus_path(ch)
        # one pytest -k expression for the chapter and its bonus notebook
        select = ch.slug if bonus is None else f"{ch.slug} or {bonus.stem}"
        cmds.append(
            [sys.executable, "-m", "pytest", "-q", "-m", "notebooks", nb_test,
             "-k", select]
        )  # fmt: skip
    if args.dry_run:
        for cmd in cmds:
            print(" ".join(cmd))
        return 0
    codes = []
    for cmd in cmds:
        code, interrupted = _run_interruptible(cmd)
        codes.append(code)
        if interrupted:  # Ctrl+C stops the tests, not only the current run
            break
    return max(codes)


def cmd_worksheet(args: argparse.Namespace) -> int:
    """numprog worksheet N ...: print a practice sheet (see numprog.exercises)."""
    from numprog.exercises.worksheet import write_error, write_worksheet

    try:
        write_worksheet(args.chapters, args.count, args.seed, args.fmt, args.output)
    except ValueError as err:
        args.parser.error(str(err))  # the usage of `numprog worksheet`
    except BrokenPipeError:
        raise  # `numprog worksheet 2 | head`: main stops quietly
    except OSError as err:
        if not args.output:
            discard_stdout()
        args.parser.exit(1, f"{args.parser.prog}: {write_error(err, args.output)}\n")
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    """numprog coverage: every outline code with its chapters, then the gaps."""
    cov = chs.coverage()
    print("Outline topic codes and the chapters that cover them\n")
    for code, numbers in cov.items():
        if numbers:
            where = ", ".join(f"ch{n}" for n in numbers)
        elif code in chs.OPEN:
            where = f"- (open: {chs.OPEN[code]})"
        elif code in chs.IN_FURTHER:
            where = "- (in the follow-up project)"
        else:
            where = "- (not planned)"
        print(f"  {code:<4} {where}")
    covered = sum(1 for numbers in cov.values() if numbers)
    print(f"\n{covered} of {len(cov)} codes covered.")
    print(f"\nOpen ({len(chs.OPEN)}): codes nobody covers yet")
    for code, task in chs.OPEN.items():
        print(f"  {code:<4} {task}")
    print(f"\nIn the follow-up project ({len(chs.IN_FURTHER)}): {chs.FURTHER_URL}")
    print("  " + " ".join(chs.IN_FURTHER))
    print(f"\nNot planned ({len(chs.NOT_PLANNED)}):")
    for code, reason in chs.NOT_PLANNED.items():
        print(f"  {code:<4} {reason}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with one subcommand per cmd_* function."""
    parser = argparse.ArgumentParser(
        prog="numprog",
        description="Numerics Explorer: list, open, test and practise the chapters.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list the chapters by part")
    p.add_argument("--part", type=int, choices=tuple(chs.PARTS))
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="what a chapter contains and where it lives")
    p.add_argument("chapter", type=int)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("open", help="open a chapter's notebook in marimo")
    p.add_argument("chapter", type=int)
    p.add_argument("--app", action="store_true", help="app mode, code hidden")
    p.add_argument(
        "--bonus", action="store_true", help="the chapter's bonus notebook instead"
    )
    p.add_argument("--dry-run", action="store_true", help="only print the command")
    p.set_defaults(func=cmd_open)

    p = sub.add_parser("test", help="run the tests of a chapter's modules")
    p.add_argument("chapter", type=int)
    p.add_argument(
        "--notebook", action="store_true", help="also run the notebook as a script"
    )
    p.add_argument("--dry-run", action="store_true", help="only print the command")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("worksheet", help="print a practice worksheet")
    p.add_argument("chapters", type=int, nargs="+")
    p.add_argument("-n", "--count", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--format",
        choices=("markdown", "html", "pdf"),
        default="markdown",
        dest="fmt",
        help="pdf needs -o",
    )
    p.add_argument("-o", "--output", help="write to this file instead of stdout")
    p.set_defaults(func=cmd_worksheet, parser=p)

    p = sub.add_parser("coverage", help="which chapters cover each outline topic code")
    p.set_defaults(func=cmd_coverage)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse argv (default sys.argv[1:]), run the subcommand, return its exit code."""
    args = build_parser().parse_args(argv)
    use_utf8_stdout()  # α and subscripts in a file under a Windows code page
    try:
        code = args.func(args)
        # short output still sits in the buffer: flush it here, inside the
        # try, or a closed pipe only shows up at interpreter exit
        sys.stdout.flush()
        return code
    except BrokenPipeError:
        # The reader closed the pipe early (`numprog list | head`): stop
        # quietly. Point stdout at devnull so the interpreter's final flush
        # does not raise again (see the Python docs on SIGPIPE).
        discard_stdout()
        return 1
    except OSError as err:  # e.g. `numprog list > /dev/full`: disk full
        discard_stdout()
        print(f"numprog: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
