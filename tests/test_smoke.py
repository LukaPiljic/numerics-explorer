"""Every module of the package imports, and every topic module has tests.

The topic modules live in one package per chapter,
numprog.part<P>.ch<NN_name>.<module>, and their tests in the mirrored folder
tests/part<P>/ch<NN_name>/test_<module>.py.

The second half smoke-tests the `numprog` command line where it meets the
outside world: errors, unwritable output, Ctrl+C, code pages and the bonus
notebooks.
"""

import importlib
import io
import os
import pkgutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import numprog
from numprog import chapters as chs
from numprog import cli
from numprog import exercises as ex

TESTS = Path(__file__).resolve().parent
MODULES = sorted(
    m.name
    for m in pkgutil.walk_packages(numprog.__path__, prefix="numprog.")
    if m.name != "numprog.__main__" and not m.name.endswith(".__main__")
)
# topic modules: numprog.part<P>.ch<NN_name>.<module>, private ones excluded
TOPIC_MODULES = [
    m
    for m in MODULES
    if m.startswith("numprog.part")
    and m.count(".") == 3
    and not m.rsplit(".", 1)[1].startswith("_")
]
# topic modules tested in another module's test file (none in Part 1)
SHARED_TESTS: set[str] = set()


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_every_chapter_has_its_package_and_nothing_else_is_there() -> None:
    for part in chs.PARTS:
        package = importlib.import_module(f"numprog.part{part}")
        found = {m.name for m in pkgutil.iter_modules(package.__path__)}
        expected = {f"ch{c.slug}" for c in chs.by_part(part)}
        assert found == expected, part
        assert package.__all__ == sorted(expected), part


@pytest.mark.parametrize("name", TOPIC_MODULES)
def test_topic_module_has_a_test_file_in_the_mirrored_folder(name: str) -> None:
    if name in SHARED_TESTS:
        pytest.skip("covered by the test file of another module")
    _, part, chapter, module = name.split(".")
    assert (TESTS / part / chapter / f"test_{module}.py").is_file()


def test_tests_mirror_the_package() -> None:
    # no test file without a module next to it in the package
    for test in TESTS.glob("part[0-9]/ch*/test_*.py"):
        module = test.stem.removeprefix("test_")
        source = Path(numprog.__file__).parent / test.relative_to(TESTS).parent
        assert (source / f"{module}.py").is_file(), test


def test_chapter_packages_list_exactly_their_modules() -> None:
    for c in chs.CHAPTERS:
        package = importlib.import_module(f"numprog.{c.package}")
        found = {
            m.name
            for m in pkgutil.iter_modules(package.__path__)
            if not m.name.startswith("_")
        }
        assert set(package.__all__) == found, c.slug
        # every module of a chapter's package is one of the chapter's topics
        assert {f"{c.package}.{m}" for m in found} <= set(c.modules), c.slug


# --------------------------------------------------------------------------
# The numprog command line
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["0"], "unknown chapter 0"),
        (["1", "-n", "0"], "count must be at least 1"),
        (["1", "--seed", "-5"], "seed must be 0 or larger, got -5"),
        (["1", "--format", "pdf"], "give a file with -o"),
    ],
)
def test_worksheet_errors_show_the_usage_of_numprog_worksheet(
    argv, message, capsys
) -> None:
    with pytest.raises(SystemExit) as exit_:
        cli.main(["worksheet", *argv])
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "usage: numprog worksheet" in err and "--chapter" not in err
    assert "numprog worksheet: error: " in err and message in err


def test_worksheet_writes_a_pdf_and_reports_an_unwritable_file(
    tmp_path, capsys
) -> None:
    target = tmp_path / "sheet.pdf"
    assert (
        cli.main(["worksheet", "4", "-n", "2", "--format", "pdf", "-o", str(target)])
        == 0
    )
    assert target.read_bytes() == ex.worksheet_pdf([4], count=2, seed=0)
    for bad in (tmp_path / "missing" / "sheet.md", tmp_path):
        with pytest.raises(SystemExit) as exit_:
            cli.main(["worksheet", "4", "-o", str(bad)])
        assert exit_.value.code == 1
        assert f"numprog worksheet: cannot write {bad}: " in capsys.readouterr().err


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
@pytest.mark.parametrize(
    "argv",
    [
        ["-m", "numprog", "list"],
        ["-m", "numprog", "worksheet", "1"],
        ["-m", "numprog.exercises", "--chapter", "1"],
    ],
)
def test_a_full_disk_is_one_line_not_a_traceback(argv) -> None:
    with open("/dev/full", "w") as full:
        proc = subprocess.run(
            [sys.executable, *argv], stdout=full, stderr=subprocess.PIPE, text=True
        )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr and "Exception ignored" not in proc.stderr
    assert "No space left on device" in proc.stderr
    assert len(proc.stderr.strip().splitlines()) == 1


def test_redirected_output_is_utf8_under_a_legacy_code_page(monkeypatch) -> None:
    # Windows before Python 3.15: a redirected stdout uses the ANSI code
    # page, which cannot encode the α, subscripts and superscripts
    raw = io.BytesIO()
    legacy = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", legacy)
    assert cli.main(["info", "1"]) == 0
    assert cli.main(["worksheet", "8", "-n", "2"]) == 0
    legacy.flush()
    text = raw.getvalue().decode("utf-8")
    assert "α" in text and "Numerics practice sheet" in text


def test_a_console_keeps_its_encoding(monkeypatch) -> None:
    class Console(io.TextIOWrapper):
        def isatty(self) -> bool:
            return True

    console = Console(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    cli.use_utf8_stdout()
    assert console.encoding == "cp1252"


def test_legacy_code_page_in_a_real_process(tmp_path) -> None:
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    for argv in (["info", "1"], ["worksheet", "2", "-n", "2"]):
        proc = subprocess.run(
            [sys.executable, "-m", "numprog", *argv], capture_output=True, env=env
        )
        assert proc.returncode == 0, proc.stderr.decode()
        proc.stdout.decode("utf-8")  # UTF-8, not cp1252


class _FakeChild:
    """A child process whose wait() is interrupted by Ctrl+C twice."""

    def __init__(self, code: int) -> None:
        self.code, self.interrupts = code, 2

    def wait(self) -> int:
        if self.interrupts:
            self.interrupts -= 1
            raise KeyboardInterrupt
        return self.code


def test_ctrl_c_waits_for_the_child_instead_of_killing_it(monkeypatch, capsys) -> None:
    for code, expected in ((0, 0), (3, 3), (-signal.SIGINT, 128 + signal.SIGINT)):
        child = _FakeChild(code)
        monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd, cwd=None, c=child: c)
        assert cli._run(["marimo", "edit", "x.py"]) == expected
        assert child.interrupts == 0  # waited through both interrupts
    assert "$ marimo edit x.py" in capsys.readouterr().out


def test_ctrl_c_during_the_tests_skips_the_notebook_run(monkeypatch) -> None:
    started = []

    def popen(cmd, cwd=None):
        started.append(cmd)
        child = _FakeChild(2)  # pytest reports the interruption with code 2
        child.interrupts = 1
        return child

    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    assert cli.main(["test", "8", "--notebook"]) == 2
    assert len(started) == 1  # the notebook run did not start


# a stand-in for marimo: it ignores Ctrl+C for a second, then ends normally
_CHILD = (
    "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
    "time.sleep(1.0); print('finished normally', flush=True)"
)
# numprog's _run in a process of its own, which then gets Ctrl+C itself
_PARENT = (
    "import os, signal, sys, threading\n"
    "from numprog import cli\n"
    "threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start()\n"
    "print('exit code', cli._run([sys.executable, '-c', sys.argv[1]]))\n"
)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ctrl_c_lets_a_real_child_finish() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _PARENT, _CHILD],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0
    assert "finished normally" in proc.stdout and "exit code 0" in proc.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["-m", "numprog", "worksheet", "2"],
        ["-m", "numprog.exercises", "--chapter", "2"],
        ["-m", "numprog", "info", "1"],
    ],
)
def test_output_into_a_closed_pipe_is_quiet(argv) -> None:
    # `numprog worksheet 2 | head -3` closes the pipe early: no traceback
    # and no "cannot write" message
    proc = subprocess.Popen(
        [sys.executable, *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    proc.stdout.close()  # before the process writes: every write hits a closed pipe
    stderr = proc.stderr.read().decode()
    proc.wait(timeout=60)
    assert "Traceback" not in stderr, stderr
    assert "Broken" not in stderr and "cannot write" not in stderr, stderr


@pytest.mark.skipif(chs.repo_root() is None, reason="needs the notebooks")
def test_info_open_and_test_know_the_bonus_notebook(capsys, monkeypatch) -> None:
    assert cli.main(["info", "3"]) == 0
    assert "bonus     notebooks/part1/03_bonus_quadrature.py" in capsys.readouterr().out
    assert cli.main(["open", "3", "--bonus", "--dry-run"]) == 0
    assert capsys.readouterr().out.strip().endswith("part1/03_bonus_quadrature.py")
    assert cli.main(["open", "3", "--bonus", "--app", "--dry-run"]) == 0
    assert "marimo run" in capsys.readouterr().out
    assert cli.main(["test", "3", "--notebook", "--dry-run"]) == 0
    assert "-k 03_quadrature or 03_bonus_quadrature" in capsys.readouterr().out
    monkeypatch.setattr(cli, "_bonus_path", lambda ch: None)
    with pytest.raises(SystemExit, match="chapter 3 has no bonus notebook"):
        cli.main(["open", "3", "--bonus"])
    assert cli.main(["test", "3", "--notebook", "--dry-run"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("-k 03_quadrature")
