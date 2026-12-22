"""Consistency checks between notebooks and the package build."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WHEEL_PATTERN = re.compile(r"numprog-([\w.]+)-py3-none-any\.whl")
# Every notebook file: the chapters and their bonus companions. A bonus
# notebook NN_bonus_<name>.py holds the methods of chapter NN_<name> that go
# beyond the course; it is not a chapter of its own (no registry entry, card
# or README row) and links back to its chapter.
NOTEBOOKS = sorted((ROOT / "notebooks").glob("part[0-9]/[0-9]*.py"))
BONUS = [p for p in NOTEBOOKS if "_bonus_" in p.stem]
CHAPTER_NOTEBOOKS = [p for p in NOTEBOOKS if p not in BONUS]


def bonus_stem(chapter_slug: str) -> str:
    """01_floating_point -> 01_bonus_floating_point"""
    number, name = chapter_slug.split("_", 1)
    return f"{number}_bonus_{name}"


def test_every_part1_chapter_has_a_bonus_notebook_and_each_bonus_has_a_chapter() -> (
    None
):
    from numprog import chapters as chs

    stems = {p.stem for p in BONUS}
    expected = {bonus_stem(c.slug) for c in chs.by_part(1)}
    assert expected <= stems, f"missing bonus notebooks: {sorted(expected - stems)}"
    by_bonus = {bonus_stem(c.slug): c for c in chs.CHAPTERS}
    for p in BONUS:
        assert p.stem in by_bonus, (
            f"{p.name}: no chapter {p.stem.replace('_bonus', '')}"
        )
        chapter = by_bonus[p.stem]
        assert p.parent.name == f"part{chapter.part}", p.name
        # the chapter points to its bonus notebook, and the bonus back to it
        assert f"../{p.stem}/" in chs.notebook_path(chapter).read_text(), chapter.slug
        assert f"../{chapter.slug}/" in p.read_text(), p.name


def test_notebook_wheel_names_match_package_version() -> None:
    # The browser version installs numprog from a wheel with a hard-coded name;
    # after a version bump in pyproject.toml the notebooks must be updated too.
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    # (the landing page gets its wheel name from numprog.__version__ when it is
    # rendered, see scripts/build_landing.py)
    for path in NOTEBOOKS:
        for found in WHEEL_PATTERN.findall(path.read_text()):
            assert found == version, f"{path.name}: wheel {found} != {version}"


def test_package_version_matches_pyproject() -> None:
    import numprog

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert numprog.__version__ == version


def test_every_chapter_loads_the_theme_and_the_page_chrome() -> None:
    # Project convention: App(css_file="../numerics.css",
    # html_head_file="../chrome.html"); marimo only logs a missing file, so
    # the back link and the contents would silently disappear from the site
    assert len(CHAPTER_NOTEBOOKS) == 8
    for nb in NOTEBOOKS:
        app_call = re.search(r"app = marimo\.App\((.*?)\n\)", nb.read_text(), re.S)
        assert app_call, nb.name
        args = app_call.group(1)
        assert 'css_file="../numerics.css"' in args, nb.name
        assert 'html_head_file="../chrome.html"' in args, nb.name
    chrome = (ROOT / "notebooks" / "chrome.html").read_text()
    assert 'class="nx-back" href="../"' in chrome  # site/<name>/ -> site/
    assert "MutationObserver" in chrome and "localStorage" in chrome


@pytest.mark.notebooks
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_runs_as_script(notebook: Path) -> None:
    # Running a marimo notebook as a script executes every cell and exits with
    # an error if one of them raises, so an API change in src/ cannot silently
    # break a notebook. Slow, hence opt-in; CI runs it in parallel with
    # pytest-xdist (pytest -m notebooks -n auto).
    # NUMPROG_FAST=1 (set in CI) lets heavy notebooks shrink their runs
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, str(notebook)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
