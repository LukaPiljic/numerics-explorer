"""The table of contents (numprog.chapters) agrees with the files, and the CLI works."""

import html
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import numprog
from numprog import chapters as chs
from numprog import cli, exercises

ROOT = Path(__file__).resolve().parent.parent
LATER = [p for p in chs.PARTS if p > 1]  # the parts with a page of their own


def _build_landing():
    # scripts/ is not a package: load the renderer from its file
    spec = importlib.util.spec_from_file_location(
        "build_landing", ROOT / "scripts" / "build_landing.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _landing_page(page: str = "index.html") -> str:
    return _build_landing().render(page)


def test_chapter_pager_follows_each_part_and_leads_on_to_the_next_part() -> None:
    # notebooks/chrome.html links each chapter to its neighbours in this list
    nav = _build_landing().nav_data()
    parts = nav["parts"]
    assert set(parts) == {str(p) for p in chs.PARTS}
    for key, part in parts.items():
        slugs = [c["slug"] for c in part["chapters"]]
        assert slugs == [c.slug for c in chs.by_part(int(key))]
        assert all(c["label"] and c["title"] for c in part["chapters"])
        assert "&amp;" not in json.dumps(part)  # titles are plain text
        assert part["title"] == chs.PARTS[int(key)]
    # each part has its page; the last chapter of a part leads on to the next
    # part's page, after Part 1 to the choice of the next part, after the
    # last part nowhere
    assert parts["1"]["home"] == "./"
    assert parts["1"]["next"]["href"] == "./#next-parts"
    for p in LATER:
        assert parts[str(p)]["home"] == f"part{p}.html"
        nxt = parts[str(p)]["next"]
        if p + 1 in chs.PARTS:
            assert nxt["href"] == f"part{p + 1}.html", p
            assert nxt["label"] == f"Part {p + 1}" and nxt["title"], p
        else:
            assert nxt is None
    # a chapter with a bonus notebook (NN_bonus_<name>.py) links to it
    for key, part in parts.items():
        for c in part["chapters"]:
            number, name = c["slug"].split("_", 1)
            bonus = ROOT / "notebooks" / f"part{key}" / f"{number}_bonus_{name}.py"
            if bonus.exists():
                assert c["bonus"] == bonus.stem and c["bonus_title"], c["slug"]
            else:
                assert "bonus" not in c, c["slug"]


def test_chapters_name_what_they_build_on_and_lead_to() -> None:
    landing = _build_landing()
    conn = landing.connections()
    order = [c.slug for c in landing.path_order()]
    assert order == [c.slug for p in chs.PARTS for c in chs.by_part(p)]
    edges = 0
    for slug, d in conn.items():
        for b in d["builds_on"]:
            # only earlier chapters are prerequisites, and the relation is
            # mirrored by leads_to
            assert order.index(b.slug) < order.index(slug), (slug, b.slug)
            assert any(c.slug == slug for c in conn[b.slug]["leads_to"])
            edges += 1
        for key in ("builds_on", "leads_to"):
            positions = [order.index(c.slug) for c in d[key]]
            assert positions == sorted(positions), (slug, key)
    assert edges >= 5  # the imports were found
    # a few that the code makes certain: iterative methods (6) build on
    # interpolation and direct solvers and lead nowhere later in Part 1
    numbers = {
        s: {k: [c.number for c in v] for k, v in d.items()} for s, d in conn.items()
    }
    assert {2, 4} <= set(numbers["06_iterative_methods"]["builds_on"])
    assert 6 in numbers["04_direct_solvers"]["leads_to"]
    assert 4 in numbers["05_odes"]["builds_on"]
    # the same edges in the notebooks' data
    nav = landing.nav_data()
    for part in nav["parts"].values():
        for c in part["chapters"]:
            assert c["builds_on"] == [b.slug for b in conn[c["slug"]]["builds_on"]]
            assert c["leads_to"] == [b.slug for b in conn[c["slug"]]["leads_to"]]
    # what a later part needs beyond Part 1 comes from earlier later parts
    for p in LATER:
        for c in landing.part_prerequisites(p):
            assert 1 < c.part < p, (p, c.slug)


def test_back_link_targets_exist_on_the_chapter_lists() -> None:
    # a notebook's back link goes to the page of its card (../part3.html#<slug>)
    # or to ../#<slug>, which web/app.js forwards with the same map; each
    # card carries its slug as id
    where = _build_landing().nav_data()["pages"]
    for part in chs.PARTS:
        page = _landing_page("index.html" if part == 1 else f"part{part}.html")
        for c in chs.by_part(part):
            assert f'id="{c.slug}"' in page, c.slug
            expected = "./" if part == 1 else f"part{part}.html"
            assert where[c.slug] == f"{expected}#{c.slug}", c.slug
    # the anchors of the pages of the later parts, which moved to the
    # follow-up project, lead to the link to it
    for anchor in ("part2", "part5", "part2a", "part2d", "capstone-2", "deeper"):
        assert where[anchor] == "./#next-parts", anchor
    # and so do the cards of the chapters that moved
    assert len(chs.MOVED_SLUGS) == 26
    assert not set(chs.MOVED_SLUGS) & {c.slug for c in chs.CHAPTERS}
    for slug in chs.MOVED_SLUGS:
        assert where[slug] == "./#next-parts", slug
    assert 'id="next-parts"' in _landing_page()


def test_every_notebook_is_registered_in_its_part() -> None:
    on_disk = {
        (int(p.parent.name[4:]), p.stem)
        for p in (ROOT / "notebooks").glob("part[0-9]/[0-9]*.py")
        if "_bonus_" not in p.stem  # companions, see tests/test_notebooks.py
    }
    registered = {(c.part, c.slug) for c in chs.CHAPTERS}
    assert on_disk == registered
    assert not list((ROOT / "notebooks").glob("[0-9]*.py"))  # nothing left at the top
    # a package and a test folder per part, and nothing in the wrong part
    for part in chs.PARTS:
        packages = {
            p.name for p in (ROOT / "src" / "numprog" / f"part{part}").glob("ch*")
        }
        assert packages == {f"ch{c.slug}" for c in chs.by_part(part)}, part
        tests = {p.name for p in (ROOT / "tests" / f"part{part}").glob("ch*")}
        assert tests == packages, part


def test_registry_is_consistent() -> None:
    numbers = [c.number for c in chs.CHAPTERS]
    assert len(set(numbers)) == len(numbers)
    assert list(chs.PARTS) == [1]
    for c in chs.CHAPTERS:
        assert c.slug.startswith(f"{c.number:02d}_")
        assert c.section in chs.SECTIONS
        assert (c.part == 1) == (chs.SECTIONS.index(c.section) < 2)
        for m in c.modules:
            importlib.import_module(f"numprog.{m}")
        assert chs.notebook_path(c).is_file()
        assert chs.chapter_tests(c), c.slug  # every chapter has tests
    # a section belongs to exactly one part
    for section in chs.SECTIONS:
        assert len({c.part for c in chs.CHAPTERS if c.section == section}) == 1
    assert [c.number for c in chs.by_part(1)] == list(range(1, 9))
    with pytest.raises(ValueError, match="part must be one of"):
        chs.by_part(2)  # the later parts are in the follow-up project


def test_sections_follow_their_order() -> None:
    for part in chs.PARTS:
        chosen = chs.by_part(part)
        # within a section, the order is the order of CHAPTERS
        for section in {c.section for c in chosen}:
            in_part = [c.number for c in chosen if c.section == section]
            listed = [c.number for c in chs.CHAPTERS if c.section == section]
            assert in_part == listed, section
        # and the sections follow SECTIONS
        indices = [chs.SECTIONS.index(c.section) for c in chosen]
        assert indices == sorted(indices)
    # every later part states its purpose (there is none in this project)
    assert set(chs.PART_INTROS) == set(LATER)
    assert all(text.endswith(".") for text in chs.PART_INTROS.values())


# `from numprog.part2.ch16_finite_elements import fem`,
# `import numprog.part1.ch06_iterative_methods.sparse as sp`, also indented in a cell
_IMPORT = re.compile(r"^\s*(?:from|import)\s+numprog\.part(\d)\.ch(\d{2})_", re.M)
# `from numprog.part2 import ch16_finite_elements` and relative imports
_IMPORT_PACKAGE = re.compile(
    r"^\s*from\s+numprog\.part(\d)\s+import\s+\(?\s*ch(\d{2})_", re.M
)
_IMPORT_RELATIVE = re.compile(r"^\s*from\s+\.+ch(\d{2})_", re.M)


def _imported_chapters(source: str) -> set[tuple[int, int]]:
    """(part, chapter number) of every chapter package the source imports."""
    found = {(int(p), int(n)) for p, n in _IMPORT.findall(source)}
    found |= {(int(p), int(n)) for p, n in _IMPORT_PACKAGE.findall(source)}
    found |= {(chs.get(int(n)).part, int(n)) for n in _IMPORT_RELATIVE.findall(source)}
    return found


def test_imported_chapters_parses_every_import_form() -> None:
    source = (
        "from numprog.part2.ch16_finite_elements import fem\n"
        "    import numprog.part1.ch06_iterative_methods.sparse as sp\n"
        "from numprog.part3 import ch19_parallel_algorithms\n"
        "from ..ch04_direct_solvers import linear_direct\n"
        "see numprog.part5.ch33_operator_learning in the text\n"
    )
    assert _imported_chapters(source) == {(2, 16), (1, 6), (3, 19), (1, 4)}


def test_every_import_names_the_part_of_its_chapter() -> None:
    # numprog.part3.ch16_... would be an import error; keep the parts honest
    # in the notebooks and the scripts too
    files = [*ROOT.glob("src/numprog/**/*.py"), *ROOT.glob("notebooks/part*/*.py")]
    files += [*ROOT.glob("tests/**/*.py"), *ROOT.glob("scripts/*.py")]
    for path in files:
        for part, number in _imported_chapters(path.read_text()):
            assert chs.get(number).part == part, (path.name, part, number)


def test_nothing_imports_the_parts_of_the_follow_up_project() -> None:
    # the later parts (numprog.part2 ... part5) live in Numerics-Further;
    # this project stands on its own
    files = [*ROOT.glob("src/numprog/**/*.py"), *ROOT.glob("notebooks/part*/*.py")]
    files += [*ROOT.glob("tests/**/*.py"), *ROOT.glob("scripts/*.py")]
    files += [*ROOT.glob("benchmarks/*.py")]
    assert len(files) > 80  # the globs found the code
    later = re.compile(r"^\s*(?:from|import)\s+numprog\.part[2-9]\b", re.M)
    for path in files:
        if path.name == "test_chapters.py":
            continue  # the examples of the import parser above
        assert not later.search(path.read_text()), path
    assert not list((ROOT / "src" / "numprog").glob("part[2-9]/ch*/*.py"))


def test_each_part_page_shows_its_chapters_in_order() -> None:
    for part in LATER:
        page = _landing_page(f"part{part}.html")
        chapters = chs.by_part(part)
        assert html.escape(chs.PART_INTROS[part], quote=False) in page
        assert f"Part {part} · <em>" in page
        cards = re.findall(r'<article class="card wide" id="([^"]+)"', page)
        assert cards == [c.slug for c in chapters], part
        # a part with a capstone shows its sections as headings
        sections = list(dict.fromkeys(c.section for c in chapters))
        headings = re.findall(
            r'<h3 class="part-sub" id="[a-z0-9-]+">([^<]+)</h3>', page
        )
        assert [html.unescape(h) for h in headings] == (
            sections if len(sections) > 1 else []
        )
        # every card has its connections, with links to the cards they name
        assert page.count('class="links"') == len(chapters)
        for href in re.findall(r'<a class="ref" href="([^"]+)"', page):
            target, _, slug = href.partition("#")
            other = chs.CHAPTERS[[c.slug for c in chs.CHAPTERS].index(slug)]
            assert target == (
                "" if other.part == part else _build_landing().page_of(other.part)
            )
        # the way back to the previous part and on to the next
        pager = page[page.index('class="part-pager"') :]
        prev = "./#part1" if part == 2 else f"part{part - 1}.html"
        assert f'href="{prev}"' in pager
        nxt = f"part{part + 1}.html" if part + 1 in chs.PARTS else "./#next-parts"
        assert f'class="part-next" href="{nxt}"' in pager
        # the header leads back to the landing page's sections
        header = page[page.index('<header class="top">') : page.index("</header>")]
        for anchor in ("part1", "next-parts"):
            assert f'href="./#{anchor}"' in header
        assert "How it works" not in header and "Run locally" not in header


def test_every_exercise_chapter_exists() -> None:
    for number in exercises.GENERATORS:
        chs.get(number)
    with pytest.raises(KeyError, match="no chapter 99"):
        chs.get(99)


def test_readme_and_website_list_every_chapter_in_its_part() -> None:
    readme = (ROOT / "README.md").read_text()
    # Part 1 is the course map on the landing page, each later part has its
    # own page
    web = _landing_page()
    heads = [readme.index(f"\n## {chs.PARTS[p]}\n") for p in chs.PARTS]
    heads.append(readme.index("\n## Practice"))
    assert heads == sorted(heads)
    w1, w_end = web.index('id="part1"'), web.index('id="next-parts"')
    for c in chs.CHAPTERS:
        link = f"]({c.notebook})"
        pos = readme.index(link)
        assert heads[c.part - 1] < pos < heads[c.part], c.slug
        if c.part == 1:
            card = web.index('class="tile"', w1)  # the tiles, not the hero
            assert w1 < web.index(f'href="{c.slug}/"', card) < w_end, c.slug
        else:
            page = _landing_page(f"part{c.part}.html")
            assert f'href="{c.slug}/"' in page, c.slug
            assert f'href="{c.slug}/"' not in web[w1:w_end], c.slug
        assert f'href="ipynb/{c.slug}.ipynb"' in web


def test_landing_page_links_the_follow_up_project_at_the_end_of_part_1() -> None:
    web = _landing_page()
    choice = web[web.index('id="next-parts"') : web.index('id="local"')]
    found = re.findall(r'<a class="(?:part-card|btn further)" href="([^"]+)"', choice)
    assert found == [f"part{p}.html" for p in LATER] + [chs.FURTHER_URL]
    assert "Further parts and more you will find in my next project" in choice
    # the header leads to it under "Where next?", one of the landing page's
    # sections, which exist
    header = web[web.index('<header class="top">') : web.index("</header>")]
    assert f'href="{chs.FURTHER_URL}"' not in header
    assert '<a class="nav-link" href="#next-parts">Where next?</a>' in header
    for anchor in ("part1", "next-parts"):
        assert f'href="#{anchor}"' in header and f'id="{anchor}"' in web
    # the page is short: no header jumps to the steps or the local setup
    assert 'href="#how"' not in header and 'href="#local"' not in header
    # every page carries the chapter search with every chapter of this
    # project (none of those that moved) and the footer
    landing = _build_landing()
    for page in [web] + [_landing_page(f"part{p}.html") for p in LATER]:
        assert 'id="search"' in page
        index = re.search(r'id="search-index">(.*?)</script>', page)
        assert index, "search index missing"
        found = [c["href"] for c in json.loads(index.group(1))]
        assert found == [f"{c.slug}/" for c in landing.path_order()]
        assert not {f"{slug}/" for slug in chs.MOVED_SLUGS} & set(found)
        assert "linkedin.com/in/luka-piljic" in page
    # no page of a later part is linked: they are in the follow-up project
    assert not re.search(r'href="part[2-9]\.html', web)
    # and the README links the follow-up project as well
    readme = (ROOT / "README.md").read_text()
    assert f"]({chs.FURTHER_URL})" in readme
    assert "Further parts and more you will find in my next project" in readme


def test_landing_page_renders_from_its_parts() -> None:
    web = _landing_page()
    assert f"numprog-{numprog.__version__}-py3-none-any.whl" in web
    assert f'href="{chs.FURTHER_URL}"' in web
    # the Part 1 course map: one tile per chapter, with its question
    cards = json.loads((ROOT / "web" / "chapters.json").read_text())["cards"]
    assert web.count('<a class="tile"') == len(chs.by_part(1))
    for c in chs.by_part(1):
        assert cards[c.slug]["question"].strip(), c.slug
        assert f'<p class="q">{cards[c.slug]["question"]}</p>' in web, c.slug
    # no scroll reveal hides the tiles or the steps (they are in the HTML and
    # visible without script)
    assert "nx-stagger" not in web and "nx-reveal" not in web
    # every chapter not yet checked by the author carries a "Not verified" badge
    pages = [web] + [_landing_page(f"part{p}.html") for p in LATER]
    unverified = sum(not cards[c.slug]["verified"] for c in chs.CHAPTERS)
    assert sum(p.count('class="badge unverified"') for p in pages) == unverified
    assert set(_build_landing().pages()) == {"index.html"} | {
        f"part{p}.html" for p in LATER
    }
    for page in pages:
        assert "{{" not in page
        for image in re.findall(r'src="assets/([^"]+)"', page):
            assert (ROOT / "assets" / image).is_file(), image
        for name in ("style.css", "motion.css", "app.js"):
            assert f'"{name}"' in page and (ROOT / "web" / name).is_file()


def _motion_block(path: Path) -> str:
    text = path.read_text()
    begin = text.index("/* ---- motion: begin")
    end = text.index("/* ---- motion: end ---- */")
    return text[begin:end]


def test_motion_layer_is_the_same_on_the_landing_page_and_in_the_notebooks() -> None:
    # the design system's motion layer (bundle.css) is copied verbatim into
    # web/motion.css and the end of notebooks/numerics.css
    landing = _motion_block(ROOT / "web" / "motion.css")
    notebooks = _motion_block(ROOT / "notebooks" / "numerics.css")
    assert landing == notebooks
    assert "@keyframes nx-rise" in landing and ".nx-progress" in landing
    # content is never hidden by default: the hiding animations sit inside
    # prefers-reduced-motion: no-preference
    guard = landing.index("@media (prefers-reduced-motion: no-preference)")
    assert landing.index("animation:") > guard


def test_cli_list_info_and_worksheet(capsys) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert chs.PARTS[1] in out
    assert out.index("Floating point") < out.index("Hardware-aware")
    assert cli.main(["list", "--part", "1"]) == 0
    assert "Quadrature" in capsys.readouterr().out
    assert cli.main(["info", "8"]) == 0
    out = capsys.readouterr().out
    assert (
        "notebooks/part1/08_hardware.py" in out
        and "tests/part1/ch08_hardware/test_hardware.py" in out
    )
    assert cli.main(["worksheet", "8", "-n", "2"]) == 0
    assert "chapter 8" in capsys.readouterr().out


def test_commands_in_ci_name_existing_chapters() -> None:
    # the CI smoke test calls `numprog info N` and `numprog worksheet N`; N must
    # be a chapter of this project
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    numbers = re.findall(r"numprog (?:info|open|test|worksheet) (\d+)", ci)
    for number in numbers:
        chs.get(int(number))  # KeyError for a chapter that moved
    assert len(numbers) >= 2


def test_cli_open_and_test_commands(capsys) -> None:
    assert cli.main(["open", "3", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "marimo edit" in out and out.strip().endswith("part1/03_quadrature.py")
    assert cli.main(["open", "3", "--app", "--dry-run"]) == 0
    assert "marimo run" in capsys.readouterr().out
    assert cli.main(["test", "8", "--notebook", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "ch08_hardware/test_hardware.py" in out
    assert "ch08_hardware/test_sfc.py" in out
    assert "-k 08_hardware" in out
    with pytest.raises(SystemExit, match="no chapter 99"):
        cli.main(["open", "99"])
    with pytest.raises(SystemExit, match="no chapter 17"):
        cli.main(["open", "17"])  # in the follow-up project


def test_outline_codes_are_complete_and_unique() -> None:
    codes = chs.OUTLINE_CODES
    assert len(codes) == len(set(codes)) == 89
    assert codes[0] == "A1" and codes[-1] == "Q11"
    for c in chs.CHAPTERS:
        assert len(set(c.codes)) == len(c.codes), c.slug
        assert set(c.codes) <= set(codes), c.slug


def test_every_outline_code_is_covered_open_not_planned_or_further() -> None:
    # closing a gap means adding its code to a chapter and removing it
    # from OPEN; this test fails until both are done. Codes of the later
    # parts are covered in the follow-up project (IN_FURTHER).
    covered = {code for c in chs.CHAPTERS for code in c.codes}
    open_, not_planned = set(chs.OPEN), set(chs.NOT_PLANNED)
    further = set(chs.IN_FURTHER)
    assert len(further) == len(chs.IN_FURTHER)
    groups = (covered, open_, not_planned, further)
    for i, a in enumerate(groups):
        for b in groups[i + 1 :]:
            assert not a & b, sorted(a & b)
    assert covered | open_ | not_planned | further == set(chs.OUTLINE_CODES)
    assert chs.coverage()["M4"] == ()
    assert chs.coverage()["J7"] == ()  # flow, in the follow-up project
    assert chs.coverage()["E1"] == (6,)


def test_cli_coverage(capsys) -> None:
    assert cli.main(["coverage"]) == 0
    out = capsys.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines() if line[:2] == "  "}
    assert "ch6" in lines["E1"]
    assert "follow-up project" in lines["H4"]
    assert "Pyodide" in out.split("Not planned")[1]
    assert chs.FURTHER_URL in out
    covered = sum(1 for numbers in chs.coverage().values() if numbers)
    assert f"{covered} of 89 codes covered" in out


def test_cli_output_into_a_closed_pipe_is_quiet() -> None:
    # `numprog list | head -3` closes the pipe early; that must not print a
    # BrokenPipeError traceback.
    proc = subprocess.Popen(
        [sys.executable, "-m", "numprog", "list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.stdout.close()  # before the process writes: every write hits a closed pipe
    stderr = proc.stderr.read().decode()
    proc.wait(timeout=60)
    # a short output is only flushed at exit, where Python reports
    # "Exception ignored ... BrokenPipeError" without a traceback
    assert "Traceback" not in stderr, stderr
    assert "BrokenPipe" not in stderr, stderr
