"""Render the pages of the website from their parts.

    uv run python scripts/build_landing.py site/index.html

It writes the given page, one page per later part (none in this project:
the later parts live in the follow-up project, chapters.FURTHER_URL) and
chapters-nav.json (the chapter order and the links between chapters, for
the notebooks and the pages) next to it. The pages are assembled from files
in web/, the chapter registry and the imports of the code:

    web/index.html      the landing page: hero with the live Runge figure,
                        Part 1 as a course map (one tile per chapter) with
                        the seven steps of every chapter under it, the link
                        to the follow-up project beside "Run locally", footer
    web/part.html       the page of a later part: its chapter cards, each with
                        the chapters it builds on and leads to, and the way on
                        to the next part
    web/chapters.json   what each chapter's card says (figure, label, heading,
                        blurb, question, tags) and whether its content is
                        verified (false: the card shows a "Not verified"
                        badge). A landing-page tile shows the question and
                        the first three tags; the search uses every tag
    web/style.css       the stylesheet (copied next to the pages)
    web/motion.css      the motion layer of the design system (copied as well)
    web/app.js          theme toggle, chapter search, Runge switch, copy
                        button, old-link forwarding (copied as well)
    web/favicon.svg     the browser-tab icon (copied as well)
    numprog.chapters    which chapters exist, their part, section and order
    src/, notebooks/    which chapters import which (connections)

The templates have placeholders that render() fills in: {{nav}} (the header:
links to the landing page's sections, "Where next?" among them, the chapter
search, GitHub and the theme toggle), {{search}} (every chapter for the
search, as JSON), {{footer}}, {{chapters:1}} (the course map: one tile per
Part 1 chapter, in order), {{parts}} (one card per later part, with what it
builds on, then the link to the follow-up project), {{part:...}} (the title,
intro, cards and the links to the neighbouring parts of one later part),
{{ipynb}} (the Jupyter download links, a table row per part, in reading
order) and {{wheel}} (the wheel of the current version).
A new chapter needs an entry in chapters.json; render() fails if one is
missing or left over. Values in chapters.json are HTML (write &amp; for &).
"""

import html
import json
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numprog
from numprog import chapters as chs

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# ---------------------------------------------------------------------------
# Connections: which chapter builds on which, read from the imports
# ---------------------------------------------------------------------------

# `from numprog.part1.ch04_direct_solvers import linear_direct`,
# `import numprog.part1.ch06_iterative_methods.sparse as sp`, also indented
_IMPORT = re.compile(r"^\s*(?:from|import)\s+numprog\.part\d\.ch(\d{2})_", re.M)
# `from numprog.part1 import ch04_direct_solvers`
_IMPORT_PACKAGE = re.compile(
    r"^\s*from\s+numprog\.part\d\s+import\s+\(?\s*ch(\d{2})_", re.M
)


def imported_chapters(source: str) -> set[int]:
    """The numbers of the chapter packages a source file imports."""
    return {int(n) for n in _IMPORT.findall(source) + _IMPORT_PACKAGE.findall(source)}


def path_order() -> list[chs.Chapter]:
    """All chapters along the learning path: Part 1, then Part 2, ..."""
    return [c for part in chs.PARTS for c in chs.by_part(part)]


@cache
def connections() -> dict[str, dict[str, tuple[chs.Chapter, ...]]]:
    """For every chapter slug, the chapters it builds on and those it leads to.

    A chapter builds on every earlier chapter (along path_order) whose
    package its own modules or its notebook import. An import of a later
    chapter (a Part 1 notebook that looks ahead) is not a prerequisite and
    is left out. leads_to is the reverse relation. Both are in path order.
    """
    order = path_order()
    position = {c.number: i for i, c in enumerate(order)}
    imports: dict[int, set[int]] = {c.number: set() for c in order}
    for path in (ROOT / "src" / "numprog").glob("part*/ch*/*.py"):
        imports[int(path.parent.name[2:4])] |= imported_chapters(path.read_text())
    for c in order:
        imports[c.number] |= imported_chapters(chs.notebook_path(c).read_text())
    out = {c.slug: {"builds_on": [], "leads_to": []} for c in order}
    for c in order:
        for n in sorted(imports[c.number], key=position.__getitem__):
            if position[n] < position[c.number]:
                out[c.slug]["builds_on"].append(order[position[n]])
                out[order[position[n]].slug]["leads_to"].append(c)
    return {
        slug: {
            key: tuple(sorted(v, key=lambda c: position[c.number]))
            for key, v in d.items()
        }
        for slug, d in out.items()
    }


def part_prerequisites(part: int) -> tuple[chs.Chapter, ...]:
    """The chapters of Parts 2 ... part - 1 that the chapters of a part build on
    (Part 1 is the common ground of every later part and is not listed)."""
    found = {
        b.number: b
        for c in chs.by_part(part)
        for b in connections()[c.slug]["builds_on"]
        if 1 < b.part < part
    }
    return tuple(c for c in path_order() if c.number in found)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_of(part: int) -> str:
    """The page that lists a part's chapters, relative to the site root."""
    return "./" if part == 1 else f"part{part}.html"


def part_name(part: int) -> str:
    """ "Part 3 · Trees, particles and parallel machines" -> "Trees, ..."."""
    return chs.PARTS[part].split(" · ", 1)[1]


def card_href(c: chs.Chapter, here: int) -> str:
    """The link to a chapter's card from the page of part `here`."""
    return f"#{c.slug}" if c.part == here else f"{page_of(c.part)}#{c.slug}"


def _label(c: chs.Chapter) -> str:
    return c.section if c.section.startswith("Capstone") else f"Chapter {c.number}"


# One tile of the course map on the landing page: a single link to the
# chapter with its number, the "Not verified" badge, its figure, title, the
# question it answers and at most three of its topics (all of them stay in
# the search).
TILE = """\
          <li><a class="tile" id="{slug}" href="{slug}/">
            <span class="thumb"><img src="assets/{image}" alt="{alt}"></span>
            <span class="meta"><span class="chap-no">{label}</span>{status}</span>
            <h3>{heading}</h3>
            <p class="q">{question}</p>
            <span class="tags">{tags}</span>
          </a></li>"""
TILE_TAGS = 3

# A card of a later part: the notebook link, then its connections. A link may
# not hold another link, so the card is an article with both inside.
LINKED_CARD = """\
          <article class="card wide" id="{slug}">
            <a class="card-link" href="{slug}/">
              <div class="thumb"><img src="assets/{image}" alt="{alt}" loading="lazy"></div>
              <div class="body">
                <div class="meta"><span class="chap-no">{label}</span>{status}</div>
                <h3>{heading}</h3>
                <p>{blurb}</p>
                <div class="tags">{tags}</div>
                <div class="go">Open notebook <span aria-hidden="true">→</span></div>
              </div>
            </a>
{links}
          </article>"""  # noqa: E501


def wheel_name() -> str:
    return f"numprog-{numprog.__version__}-py3-none-any.whl"


# Shown on a card until the author has checked the chapter's content
# ("verified": true in chapters.json removes it).
UNVERIFIED = '<span class="badge unverified">Not verified</span>'


def _tags(d: dict) -> str:
    return "".join(f"<span>{t}</span>" for t in d["tags"])


def _chapter_map(part: int, cards: dict) -> str:
    """The course map: one tile per chapter of the part, in reading order
    (style.css lays them out in four columns, two, or a list on phones)."""
    out = ['        <ol class="map">']
    for c in chs.by_part(part):
        d = cards[c.slug]
        out.append(
            TILE.format(
                slug=c.slug,
                image=d["image"],
                alt=d["alt"],
                label=_label(c),
                status="" if d["verified"] else UNVERIFIED,
                heading=d["heading"],
                question=d["question"],
                tags="".join(f"<span>{t}</span>" for t in d["tags"][:TILE_TAGS]),
            )
        )
    out.append("        </ol>")
    return "\n".join(out)


def _refs(chapters: tuple[chs.Chapter, ...], here: int, cards: dict) -> str:
    """Chapter links grouped by part: "Part 1 4 6 · Part 2 16"."""
    groups = []
    for part in chs.PARTS:
        inside = [c for c in chapters if c.part == part]
        if not inside:
            continue
        links = "".join(
            f'<a class="ref" href="{card_href(c, here)}" '
            f'title="{_label(c)} · {cards[c.slug]["heading"]}">{c.number}</a>'
            for c in inside
        )
        own = " same" if part == here else ""
        groups.append(
            f'<span class="ref-group{own}">'
            f'<span class="ref-part">Part {part}</span>{links}</span>'
        )
    return "".join(groups)


def _links(c: chs.Chapter, cards: dict) -> str:
    conn = connections()[c.slug]
    rows = []
    for key, name in (("builds_on", "Builds on"), ("leads_to", "Leads to")):
        if conn[key]:
            rows.append(
                f'<div class="links-row"><span class="links-label">{name}</span>'
                f"{_refs(conn[key], c.part, cards)}</div>"
            )
    if not rows:
        rows.append(
            '<div class="links-row">'
            '<span class="links-label">Stands on its own</span></div>'
        )
    return (
        '            <nav class="links" aria-label="Connections of this chapter">'
        + "".join(rows)
        + "</nav>"
    )


def _linked_card(c: chs.Chapter, d: dict, cards: dict) -> str:
    return LINKED_CARD.format(
        slug=c.slug,
        tags=_tags(d),
        status="" if d["verified"] else UNVERIFIED,
        links=_links(c, cards),
        **{k: v for k, v in d.items() if k not in ("tags", "verified")},
    )


def section_id(section: str) -> str:
    """The anchor of a section heading on a part's page.

    "Simulating PDEs" -> "simulating-pdes", "Capstone II" -> "capstone-2".
    """
    if section.startswith("Capstone"):
        roman = section.split()[1]
        return f"capstone-{('I', 'II', 'III').index(roman) + 1}"
    return re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")


def _part_cards(part: int, cards: dict) -> str:
    """The cards of a later part; under section headings if it has several
    sections (a capstone and its theme)."""
    chapters = chs.by_part(part)
    sections = list(dict.fromkeys(c.section for c in chapters))
    out = []
    for section in sections:
        if len(sections) > 1:
            name = html.escape(section, quote=False)
            out.append(
                f'        <h3 class="part-sub" id="{section_id(section)}">{name}</h3>'
            )
        out.append('        <div class="chapters">')
        out += [
            _linked_card(c, cards[c.slug], cards)
            for c in chapters
            if c.section == section
        ]
        out.append("        </div>")
    return "\n".join(out)


def _builds_text(part: int) -> str:
    """What a later part needs, as HTML: "Part 1 and chapter 16 (Part 2)"."""
    pre = part_prerequisites(part)
    if not pre:
        return "Part 1"
    groups = []
    for p in chs.PARTS:
        numbers = [str(c.number) for c in pre if c.part == p]
        if numbers:
            word = "chapter" if len(numbers) == 1 else "chapters"
            groups.append(f"{word} {', '.join(numbers)} (Part {p})")
    return "Part 1 and " + ", ".join(groups)


def _builds_links(part: int, cards: dict) -> str:
    """The same as _builds_text with links to the cards, for a part's page."""
    pre = part_prerequisites(part)
    first = '<a class="ref wide" href="./#part1">Part 1</a>'
    if not pre:
        return first
    return first + _refs(pre, part, cards)


FURTHER_LINK = (
    '        <a class="btn further" href="{url}" id="go-further">'
    'Open Numerics Simulator <span aria-hidden="true">→</span></a>'
)


def _parts(cards: dict) -> str:
    """The landing page's way on after Part 1: one card per later part (none
    in this project), then the link to the follow-up project with the
    further parts."""
    out = []
    later = list(chs.PARTS)[1:]
    if later:
        out.append('        <div class="parts">')
    for part in later:
        chapters = chs.by_part(part)
        capstones = [c.section for c in chapters if c.section.startswith("Capstone")]
        meta = f"{len(chapters)} chapters"
        if capstones:
            meta += " · with " + " and ".join(capstones)
        name = html.escape(part_name(part), quote=False)
        intro = html.escape(chs.PART_INTROS[part], quote=False)
        out.append(
            f"""\
          <a class="part-card" href="{page_of(part)}" id="go-part{part}">
            <span class="part-no">Part {part}</span>
            <span class="part-title">{name}</span>
            <span class="part-text">{intro}</span>
            <span class="part-meta">{meta}</span>
            <span class="part-needs"><span>Builds on</span> {_builds_text(part)}</span>
            <span class="go">Open Part {part} <span aria-hidden="true">→</span></span>
          </a>"""
        )
    if later:
        out.append("        </div>")
    out.append(FURTHER_LINK.format(url=html.escape(chs.FURTHER_URL, quote=True)))
    return "\n".join(out)


PAGER_LINK = (
    '          <a class="{cls}" href="{href}"><span class="dir">{dir}</span>'
    '<span class="label">{label}</span><span class="title">{title}</span></a>'
)


def _neighbours(part: int) -> str:
    """The links at the end of a part's page: the previous and the next part
    (or, after the last one, back to the start)."""
    prev_part, next_part = part - 1, part + 1
    out = ['        <nav class="part-pager" aria-label="Parts">']
    out.append(
        PAGER_LINK.format(
            cls="part-prev",
            href="./#part1" if prev_part == 1 else page_of(prev_part),
            dir="← Previous part",
            label=f"Part {prev_part}",
            title=html.escape(part_name(prev_part), quote=False),
        )
    )
    if next_part in chs.PARTS:
        nxt = {
            "href": page_of(next_part),
            "dir": "Next part →",
            "label": f"Part {next_part}",
            "title": html.escape(part_name(next_part), quote=False),
        }
    else:
        nxt = {
            "href": "./#next-parts",
            "dir": "The end of the path",
            "label": "All parts",
            "title": "Back to the overview",
        }
    out.append(PAGER_LINK.format(cls="part-next", **nxt))
    out.append("        </nav>")
    return "\n".join(out)


# The header: the landing page's sections ("Where next?" leads to the
# follow-up project), the chapter search, GitHub and the theme toggle. On a
# part's page the section links lead back to the landing page.
NAV_LINKS = (
    ("part1", "Chapters"),
    ("next-parts", "Where next?"),
)
REPO = "https://github.com/LukaPiljic/numerics-explorer"
SEARCH = """\
      <div class="search" role="search">
        <label class="search-box">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
          <span class="sr-only">Find a chapter or method</span>
          <input id="search" type="search" placeholder="Find a chapter or method" autocomplete="off" spellcheck="false" role="combobox" aria-expanded="false" aria-controls="search-results" aria-autocomplete="list">
          <kbd aria-hidden="true">/</kbd>
        </label>
        <ul class="search-results" id="search-results" role="listbox" aria-label="Chapters" hidden></ul>
      </div>"""  # noqa: E501
THEME = """\
      <button class="icon-btn" id="theme" type="button" aria-label="Toggle dark mode">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 15A8.5 8.5 0 1 1 9 4a8.5 8.5 0 0 0 11 11z"/></svg>
      </button>"""  # noqa: E501


def _nav(here: int) -> str:
    """The header's nav: section links, then the chapter search, GitHub and
    the theme toggle."""
    base = "" if here == 1 else "./"
    links = "".join(
        f'<a class="nav-link" href="{base}#{anchor}">{text}</a>'
        for anchor, text in NAV_LINKS
    )
    return (
        f'<span class="nav-links">{links}</span>\n{SEARCH}\n'
        f'      <a class="nav-link hide-sm" href="{REPO}">GitHub</a>\n{THEME}'
    )


def _headings(c: chs.Chapter) -> list[str]:
    """Section titles (## and ###) of a chapter's notebook and its bonus
    notebook, without numbers and inline math."""
    out = []
    for path in sorted(chs.notebook_path(c).parent.glob(f"{c.slug[:2]}_*.py")):
        for title in re.findall(r"^\s*#{2,3} (.+)$", path.read_text(), re.M):
            title = re.sub(r"\$[^$]*\$|^[\d.]+\s*", "", title).strip()
            if title and title not in out:
                out.append(title)
    return out


def _search() -> str:
    """Every chapter for the header search (app.js): its link, label, title
    and tags, in reading order, as JSON inside a script element."""
    cards = _cards_data()
    # headings that most chapters share ("Practice", "Three takeaways") say
    # nothing about a chapter
    shared = Counter(h for c in path_order() for h in _headings(c))
    items = [
        {
            "href": f"{c.slug}/",
            "number": c.number,
            "label": _label(c),
            "title": html.unescape(cards[c.slug]["heading"]),
            "tags": [html.unescape(t) for t in cards[c.slug]["tags"]],
            # found by the search, not shown: the methods the chapter
            # (with its bonus notebook) teaches and its section headings
            "keywords": cards[c.slug].get("keywords", [])
            + [h for h in _headings(c) if shared[h] <= 2],
        }
        for c in path_order()
    ]
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f'<script type="application/json" id="search-index">{data}</script>'


LINKEDIN = "https://www.linkedin.com/in/luka-piljic/"
FOOTER = f"""\
<footer>
  <div class="wrap">
    <div class="footer-author">
      <p class="made-by">Made by Luka Piljic
        <a class="social" href="{LINKEDIN}" aria-label="Luka Piljic on LinkedIn" rel="me noopener" target="_blank">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M20.45 20.45h-3.55v-5.57c0-1.33-.03-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.36V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.13 2.06 2.06 0 0 1 0 4.13zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z"/></svg>
        </a>
      </p>
      <p>Open for corrections and improvements: spotted an error or have an idea? <a href="{REPO}/issues">Open an issue on GitHub</a>.</p>
      <p>An unofficial personal project. It is not affiliated with or endorsed by the Technical University of Munich (TUM), any of its chairs or any lecture, and contains no lecture material.</p>
    </div>
    <div class="footer-legal">
      <p>Own code: MIT · Text and figures: CC BY 4.0 · Notebooks run on marimo and Pyodide · <a href="licenses/README.txt">Third-party licences</a> · <a href="{REPO}">Source on GitHub</a></p>
      <p>Privacy: no cookies, no analytics, fonts served from this site. Opening a chapter loads Python (Pyodide) and packages from cdn.jsdelivr.net, wasm.marimo.app, pypi.org and files.pythonhosted.org, which see your IP address and browser like any web request.</p>
    </div>
  </div>
</footer>"""  # noqa: E501


def _ipynb() -> str:
    """The Jupyter downloads as table rows, one per part, in reading order."""
    rows = []
    for part in chs.PARTS:
        links = []
        for c in chs.by_part(part):
            name = (
                c.section.replace("Capstone", "capstone")
                if c.section.startswith("Capstone")
                else f"{c.number:02d}"
            )
            links.append(f'<a href="ipynb/{c.slug}.ipynb" download>{name}</a>')
        cells = " · ".join(links)
        rows.append(f'<tr><th scope="row">Part {part}</th><td>{cells}</td></tr>')
        bonus = " · ".join(
            f'<a href="ipynb/{c.slug[:3]}bonus_{c.slug[3:]}.ipynb" download>'
            f"{c.number:02d}</a>"
            for c in chs.by_part(part)
            if (
                chs.notebook_path(c).parent / f"{c.slug[:3]}bonus_{c.slug[3:]}.py"
            ).exists()
        )
        if bonus:
            rows.append(f'<tr><th scope="row">Bonus</th><td>{bonus}</td></tr>')
    return "\n".join(rows)


def _cards_data() -> dict:
    data = json.loads((WEB / "chapters.json").read_text())
    cards = data["cards"]
    slugs = {c.slug for c in chs.CHAPTERS}
    if set(cards) != slugs:
        raise ValueError(
            f"chapters.json and numprog.chapters disagree: missing "
            f"{sorted(slugs - set(cards))}, left over {sorted(set(cards) - slugs)}"
        )
    return cards


def pages() -> dict[str, str]:
    """The file name of every page of the site and its template."""
    return {
        "index.html": "index.html",
        **{page_of(p): "part.html" for p in list(chs.PARTS)[1:]},
    }


def render(page: str = "index.html") -> str:
    """A page of the site as HTML ("index.html" or "part3.html").

    Raises:
        ValueError: if chapters.json and numprog.chapters disagree, or a
            placeholder is left in the page.
    """
    cards = _cards_data()
    template = pages()[page]
    here = 1 if page == "index.html" else int(page[4])
    text = (WEB / template).read_text()
    fill = {
        "{{nav}}": lambda: _nav(here),
        "{{chapters:1}}": lambda: _chapter_map(1, cards),
        "{{parts}}": lambda: _parts(cards),
        "{{ipynb}}": _ipynb,
        "{{search}}": _search,
        "{{footer}}": lambda: FOOTER,
        "{{wheel}}": wheel_name,
        "{{part:number}}": lambda: str(here),
        "{{part:name}}": lambda: html.escape(part_name(here), quote=False),
        "{{part:intro}}": lambda: html.escape(chs.PART_INTROS[here], quote=False),
        "{{part:builds}}": lambda: _builds_links(here, cards),
        "{{part:back}}": lambda: "./#part1" if here == 2 else page_of(here - 1),
        "{{part:back_name}}": lambda: html.escape(chs.PARTS[here - 1], quote=False),
        "{{part:cards}}": lambda: _part_cards(here, cards),
        "{{part:pager}}": lambda: _neighbours(here),
    }
    for key, value in fill.items():
        if key in text:
            text = text.replace(key, value())
    if "{{" in text:
        raise ValueError(f"unfilled placeholder in web/{template} for {page}")
    return text


def nav_data() -> dict:
    """The chapter order and links for the notebooks (notebooks/chrome.html
    reads it as ../chapters-nav.json) and for the old-link forwarding of
    web/app.js.

    parts: each part in registry order, with its page (home), its title, the
        way on after its last chapter (next: the next part's page; after
        Part 1 the link to the follow-up project; none after the last part)
        and its
        chapters. A chapter names the chapters it builds on and leads to
        (connections) and, if it has one, its bonus notebook
        (NN_bonus_<name>.py next to it: the methods beyond the course core)
        with its title.
    pages: where the card of every chapter (by slug) lives. The anchors of
        the pages of the later parts that moved to the follow-up project
        (part2 ... part5, part2a ... part2d, capstone-1, capstone-2, deeper)
        lead to the link to it.
    """
    cards = _cards_data()
    conn = connections()
    parts = {}
    for part in chs.PARTS:
        if part == 1:
            nxt = {
                "href": "./#next-parts",
                "label": "Where next?",
                "title": "Further parts and more in my next project",
            }
        elif part + 1 in chs.PARTS:
            nxt = {
                "href": page_of(part + 1),
                "label": f"Part {part + 1}",
                "title": part_name(part + 1),
            }
        else:
            nxt = None
        entries = []
        for c in chs.by_part(part):
            entry = {
                "slug": c.slug,
                "label": _label(c),
                "title": html.unescape(cards[c.slug]["heading"]),
                "builds_on": [b.slug for b in conn[c.slug]["builds_on"]],
                "leads_to": [b.slug for b in conn[c.slug]["leads_to"]],
            }
            number, name = c.slug.split("_", 1)
            bonus = chs.notebook_path(c).with_name(f"{number}_bonus_{name}.py")
            if bonus.exists():
                entry["bonus"] = bonus.stem
                entry["bonus_title"] = _bonus_title(bonus)
            entries.append(entry)
        parts[str(part)] = {
            "home": page_of(part),
            "title": chs.PARTS[part],
            "next": nxt,
            "chapters": entries,
        }
    where = {c.slug: f"{page_of(c.part)}#{c.slug}" for c in chs.CHAPTERS}
    # the later parts moved to the follow-up project: their old anchors
    # (part pages, sub-parts of the single Part 2 page, capstone headings,
    # "Dig deeper" and the cards of chapters 9-34) lead to the link to it
    moved = [f"part{p}" for p in (2, 3, 4, 5)] + [f"part2{x}" for x in "abcd"]
    moved += ["capstone-1", "capstone-2", "deeper", *chs.MOVED_SLUGS]
    where |= {anchor: "./#next-parts" for anchor in moved}
    return {"parts": parts, "pages": where}


def _bonus_title(path: Path) -> str:
    """The theme of a bonus notebook, from its h1 "Chapter N · Bonus: <theme>"."""
    found = re.search(r"#\s*Chapter \d+ · Bonus: ([^\n\"]+)", path.read_text())
    return found.group(1).strip() if found else "More methods for this chapter"


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.split("\n\n")[1])
        return 2
    out = Path(argv[0])
    out.write_text(render())
    for page in pages():
        if page != "index.html":
            (out.parent / page).write_text(render(page))
    (out.parent / "chapters-nav.json").write_text(json.dumps(nav_data(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
