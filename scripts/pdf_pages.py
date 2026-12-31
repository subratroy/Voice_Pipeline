"""Find the page of a PDF that a spoken request means. Only reads the file."""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path

MAX_PAGES = 600
NUMBERING = re.compile(r"^\W*(?:(?:chapter|section|part|appendix)\s+)?(?:[\divxlc]+(?:\.\d+)*[.):]?\s+)?", re.I)
NOISE = set("the a an of in on to page pages section part chapter where it says about pdf".split())


@lru_cache(maxsize=2)
def _pages(path: Path, changed: float) -> tuple[str, ...]:
    from pypdf import PdfReader

    return tuple(p.extract_text() or "" for p in PdfReader(path).pages[:MAX_PAGES])


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _same(a: str, b: str) -> bool:
    """Close enough for speech: "conclusion" and "Conclusions"."""
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def find(path: Path, what: str) -> tuple[int, str] | None:
    """(page number, why) for "page 5", a heading, or the page that says it most."""
    pages = _pages(path, path.stat().st_mtime)
    if m := re.search(r"\bpage (?:number )?(\d{1,4})\b", what, re.I):
        n = int(m[1])
        return (n, f"page {n}") if 1 <= n <= len(pages) else None
    if re.search(r"\b(?:last|final) page\b", what, re.I):
        return len(pages), "the last page"
    if m := re.search(r"\b(?:section|appendix|chapter|part) ([a-z]|\d+(?:\.\d+)*)\W*$", what, re.I):
        label = re.compile(rf"(?:(?:section|appendix|chapter|part) )?{re.escape(m[1])}[.:]?\s+[A-Z][a-z]{{2,}}", re.I)
        for n, text in enumerate(pages, 1):
            for line in map(str.strip, text.splitlines()):
                if (label.match(line) and len(line.split()) <= 10 and line[-1:] not in ".,;"
                        and not re.search(r"(?:\.\s*){3,}|\s\d+$", line)
                        and (len(m[1]) > 1 or m[1].isdigit() or line.split()[0].isupper() or line[0].isupper()
                             and line.split()[0].lower() in ("section", "appendix", "chapter", "part"))):
                    return n, f"“{line[:60]}” on page {n}"
        return None
    want = [w for w in _words(what) if w not in NOISE]
    if not want:
        return None
    said = " ".join(want)
    for exact in (True, False):
        for n, text in enumerate(pages, 1):
            for line in text.splitlines():
                # A line ending in a page number is the table of contents.
                if len(line) > 90 or re.search(r"(?:\.\s*){3,}|\s\d+\s*$", line):
                    continue
                head = [w for w in _words(NUMBERING.sub("", line)) if w not in NOISE]
                if not head or len(head) > len(want) + (0 if exact else 4):
                    continue
                if _same(" ".join(head), said) if exact else (
                        line.strip()[-1:] not in ".,;" and line.strip()[:1].isupper() | line.strip()[:1].isdigit()
                        and all(any(_same(w, h) for h in head) for w in want)):
                    return n, f"“{line.strip()[:60]}” on page {n}"
    counts = [min(_words(t).count(w) for w in want) for t in pages]
    best = max(range(len(pages)), key=counts.__getitem__, default=0)
    return (best + 1, f"page {best + 1}, which mentions {said} most") if pages and counts[best] else None


def count(path: Path) -> int:
    return len(_pages(path, path.stat().st_mtime))


def text(path: Path, first: int, last: int) -> str:
    """The words on these pages, with lines joined back into paragraphs."""
    raw = "\n\n".join(_pages(path, path.stat().st_mtime)[first - 1:last])
    raw = re.sub(r"(\w)-\n(?=[a-z])", r"\1", raw)
    return re.sub(r"(?<![.:!?\n])\n(?=[a-z(])", " ", raw)
