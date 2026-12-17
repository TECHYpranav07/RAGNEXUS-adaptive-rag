"""Shared page references for routing, retrieval and evidence checks."""
import re

_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_PAGE = re.compile(
    r"\b(?:pages?|pgs?\.?|pp\.?|p\.|p(?=\s))\s*(?:(?:numbers?|nos?\.?|num\.?)\s*)?[:#]?\s*"
    r"(\d{1,8})\b(?:\s*(?:-|to|through|\u2013|\u2014)\s*(\d{1,8})\b)?", re.I
)
_NEXT = re.compile(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)(\d{1,8})\b", re.I)
_REVERSE = re.compile(r"\b(\d{1,8})(?:st|nd|rd|th)?\s+page\b", re.I)
_WORD = re.compile(r"\b(" + "|".join(_ORDINALS) + r"|opening|cover|last|final)\s+page\b", re.I)


def page_numbers(query: str) -> set[int]:
    """Explicit numeric targets. Relative last-page references need the corpus."""
    pages = set()
    for match in _PAGE.finditer(query):
        first, end = match.groups()
        start = int(first)
        if end and 0 <= int(end) - start <= 50:
            pages.update(range(start, int(end) + 1))
        elif end:
            pages.add(0)  # Invalid range cannot match a one-based page.
        else:
            pages.add(start)
            if match.group().lower().startswith(("pages", "pp", "pgs")):
                pos = match.end()
                while more := _NEXT.match(query, pos):
                    pages.add(int(more[1]))
                    pos = more.end()
    pages.update(map(int, _REVERSE.findall(query)))
    for word in _WORD.findall(query.lower()):
        if word in _ORDINALS:
            pages.add(_ORDINALS.index(word) + 1)
        elif word in ("opening", "cover"):
            pages.add(1)
    return pages


def targets_page(query: str) -> bool:
    return bool(_PAGE.search(query) or _REVERSE.search(query) or _WORD.search(query))
