"""Deterministic text cleaning utilities for AG News."""

from __future__ import annotations

import html
import re

import pandas as pd

_MALFORMED_NUMERIC_ENTITY_RE = re.compile(r"(?<!&)#(\d+);")
_HTML_TAG_RE = re.compile(
    r"</[a-zA-Z][a-zA-Z0-9]*\s*>"
    r"|<[a-zA-Z][a-zA-Z0-9]*\s*/?>"
    r'|<[a-zA-Z][a-zA-Z0-9]*(?:(?:\s+|\\\s*)[a-zA-Z_:][-a-zA-Z0-9_.:]*\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s"\'>]+))+(?:\s+|\\\s*)*/?>'
)
_ESCAPED_PUNCT_RE = re.compile(r"\\(['\"$])")
_SPACED_POSSESSIVE_RE = re.compile(r"\s+'([sS])\b")
_PAREN_SOURCE_TAG_RE = re.compile(
    r"\(\s*(?:Reuters|REUTERS|AP|AFP)\s*\)(?:\s*(?:Reuters|REUTERS|AP|AFP)\s+-\s+)?"
)
_WIRE_PREFIX_RE = re.compile(
    r"(?:^|(?<=\s))(?:Reuters|REUTERS|AP|AFP)\s+-\s+(?=[A-Z0-9\"'\u201c\u2018(])"
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(
    text: str,
    *,
    strip_source_tags: bool = True,
    repair_entities: bool = True,
    strip_html_tags: bool = True,
    fix_backslashes: bool = True,
    fix_possessives: bool = True,
) -> str:
    """Clean a single AG News document deterministically.

    Preserves literal comparison operators (e.g. "x < 5 and y > 2") and
    hyphenated terms (e.g. "AP-based") while repairing malformed HTML entities,
    escaped markup, backslash artifacts, spaced possessives, and optional
    wire-service tags.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    s = text
    if repair_entities:
        # Repair malformed AG News numeric entities missing '&' (e.g. #39; -> &#39;, #36; -> &#36;).
        s = _MALFORMED_NUMERIC_ENTITY_RE.sub(r"&#\1;", s)
        s = html.unescape(s)

    if strip_html_tags:
        s = _HTML_TAG_RE.sub(" ", s)

    if fix_backslashes:
        # Unescape \$ / \' / \" without adding spaces, then turn remaining backslashes into spaces.
        s = _ESCAPED_PUNCT_RE.sub(r"\1", s)
        s = s.replace("\\", " ")

    if fix_possessives:
        s = _SPACED_POSSESSIVE_RE.sub(r"'\1", s)

    if strip_source_tags:
        s = _PAREN_SOURCE_TAG_RE.sub(" ", s)
        s = _WIRE_PREFIX_RE.sub(" ", s)

    return _WHITESPACE_RE.sub(" ", s).strip()


def clean_records(df: pd.DataFrame, **clean_kwargs) -> pd.DataFrame:
    """Return a copy of df with the 'text' column cleaned and IDs/labels preserved."""
    out = df.copy()
    out["text"] = [clean_text(t, **clean_kwargs) for t in out["text"]]
    return out
