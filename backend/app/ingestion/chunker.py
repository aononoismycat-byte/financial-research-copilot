"""Page-anchored text chunking.

Chunks never cross a page boundary, so every chunk (and therefore every
citation) maps to exactly one PDF page. Within a page we split on paragraph /
line boundaries and carry a small overlap to avoid cutting a table row or
sentence in half. When a pipe-delimited financial table spans multiple chunks
on the same page, its most recent column-header line(s) (years / units) are
repeated at the top of the continuation chunk so numbers keep their column
context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.pdf_parser import MIN_PAGE_CHARS, ParsedPage

_YEAR_CELL_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_UNIT_CELL_RE = re.compile(r"(?:^|\|\s*)(?:US\$|HK\$|[$£€¥])?(?:m|bn|tn|k|%|bps)(?:\s*$|\s*\|)", re.IGNORECASE)


@dataclass
class Chunk:
    page: int
    index: int
    text: str


def _is_year_header(line: str) -> bool:
    return " | " in line and len(_YEAR_CELL_RE.findall(line)) >= 2


def _is_unit_header(line: str) -> bool:
    return " | " in line and len(_UNIT_CELL_RE.findall(line)) >= 2


def _split_long_line(line: str, size: int) -> list[str]:
    parts, buf = [], ""
    for word in line.split(" "):
        if len(buf) + len(word) + 1 > size and buf:
            parts.append(buf)
            buf = word
        else:
            buf = f"{buf} {word}" if buf else word
    if buf:
        parts.append(buf)
    return parts


def chunk_page(page: ParsedPage, size: int = 1200, overlap: int = 200) -> list[str]:
    text = page.text.strip()
    if len(text) < MIN_PAGE_CHARS:
        return []
    if len(text) <= size:
        return [text]

    lines: list[str] = []
    for line in text.split("\n"):
        lines.extend(_split_long_line(line, size) if len(line) > size else [line])

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    table_header: list[str] = []
    lines_since_year_hdr = 99

    for line in lines:
        if length + len(line) + 1 > size and current:
            chunks.append("\n".join(current).strip())
            # overlap: keep trailing lines up to `overlap` chars
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1

            # If we are still inside a pipe-delimited table, keep its column header
            # at the top of the continuation chunk so figures stay tied to years/units.
            in_table = " | " in line or (tail and " | " in tail[0])
            if in_table and table_header:
                missing_hdr = [h for h in table_header if h not in tail]
                hdr_len = sum(len(h) + 1 for h in missing_hdr)
                if missing_hdr and hdr_len + len(line) + 1 <= size:
                    while tail and hdr_len + tail_len + len(line) + 1 > size:
                        removed = tail.pop(0)
                        tail_len -= len(removed) + 1
                    tail = missing_hdr + tail
                    tail_len += hdr_len

            current, length = tail, tail_len

        current.append(line)
        length += len(line) + 1

        if _is_year_header(line):
            table_header = [line]
            lines_since_year_hdr = 0
        elif _is_unit_header(line):
            if lines_since_year_hdr <= 4 and table_header:
                table_header = [table_header[0], line]
            else:
                table_header = [line]
            lines_since_year_hdr += 1
        else:
            lines_since_year_hdr += 1

    if current:
        last = "\n".join(current).strip()
        if last and (not chunks or last not in chunks[-1]):
            chunks.append(last)
    return [c for c in chunks if c]


def chunk_pages(pages: list[ParsedPage], size: int = 1200, overlap: int = 200) -> list[Chunk]:
    out: list[Chunk] = []
    idx = 0
    for page in pages:
        for text in chunk_page(page, size, overlap):
            out.append(Chunk(page=page.number, index=idx, text=text))
            idx += 1
    return out
