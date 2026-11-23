"""PDF text extraction with PyMuPDF.

Design notes
------------
* The PDF is opened from bytes; nothing in the file is ever executed
  (PyMuPDF does not run embedded JavaScript, and we never extract or launch
  attachments).
* Text is extracted per page so every chunk keeps an exact 1-based page
  number for citations.
* Encrypted, empty and image-only (scanned) PDFs are rejected with an
  explicit, user-facing error. OCR is intentionally out of scope.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import pymupdf

log = logging.getLogger(__name__)

MIN_TOTAL_CHARS = 200          # below this the PDF is treated as having no text layer
MIN_TEXT_PAGE_RATIO = 0.2      # at least 20% of pages must carry text
MIN_PAGE_CHARS = 40


class PDFParseError(ValueError):
    """Raised for PDFs that cannot be used (user-facing message)."""


@dataclass
class ParsedPage:
    number: int  # 1-based
    text: str


@dataclass
class ParsedPDF:
    page_count: int
    pages: list[ParsedPage]
    title: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def text_pages(self) -> list[ParsedPage]:
        return [p for p in self.pages if len(p.text) >= MIN_PAGE_CHARS]


_WS_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


_CELL_RE = re.compile(
    r"^\(?[-–—]?\s?(?:US\$|HK\$|[$£€¥])?\d[\d,]*(?:\.\d+)?\)?\s?(?:%|bn|m|bps|x|pp)?\)?$", re.IGNORECASE
)
_CELL_TOKENS = {"$m", "$bn", "£m", "€m", "%", "–", "-", "—", "n/a", "nm", "$", "bps", "x"}


def _is_cell(line: str) -> bool:
    return bool(_CELL_RE.match(line)) or line.lower() in _CELL_TOKENS


def join_table_rows(lines: list[str]) -> list[str]:
    """Re-assemble table rows that PDF extraction emits one cell per line.

    ``["Revenue", "68,274", "65,854"]`` -> ``["Revenue | 68,274 | 65,854"]``.
    This keeps a row label next to its figures, which matters for retrieval
    and for the model mapping values to columns.
    """
    out: list[str] = []
    for line in lines:
        if out and _is_cell(line):
            out[-1] = f"{out[-1]} | {line}"
        else:
            out.append(line)
    return out


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n").replace("\u00ad", "")  # soft hyphen
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    lines = [_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    lines = join_table_rows([ln for ln in lines if ln])
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()


def parse_pdf_bytes(data: bytes, max_pages: int = 2000) -> ParsedPDF:
    if not data.startswith(b"%PDF-"):
        raise PDFParseError("File is not a PDF (missing %PDF- header).")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises various internal errors
        raise PDFParseError(f"PDF could not be opened (corrupt or unsupported): {exc}") from exc

    try:
        if doc.needs_pass or doc.is_encrypted:
            raise PDFParseError("PDF is password-protected; please upload an unencrypted file.")
        if doc.page_count == 0:
            raise PDFParseError("PDF contains no pages.")
        if doc.page_count > max_pages:
            raise PDFParseError(f"PDF has {doc.page_count} pages; the limit is {max_pages}.")

        pages: list[ParsedPage] = []
        warnings: list[str] = []
        failed_pages = 0
        for i in range(doc.page_count):
            try:
                page = doc.load_page(i)
                # Content-stream order keeps multi-column layouts (KPI tiles,
                # two-column narrative) intact; sort=True interleaves columns
                # line by line on annual-report layouts. Table rows are
                # re-assembled afterwards by join_table_rows().
                raw = page.get_text("text")
            except Exception as exc:  # pragma: no cover - defensive
                failed_pages += 1
                log.warning("page %s extraction failed: %s", i + 1, exc)
                raw = ""
            pages.append(ParsedPage(number=i + 1, text=clean_text(raw)))
        if failed_pages:
            warnings.append(f"{failed_pages} page(s) could not be read and were skipped.")

        meta = {k: v for k, v in (doc.metadata or {}).items() if isinstance(v, str) and v}
        parsed = ParsedPDF(page_count=doc.page_count, pages=pages, title=meta.get("title") or None,
                           metadata=meta, warnings=warnings)
    finally:
        doc.close()

    total_chars = sum(len(p.text) for p in parsed.pages)
    text_pages = len(parsed.text_pages)
    if total_chars < MIN_TOTAL_CHARS or text_pages / parsed.page_count < MIN_TEXT_PAGE_RATIO:
        raise PDFParseError(
            "No extractable text layer found (the PDF is probably scanned images). "
            "OCR is not supported in this version."
        )
    empty = parsed.page_count - text_pages
    if empty:
        parsed.warnings.append(f"{empty} page(s) contain little or no extractable text (images/covers).")
    return parsed


# --------------------------------------------------------------------------
# Lightweight metadata detection (company / fiscal year) – user can override
# --------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(20[0-4]\d)\b")
_REPORT_YEAR_RE = re.compile(
    r"(?:annual\s+report(?:\s+and\s+accounts)?|strategic\s+report|full[-\s]year|"
    r"results|form\s+20-f|financial\s+statements)[^\n]{0,40}?\b(20[0-4]\d)\b",
    re.IGNORECASE,
)
_COMPANY_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\-]*(?:\s+[A-Z][A-Za-z&.\-]*){0,4}\s+"
    r"(?:Holdings\s+plc|plc|PLC|Limited|Ltd|Inc\.?|Corporation|Group|AG|SA|N\.V\.))"
)


def detect_fiscal_year(parsed: ParsedPDF, filename: str = "") -> int | None:
    head = "\n".join(p.text for p in parsed.pages[:5])
    for source in (parsed.title or "", filename.replace("-", " ").replace("_", " "), head):
        m = _REPORT_YEAR_RE.search(source)
        if m:
            return int(m.group(1))
    years = _YEAR_RE.findall(filename) or _YEAR_RE.findall(head)
    return int(max(years)) if years else None


def detect_company(parsed: ParsedPDF, filename: str = "") -> str | None:
    author = parsed.metadata.get("author", "")
    for source in (parsed.title or "", author, "\n".join(p.text for p in parsed.pages[:4])):
        m = _COMPANY_RE.search(source)
        if m:
            return m.group(1).strip()
    stem = re.sub(r"[-_]+", " ", filename.rsplit(".", 1)[0]).strip()
    return stem.split(" ")[0].upper() if stem else None
