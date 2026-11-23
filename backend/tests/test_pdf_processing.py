"""PDF parsing, table-row reconstruction, chunking and upload validation."""

import pymupdf
import pytest

from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import (
    ParsedPage,
    PDFParseError,
    clean_text,
    detect_company,
    detect_fiscal_year,
    join_table_rows,
    parse_pdf_bytes,
)
from app.ingestion.pipeline import UploadValidationError, sanitize_filename, validate_upload
from tests.conftest import ACME_PAGES, make_pdf


def test_parse_keeps_page_numbers(acme_pdf):
    parsed = parse_pdf_bytes(acme_pdf)
    assert parsed.page_count == len(ACME_PAGES)
    assert [p.number for p in parsed.pages] == [1, 2, 3, 4, 5]
    assert "Liquidity risk" in parsed.pages[3].text


def test_table_rows_are_joined(acme_pdf):
    page3 = parse_pdf_bytes(acme_pdf).pages[2].text
    assert "Profit before tax | 12,500 | 11,000" in page3
    assert "Total operating expenses | (20,100) | (19,500)" in page3


def test_join_table_rows_unit():
    lines = ["Revenue", "68,274", "65,854", "(1,936)", "Narrative sentence follows.", "4%"]
    assert join_table_rows(lines) == ["Revenue | 68,274 | 65,854 | (1,936)", "Narrative sentence follows. | 4%"]


def test_clean_text_normalises_whitespace():
    assert clean_text("a  \t b\r\n\n\n\nc\u00ad") == "a b\nc"


def test_detect_metadata(acme_pdf):
    parsed = parse_pdf_bytes(acme_pdf)
    assert detect_fiscal_year(parsed, "acme.pdf") == 2025
    assert detect_company(parsed, "acme.pdf") == "Acme Bank plc"


def test_rejects_non_pdf():
    with pytest.raises(PDFParseError, match="not a PDF"):
        parse_pdf_bytes(b"hello world")


def test_rejects_corrupt_pdf():
    with pytest.raises(PDFParseError):
        parse_pdf_bytes(b"%PDF-1.7\n this is not really a pdf")


def test_rejects_scanned_pdf_without_text():
    doc = pymupdf.open()
    for _ in range(3):
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(50, 50, 300, 300), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    data = doc.tobytes()
    with pytest.raises(PDFParseError, match="No extractable text"):
        parse_pdf_bytes(data)


def test_rejects_encrypted_pdf():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret financials " * 20)
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(PDFParseError, match="password"):
        parse_pdf_bytes(data)


def test_chunks_never_cross_pages():
    pages = [ParsedPage(1, "alpha line\n" * 200), ParsedPage(2, "beta line\n" * 200), ParsedPage(3, "tiny")]
    chunks = chunk_pages(pages, size=500, overlap=50)
    assert {c.page for c in chunks} == {1, 2}  # page 3 too short to index
    for c in chunks:
        assert len(c.text) <= 500
        assert ("alpha" in c.text) != ("beta" in c.text)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_overlap_carries_context():
    text = "\n".join(f"line {i:03d} of the risk review section" for i in range(60))
    chunks = chunk_pages([ParsedPage(1, text)], size=400, overlap=120)
    assert len(chunks) > 2
    last_line_first = chunks[0].text.split("\n")[-1]
    assert last_line_first in chunks[1].text


def test_chunk_preserves_table_header_on_split():
    rows = [
        "Income statement results | 2025 | 2024 | 2023",
        "Reported results | $m | $m | $m",
        *[f"Line item {i:02d} description | {10000 + i} | {9000 + i} | {8000 + i}" for i in range(12)],
        "Profit after tax | 23,131 | 24,999 | 24,559",
    ]
    chunks = chunk_pages([ParsedPage(16, "\n".join(rows))], size=450, overlap=60)
    assert len(chunks) >= 2
    pat_chunk = next(c for c in chunks if "Profit after tax | 23,131" in c.text)
    assert "2025 | 2024 | 2023" in pat_chunk.text
    assert "$m | $m | $m" in pat_chunk.text
    assert all(len(c.text) <= 450 for c in chunks)


class TestUploadValidation:
    def test_ok(self, settings, acme_pdf):
        validate_upload("report.pdf", "application/pdf", acme_pdf, settings)

    @pytest.mark.parametrize(
        "name,ctype,data,status",
        [
            ("report.txt", "text/plain", b"%PDF-1.4", 415),
            ("report.pdf", "image/png", b"%PDF-1.4", 415),
            ("report.pdf", "application/pdf", b"", 400),
            ("report.pdf", "application/pdf", b"MZ\x90\x00 executable", 415),
        ],
    )
    def test_rejections(self, settings, name, ctype, data, status):
        with pytest.raises(UploadValidationError) as exc:
            validate_upload(name, ctype, data, settings)
        assert exc.value.status_code == status

    def test_size_limit(self, settings):
        settings.max_upload_mb = 1
        with pytest.raises(UploadValidationError) as exc:
            validate_upload("big.pdf", "application/pdf", b"%PDF-" + b"0" * (1024 * 1024 + 10), settings)
        assert exc.value.status_code == 413

    def test_filename_sanitised(self):
        assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
        assert sanitize_filename("C:\\Windows\\evil<script>.pdf") == "evil_script_.pdf"


def test_pipeline_marks_bad_pdf_failed(db, settings, ingest):
    doc = ingest(b"%PDF-1.4\n%%EOF garbage", name="broken.pdf")
    assert doc["status"] == "failed"
    assert doc["error"]


def test_pipeline_indexes_and_dedupes(db, settings, ingest, acme_pdf):
    from app.ingestion.pipeline import register_upload

    doc = ingest(acme_pdf)
    assert doc["status"] == "ready"
    assert doc["company"] == "Acme Bank plc" and doc["fiscal_year"] == 2025
    assert doc["chunk_count"] >= 4
    assert doc["embedding_model"] == "hash-512"
    again, dup = register_upload(db, settings, "copy.pdf", "application/pdf", acme_pdf)
    assert dup and again["id"] == doc["id"]


def test_user_metadata_overrides_detection(ingest):
    doc = ingest(make_pdf(["Some Holdings plc\nAnnual report 2023\n" + "text " * 50]), company="Override Co",
                 fiscal_year=2022)
    assert doc["company"] == "Override Co" and doc["fiscal_year"] == 2022
