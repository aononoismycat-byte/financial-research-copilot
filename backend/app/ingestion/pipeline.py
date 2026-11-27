"""Document ingestion: validate -> store -> parse -> chunk -> embed -> index."""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from pathlib import Path

import numpy as np

from app.config import Settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import PDFParseError, detect_company, detect_fiscal_year, parse_pdf_bytes
from app.retrieval.embeddings import get_embedder
from app.retrieval.retriever import dense_cache
from app.storage.db import Database

log = logging.getLogger(__name__)


class UploadValidationError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ \-()]+")


def sanitize_filename(name: str) -> str:
    name = re.split(r"[/\\]", name or "document.pdf")[-1]  # strip POSIX and Windows path components
    name = _SAFE_NAME_RE.sub("_", name).strip(" .") or "document.pdf"
    return name[:150]


def validate_upload(filename: str, content_type: str | None, data: bytes, settings: Settings) -> None:
    if not filename.lower().endswith(".pdf"):
        raise UploadValidationError("Only .pdf files are accepted.", 415)
    if content_type and content_type not in {"application/pdf", "application/x-pdf", "application/octet-stream"}:
        raise UploadValidationError(f"Unsupported content type {content_type!r}; expected application/pdf.", 415)
    if not data:
        raise UploadValidationError("Uploaded file is empty.")
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise UploadValidationError(f"File exceeds the {settings.max_upload_mb} MB limit.", 413)
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise UploadValidationError("File content is not a valid PDF (missing %PDF- signature).", 415)


def register_upload(
    db: Database,
    settings: Settings,
    filename: str,
    content_type: str | None,
    data: bytes,
    company: str | None = None,
    fiscal_year: int | None = None,
) -> tuple[dict, bool]:
    """Validate and persist the raw file. Returns (document_row, is_duplicate)."""
    validate_upload(filename, content_type, data, settings)
    sha = hashlib.sha256(data).hexdigest()
    existing = db.find_by_sha(sha)
    if existing:
        return existing, True
    doc_id = uuid.uuid4().hex[:12]
    safe = sanitize_filename(filename)
    # Stored under a server-generated name: the user-supplied name never
    # becomes part of a filesystem path.
    path = settings.upload_dir / f"{doc_id}.pdf"
    path.write_bytes(data)
    db.insert_document({
        "id": doc_id,
        "original_name": safe,
        "stored_path": str(path),
        "sha256": sha,
        "size_bytes": len(data),
        "company": (company or "").strip() or None,
        "fiscal_year": fiscal_year,
        "status": "pending",
    })
    return db.get_document(doc_id), False  # type: ignore[return-value]


def _index_header(doc: dict, page: int) -> str:
    parts = [doc.get("company") or "", str(doc.get("fiscal_year") or ""), doc.get("original_name") or ""]
    return f"[{' | '.join(p for p in parts if p)} | page {page}]"


def process_document(db: Database, settings: Settings, doc_id: str) -> None:
    """Parse, chunk, embed and index a stored PDF. Never raises; records status."""
    doc = db.get_document(doc_id)
    if not doc:
        log.error("process_document: unknown id %s", doc_id)
        return
    db.update_document(doc_id, status="processing", error=None)
    try:
        data = Path(doc["stored_path"]).read_bytes()
        parsed = parse_pdf_bytes(data)
        company = doc.get("company") or detect_company(parsed, doc["original_name"])
        year = doc.get("fiscal_year") or detect_fiscal_year(parsed, doc["original_name"])
        doc = {**doc, "company": company, "fiscal_year": year}

        chunks = chunk_pages(parsed.pages, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise PDFParseError("No text chunks could be produced from this PDF.")
        index_texts = [f"{_index_header(doc, c.page)}\n{c.text}" for c in chunks]

        embedder = get_embedder(settings)
        vectors: np.ndarray | None = None
        warnings = list(parsed.warnings)
        if embedder is not None:
            try:
                vectors = embedder.embed_documents(index_texts)
            except Exception as exc:
                log.exception("embedding failed for %s", doc_id)
                warnings.append(f"Embedding failed ({exc}); lexical retrieval only.")
                vectors = None
        else:
            warnings.append("Dense embeddings disabled/unavailable; lexical (BM25) retrieval only.")

        rows = []
        for i, c in enumerate(chunks):
            rows.append({
                "id": f"{doc_id}-{c.index:05d}",
                "document_id": doc_id,
                "page": c.page,
                "chunk_index": c.index,
                "text": c.text,
                "index_text": index_texts[i],
                "embedding": vectors[i].astype(np.float32).tobytes() if vectors is not None else None,
            })
        db.replace_chunks(doc_id, rows)
        dense_cache.invalidate(doc_id)
        db.update_document(
            doc_id,
            status="ready",
            company=company,
            fiscal_year=year,
            title=parsed.title,
            page_count=parsed.page_count,
            chunk_count=len(rows),
            embedding_model=embedder.name if (embedder is not None and vectors is not None) else None,
            warnings="\n".join(warnings) or None,
        )
        log.info("indexed %s: %s pages, %s chunks", doc_id, parsed.page_count, len(rows))
    except PDFParseError as exc:
        log.warning("document %s rejected: %s", doc_id, exc)
        db.update_document(doc_id, status="failed", error=str(exc))
    except Exception as exc:  # unexpected – keep the server alive, surface the error
        log.exception("document %s failed", doc_id)
        db.update_document(doc_id, status="failed", error=f"Unexpected processing error: {exc}")
