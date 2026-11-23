"""Document management and retrieval endpoints."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.api.schemas import DocumentOut, DocumentUpdate, SearchHit, SearchRequest, UploadResponse
from app.config import get_settings
from app.ingestion.pipeline import UploadValidationError, process_document, register_upload
from app.retrieval.retriever import HybridRetriever, dense_cache
from app.services import get_db

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])


def _get_or_404(doc_id: str) -> dict:
    doc = get_db().get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found")
    return doc


@router.post("", response_model=UploadResponse, status_code=201)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    company: str | None = Form(default=None, max_length=120),
    fiscal_year: int | None = Form(default=None, ge=1900, le=2100),
) -> UploadResponse:
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)  # bounded read: never buffer more than limit+1 bytes
    try:
        doc, duplicate = register_upload(
            get_db(), settings, file.filename or "", file.content_type, data, company, fiscal_year
        )
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if not duplicate:
        background.add_task(process_document, get_db(), settings, doc["id"])
    log.info("upload %s (%s bytes) duplicate=%s", doc["id"], len(data), duplicate)
    return UploadResponse(document=DocumentOut.from_row(doc), duplicate=duplicate)


@router.get("", response_model=list[DocumentOut])
def list_documents() -> list[DocumentOut]:
    return [DocumentOut.from_row(d) for d in get_db().list_documents()]


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: str) -> DocumentOut:
    return DocumentOut.from_row(_get_or_404(doc_id))


@router.patch("/{doc_id}", response_model=DocumentOut)
def update_document(doc_id: str, body: DocumentUpdate) -> DocumentOut:
    _get_or_404(doc_id)
    fields = body.model_dump(exclude_none=True)
    if fields:
        get_db().update_document(doc_id, **fields)
    return DocumentOut.from_row(_get_or_404(doc_id))


@router.post("/{doc_id}/reindex", response_model=DocumentOut, status_code=202)
def reindex_document(doc_id: str, background: BackgroundTasks) -> DocumentOut:
    doc = _get_or_404(doc_id)
    if doc["status"] == "processing":
        raise HTTPException(status_code=409, detail="Document is already being processed")
    get_db().update_document(doc_id, status="pending", error=None)
    background.add_task(process_document, get_db(), get_settings(), doc_id)
    return DocumentOut.from_row(_get_or_404(doc_id))


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> None:
    doc = _get_or_404(doc_id)
    get_db().delete_document(doc_id)
    dense_cache.invalidate(doc_id)
    path = Path(doc["stored_path"])
    if path.is_file() and path.resolve().parent == get_settings().upload_dir.resolve():
        path.unlink(missing_ok=True)


@router.get("/{doc_id}/file")
def get_document_file(doc_id: str) -> FileResponse:
    """Serve the original PDF inline so citations can deep-link to ``#page=N``."""
    doc = _get_or_404(doc_id)
    path = Path(doc["stored_path"])
    if not path.is_file() or path.resolve().parent != get_settings().upload_dir.resolve():
        raise HTTPException(status_code=404, detail="Stored file missing")
    return FileResponse(
        path, media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc_id}.pdf"', "X-Content-Type-Options": "nosniff"},
    )


search_router = APIRouter(prefix="/api", tags=["retrieval"])


@search_router.post("/search", response_model=list[SearchHit])
def search(body: SearchRequest) -> list[SearchHit]:
    """Direct hybrid retrieval (useful for debugging retrieval quality)."""
    db = get_db()
    docs = {d["id"]: d for d in db.list_documents() if d["status"] == "ready"}
    ids = [i for i in body.document_ids if i in docs] if body.document_ids else list(docs)
    if not ids:
        raise HTTPException(status_code=400, detail="No ready documents to search")
    hits = HybridRetriever(db, get_settings()).search(body.query, ids, body.top_k)
    return [
        SearchHit(chunk_id=h.chunk_id, document_id=h.document_id, document_name=docs[h.document_id]["original_name"],
                  page=h.page, score=h.score, text=h.text)
        for h in hits
    ]
