"""Upload, list and delete documents in the knowledge base."""

import os
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.dependencies import get_ingestion_pipeline, get_vector_store
from app.core.config import settings
from app.core.exceptions import DocumentNotFoundError
from app.models.rag import DocumentInfo, IngestResponse
from app.rag.ingestion import IngestionPipeline
from app.rag.vector_store import VectorStore
from app.services.loaders import SUPPORTED_EXTENSIONS

router = APIRouter(prefix="/documents", tags=["documents"])



def _safe_name(filename: str | None) -> str:
    """Keep only the base name to block path traversal (e.g. '../../x.pdf')."""
    name = Path(filename or "").name
    if not name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File name is missing.")
    return name


@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile = File(...),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    store: VectorStore = Depends(get_vector_store),
) -> IngestResponse:
    """Upload a document, then extract, chunk, embed and index it."""
    name = _safe_name(file.filename)
    suffix = Path(name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    # Windows file names are case-insensitive: 'Report.pdf' and 'report.pdf' would share one file
    for existing in store.list_documents():
        if existing.document_name.lower() == name.lower() and existing.document_name != name:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"'{existing.document_name}' already exists. Use the same name to replace it.",
            )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    # Write to a temp file first; it only replaces the stored copy once ingestion succeeds
    temp_path = settings.upload_dir / f".upload-{uuid.uuid4().hex}{suffix}"
    max_bytes = settings.max_upload_mb * 1024 * 1024

    try:
        # Stream to disk in 1 MB blocks and stop as soon as the limit is passed
        written = 0
        with temp_path.open("wb") as buffer:
            while block := file.file.read(1024 * 1024):
                written += len(block)
                if written > max_bytes:
                    raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB.")  # Content Too Large
                buffer.write(block)

        result = pipeline.ingest(temp_path, document_name=name)
        os.replace(temp_path, settings.upload_dir / name)
        return result
    finally:
        temp_path.unlink(missing_ok=True)


@router.get("", response_model=list[DocumentInfo])
def list_documents(store: VectorStore = Depends(get_vector_store)) -> list[DocumentInfo]:
    """List indexed documents with their chunk counts."""
    return store.list_documents()


@router.delete("/{document_name}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_name: str, store: VectorStore = Depends(get_vector_store)) -> None:
    """Remove a document's chunks and its uploaded file."""
    name = _safe_name(document_name)
    if store.delete_document(name) == 0:
        raise DocumentNotFoundError(f"Document '{name}' not found.")
    (settings.upload_dir / name).unlink(missing_ok=True)
