import hashlib
import io
import logging
import os
from datetime import datetime, timezone

from db.mongo import get_db
from exceptions import DocumentError, DuplicateDocumentError, EduPilotError, IngestionError
from services.embedding_service import embed_texts
from utils.pdf_utils import extract_pdf_pages
from utils.text_utils import chunk_text, clean_text

logger = logging.getLogger("edupilot")


def build_chunks(document_id, filename, pages):
    """Clean and chunk each page; every chunk remembers its page number."""
    chunks = []
    for page in pages:
        text = clean_text(page["text"])
        for index, chunk in enumerate(chunk_text(text)):
            chunks.append({
                "document_id": document_id,
                "filename": filename,
                "page": page["page"],
                "chunk_index": index,
                "text": chunk,
            })
    return chunks


def ingest_document(file):
    """PDF -> pages -> clean -> chunks -> embeddings -> MongoDB."""
    filename = os.path.basename(file.filename)
    data = file.read()
    if not data:
        raise DocumentError("The uploaded file is empty.")
    sha256 = hashlib.sha256(data).hexdigest()

    db = get_db()
    # The same PDF indexed twice would put duplicate passages into the top-k
    # results and waste embedding work, so it is rejected.
    existing = db.documents.find_one({"sha256": sha256, "status": "ready"})
    if existing:
        raise DuplicateDocumentError(
            f"This PDF is already in the library as '{existing.get('filename')}'."
        )

    document_id = db.documents.insert_one({
        "filename": filename,
        "sha256": sha256,
        "uploaded_at": datetime.now(timezone.utc),
        "status": "processing",
    }).inserted_id

    try:
        pages = extract_pdf_pages(io.BytesIO(data))
        chunks = build_chunks(document_id, filename, pages)
        if not chunks:
            raise DocumentError(
                "No extractable text found. Scanned or image-only PDFs are not supported."
            )

        vectors = embed_texts([chunk["text"] for chunk in chunks])
        for chunk, vector in zip(chunks, vectors):
            chunk["embedding"] = vector

        db.chunks.insert_many(chunks)
        db.documents.update_one(
            {"_id": document_id},
            {"$set": {"chunk_count": len(chunks), "status": "ready"}},
        )
    except Exception as exc:
        db.chunks.delete_many({"document_id": document_id})  # no half-ingested documents
        # The full reason is kept in the database and the log, not sent to the client.
        db.documents.update_one(
            {"_id": document_id},
            {"$set": {"status": "failed", "error": str(exc)[:500]}},
        )
        if isinstance(exc, EduPilotError):
            raise
        logger.exception("Ingestion of %s failed", filename)
        raise IngestionError(
            "Document ingestion failed because of a server error. Please try again."
        ) from exc

    return {
        "document_id": str(document_id),
        "filename": filename,
        "chunk_count": len(chunks),
    }


def list_documents(limit=50):
    """Document metadata for the dashboard, newest first."""
    db = get_db()
    cursor = db.documents.find().sort("uploaded_at", -1).limit(limit)
    return [
        {
            "document_id": str(doc["_id"]),
            "filename": doc.get("filename"),
            "status": doc.get("status"),
            "chunk_count": doc.get("chunk_count", 0),
            "uploaded_at": doc["uploaded_at"].isoformat() if doc.get("uploaded_at") else None,
        }
        for doc in cursor
    ]
