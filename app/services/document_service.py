import os
import uuid
import re
from fastapi import UploadFile, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from app.db import SessionLocal
from app.models import Document, Base
from app.vectorstore import vector_store
from app.utils.ingest import DocumentIngestor
from app.config import UPLOAD_DIR

# Ensure tables exist
Base.metadata.create_all(bind=SessionLocal().get_bind())


def sanitize_extension(ext: str) -> str:
    """Allow only letters, numbers, and dot. Prevent special chars."""
    return re.sub(r"[^a-zA-Z0-9.]", "", ext)


async def process_document(file: UploadFile, tags: str = ""):
    original_filename = file.filename or "uploaded"

    # Extract extension
    ext = os.path.splitext(original_filename)[1].lower()
    ext = sanitize_extension(ext)

    if ext not in [".pdf", ".txt", ".docx"]:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    # Create guaranteed-safe filename
    safe_filename = f"{uuid.uuid4()}{ext}"
    saved_path = os.path.join(str(UPLOAD_DIR), safe_filename)

    # Save file safely
    try:
        with open(saved_path, "wb") as f:
            f.write(await file.read())
    except Exception:
        raise HTTPException(500, "Failed to save uploaded file")

    # Ingest and chunk file
    try:
        ingestor = DocumentIngestor(saved_path)
        chunk_docs = ingestor.ingest()
    except Exception as e:
        raise HTTPException(400, f"Failed to read file: {str(e)}")

    chunks = [d.page_content for d in chunk_docs]

    if not chunks:
        raise HTTPException(400, "No readable text found in document")

    # Save document metadata
    db: Session = SessionLocal()
    try:
        doc = Document(
            filename=original_filename,
            filepath=saved_path,
            content="\n\n".join(chunks),
            chunks=len(chunks),
            tags=tags
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(500, "Database error during document insert")
    finally:
        db.close()

    # Add vectors to FAISS
    try:
        vector_store.add_documents(doc.id, original_filename, chunks)
    except Exception:
        raise HTTPException(500, "Failed to index document into vector store")

    return {
        "message": "uploaded",
        "document_id": doc.id,
        "chunks": len(chunks)
    }


def list_documents():
    db = SessionLocal()
    try:
        return db.query(Document).all()
    finally:
        db.close()


def get_document(id: int):
    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == id).first()
        if not doc:
            raise HTTPException(404, "Document not found")
        return doc
    finally:
        db.close()


def delete_document(id: int):
    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == id).first()
        if not doc:
            raise HTTPException(404, "Document not found")

        removed = vector_store.delete_document(document_id=doc.id)

        db.delete(doc)
        db.commit()

        return {"message": "deleted", "vectors_removed": removed}
    finally:
        db.close()
