from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from app.services.document_service import process_document, list_documents, get_document, delete_document
from app.config import MAX_FILE_SIZE_BYTES, ALLOWED_EXTENSIONS, ALLOWED_MIME_TYPES
import os

router = APIRouter(prefix="/documents")
def validate_file(file: UploadFile):
    
    filename = file.filename
    if not filename:
        raise HTTPException(400, "Uploaded file has no name")

    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Invalid file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}")

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(400, f"Invalid MIME type '{file.content_type}'")

    return ext


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    tags: str = Form("")
):
    ext = validate_file(file)

    # size validation must read first chunk only, not entire file
    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(400, "File is empty")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            413,
            f"File too large. Max allowed size: {MAX_FILE_SIZE_BYTES / 1024 / 1024} MB"
        )

    # reset pointer to re-read in service layer
    file.file.seek(0)

    return await process_document(file, tags=tags)

@router.post("/bulk-upload")
async def bulk_upload_documents(
    files: list[UploadFile] = File(...),
    tags: str = Form("")
):
    results = []
    for file in files:
        try:
            ext = validate_file(file)

            # size validation must read first chunk only, not entire file
            file_bytes = file.file.read()
            if len(file_bytes) == 0:
                results.append({"filename": file.filename, "status": "failed", "reason": "File is empty"})
                continue

            if len(file_bytes) > MAX_FILE_SIZE_BYTES:
                results.append({
                    "filename": file.filename,
                    "status": "failed",
                    "reason": f"File too large. Max allowed size: {MAX_FILE_SIZE_BYTES / 1024 / 1024} MB"
                })
                continue

            # reset pointer to re-read in service layer
            file.file.seek(0)

            res = await process_document(file, tags=tags)
            results.append({"filename": file.filename, "status": "success", "document_id": res.get("document_id")})
        except HTTPException as he:
            results.append({"filename": file.filename, "status": "failed", "reason": he.detail})
    return {"results": results}


@router.get("")
def all_docs():
    return list_documents()

@router.get("/{id}")
def get_doc(id: int):
    return get_document(id)

@router.delete("/{id}")
def remove_doc(id: int):
    return delete_document(id)