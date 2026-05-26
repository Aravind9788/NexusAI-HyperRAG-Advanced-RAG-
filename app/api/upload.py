import os
import tempfile
import asyncio
from pathlib import Path
from typing import List

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from ingestion.pipeline import nexus_pipeline
from schemas.document import UploadResponse
from sessions.session_store import nexus_session_store

router = APIRouter(
    prefix="/upload",
    tags=["Upload"],
)

MAX_FILE_SIZE_MB = 25

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".csv",
    ".rtf",
    ".odt",
    ".odp",
    ".ods",
    ".txt",
    ".md",
    ".html",
    ".htm",
    ".epub",
    ".xml",
    ".jpg",
    ".jpeg",
    ".png",
    ".tiff",
    ".bmp",
    ".webp",
}


def _validate_upload(file: UploadFile) -> None:
    """
    Validate uploaded file type.
    """
    if not file:
        raise HTTPException(status_code=400, detail="File is required.")

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {extension}")


async def _process_single_file(
    file: UploadFile,
    user_id: str,
    session_id: str
) -> UploadResponse:
    """
    Helper function to process a single file for parallel execution.
    """
    _validate_upload(file)
    temp_path = None

    try:
        contents = await file.read()
        if not contents:
            raise ValueError(f"Uploaded file '{file.filename}' is empty.")

        file_size_mb = len(contents) / (1024 * 1024)

        if file_size_mb > MAX_FILE_SIZE_MB:
            raise ValueError(f"File '{file.filename}' exceeds {MAX_FILE_SIZE_MB} MB limit.")

        original_extension = Path(file.filename).suffix.lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=original_extension,
        ) as temp_file:
            temp_file.write(contents)
            temp_path = temp_file.name

        result = await nexus_pipeline.process_file(
            file_path=temp_path,
            user_id=user_id,
            session_id=session_id,
            original_filename=file.filename,
        )

        # Update session metadata with new doc and chunk counts
        nexus_session_store.update_metadata(
            session_id=session_id,
            doc_count_delta=1,
            chunk_count_delta=result["chunk_count"],
        )

        return UploadResponse(
            success=True,
            filename=file.filename,
            user_id=user_id,
            session_id=session_id,
            parsed_blocks=result["parsed_blocks"],
            chunk_count=result["chunk_count"],
            dense_inserted=result["dense_inserted"],
            bm25_inserted=result["bm25_inserted"],
        )

    except Exception as exc:
        # We raise an Exception so asyncio.gather can catch it cleanly
        raise ValueError(f"Failed to process {file.filename}: {str(exc)}") from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@router.post(
    "",
    response_model=List[UploadResponse],
)
async def upload_documents(
    files: List[UploadFile] = File(...),
    user_id: str = Form(...),
    session_id: str = Form(...),
):
    """
    Upload multiple documents and run the full ingestion pipeline in PARALLEL.
    Appends documents to an existing session (does NOT replace).
    """
    user_id = (user_id or "").strip()
    session_id = (session_id or "").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id required.")

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id required.")

    # Validate session ownership before touching any data
    session = nexus_session_store.get_session_for_user(
        session_id=session_id,
        user_id=user_id,
    )
    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or does not belong to this user.",
        )

    # Create async tasks for all uploaded files
    tasks = [
        _process_single_file(file=file, user_id=user_id, session_id=session_id)
        for file in files
    ]

    # Execute all file uploads and processing concurrently (parallel processing)
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful_responses = []
    errors = []

    # Process results separating successes from failures
    for idx, res in enumerate(results):
        if isinstance(res, Exception):
            errors.append(str(res))
        else:
            successful_responses.append(res)

    # If ALL files failed to process, raise a 500 error
    if not successful_responses and errors:
        error_msg = " | ".join(errors)
        raise HTTPException(
            status_code=500,
            detail=f"All uploads failed: {error_msg}"
        )

    # Return successful ones even if a few failed (partial success)
    return successful_responses