import logging
from typing import List

from fastapi import APIRouter, HTTPException, Query

from memory.memory_store import nexus_memory_store
from retrieval.bm25_store import nexus_bm25_store
from retrieval.vector_store import nexus_vector_store
from schemas.session import (
    CreateSessionRequest,
    RenameSessionRequest,
    SessionResponse,
)
from sessions.session_store import nexus_session_store

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/sessions",
    tags=["Sessions"],
)


def _session_to_response(session: dict) -> SessionResponse:
    return SessionResponse(**session)


def _require_session(session_id: str, user_id: str) -> dict:
    """
    Fetch and validate session ownership.
    Raises 404 if not found, 403 if wrong owner.
    """
    session = nexus_session_store.get_session(session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )

    if session["user_id"] != user_id:
        raise HTTPException(
            status_code=403,
            detail="You do not have access to this session.",
        )

    return session


# ------------------------------------------------------------------
# POST /sessions — Create a new session
# ------------------------------------------------------------------
@router.post(
    "",
    response_model=SessionResponse,
    status_code=201,
)
async def create_session(body: CreateSessionRequest):
    """
    Create a new named session (workspace) for a user.
    """
    user_id = (body.user_id or "").strip()
    title = (body.title or "Untitled Session").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")

    try:
        session = nexus_session_store.create_session(
            user_id=user_id,
            title=title,
        )
        return _session_to_response(session)

    except Exception as exc:
        logger.exception("Failed to create session")
        raise HTTPException(
            status_code=500,
            detail=f"Session creation failed: {str(exc)}",
        ) from exc


# ------------------------------------------------------------------
# GET /sessions?user_id=... — List all sessions for a user
# ------------------------------------------------------------------
@router.get(
    "",
    response_model=List[SessionResponse],
)
async def list_sessions(
    user_id: str = Query(..., description="The user's identity token"),
):
    """
    List all sessions for a user, most recently updated first.
    """
    user_id = (user_id or "").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")

    try:
        sessions = nexus_session_store.list_sessions(user_id=user_id)
        return [_session_to_response(s) for s in sessions]

    except Exception as exc:
        logger.exception("Failed to list sessions")
        raise HTTPException(
            status_code=500,
            detail=f"Session listing failed: {str(exc)}",
        ) from exc


# ------------------------------------------------------------------
# GET /sessions/{session_id}?user_id=... — Get a single session
# ------------------------------------------------------------------
@router.get(
    "/{session_id}",
    response_model=SessionResponse,
)
async def get_session(
    session_id: str,
    user_id: str = Query(..., description="The user's identity token"),
):
    """
    Get session metadata. Validates ownership.
    """
    user_id = (user_id or "").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")

    session = _require_session(session_id=session_id, user_id=user_id)
    return _session_to_response(session)


# ------------------------------------------------------------------
# PATCH /sessions/{session_id} — Rename a session
# ------------------------------------------------------------------
@router.patch(
    "/{session_id}",
    response_model=SessionResponse,
)
async def rename_session(
    session_id: str,
    body: RenameSessionRequest,
):
    """
    Rename a session. Validates ownership.
    """
    user_id = (body.user_id or "").strip()
    title = (body.title or "").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")

    if not title:
        raise HTTPException(status_code=400, detail="title cannot be empty.")

    _require_session(session_id=session_id, user_id=user_id)

    try:
        updated = nexus_session_store.rename_session(
            session_id=session_id,
            user_id=user_id,
            title=title,
        )

        if not updated:
            raise HTTPException(status_code=404, detail="Session not found.")

        return _session_to_response(updated)

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Failed to rename session")
        raise HTTPException(
            status_code=500,
            detail=f"Rename failed: {str(exc)}",
        ) from exc


# ------------------------------------------------------------------
# DELETE /sessions/{session_id}?user_id=... — Delete a session
# ------------------------------------------------------------------
@router.delete(
    "/{session_id}",
    status_code=204,
)
async def delete_session(
    session_id: str,
    user_id: str = Query(..., description="The user's identity token"),
):
    """
    Delete a session and clean up all associated data:
    - Session registry (SQLite)
    - Chat history (Redis)
    - Vector embeddings (Qdrant)
    - BM25 index (disk)
    """
    user_id = (user_id or "").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")

    _require_session(session_id=session_id, user_id=user_id)

    errors = []

    # 1. Delete from SQLite registry
    try:
        nexus_session_store.delete_session(
            session_id=session_id,
            user_id=user_id,
        )
    except Exception as exc:
        logger.exception("Session registry delete failed")
        errors.append(f"registry: {str(exc)}")

    # 2. Clear Redis chat history
    try:
        nexus_memory_store.clear_session(
            user_id=user_id,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("Redis history clear failed")
        errors.append(f"chat_history: {str(exc)}")

    # 3. Delete Qdrant vector documents
    try:
        nexus_vector_store.delete_session_documents(
            user_id=user_id,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("Qdrant delete failed")
        errors.append(f"vector_store: {str(exc)}")

    # 4. Delete BM25 index
    try:
        nexus_bm25_store.delete_session_documents(
            user_id=user_id,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("BM25 delete failed")
        errors.append(f"bm25_store: {str(exc)}")

    if errors:
        logger.error(
            "Session deletion partially failed | session=%s | errors=%s",
            session_id,
            errors,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Session deleted from registry but cleanup errors occurred: {errors}",
        )

    logger.info(
        "Session fully deleted | user=%s | session=%s", user_id, session_id
    )


# ------------------------------------------------------------------
# GET /sessions/{session_id}/history?user_id=... — Get chat history
# ------------------------------------------------------------------
@router.get(
    "/{session_id}/history",
)
async def get_session_history(
    session_id: str,
    user_id: str = Query(..., description="The user's identity token"),
):
    """
    Get chat history for a session.
    Used by the frontend to restore previous conversation on session resume.
    """
    user_id = (user_id or "").strip()

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")

    _require_session(session_id=session_id, user_id=user_id)

    try:
        history = nexus_memory_store.get_history(
            user_id=user_id,
            session_id=session_id,
        )
        return {"session_id": session_id, "history": history}

    except Exception as exc:
        logger.exception("Failed to fetch session history")
        raise HTTPException(
            status_code=500,
            detail=f"History fetch failed: {str(exc)}",
        ) from exc
