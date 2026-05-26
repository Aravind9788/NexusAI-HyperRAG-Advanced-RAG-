import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_SESSION_ID_PREFIX = "sess_"
_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    title        TEXT NOT NULL DEFAULT 'Untitled Session',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    doc_count    INTEGER NOT NULL DEFAULT 0,
    chunk_count  INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id
    ON sessions(user_id);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_session_id() -> str:
    import uuid
    return _SESSION_ID_PREFIX + uuid.uuid4().hex[:12]


def _row_to_dict(row: sqlite3.Row) -> Dict:
    return {
        "session_id": row["session_id"],
        "user_id": row["user_id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "doc_count": row["doc_count"],
        "chunk_count": row["chunk_count"],
    }


class SessionStoreError(Exception):
    """Raised when session store operations fail."""


class NexusSessionStore:
    """
    SQLite-backed session registry.

    Each session is a workspace that owns:
    - uploaded documents (Qdrant + BM25)
    - chat history (Redis)
    - metadata (title, doc_count, chunk_count)

    Thread-safe via per-connection threading with check_same_thread=False
    and an explicit write lock.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        resolved = db_path or os.getenv(
            "SESSION_DB_PATH", "data/nexus_sessions.db"
        )
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._write_lock = threading.Lock()
        self._init_db()

        logger.info("SessionStore initialized at %s", self.db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,   # autocommit; we manage transactions manually
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.executescript(_DB_SCHEMA)
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_session(
        self,
        user_id: str,
        title: str = "Untitled Session",
    ) -> Dict:
        """
        Create a new session for a user.
        Returns the full session dict.
        """
        user_id = (user_id or "").strip()
        title = (title or "Untitled Session").strip()

        if not user_id:
            raise SessionStoreError("user_id is required")

        session_id = _generate_session_id()
        now = _now_iso()

        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO sessions
                        (session_id, user_id, title, created_at, updated_at, doc_count, chunk_count)
                    VALUES (?, ?, ?, ?, ?, 0, 0)
                    """,
                    (session_id, user_id, title, now, now),
                )
            finally:
                conn.close()

        logger.info(
            "Session created | user=%s | session=%s | title=%s",
            user_id, session_id, title,
        )

        return {
            "session_id": session_id,
            "user_id": user_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "doc_count": 0,
            "chunk_count": 0,
        }

    def list_sessions(self, user_id: str) -> List[Dict]:
        """
        Return all sessions for a user, most recently updated first.
        """
        user_id = (user_id or "").strip()

        if not user_id:
            raise SessionStoreError("user_id is required")

        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                SELECT * FROM sessions
                WHERE user_id = ?
                ORDER BY updated_at DESC
                """,
                (user_id,),
            )
            return [_row_to_dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_session(self, session_id: str) -> Optional[Dict]:
        """
        Get a single session by session_id.
        Returns None if not found.
        """
        session_id = (session_id or "").strip()

        conn = self._connect()
        try:
            cursor = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            row = cursor.fetchone()
            return _row_to_dict(row) if row else None
        finally:
            conn.close()

    def get_session_for_user(
        self,
        session_id: str,
        user_id: str,
    ) -> Optional[Dict]:
        """
        Get a session only if it belongs to user_id.
        Use this for ownership validation before chat/upload.
        Returns None if not found or wrong owner.
        """
        session_id = (session_id or "").strip()
        user_id = (user_id or "").strip()

        conn = self._connect()
        try:
            cursor = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            )
            row = cursor.fetchone()
            return _row_to_dict(row) if row else None
        finally:
            conn.close()

    def rename_session(
        self,
        session_id: str,
        user_id: str,
        title: str,
    ) -> Optional[Dict]:
        """
        Rename a session. Returns updated session dict, or None if not found/unauthorized.
        """
        session_id = (session_id or "").strip()
        user_id = (user_id or "").strip()
        title = (title or "").strip()

        if not title:
            raise SessionStoreError("title cannot be empty")

        now = _now_iso()

        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE sessions
                    SET title = ?, updated_at = ?
                    WHERE session_id = ? AND user_id = ?
                    """,
                    (title, now, session_id, user_id),
                )
            finally:
                conn.close()

        return self.get_session_for_user(session_id, user_id)

    def update_metadata(
        self,
        session_id: str,
        doc_count_delta: int = 0,
        chunk_count_delta: int = 0,
    ) -> None:
        """
        Increment doc_count and chunk_count after a successful upload.
        """
        now = _now_iso()

        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE sessions
                    SET doc_count   = doc_count + ?,
                        chunk_count = chunk_count + ?,
                        updated_at  = ?
                    WHERE session_id = ?
                    """,
                    (doc_count_delta, chunk_count_delta, now, session_id),
                )
            finally:
                conn.close()

    def touch_session(self, session_id: str) -> None:
        """
        Update updated_at timestamp. Called after every chat interaction.
        """
        now = _now_iso()

        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
            finally:
                conn.close()

    def delete_session(self, session_id: str, user_id: str) -> bool:
        """
        Delete a session from the registry.
        Returns True if deleted, False if not found/unauthorized.
        Note: caller is responsible for cleaning up Redis, Qdrant, and BM25.
        """
        session_id = (session_id or "").strip()
        user_id = (user_id or "").strip()

        with self._write_lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "DELETE FROM sessions WHERE session_id = ? AND user_id = ?",
                    (session_id, user_id),
                )
                deleted = cursor.rowcount > 0
            finally:
                conn.close()

        if deleted:
            logger.info(
                "Session deleted | user=%s | session=%s", user_id, session_id
            )

        return deleted


nexus_session_store = NexusSessionStore()
