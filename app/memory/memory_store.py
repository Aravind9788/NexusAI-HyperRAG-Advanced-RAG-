import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import redis


logger = logging.getLogger(__name__)


class MemoryStoreError(Exception):
    """Memory store exception."""


class NexusMemoryStore:
    """
    Redis-backed conversation memory store.

    Key pattern: chat:memory:{user_id}:{session_id}

    Stores structured semantic conversation state per user+session.
    """

    def __init__(self) -> None:
        self.redis_host = os.getenv("REDIS_HOST", "localhost")
        self.redis_port = int(os.getenv("REDIS_PORT", "6379"))
        self.redis_db = int(os.getenv("REDIS_DB", "0"))

        self.session_ttl = int(
            os.getenv("MEMORY_SESSION_TTL_SECONDS", "86400")
        )
        self.max_history_messages = int(
            os.getenv("MEMORY_MAX_HISTORY_MESSAGES", "12")
        )

        self.client = None

    def _get_client(self) -> redis.Redis:
        """
        Lazy Redis client init.
        """
        if self.client is not None:
            return self.client

        try:
            self.client = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                db=self.redis_db,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
                retry_on_timeout=True,
            )
            self.client.ping()
            return self.client

        except Exception as exc:
            logger.exception("Redis connection failed")
            raise MemoryStoreError(
                f"Redis connection failed: {str(exc)}"
            ) from exc

    def _build_key(self, user_id: str, session_id: str) -> str:
        user_id = (user_id or "").strip()
        session_id = (session_id or "").strip()

        if not user_id:
            raise ValueError("user_id required")

        if not session_id:
            raise ValueError("session_id required")

        return f"chat:memory:{user_id}:{session_id}"

    def get_history(
        self,
        user_id: str,
        session_id: str,
    ) -> List[Dict]:
        """
        Fetch structured session history.
        """
        key = self._build_key(user_id=user_id, session_id=session_id)

        try:
            client = self._get_client()
            raw = client.get(key)

            if not raw:
                return []

            history = json.loads(raw)

            if not isinstance(history, list):
                return []

            return history

        except Exception as exc:
            logger.exception("Memory fetch failed")
            raise MemoryStoreError(
                f"Memory fetch failed: {str(exc)}"
            ) from exc

    def add_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        intent: Optional[str] = None,
        resolved_query: Optional[str] = None,
        topic_entities: Optional[List[str]] = None,
    ) -> None:
        """
        Store structured conversation state.
        """
        role = (role or "").strip()
        content = (content or "").strip()

        if role not in {"user", "assistant", "system"}:
            raise ValueError("invalid role")

        if not content:
            raise ValueError("content required")

        key = self._build_key(user_id=user_id, session_id=session_id)

        try:
            client = self._get_client()

            history = self.get_history(
                user_id=user_id,
                session_id=session_id,
            )

            message: Dict = {
                "role": role,
                "content": content,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

            if role == "user":
                message["intent"] = intent
                message["resolved_query"] = resolved_query
                message["topic_entities"] = topic_entities or []

            history.append(message)

            if len(history) > self.max_history_messages:
                history = history[-self.max_history_messages:]

            client.set(key, json.dumps(history), ex=self.session_ttl)

        except Exception as exc:
            logger.exception("Memory write failed")
            raise MemoryStoreError(
                f"Memory write failed: {str(exc)}"
            ) from exc

    def get_last_user_state(
        self,
        user_id: str,
        session_id: str,
    ) -> Optional[Dict]:
        """
        Get latest user semantic state.
        """
        history = self.get_history(user_id=user_id, session_id=session_id)

        for item in reversed(history):
            if item.get("role") == "user":
                return item

        return None

    def get_last_assistant_message(
        self,
        user_id: str,
        session_id: str,
    ) -> Optional[str]:
        """
        Get previous assistant response.
        """
        history = self.get_history(user_id=user_id, session_id=session_id)

        for item in reversed(history):
            if item.get("role") == "assistant":
                return item.get("content")

        return None

    def get_recent_user_states(
        self,
        user_id: str,
        session_id: str,
        limit: int = 3,
    ) -> List[Dict]:
        """
        Get recent semantic user states.
        Used for conversational reasoning (compare both, explain previous topic, etc).
        """
        if limit <= 0:
            return []

        history = self.get_history(user_id=user_id, session_id=session_id)

        user_states = []

        for item in reversed(history):
            if item.get("role") != "user":
                continue

            user_states.append(item)

            if len(user_states) >= limit:
                break

        return list(reversed(user_states))

    def clear_session(
        self,
        user_id: str,
        session_id: str,
    ) -> None:
        key = self._build_key(user_id=user_id, session_id=session_id)

        try:
            client = self._get_client()
            client.delete(key)

        except Exception as exc:
            logger.exception("Memory clear failed")
            raise MemoryStoreError(
                f"Memory clear failed: {str(exc)}"
            ) from exc

    def close(self) -> None:
        """
        Close Redis connection.
        """
        if self.client:
            try:
                self.client.close()
            except Exception:
                logger.exception("Redis close failed")


nexus_memory_store = NexusMemoryStore()