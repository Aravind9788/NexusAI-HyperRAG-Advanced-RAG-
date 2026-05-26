import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

import bm25s
from langchain_core.documents import Document


logger = logging.getLogger(__name__)


class BM25StoreError(Exception):
    """BM25 store exception."""


class NexusBM25Store:
    """
    Production lexical retrieval store using BM25S.

    Multi-tenant safe:
    user_id + session_id isolation.
    """

    def __init__(self) -> None:
        self.index_root = Path(
            os.getenv("BM25_INDEX_PATH", "data/bm25_index")
        )
        self.index_root.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

        logger.info("BM25 store initialized at %s", self.index_root)

    def _session_key(self, user_id: str, session_id: str) -> str:
        user_id = user_id.strip().lower()
        session_id = session_id.strip().lower()
        return f"{user_id}__{session_id}"

    def _session_dir(self, user_id: str, session_id: str) -> Path:
        return self.index_root / self._session_key(user_id, session_id)

    def _metadata_file(self, user_id: str, session_id: str) -> Path:
        return self._session_dir(user_id, session_id) / "documents.json"

    def index_documents(self, documents: List[Document]) -> int:
        """
        Build BM25 index for session documents (safely appends to existing).
        """
        if not documents:
            return 0

        first_meta = documents[0].metadata or {}
        user_id = first_meta.get("user_id")
        session_id = first_meta.get("session_id")

        if not user_id or not session_id:
            raise BM25StoreError(
                "Documents missing user_id/session_id metadata"
            )

        session_dir = self._session_dir(user_id, session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        metadata_file = self._metadata_file(user_id, session_id)

        try:
            with self._lock:
                metadata_store = []

                if metadata_file.exists():
                    with open(metadata_file, "r", encoding="utf-8") as f:
                        try:
                            metadata_store = json.load(f)
                        except json.JSONDecodeError:
                            metadata_store = []

                for doc in documents:
                    metadata_store.append({
                        "page_content": doc.page_content,
                        "metadata": doc.metadata,
                    })

                corpus = [item["page_content"] for item in metadata_store]

                tokens = bm25s.tokenize(corpus)
                retriever = bm25s.BM25()
                retriever.index(tokens)
                retriever.save(str(session_dir))

                with open(metadata_file, "w", encoding="utf-8") as f:
                    json.dump(metadata_store, f, ensure_ascii=False)

                logger.info(
                    "BM25 indexed | user=%s | session=%s | total_docs=%d (new=%d)",
                    user_id,
                    session_id,
                    len(metadata_store),
                    len(documents),
                )

                return len(metadata_store)

        except Exception as exc:
            logger.exception("BM25 indexing failed")
            raise BM25StoreError(
                f"BM25 indexing failed: {str(exc)}"
            ) from exc

    def search(
        self,
        query: str,
        user_id: str,
        session_id: str,
        top_k: int = 10,
    ) -> List[Document]:
        """
        Production-safe BM25 lexical retrieval.
        """
        query = (query or "").strip()
        user_id = (user_id or "").strip()
        session_id = (session_id or "").strip()

        if not query:
            raise ValueError("query cannot be empty")

        if not user_id:
            raise ValueError("user_id required")

        if not session_id:
            raise ValueError("session_id required")

        top_k = max(1, min(top_k, 50))

        session_dir = self._session_dir(user_id, session_id)
        metadata_file = self._metadata_file(user_id, session_id)

        if not session_dir.exists():
            logger.warning(
                "BM25 session directory not found | user=%s | session=%s",
                user_id,
                session_id,
            )
            return []

        if not metadata_file.exists():
            logger.warning(
                "BM25 metadata file not found | user=%s | session=%s",
                user_id,
                session_id,
            )
            return []

        try:
            with self._lock:
                retriever = bm25s.BM25.load(str(session_dir))

                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata_store = json.load(f)

                if not metadata_store:
                    return []

                query_tokens = bm25s.tokenize([query])

                safe_k = min(top_k, len(metadata_store))

                if safe_k <= 0:
                    return []

                results, scores = retriever.retrieve(
                    query_tokens,
                    k=safe_k,
                )

                docs = []
                MIN_BM25_SCORE = 0.05

                for idx, score in zip(results[0], scores[0]):
                    score = float(score)

                    if score <= MIN_BM25_SCORE:
                        continue

                    if idx >= len(metadata_store):
                        continue

                    item = metadata_store[idx]
                    meta = dict(item.get("metadata", {}))
                    meta["bm25_score"] = score
                    meta["retrieval_source"] = "bm25"

                    docs.append(
                        Document(
                            page_content=item["page_content"],
                            metadata=meta,
                        )
                    )

                return docs

        except Exception as exc:
            logger.exception("BM25 search failed")
            raise BM25StoreError(
                f"BM25 search failed: {str(exc)}"
            ) from exc

    def delete_session_documents(
        self,
        user_id: str,
        session_id: str,
    ) -> None:
        """
        Delete session lexical index.
        """
        session_dir = self._session_dir(user_id, session_id)

        try:
            if session_dir.exists():
                for child in session_dir.iterdir():
                    child.unlink()
                session_dir.rmdir()

                logger.info(
                    "BM25 session deleted | user=%s | session=%s",
                    user_id,
                    session_id,
                )

        except Exception as exc:
            logger.exception("BM25 delete failed")
            raise BM25StoreError(
                f"BM25 delete failed: {str(exc)}"
            ) from exc

    def health_check(self) -> Dict:
        return {
            "status": "healthy",
            "index_root": str(self.index_root),
        }


nexus_bm25_store = NexusBM25Store()