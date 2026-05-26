from __future__ import annotations

import uuid
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from openai import AzureOpenAI
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models


logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when vector store operations fail."""


def _batched(
    items: Sequence[str],
    batch_size: int,
) -> Iterable[List[str]]:
    for start in range(0, len(items), batch_size):
        yield list(items[start:start + batch_size])


class NexusVectorStore:
    """
    Production multi-tenant vector store.

    Tenant isolation:
    user_id + session_id
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        qdrant_path: Optional[str] = None,
        batch_size: int = 128,
    ) -> None:
        self.collection_name = collection_name or os.getenv(
            "QDRANT_COLLECTION_NAME",
            "nexus_documents",
        )

        self.qdrant_path = Path(
            qdrant_path or os.getenv(
                "QDRANT_PATH",
                "data/qdrant_db",
            )
        )
        self.qdrant_path.mkdir(parents=True, exist_ok=True)

        self.azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        self.embedding_deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

        if not all([
            self.azure_api_key,
            self.azure_endpoint,
            self.azure_api_version,
            self.embedding_deployment,
        ]):
            raise ValueError(
                "Azure embedding environment variables are missing."
            )

        self.embedding_dimension = int(
            os.getenv("AZURE_EMBEDDING_DIMENSION", "3072")
        )
        self.batch_size = batch_size

        self.client = QdrantClient(path=str(self.qdrant_path))

        self.azure_client = AzureOpenAI(
            api_key=self.azure_api_key,
            azure_endpoint=self.azure_endpoint,
            api_version=self.azure_api_version,
        )

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        try:
            if self.client.collection_exists(self.collection_name):
                info = self.client.get_collection(self.collection_name)
                existing_dim = info.config.params.vectors.size

                if existing_dim != self.embedding_dimension:
                    logger.warning(
                        "Vector dimension mismatch detected. "
                        "Recreating Qdrant collection."
                    )
                    self.client.delete_collection(self.collection_name)
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=self.embedding_dimension,
                            distance=models.Distance.COSINE,
                        ),
                    )
                    return
            else:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.embedding_dimension,
                        distance=models.Distance.COSINE,
                    ),
                )

        except Exception as exc:
            logger.exception("Qdrant init failed")
            raise VectorStoreError(
                f"Failed to initialize Qdrant: {str(exc)}"
            ) from exc

    @staticmethod
    def _stringify(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    @staticmethod
    def _make_point_id(
        user_id: str,
        session_id: str,
        source_file: str,
        chunk_id: str,
        chunk_index: int,
    ) -> str:
        raw = (
            f"{user_id}|"
            f"{session_id}|"
            f"{source_file}|"
            f"{chunk_id}|"
            f"{chunk_index}"
        )
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw))

    def _prepare_payload(
        self,
        doc: Document,
        fallback_index: int,
    ) -> Tuple[str, Dict[str, Any]]:
        text = (doc.page_content or "").strip()

        if not text:
            raise VectorStoreError("Cannot index empty chunk")

        metadata = dict(doc.metadata or {})

        user_id = self._stringify(metadata.get("user_id"))
        session_id = self._stringify(metadata.get("session_id"))

        if not user_id:
            raise VectorStoreError("Document missing user_id")

        if not session_id:
            raise VectorStoreError("Document missing session_id")

        source_file = self._stringify(
            metadata.get("source_file") or "unknown_file"
        )

        chunk_id = self._stringify(
            metadata.get("chunk_id")
            or metadata.get("global_chunk_id")
            or fallback_index
        )

        chunk_index = metadata.get("chunk_index", fallback_index)

        payload = {
            "text": text,
            "user_id": user_id,
            "session_id": session_id,
            "source_file": source_file,
            "source_path": self._stringify(metadata.get("source_path")),
            "page_number": self._stringify(metadata.get("page_number")),
            "chunk_id": chunk_id,
            "chunk_index": self._stringify(chunk_index),
            "section_title": self._stringify(metadata.get("section_title")),
            "content_type": self._stringify(metadata.get("content_type")),
            "llama_file_id": self._stringify(metadata.get("llama_file_id")),
            "doc_index": self._stringify(metadata.get("doc_index")),
            "global_chunk_id": self._stringify(metadata.get("global_chunk_id")),
        }

        payload = {k: v for k, v in payload.items() if v is not None}

        return text, payload

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> List[List[float]]:
        if not texts:
            return []

        try:
            embeddings = []

            for batch in _batched(list(texts), self.batch_size):
                response = self.azure_client.embeddings.create(
                    model=self.embedding_deployment,
                    input=batch,
                )

                batch_vectors = [item.embedding for item in response.data]

                if not batch_vectors:
                    raise VectorStoreError("Azure returned no embeddings")

                embeddings.extend(batch_vectors)

            return embeddings

        except Exception as exc:
            logger.exception("Azure embedding failed")
            raise VectorStoreError(
                f"Azure embedding failed: {str(exc)}"
            ) from exc

    def embed_query(self, query: str) -> List[float]:
        query = (query or "").strip()

        if not query:
            raise ValueError("query cannot be empty")

        try:
            response = self.azure_client.embeddings.create(
                model=self.embedding_deployment,
                input=[query],
            )

            if not response.data:
                raise VectorStoreError("Azure returned no query embedding")

            return response.data[0].embedding

        except Exception as exc:
            logger.exception("Azure query embedding failed")
            raise VectorStoreError(
                f"Azure query embedding failed: {str(exc)}"
            ) from exc

    def store_documents(
        self,
        documents: Sequence[Document],
    ) -> int:
        if not documents:
            return 0

        prepared = []

        for idx, doc in enumerate(documents):
            text, payload = self._prepare_payload(doc=doc, fallback_index=idx)
            prepared.append((
                text,
                payload,
                str(payload["source_file"]),
                int(payload["chunk_index"]),
            ))

        texts = [item[0] for item in prepared]
        vectors = self.embed_texts(texts)

        points = []

        for (_, payload, source_file, chunk_index), vector in zip(prepared, vectors):
            point_id = self._make_point_id(
                user_id=str(payload["user_id"]),
                session_id=str(payload["session_id"]),
                source_file=source_file,
                chunk_id=str(payload["chunk_id"]),
                chunk_index=chunk_index,
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        return len(points)

    def search_documents(
        self,
        query: str,
        user_id: str,
        session_id: str,
        top_k: int = 5,
    ) -> List[Document]:
        query = (query or "").strip()

        if not query:
            raise ValueError("query cannot be empty")

        if not user_id:
            raise ValueError("user_id required")

        if not session_id:
            raise ValueError("session_id required")

        try:
            query_vector = self.embed_query(query)

            tenant_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id),
                    ),
                    models.FieldCondition(
                        key="session_id",
                        match=models.MatchValue(value=session_id),
                    ),
                ]
            )

            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=tenant_filter,
                limit=top_k,
                with_payload=True,
            )

            results = []

            for hit in response.points:
                payload = dict(hit.payload or {})
                text = (payload.get("text") or "").strip()

                if not text:
                    continue

                payload["score"] = hit.score

                results.append(
                    Document(
                        page_content=text,
                        metadata=payload,
                    )
                )

            return results

        except Exception as exc:
            logger.exception("Vector search failed")
            raise VectorStoreError(
                f"Vector search failed: {str(exc)}"
            ) from exc

    def delete_session_documents(
        self,
        user_id: str,
        session_id: str,
    ) -> None:
        tenant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id",
                    match=models.MatchValue(value=user_id),
                ),
                models.FieldCondition(
                    key="session_id",
                    match=models.MatchValue(value=session_id),
                ),
            ]
        )

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=tenant_filter,
            wait=True,
        )

    def health_check(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "collection": self.collection_name,
            "embedding_model": self.embedding_deployment,
            "dimension": self.embedding_dimension,
        }

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass


class LazyNexusVectorStore:
    def __init__(self) -> None:
        self._store = None
        self._lock = threading.Lock()

    def _get_store(self):
        if self._store is None:
            with self._lock:
                if self._store is None:
                    self._store = NexusVectorStore()
        return self._store

    def store_documents(self, documents):
        return self._get_store().store_documents(documents)

    def search_documents(
        self,
        query,
        user_id,
        session_id,
        top_k=5,
    ):
        return self._get_store().search_documents(
            query=query,
            user_id=user_id,
            session_id=session_id,
            top_k=top_k,
        )

    def delete_session_documents(self, user_id, session_id):
        return self._get_store().delete_session_documents(
            user_id=user_id,
            session_id=session_id,
        )

    def health_check(self):
        return self._get_store().health_check()

    def close(self):
        if self._store is not None:
            self._store.close()


nexus_vector_store = LazyNexusVectorStore()