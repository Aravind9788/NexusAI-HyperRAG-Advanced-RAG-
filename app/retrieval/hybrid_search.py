import logging
import os
from typing import List

from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document

from retrieval.query_rewriter import get_query_rewriter
from retrieval.vector_store import nexus_vector_store
from retrieval.bm25_store import nexus_bm25_store


logger = logging.getLogger(__name__)


class HybridSearchError(Exception):
    """Raised when hybrid retrieval fails."""


class NexusHybridSearch:
    """
    Production advanced retrieval pipeline.

    Flow:
    user query
    -> query rewrite
    -> dense retrieval (filtered by user_id + session_id)
    -> BM25 retrieval (filtered by user_id + session_id)
    -> deduplicate
    -> flashrank rerank
    -> final top chunks
    """

    def __init__(self) -> None:
        self.candidate_pool = 12
        self.final_top_k = 6
        self.rewriter = get_query_rewriter()

        # Production-safe lightweight reranker
        self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

    def _dense_multi_query_search(
        self,
        queries: List[str],
        user_id: str,
        session_id: str,
    ) -> List[Document]:
        """
        Dense retrieval across query variants, strictly scoped to user+session.
        """
        all_results = []

        for query in queries:
            try:
                docs = nexus_vector_store.search_documents(
                    query=query,
                    user_id=user_id,
                    session_id=session_id,
                    top_k=self.candidate_pool,
                )

                for doc in docs:
                    metadata = dict(doc.metadata or {})
                    metadata["retrieval_query"] = query

                    all_results.append(
                        Document(
                            page_content=doc.page_content,
                            metadata=metadata,
                        )
                    )

            except Exception:
                logger.exception(
                    "Dense retrieval failed for query=%s",
                    query,
                )

        return all_results

    def _bm25_multi_query_search(
        self,
        queries: List[str],
        user_id: str,
        session_id: str,
    ) -> List[Document]:
        """
        BM25 lexical retrieval across query variants, strictly scoped to user+session.
        """
        all_results = []

        for query in queries:
            try:
                docs = nexus_bm25_store.search(
                    query=query,
                    user_id=user_id,
                    session_id=session_id,
                    top_k=self.candidate_pool,
                )

                for doc in docs:
                    metadata = dict(doc.metadata or {})
                    metadata["retrieval_query"] = query

                    all_results.append(
                        Document(
                            page_content=doc.page_content,
                            metadata=metadata,
                        )
                    )

            except Exception:
                logger.exception(
                    "BM25 retrieval failed for query=%s",
                    query,
                )

        return all_results

    def _merge_candidates(
        self,
        documents: List[Document],
    ) -> List[Document]:
        """
        Merge and deduplicate dense + BM25 candidates.
        """
        if not documents:
            return []

        best_docs = {}

        for doc in documents:
            metadata = doc.metadata or {}

            unique_key = (
                metadata.get("user_id"),
                metadata.get("session_id"),
                metadata.get("chunk_id"),
            )

            dense_score = metadata.get("score", 0)
            bm25_score = metadata.get("bm25_score", 0)
            combined_score = max(float(dense_score), float(bm25_score))

            existing = best_docs.get(unique_key)

            if existing is None:
                best_docs[unique_key] = doc
                continue

            existing_meta = existing.metadata or {}
            existing_combined = max(
                float(existing_meta.get("score", 0)),
                float(existing_meta.get("bm25_score", 0)),
            )

            if combined_score > existing_combined:
                best_docs[unique_key] = doc

        return list(best_docs.values())

    def _rerank(
        self,
        query: str,
        candidates: List[Document],
    ) -> List[Document]:
        """
        Local FlashRank reranking with safe fallback.
        """
        if not candidates:
            return []

        try:
            passages = [
                {"id": idx, "text": doc.page_content}
                for idx, doc in enumerate(candidates)
            ]

            rerank_request = RerankRequest(
                query=query,
                passages=passages,
            )

            reranked = self.ranker.rerank(rerank_request)

            ranked_docs = []
            MIN_RERANK_SCORE = float(
                os.getenv("MIN_RERANK_SCORE", "0.08")
            )

            for item in reranked:
                idx = item["id"]
                score = float(item["score"])

                logger.info("Rerank score=%s", score)

                original_doc = candidates[idx]
                metadata = dict(original_doc.metadata or {})
                metadata["rerank_score"] = score

                if score >= MIN_RERANK_SCORE:
                    ranked_docs.append(
                        Document(
                            page_content=original_doc.page_content,
                            metadata=metadata,
                        )
                    )

                if len(ranked_docs) >= self.final_top_k:
                    break

            # fallback if threshold rejects everything
            if not ranked_docs:
                logger.warning(
                    "No reranked docs passed threshold, falling back to top reranked docs"
                )

                for item in reranked[: self.final_top_k]:
                    idx = item["id"]
                    score = float(item["score"])

                    original_doc = candidates[idx]
                    metadata = dict(original_doc.metadata or {})
                    metadata["rerank_score"] = score

                    ranked_docs.append(
                        Document(
                            page_content=original_doc.page_content,
                            metadata=metadata,
                        )
                    )

            return ranked_docs

        except Exception as exc:
            logger.exception("FlashRank reranking failed")
            raise HybridSearchError(
                f"FlashRank reranking failed: {str(exc)}"
            ) from exc

    def retrieve(
        self,
        query: str,
        user_id: str,
        session_id: str,
    ) -> List[Document]:
        """
        Production-safe hybrid retrieval pipeline.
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

        try:
            rewritten_query = self.rewriter.rewrite_query(query=query)
            query_variants = [rewritten_query]

            logger.info(
                "Hybrid retrieval | user=%s | session=%s | query=%s",
                user_id,
                session_id,
                query,
            )

            dense_candidates = self._dense_multi_query_search(
                queries=query_variants,
                user_id=user_id,
                session_id=session_id,
            )

            bm25_candidates = self._bm25_multi_query_search(
                queries=query_variants,
                user_id=user_id,
                session_id=session_id,
            )

            all_candidates = dense_candidates + bm25_candidates
            merged = self._merge_candidates(all_candidates)

            if not merged:
                logger.warning(
                    "No retrieval candidates found | user=%s | session=%s | query=%s",
                    user_id,
                    session_id,
                    query,
                )
                return []

            ranked = self._rerank(
                query=query,
                candidates=merged,
            )

            if not ranked:
                logger.warning(
                    "No relevant documents after reranking | user=%s | session=%s | query=%s",
                    user_id,
                    session_id,
                    query,
                )
                return []

            return ranked

        except Exception as exc:
            logger.exception(
                "Hybrid retrieval failed | user=%s | session=%s",
                user_id,
                session_id,
            )
            raise HybridSearchError(
                f"Hybrid retrieval failed: {str(exc)}"
            ) from exc


nexus_hybrid_search = None


def get_hybrid_search() -> NexusHybridSearch:
    global nexus_hybrid_search

    if nexus_hybrid_search is None:
        nexus_hybrid_search = NexusHybridSearch()

    return nexus_hybrid_search