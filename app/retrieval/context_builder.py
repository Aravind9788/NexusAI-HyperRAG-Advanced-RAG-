import logging
from typing import Dict, List, Optional

from langchain_core.documents import Document


logger = logging.getLogger(__name__)


class ContextBuilderError(Exception):
    """Context builder exception."""


class NexusContextBuilder:
    """
    Production context builder.

    Responsibilities:
    - deduplicate retrieval docs
    - sort by rerank score
    - token/size budget control
    - structured context formatting
    """

    def __init__(
        self,
        max_chars: int = 12000,
    ) -> None:
        self.max_chars = max_chars

    def _deduplicate(
        self,
        documents: List[Document],
    ) -> List[Document]:
        """
        Remove duplicate chunk content.
        """
        seen = set()
        unique_docs = []

        for doc in documents:
            text = (
                doc.page_content or ""
            ).strip()

            if not text:
                continue

            fingerprint = text[:500]

            if fingerprint in seen:
                continue

            seen.add(fingerprint)
            unique_docs.append(doc)

        return unique_docs

    def _sort_by_relevance(
        self,
        documents: List[Document],
    ) -> List[Document]:
        """
        Highest rerank first.
        """
        return sorted(
            documents,
            key=lambda d: float(
                (
                    d.metadata or {}
                ).get(
                    "rerank_score",
                    0,
                )
            ),
            reverse=True,
        )

    def build_context(
        self,
        documents: List[Document],
    ) -> Optional[Dict]:
        """
        Build grounded LLM context.
        """
        if not documents:
            return None

        try:
            docs = self._deduplicate(
                documents
            )

            docs = self._sort_by_relevance(
                docs
            )

            context_parts = []
            sources = []
            total_chars = 0

            for idx, doc in enumerate(
                docs,
                start=1,
            ):
                metadata = doc.metadata or {}

                source_file = metadata.get(
                    "source_file",
                    "unknown",
                )

                page_number = metadata.get(
                    "page_number",
                    "unknown",
                )

                chunk_id = metadata.get(
                    "chunk_id",
                    "unknown",
                )

                content = (
                    doc.page_content or ""
                ).strip()

                if not content:
                    continue

                block = f"""
[Source {idx}]
File: {source_file}
Page: {page_number}
Chunk: {chunk_id}

Content:
{content}
"""

                if (
                    total_chars + len(block)
                    > self.max_chars
                ):
                    break

                context_parts.append(
                    block.strip()
                )

                sources.append(
                    {
                        "source_file": source_file,
                        "page_number": page_number,
                        "chunk_id": chunk_id,
                    }
                )

                total_chars += len(block)

            if not context_parts:
                return None

            return {
                "context_text": "\n\n".join(
                    context_parts
                ),
                "sources": sources,
                "document_count": len(
                    context_parts
                ),
                "total_chars": total_chars,
            }

        except Exception as exc:
            logger.exception(
                "Context building failed"
            )

            raise ContextBuilderError(
                f"Context building failed: {str(exc)}"
            ) from exc


nexus_context_builder = NexusContextBuilder()