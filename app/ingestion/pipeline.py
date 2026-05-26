import logging
from pathlib import Path
from typing import Dict, List, Optional

from vision.vision_handler import nexus_vision_handler
from langchain_core.documents import Document

from ingestion.chunker import ChunkingError, MarkdownChunker, nexus_chunker
from ingestion.parser import DocumentParseError, NexusParser, nexus_parser
from retrieval.bm25_store import nexus_bm25_store
from retrieval.vector_store import nexus_vector_store

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Raised when the full ingestion pipeline fails."""


class IngestionPipeline:
    """
    Full ingestion pipeline:
    file -> parse -> chunk -> metadata enrichment -> store
    """

    def __init__(
        self,
        parser: Optional[NexusParser] = None,
        chunker: Optional[MarkdownChunker] = None,
    ) -> None:
        self.parser = parser or nexus_parser
        self.chunker = chunker or nexus_chunker

    def _validate_upload(self, file_path: str) -> Path:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Upload not found: {file_path}")
        if not path.is_file():
            raise IngestionError(f"Upload path is not a file: {file_path}")
        return path

    def _is_vision_file(self, file_path: str) -> bool:
        """
        Check whether uploaded file should use vision pipeline.
        """
        extension = Path(file_path).suffix.lower()
        return extension in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    def _attach_global_metadata(
        self,
        chunks: List[Document],
        user_id: str,
        session_id: str,
        source_file: str,
    ) -> List[Document]:
        """
        Attach tenant-aware metadata to every chunk.

        Multi-tenant isolation requires BOTH:
        - user_id
        - session_id
        """
        if not user_id or not user_id.strip():
            raise IngestionError("user_id is required")

        if not session_id or not session_id.strip():
            raise IngestionError("session_id is required")

        enriched: List[Document] = []

        for idx, chunk in enumerate(chunks):
            metadata = dict(chunk.metadata or {})
            metadata.update({
                "user_id": user_id.strip(),
                "session_id": session_id.strip(),
                "source_file": source_file,
                "global_chunk_id": idx,
            })

            enriched.append(
                Document(
                    page_content=chunk.page_content,
                    metadata=metadata,
                )
            )

        return enriched

    async def process_file(
        self,
        file_path: str,
        user_id: str,
        session_id: str,
        original_filename: Optional[str] = None,
    ) -> Dict[str, object]:
        """
        Parse + chunk + enrich metadata + store in vector and BM25 indexes.

        Returns:
        {
            chunks,
            source_file,
            parsed_blocks,
            chunk_count,
            dense_inserted,
            bm25_inserted,
        }
        """
        path = self._validate_upload(file_path)

        if not user_id or not user_id.strip():
            raise IngestionError("user_id is required")

        if not session_id or not session_id.strip():
            raise IngestionError("session_id is required")

        actual_filename = original_filename or path.name

        try:
            logger.info(
                "Starting ingestion pipeline | user=%s | session=%s | file=%s",
                user_id,
                session_id,
                actual_filename,
            )

            # -------------------------------
            # Vision ingestion path
            # -------------------------------
            if self._is_vision_file(str(path)):
                logger.info(
                    "Vision ingestion triggered | file=%s", actual_filename
                )

                vision_docs = nexus_vision_handler.analyze_visual_document(
                    file_path=str(path),
                    source_file=actual_filename,
                )

                if not vision_docs:
                    raise IngestionError(
                        f"No meaningful visual content produced for file: {actual_filename}"
                    )

                final_chunks = self._attach_global_metadata(
                    chunks=vision_docs,
                    user_id=user_id,
                    session_id=session_id,
                    source_file=actual_filename,
                )

                parsed_count = len(vision_docs)

            # -------------------------------
            # Normal document ingestion path
            # -------------------------------
            else:
                parsed_docs = await self.parser.parse_document(str(path))

                if not parsed_docs:
                    raise IngestionError(
                        f"No parsed content produced for file: {actual_filename}"
                    )

                chunked_docs = self.chunker.chunk_documents(parsed_docs)

                if not chunked_docs:
                    raise IngestionError(
                        f"No chunks produced for file: {actual_filename}"
                    )

                final_chunks = self._attach_global_metadata(
                    chunks=chunked_docs,
                    user_id=user_id,
                    session_id=session_id,
                    source_file=actual_filename,
                )

                parsed_count = len(parsed_docs)

            # Dense vector storage
            dense_inserted = nexus_vector_store.store_documents(final_chunks)

            # Lexical BM25 indexing
            bm25_inserted = nexus_bm25_store.index_documents(final_chunks)

            if dense_inserted <= 0:
                raise IngestionError("Dense vector storage failed")

            if bm25_inserted <= 0:
                raise IngestionError("BM25 indexing failed")

            logger.info(
                "Ingestion complete | user=%s | session=%s | parsed=%d | chunks=%d | dense=%d | bm25=%d",
                user_id,
                session_id,
                parsed_count,
                len(final_chunks),
                dense_inserted,
                bm25_inserted,
            )

            return {
                "chunks": final_chunks,
                "source_file": path.name,
                "parsed_blocks": parsed_count,
                "chunk_count": len(final_chunks),
                "dense_inserted": dense_inserted,
                "bm25_inserted": bm25_inserted,
            }

        except (DocumentParseError, ChunkingError) as exc:
            logger.exception("Ingestion pipeline failed")
            raise IngestionError(str(exc)) from exc

        except Exception as exc:
            logger.exception("Unexpected ingestion failure")
            raise IngestionError(
                f"Unexpected ingestion failure for {path.name}: {str(exc)}"
            ) from exc


nexus_pipeline = IngestionPipeline()