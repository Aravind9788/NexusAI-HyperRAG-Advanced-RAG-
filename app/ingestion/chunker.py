import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document


logger = logging.getLogger(__name__)


@dataclass
class ChunkConfig:
    max_chunk_size: int = 1200
    chunk_overlap: int = 200
    min_chunk_size: int = 120


class ChunkingError(Exception):
    """Raised when chunking fails."""


class MarkdownChunker:
    """
    Production markdown-aware semantic chunker.

    Strategy:
    1. split by markdown headings
    2. preserve semantic sections
    3. recursively split oversized sections
    4. preserve metadata
    """

    HEADING_PATTERN = re.compile(
        r"^(#{1,6})\s+(.+)$",
        re.MULTILINE,
    )

    def __init__(
        self,
        config: Optional[ChunkConfig] = None,
    ) -> None:
        self.config = config or ChunkConfig()

        if self.config.chunk_overlap >= self.config.max_chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than max_chunk_size"
            )

    def _normalize_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _split_markdown_sections(
        self,
        text: str,
    ) -> List[tuple]:
        """
        Split markdown by headings.

        Returns:
        [
            (section_title, section_content)
        ]
        """
        matches = list(
            self.HEADING_PATTERN.finditer(text)
        )

        if not matches:
            return [("untitled", text)]

        sections = []

        for idx, match in enumerate(matches):
            title = match.group(2).strip()
            start = match.start()

            if idx + 1 < len(matches):
                end = matches[idx + 1].start()
            else:
                end = len(text)

            content = text[start:end].strip()

            if content:
                sections.append((title, content))

        return sections
    
    def _split_concepts(
        self,
        text: str,
    ) -> List[str]:
        """
        Split large semantic sections into concept-level chunks.

        Example:
        Stack
        Queue
        Linked List
        """
        concept_patterns = [
            r"^\([ivxIVX]+\)\s+.+$",                 
            r"^\([a-zA-Z]\)\s+.+$",                  
            r"^\d+\)\s+.+$",                         
            r"^\d+\.\d+\s+.+$",                      
            r"^(Array|Stack|Queue|Linked List|Tree|Graph)\b",
            r"^[A-Z][A-Za-z\s]{3,50}$",
        ]

        combined = re.compile(
            "|".join(concept_patterns),
            re.MULTILINE,
        )

        matches = list(
            combined.finditer(text)
        )

        if len(matches) <= 1:
            return [text]

        chunks = []

        for idx, match in enumerate(matches):
            start = match.start()

            if idx + 1 < len(matches):
                end = matches[idx + 1].start()
            else:
                end = len(text)

            piece = text[start:end].strip()

            if piece:
                chunks.append(piece)

        return chunks

    def _recursive_split(
        self,
        text: str,
    ) -> List[str]:
        """
        Split oversized sections intelligently.
        """
        if len(text) <= self.config.max_chunk_size:
            return [text]

        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n", text)
            if p.strip()
        ]

        chunks = []
        current = ""

        for para in paragraphs:
            candidate = (
                para
                if not current
                else f"{current}\n\n{para}"
            )

            if len(candidate) <= self.config.max_chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current)

            current = para

        if current:
            chunks.append(current)

        final_chunks = []

        for chunk in chunks:
            if len(chunk) <= self.config.max_chunk_size:
                final_chunks.append(chunk)
                continue

            start = 0

            while start < len(chunk):
                end = start + self.config.max_chunk_size
                piece = chunk[start:end].strip()

                if piece:
                    final_chunks.append(piece)

                if end >= len(chunk):
                    break

                start = max(
                    0,
                    end - self.config.chunk_overlap,
                )

        return final_chunks

    def chunk_documents(
        self,
        documents: List[Document],
    ) -> List[Document]:
        """
        Production semantic chunking pipeline.

        Flow:
        markdown sections
        -> concept splitting
        -> recursive size splitting
        -> metadata preservation
        """
        if not documents:
            return []

        chunked_documents = []

        for doc_idx, doc in enumerate(documents):
            try:
                text = self._normalize_text(
                    doc.page_content
                )

                if not text:
                    continue

                sections = self._split_markdown_sections(
                    text
                )

                source_metadata = dict(
                    doc.metadata or {}
                )

                chunk_counter = 0

                for section_title, content in sections:
                    # NEW: split semantic concepts inside same heading
                    concept_chunks = self._split_concepts(
                        content
                    )

                    for concept in concept_chunks:
                        sub_chunks = self._recursive_split(
                            concept
                        )

                        for chunk_text in sub_chunks:
                            if (
                                len(chunk_text)
                                < self.config.min_chunk_size
                            ):
                                continue

                            content_type = (
                                "table"
                                if "|" in chunk_text
                                else "text"
                            )

                            metadata = {
                                **source_metadata,
                                "chunk_id": f"{doc_idx}_{chunk_counter}",
                                "chunk_index": chunk_counter,
                                "section_title": section_title,
                                "content_type": content_type,
                            }

                            chunked_documents.append(
                                Document(
                                    page_content=chunk_text,
                                    metadata=metadata,
                                )
                            )

                            chunk_counter += 1

            except Exception as exc:
                logger.exception(
                    "Chunking failed for doc %s",
                    doc_idx,
                )

                raise ChunkingError(
                    f"Chunking failed: {str(exc)}"
                ) from exc

        if not chunked_documents:
            raise ChunkingError(
                "No valid chunks produced."
            )

        logger.info(
            "Chunking complete | input_docs=%d | output_chunks=%d",
            len(documents),
            len(chunked_documents),
        )

        return chunked_documents


nexus_chunker = MarkdownChunker()