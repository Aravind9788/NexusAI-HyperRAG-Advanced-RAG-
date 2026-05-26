import asyncio
import logging
import os
from pathlib import Path
from typing import List, Optional
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from llama_cloud import LlamaCloud


load_dotenv()

logger = logging.getLogger(__name__)


class DocumentParseError(Exception):
    """Raised when document parsing fails."""


class NexusParser:
    """
    Production parser wrapper around LlamaCloud parsing API.

    Responsibilities:
    - Validate input file
    - Upload file to LlamaCloud
    - Parse into markdown pages
    - Return LangChain Documents with metadata
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("LLAMA_CLOUD_API_KEY")
        if not self.api_key:
            raise ValueError(
                "LLAMA_CLOUD_API_KEY environment variable is missing."
            )

        self.client = LlamaCloud(api_key=self.api_key)

    def _validate_file(self, file_path: str) -> Path:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not path.is_file():
            raise DocumentParseError(f"Path is not a file: {file_path}")

        if path.stat().st_size == 0:
            raise DocumentParseError(f"File is empty: {file_path}")

        return path

    def _parse_sync(self, path: Path) -> List[Document]:
        """
        Synchronous parsing logic using LlamaCloud client.
        """
        try:
            logger.info("Uploading file to LlamaCloud: %s", path.name)

            uploaded_file = self.client.files.create(
                file=str(path),
                purpose="parse",
            )

            result = self.client.parsing.parse(
                file_id=uploaded_file.id,
                tier="agentic",
                version="latest",
                expand=["markdown"],
            )

            pages = getattr(getattr(result, "markdown", None), "pages", None)
            if not pages:
                raise DocumentParseError(
                    f"No markdown pages returned by LlamaCloud for file: {path.name}"
                )

            documents: List[Document] = []
            for idx, page in enumerate(pages):
                content = (getattr(page, "markdown", "") or "").strip()
                if not content:
                    continue

                metadata = {
                    "source_file": path.name,
                    "source_path": str(path),
                    "page_number": idx + 1,
                    "llama_file_id": uploaded_file.id,
                }

                documents.append(Document(page_content=content, metadata=metadata))

            if not documents:
                raise DocumentParseError(
                    f"LlamaCloud returned only empty markdown for file: {path.name}"
                )

            logger.info(
                "Parsed %d markdown pages from %s",
                len(documents),
                path.name,
            )
            return documents

        except Exception as exc:
            logger.exception("Failed to parse file %s", path.name)
            raise DocumentParseError(f"Failed to parse {path.name}: {str(exc)}") from exc

    async def parse_document(self, file_path: str) -> List[Document]:
        """
        Async wrapper so the ingestion pipeline can stay async.
        """
        path = self._validate_file(file_path)
        return await asyncio.to_thread(self._parse_sync, path)


nexus_parser = NexusParser()