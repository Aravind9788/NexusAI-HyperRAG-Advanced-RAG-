import base64
import io
import logging
import os
from pathlib import Path
from typing import List, Optional


from PIL import Image
from langchain_core.documents import Document
from openai import AzureOpenAI
from dotenv import load_dotenv
load_dotenv()


logger = logging.getLogger(__name__)


class VisionProcessingError(Exception):
    """Raised when vision processing fails."""


class NexusVisionHandler:
    """
    Production document-vision semantic understanding module.

    Purpose:
    Supplement parser OCR/text extraction with visual semantic understanding.

    Handles:
    - diagrams
    - architecture flows
    - flowcharts
    - hierarchy charts
    - dashboards
    - UI screenshots
    - chart relationships

    Does NOT do generic object detection.
    """

    SUPPORTED_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tiff",
    }

    MAX_IMAGE_DIMENSION = 1600
    JPEG_QUALITY = 85

    def __init__(self) -> None:
        self.client = None
        self.deployment = os.getenv(
            "AZURE_OPENAI_TEXT_DEPLOYMENT"
        )

    def _get_client(self) -> AzureOpenAI:
        """
        Lazy Azure client initialization.
        """
        if self.client is not None:
            return self.client

        api_key = os.getenv(
            "AZURE_OPENAI_API_KEY"
        )
        endpoint = os.getenv(
            "AZURE_OPENAI_ENDPOINT"
        )
        api_version = os.getenv(
            "AZURE_OPENAI_API_VERSION"
        )

        if not all(
            [
                api_key,
                endpoint,
                api_version,
                self.deployment,
            ]
        ):
            raise VisionProcessingError(
                "Azure OpenAI environment variables missing."
            )

        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )

        return self.client

    def _validate_file(
        self,
        file_path: str,
    ) -> Path:
        """
        Validate visual file.
        """
        if not file_path:
            raise ValueError(
                "file_path cannot be empty"
            )

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        if not path.is_file():
            raise VisionProcessingError(
                f"Path is not a file: {file_path}"
            )

        if path.stat().st_size == 0:
            raise VisionProcessingError(
                f"File is empty: {file_path}"
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise VisionProcessingError(
                f"Unsupported vision file type: {extension}"
            )

        return path

    def _optimize_image(
        self,
        path: Path,
    ) -> str:
        """
        Resize/compress image before sending to GPT-4o.
        Returns base64 JPEG.
        """
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")

                width, height = image.size

                if (
                    width > self.MAX_IMAGE_DIMENSION
                    or height > self.MAX_IMAGE_DIMENSION
                ):
                    image.thumbnail(
                        (
                            self.MAX_IMAGE_DIMENSION,
                            self.MAX_IMAGE_DIMENSION,
                        )
                    )

                buffer = io.BytesIO()

                image.save(
                    buffer,
                    format="JPEG",
                    quality=self.JPEG_QUALITY,
                    optimize=True,
                )

                encoded = base64.b64encode(
                    buffer.getvalue()
                ).decode("utf-8")

                return encoded

        except Exception as exc:
            logger.exception(
                "Image optimization failed"
            )
            raise VisionProcessingError(
                f"Image optimization failed: {str(exc)}"
            ) from exc

    def _build_prompt(self) -> str:
        """
        Strict document-visual semantic prompt.
        """
        return """
You are a document visual analysis engine.

Analyze this document image and extract ONLY meaningful semantic information.

Focus on:
- architecture diagrams
- component relationships
- directional flows
- dependency connections
- flowcharts
- hierarchy structures
- dashboard/chart trends
- UI screen structure
- interactions between visible elements

Rules:
1. Ignore generic object descriptions unless essential.
2. Do NOT describe colors/background unless relevant.
3. Focus on semantic meaning, relationships, structure.
4. If this is purely decorative or irrelevant, reply EXACTLY:
NO_MEANINGFUL_VISUAL_CONTEXT
5. Return concise structured markdown.
"""

    def analyze_visual_document(
        self,
        file_path: str,
        source_file: Optional[str] = None,
    ) -> List[Document]:
        """
        Analyze visual document using GPT-4o vision.

        Returns LangChain Documents.
        """
        path = self._validate_file(
            file_path
        )

        source_name = source_file or path.name

        try:
            encoded_image = self._optimize_image(
                path
            )

            client = self._get_client()

            response = client.chat.completions.create(
                model=self.deployment,
                temperature=0,
                max_tokens=1200,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": self._build_prompt(),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        "data:image/jpeg;base64,"
                                        f"{encoded_image}"
                                    )
                                },
                            },
                        ],
                    }
                ],
            )

            content = (
                response.choices[0]
                .message.content
            )

            if not content:
                logger.warning(
                    "Vision model returned empty response"
                )
                return []

            if content.startswith("```"):
                content = content.replace("```markdown", "")
                content = content.replace("```", "")
                content = content.strip()

            if (
                content
                == "NO_MEANINGFUL_VISUAL_CONTEXT"
            ):
                logger.info(
                    "No meaningful visual context found"
                )
                return []

            return [
                Document(
                    page_content=content,
                    metadata={
                        "source_file": source_name,
                        "page_number": 1,
                        "source_type": "vision",
                        "content_type": "visual_semantic",
                    },
                )
            ]

        except VisionProcessingError:
            raise

        except Exception as exc:
            logger.exception(
                "Vision analysis failed"
            )
            raise VisionProcessingError(
                f"Vision analysis failed: {str(exc)}"
            ) from exc


nexus_vision_handler = NexusVisionHandler()