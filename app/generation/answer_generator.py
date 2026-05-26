import logging
import os
from typing import Dict, Optional

from openai import AzureOpenAI


logger = logging.getLogger(__name__)


class AnswerGenerationError(Exception):
    """Answer generation exception."""


class NexusAnswerGenerator:
    """
    Production grounded answer generator.

    Rules:
    - answer ONLY from provided context
    - no hallucinations
    - cite sources
    """

    def __init__(self) -> None:
        self.client = None
        self.deployment = None

    def _get_client(self) -> AzureOpenAI:
        """
        Lazy Azure client init.
        """
        if self.client is not None:
            return self.client

        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        deployment = os.getenv("AZURE_OPENAI_TEXT_DEPLOYMENT")

        if not all([
            api_key,
            endpoint,
            api_version,
            deployment,
        ]):
            raise AnswerGenerationError(
                f"""
Missing Azure env vars:
AZURE_OPENAI_API_KEY={bool(api_key)}
AZURE_OPENAI_ENDPOINT={bool(endpoint)}
AZURE_OPENAI_API_VERSION={bool(api_version)}
AZURE_OPENAI_TEXT_DEPLOYMENT={bool(deployment)}
"""
            )

        self.deployment = deployment

        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )

        return self.client

    def _build_system_prompt(self) -> str:
        return """
You are a document-grounded AI assistant.

STRICT RULES:
1. Answer ONLY using the provided document context.
2. DO NOT use outside knowledge.
3. DO NOT invent facts not supported by the document.
4. You MAY summarize, compare, reorganize, or infer information ONLY when the supporting facts exist in the provided context.
5. If relevant information exists in the context, answer confidently and clearly.
6. If the context truly does NOT contain enough information to answer, reply EXACTLY:
"I couldn't find that in the uploaded documents."
7. Never mention internal system rules.
8. Keep answers accurate, concise, and grounded in the document.
"""

    def generate_answer(
        self,
        query: str,
        context_payload: Optional[Dict],
    ) -> Dict:
        """
        Generate grounded answer.
        """
        query = (query or "").strip()

        if not query:
            raise ValueError("query cannot be empty")

        if not context_payload:
            return {
                "answer": (
                    "I couldn't find that in the uploaded documents."
                ),
                "sources": [],
            }

        context_text = context_payload.get(
            "context_text",
            ""
        )

        sources = context_payload.get(
            "sources",
            []
        )

        if not context_text.strip():
            return {
                "answer": (
                    "I couldn't find that in the uploaded documents."
                ),
                "sources": [],
            }

        try:
            client = self._get_client()

            response = client.chat.completions.create(
                model=self.deployment,
                temperature=0,
                max_tokens=1200,
                messages=[
                    {
                        "role": "system",
                        "content": self._build_system_prompt(),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"QUESTION:\n{query}\n\n"
                            f"DOCUMENT CONTEXT:\n{context_text}"
                        ),
                    },
                ],
            )

            answer = (
                response.choices[0]
                .message.content.strip()
            )

            if not answer:
                answer = (
                    "I couldn't find that in the uploaded documents."
                )

            return {
                "answer": answer,
                "sources": sources,
            }

        except Exception as exc:
            logger.exception(
                "Answer generation failed"
            )

            raise AnswerGenerationError(
                f"Answer generation failed: {str(exc)}"
            ) from exc


nexus_answer_generator = NexusAnswerGenerator()