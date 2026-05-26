import json
import logging
import os
from typing import Dict, List, Optional

from openai import AzureOpenAI


logger = logging.getLogger(__name__)


class QueryRewriteError(Exception):
    """Raised when query rewriting fails."""


class NexusQueryRewriter:
    """
    Advanced RAG query rewriting.

    Responsibilities:
    - follow-up query rewriting
    - typo cleanup
    - abbreviation expansion
    - query normalization
    """

    def __init__(self) -> None:
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment = os.getenv("AZURE_OPENAI_TEXT_DEPLOYMENT")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION")

        if not all(
            [
                self.api_key,
                self.endpoint,
                self.deployment,
                self.api_version,
            ]
        ):
            raise ValueError(
                "Azure OpenAI environment variables are missing."
            )

        self.client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            api_version=self.api_version,
        )

    @staticmethod
    def _is_simple_query(query: str) -> bool:
        """
        Skip expensive rewrite for already clean queries.
        """
        word_count = len(query.split())

        if word_count >= 5:
            return False

        simple_keywords = [
            "summarize",
            "summary",
            "explain",
            "define",
            "what is",
            "show",
            "find",
            "list",
        ]

        query_lower = query.lower()

        return any(k in query_lower for k in simple_keywords)

    def rewrite_query(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        Rewrite user query into retrieval-friendly standalone query.
        """
        query = (query or "").strip()

        if not query:
            raise ValueError("query cannot be empty")

        if self._is_simple_query(query):
            return query

        history_text = ""

        if chat_history:
            history_lines = []

            for msg in chat_history[-6:]:
                role = msg.get("role", "user")
                content = msg.get("content", "")

                if content:
                    history_lines.append(
                        f"{role}: {content}"
                    )

            history_text = "\n".join(history_lines)

        system_prompt = """
You are an advanced retrieval query rewriting engine.

Your task:
Rewrite the user's query into a standalone optimized retrieval query.

Rules:
- Preserve original intent
- Fix spelling mistakes
- Expand abbreviations
- Resolve vague references using chat history
- DO NOT invent facts
- DO NOT answer the question
- Return ONLY the rewritten query
"""

        user_prompt = f"""
Chat History:
{history_text}

User Query:
{query}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                temperature=0,
                max_tokens=120,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
            )

            rewritten = (
                response.choices[0]
                .message
                .content
                .strip()
            )

            if not rewritten:
                return query

            logger.info(
                "Query rewritten | original=%s | rewritten=%s",
                query,
                rewritten,
            )

            return rewritten

        except Exception as exc:
            logger.exception("Query rewrite failed")
            raise QueryRewriteError(
                f"Query rewrite failed: {str(exc)}"
            ) from exc

    def expand_query_variants(
        self,
        rewritten_query: str,
    ) -> List[str]:
        """
        Generate alternative retrieval variants.

        Handles:
        - raw JSON
        - markdown wrapped JSON
        - malformed model output
        """
        rewritten_query = (rewritten_query or "").strip()

        if not rewritten_query:
            return []

        system_prompt = """
    Generate 3 retrieval-focused query variants.

    Rules:
    - preserve exact meaning
    - improve retrieval coverage
    - no hallucinations
    - return ONLY a valid JSON array of strings
    """

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                temperature=0,
                max_tokens=150,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": rewritten_query,
                    },
                ],
            )

            raw = response.choices[0].message.content

            if not raw:
                return [rewritten_query]

            raw = raw.strip()

            # Handle markdown wrapped JSON
            if raw.startswith("```"):
                raw = raw.replace("```json", "")
                raw = raw.replace("```", "")
                raw = raw.strip()

            variants = json.loads(raw)

            if not isinstance(variants, list):
                return [rewritten_query]

            clean_variants = []

            for item in variants:
                if isinstance(item, str):
                    item = item.strip()

                    if item and item not in clean_variants:
                        clean_variants.append(item)

            if rewritten_query not in clean_variants:
                clean_variants.insert(0, rewritten_query)

            # safety cap
            return clean_variants[:4]

        except json.JSONDecodeError:
            logger.exception("Variant JSON parsing failed")
            return [rewritten_query]

        except Exception:
            logger.exception("Variant expansion failed")
            return [rewritten_query]


nexus_query_rewriter = None

def get_query_rewriter() -> NexusQueryRewriter:
    global nexus_query_rewriter

    if nexus_query_rewriter is None:
        nexus_query_rewriter = NexusQueryRewriter()

    return nexus_query_rewriter