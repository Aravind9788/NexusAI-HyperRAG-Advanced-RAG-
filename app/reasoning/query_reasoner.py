import logging
import re
from typing import Dict, List, Optional

from reasoning.intent_classifier import QueryIntent


logger = logging.getLogger(__name__)


class QueryReasonerError(Exception):
    """Query reasoner exception."""


class NexusQueryReasoner:
    """
    Production semantic query reasoner.

    Responsibilities:
    - resolve conversational ambiguity
    - preserve strict document grounding
    - generate retrieval-friendly rewritten queries
    """

    def __init__(self) -> None:
        self.stop_words = {
            "what",
            "is",
            "the",
            "a",
            "an",
            "about",
            "define",
            "explain",
            "difference",
            "between",
            "compare",
            "both",
            "them",
            "list",
            "all",
            "show",
            "give",
            "find",
            "this",
            "that",
        }

    def _extract_entities(
        self,
        text: str,
    ) -> List[str]:
        """
        Lightweight deterministic entity extraction.
        """
        if not text:
            return []

        words = re.findall(
            r"\b[a-zA-Z][a-zA-Z0-9_-]*\b",
            text.lower(),
        )

        entities = []

        for word in words:
            if word in self.stop_words:
                continue

            if len(word) < 3:
                continue

            entities.append(word)

        seen = set()
        unique = []

        for entity in entities:
            if entity not in seen:
                seen.add(entity)
                unique.append(entity)

        return unique[:5]

    def _collect_recent_entities(
        self,
        recent_user_states: Optional[List[Dict]],
    ) -> List[str]:
        """
        Collect semantic entities from recent user states.
        """
        if not recent_user_states:
            return []

        collected = []

        for state in recent_user_states:
            entities = (
                state.get("topic_entities", [])
                or []
            )

            for entity in entities:
                if entity not in collected:
                    collected.append(entity)

        return collected[:5]

    def _resolve_follow_up(
        self,
        query: str,
        recent_user_states: Optional[List[Dict]],
    ) -> Dict:
        """
        Resolve conversational follow-up queries.
        """
        query_lower = query.lower()

        recent_entities = self._collect_recent_entities(
            recent_user_states
        )

        # what about queue?
        if "what about" in query_lower:
            new_entities = self._extract_entities(
                query
            )

            if new_entities:
                return {
                    "resolved_query": (
                        f"what is {new_entities[0]}"
                    ),
                    "topic_entities": new_entities,
                }

        # compare both / compare them
        if (
            "compare both" in query_lower
            or "compare them" in query_lower
        ):
            if len(recent_entities) >= 2:
                return {
                    "resolved_query": (
                        f"compare "
                        f"{recent_entities[0]} "
                        f"and "
                        f"{recent_entities[1]}"
                    ),
                    "topic_entities": recent_entities[:2],
                }

        # explain that
        if "explain that" in query_lower:
            if recent_entities:
                return {
                    "resolved_query": (
                        f"explain "
                        f"{recent_entities[-1]}"
                    ),
                    "topic_entities": recent_entities,
                }

        # fallback
        fallback_entities = self._extract_entities(
            query
        )

        return {
            "resolved_query": query,
            "topic_entities": fallback_entities,
        }

    def reason(
        self,
        query: str,
        intent: QueryIntent,
        recent_user_states: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Semantic reasoning.

        Returns:
        {
            "resolved_query": str,
            "topic_entities": List[str]
        }
        """
        query = (query or "").strip()

        if not query:
            raise ValueError(
                "query cannot be empty"
            )

        try:
            if intent == QueryIntent.FOLLOW_UP:
                result = self._resolve_follow_up(
                    query=query,
                    recent_user_states=recent_user_states,
                )

                logger.info(
                    "Follow-up resolved | original=%s | resolved=%s",
                    query,
                    result["resolved_query"],
                )

                return result

            entities = self._extract_entities(
                query
            )

            return {
                "resolved_query": query,
                "topic_entities": entities,
            }

        except Exception as exc:
            logger.exception(
                "Query reasoning failed"
            )

            raise QueryReasonerError(
                f"Query reasoning failed: {str(exc)}"
            ) from exc


nexus_query_reasoner = NexusQueryReasoner()