import re
from enum import Enum


class QueryIntent(str, Enum):
    DOCUMENT_QA = "document_qa"
    DOCUMENT_SUMMARY = "document_summary"
    DOCUMENT_COMPARE = "document_compare"
    DOCUMENT_EXTRACT = "document_extract"
    FOLLOW_UP = "follow_up"
    ANSWER_TRANSFORM = "answer_transform"
    OUT_OF_SCOPE = "out_of_scope"


class NexusIntentClassifier:
    """
    Deterministic document-grounded intent classifier.
    """

    SUMMARY_PATTERNS = [
        r"\bsummarize\b",
        r"\bsummary\b",
        r"\bsummarise\b",
        r"\bbrief\b",
        r"\boverview\b",
    ]

    COMPARE_PATTERNS = [
        r"\bcompare\b",
        r"\bdifference\b",
        r"\bdifferences\b",
        r"\bvs\b",
        r"\bversus\b",
        r"\bcontrast\b",
    ]

    EXTRACT_PATTERNS = [
        r"\blist\b",
        r"\bextract\b",
        r"\bshow\b",
        r"\bgive all\b",
        r"\bfind all\b",
        r"\bwhat are the\b",
    ]

    FOLLOW_UP_PATTERNS = [
        r"\bwhat about\b",
        r"\bcompare both\b",
        r"\bcompare them\b",
        r"\bthat one\b",
        r"\bthis one\b",
        r"\bexplain that\b",
        r"\bcontinue\b",
        r"\bmore details\b",
    ]

    ANSWER_TRANSFORM_PATTERNS = [
        r"\bmake it shorter\b",
        r"\bshorter\b",
        r"\bsimplify\b",
        r"\brephrase\b",
        r"\bmake concise\b",
        r"\bbrief version\b",
        r"\bshort version\b",
        r"\bmake it simple\b",
    ]

    # Only block clearly non-document conversational queries.
    # Do NOT block content-domain keywords (news, quantum, bitcoin, etc.)
    # because users may upload documents about those very topics.
    OUT_OF_SCOPE_PATTERNS = [
        r"^(hi|hello|hey|howdy|greetings)[\s!?.]*$",
        r"\bwhat(?:'s| is) the weather\b",
        r"\btell me a joke\b",
        r"\bwrite me a poem\b",
        r"\bplay (?:music|a song)\b",
        r"\bset (?:a )?(?:timer|alarm|reminder)\b",
        r"\bopen (?:youtube|spotify|netflix)\b",
    ]

    def _matches(
        self,
        query: str,
        patterns,
    ) -> bool:
        for pattern in patterns:
            if re.search(
                pattern,
                query,
                flags=re.IGNORECASE,
            ):
                return True

        return False

    def classify(
        self,
        query: str,
        has_history: bool = False,
    ) -> QueryIntent:
        """
        Classify document chat intent.
        """
        query = (query or "").strip()

        if not query:
            raise ValueError(
                "query cannot be empty"
            )

        if self._matches(
            query,
            self.OUT_OF_SCOPE_PATTERNS,
        ):
            return QueryIntent.OUT_OF_SCOPE

        if (
            has_history
            and self._matches(
                query,
                self.ANSWER_TRANSFORM_PATTERNS,
            )
        ):
            return QueryIntent.ANSWER_TRANSFORM

        if (
            has_history
            and self._matches(
                query,
                self.FOLLOW_UP_PATTERNS,
            )
        ):
            return QueryIntent.FOLLOW_UP

        if self._matches(
            query,
            self.SUMMARY_PATTERNS,
        ):
            return QueryIntent.DOCUMENT_SUMMARY

        if self._matches(
            query,
            self.COMPARE_PATTERNS,
        ):
            return QueryIntent.DOCUMENT_COMPARE

        if self._matches(
            query,
            self.EXTRACT_PATTERNS,
        ):
            return QueryIntent.DOCUMENT_EXTRACT

        return QueryIntent.DOCUMENT_QA


nexus_intent_classifier = (
    NexusIntentClassifier()
)