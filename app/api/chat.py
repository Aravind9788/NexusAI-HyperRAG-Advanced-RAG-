import logging

from fastapi import APIRouter, HTTPException
from reasoning.math_handler import nexus_math_handler
from generation.answer_generator import nexus_answer_generator
from memory.memory_store import nexus_memory_store
from reasoning.intent_classifier import QueryIntent, nexus_intent_classifier
from reasoning.query_reasoner import nexus_query_reasoner
from retrieval.context_builder import nexus_context_builder
from retrieval.hybrid_search import get_hybrid_search
from schemas.chat import ChatRequest, ChatResponse
from sessions.session_store import nexus_session_store

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)

OUT_OF_SCOPE_RESPONSE = (
    "I couldn't find that in the uploaded documents."
)

NO_RELEVANT_RESPONSE = (
    "I couldn't find relevant information in the uploaded documents."
)


def _transform_previous_answer(
    previous_answer: str,
    user_query: str,
) -> str:
    """
    Transform previous grounded answer
    without introducing new knowledge.
    """
    query_lower = user_query.lower()

    if "shorter" in query_lower:
        transform_query = "Make this answer shorter without adding new information."
    elif "simplify" in query_lower:
        transform_query = "Simplify this answer without adding new information."
    elif "rephrase" in query_lower:
        transform_query = "Rephrase this answer without adding new information."
    else:
        transform_query = "Transform this answer without adding new information."

    payload = nexus_answer_generator.generate_answer(
        query=transform_query,
        context_payload={
            "context_text": previous_answer,
            "sources": [],
            "document_count": 1,
            "total_chars": len(previous_answer),
        },
    )

    return payload["answer"]


@router.post(
    "",
    response_model=ChatResponse,
)
async def chat(request: ChatRequest):
    """
    Production document-grounded chat API.

    Flow:
    1. Validate request fields
    2. Validate session ownership
    3. Classify query intent
    4. Semantic reasoning (follow-up resolution)
    5. Hybrid retrieval (user_id + session_id scoped)
    6. Context build
    7. Math handler
    8. Answer generation
    9. Persist to Redis memory
    10. Touch session updated_at
    """
    query = (request.query or "").strip()
    user_id = (request.user_id or "").strip()
    session_id = (request.session_id or "").strip()

    if not query:
        raise HTTPException(status_code=400, detail="query required.")

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id required.")

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id required.")

    # Validate session ownership
    session = nexus_session_store.get_session_for_user(
        session_id=session_id,
        user_id=user_id,
    )
    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or does not belong to this user.",
        )

    try:
        history = nexus_memory_store.get_history(
            user_id=user_id,
            session_id=session_id,
        )

        recent_user_states = nexus_memory_store.get_recent_user_states(
            user_id=user_id,
            session_id=session_id,
            limit=3,
        )

        intent = nexus_intent_classifier.classify(
            query=query,
            has_history=bool(history),
        )

        logger.info(
            "Chat intent | user=%s | session=%s | intent=%s",
            user_id,
            session_id,
            intent.value,
        )

        # ── Strict out-of-scope block ──────────────────────────────
        if intent == QueryIntent.OUT_OF_SCOPE:
            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="user",
                content=query,
                intent=intent.value,
                resolved_query=query,
                topic_entities=[],
            )
            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                content=OUT_OF_SCOPE_RESPONSE,
            )
            nexus_session_store.touch_session(session_id)
            return ChatResponse(answer=OUT_OF_SCOPE_RESPONSE, sources=[])

        # ── Answer transform path ──────────────────────────────────
        if intent == QueryIntent.ANSWER_TRANSFORM:
            previous_answer = nexus_memory_store.get_last_assistant_message(
                user_id=user_id,
                session_id=session_id,
            )

            if not previous_answer:
                raise HTTPException(
                    status_code=400,
                    detail="No previous assistant response available.",
                )

            transformed_answer = _transform_previous_answer(
                previous_answer=previous_answer,
                user_query=query,
            )

            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="user",
                content=query,
                intent=intent.value,
                resolved_query=query,
                topic_entities=[],
            )
            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                content=transformed_answer,
            )
            nexus_session_store.touch_session(session_id)
            return ChatResponse(answer=transformed_answer, sources=[])

        # ── Semantic reasoning ─────────────────────────────────────
        reasoning_result = nexus_query_reasoner.reason(
            query=query,
            intent=intent,
            recent_user_states=recent_user_states,
        )

        resolved_query = reasoning_result["resolved_query"]
        topic_entities = reasoning_result["topic_entities"]

        logger.info(
            "Resolved query | original=%s | resolved=%s",
            query,
            resolved_query,
        )

        # ── Hybrid retrieval (scoped to user_id + session_id) ──────
        hybrid_search = get_hybrid_search()

        docs = hybrid_search.retrieve(
            query=resolved_query,
            user_id=user_id,
            session_id=session_id,
        )

        if not docs:
            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="user",
                content=query,
                intent=intent.value,
                resolved_query=resolved_query,
                topic_entities=topic_entities,
            )
            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                content=NO_RELEVANT_RESPONSE,
            )
            nexus_session_store.touch_session(session_id)
            return ChatResponse(answer=NO_RELEVANT_RESPONSE, sources=[])

        # ── Context build ──────────────────────────────────────────
        context_payload = nexus_context_builder.build_context(docs)

        # ── Deterministic math path ────────────────────────────────
        math_result = nexus_math_handler.solve_from_context(
            query=resolved_query,
            context=context_payload["context_text"],
        )

        if math_result:
            math_answer = f"Computed result: {math_result['result']}"

            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="user",
                content=query,
                intent=intent.value,
                resolved_query=resolved_query,
                topic_entities=topic_entities,
            )
            nexus_memory_store.add_message(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                content=math_answer,
            )
            nexus_session_store.touch_session(session_id)
            return ChatResponse(
                answer=math_answer,
                sources=context_payload["sources"],
            )

        # ── Grounded generation ────────────────────────────────────
        answer_payload = nexus_answer_generator.generate_answer(
            query=resolved_query,
            context_payload=context_payload,
        )

        nexus_memory_store.add_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=query,
            intent=intent.value,
            resolved_query=resolved_query,
            topic_entities=topic_entities,
        )
        nexus_memory_store.add_message(
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=answer_payload["answer"],
        )
        nexus_session_store.touch_session(session_id)

        return ChatResponse(
            answer=answer_payload["answer"],
            sources=answer_payload["sources"],
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Chat endpoint failed")
        raise HTTPException(
            status_code=500,
            detail=f"Chat failed: {str(exc)}",
        ) from exc