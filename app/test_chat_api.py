import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from api.chat import chat
from ingestion.pipeline import nexus_pipeline
from memory.memory_store import nexus_memory_store
from retrieval.bm25_store import nexus_bm25_store
from retrieval.vector_store import nexus_vector_store
from schemas.chat import ChatRequest


TEST_FILE = r"D:\Advanced_rag\Introduction-of-Data-structure.pdf"

USERNAME = "aravind"
SESSION_ID = "chat_api_test"

TEST_QUERIES = [
    "what is stack?",
    "what about queue?",
    "compare both",
    "make it shorter",
    "list all data structure operations",
    "what is quantum physics?",
]


async def prepare_data():
    """
    Prepare fresh test dataset.
    """
    file_path = Path(TEST_FILE)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_FILE}"
        )

    print("=" * 100)
    print("PREPARING TEST DATA")
    print("=" * 100)

    # cleanup old data
    nexus_vector_store.delete_session_documents(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    nexus_bm25_store.delete_session_documents(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    nexus_memory_store.clear_session(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    result = await nexus_pipeline.process_file(
        file_path=str(file_path),
        username=USERNAME,
        session_id=SESSION_ID,
    )

    print(
        f"Parsed blocks   : {result['parsed_blocks']}"
    )
    print(
        f"Chunk count     : {result['chunk_count']}"
    )
    print(
        f"Dense inserted  : {result['dense_inserted']}"
    )
    print(
        f"BM25 indexed    : {result['bm25_inserted']}"
    )


def print_response(
    query,
    response,
):
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    print("\nANSWER:")
    print(response.answer)

    print("\nSOURCES:")

    if not response.sources:
        print("NO SOURCES")
        return

    for source in response.sources:
        print(source)


def print_memory_state():
    """
    Print semantic Redis memory state.
    """
    print("\n" + "=" * 100)
    print("REDIS MEMORY CHECK")
    print("=" * 100)

    history = nexus_memory_store.get_history(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    print(f"Stored messages: {len(history)}")

    for idx, item in enumerate(history, start=1):
        print("\n" + "-" * 80)
        print(f"MESSAGE #{idx}")
        print("-" * 80)

        print(
            f"Role            : {item.get('role')}"
        )
        print(
            f"Content         : {item.get('content')}"
        )

        if item.get("role") == "user":
            print(
                f"Intent          : {item.get('intent')}"
            )
            print(
                f"Resolved Query  : {item.get('resolved_query')}"
            )
            print(
                f"Topic Entities  : {item.get('topic_entities')}"
            )


async def run_chat_tests():
    """
    Run full conversational tests.
    """
    print("\n" + "=" * 100)
    print("RUNNING CHAT API TESTS")
    print("=" * 100)

    for query in TEST_QUERIES:
        request = ChatRequest(
            query=query,
            username=USERNAME,
            session_id=SESSION_ID,
        )

        response = await chat(request)

        print_response(
            query=query,
            response=response,
        )

    print_memory_state()


async def main():
    required_env = [
        "LLAMA_CLOUD_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_TEXT_DEPLOYMENT",
        "AZURE_EMBEDDING_DEPLOYMENT",
    ]

    for env_key in required_env:
        if not os.getenv(env_key):
            raise RuntimeError(
                f"{env_key} missing"
            )

    await prepare_data()
    await run_chat_tests()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        nexus_vector_store.close()
        nexus_memory_store.close()