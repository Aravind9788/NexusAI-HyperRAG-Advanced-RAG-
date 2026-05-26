import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from generation.answer_generator import (
    nexus_answer_generator,
)
from ingestion.pipeline import nexus_pipeline
from retrieval.bm25_store import nexus_bm25_store
from retrieval.context_builder import (
    nexus_context_builder,
)
from retrieval.hybrid_search import (
    nexus_hybrid_search,
)
from retrieval.vector_store import (
    nexus_vector_store,
)


TEST_FILE = r"D:\Advanced_rag\Introduction-of-Data-structure.pdf"

USERNAME = "aravind"
SESSION_ID = "answer_generator_test"

TEST_QUERIES = [
    "what is stack?",
    "what is queue?",
    "define algorithm",
    "difference between primitive and non primitive data types",
    "difference between tree and graph",
    "what is quantum physics?",
]


async def prepare_data():
    """
    Full ingestion setup.
    """
    file_path = Path(TEST_FILE)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_FILE}"
        )

    print("=" * 100)
    print("PREPARING TEST DATA")
    print("=" * 100)

    nexus_vector_store.delete_session_documents(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    nexus_bm25_store.delete_session_documents(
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


def print_answer_result(
    query,
    context_payload,
    answer_payload,
):
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    if not context_payload:
        print("NO CONTEXT BUILT")
    else:
        print(
            f"Context Docs  : {context_payload['document_count']}"
        )
        print(
            f"Context Chars : {context_payload['total_chars']}"
        )

    print("\nANSWER:")
    print(answer_payload["answer"])

    print("\nSOURCES:")
    for source in answer_payload["sources"]:
        print(source)


async def main():
    required_env = [
        "LLAMA_CLOUD_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_EMBEDDING_DEPLOYMENT",
        "AZURE_OPENAI_TEXT_DEPLOYMENT",
    ]

    for env_key in required_env:
        if not os.getenv(env_key):
            raise RuntimeError(
                f"{env_key} missing"
            )

    await prepare_data()

    print("\n" + "=" * 100)
    print("RUNNING FULL RAG TEST")
    print("=" * 100)

    for query in TEST_QUERIES:
        try:
            # retrieval
            docs = nexus_hybrid_search.retrieve(
                query=query,
                username=USERNAME,
                session_id=SESSION_ID,
            )

            # context build
            context_payload = (
                nexus_context_builder.build_context(
                    docs
                )
            )

            # answer generation
            answer_payload = (
                nexus_answer_generator.generate_answer(
                    query=query,
                    context_payload=context_payload,
                )
            )

            print_answer_result(
                query=query,
                context_payload=context_payload,
                answer_payload=answer_payload,
            )

        except Exception as exc:
            print("\n" + "=" * 100)
            print(f"FAILED QUERY: {query}")
            print(f"ERROR: {str(exc)}")
            print("=" * 100)

    print("\n" + "=" * 100)
    print("FULL RAG TEST COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        nexus_vector_store.close()