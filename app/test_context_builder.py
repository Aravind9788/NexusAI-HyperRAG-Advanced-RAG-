import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from ingestion.pipeline import nexus_pipeline
from retrieval.bm25_store import nexus_bm25_store
from retrieval.context_builder import nexus_context_builder
from retrieval.hybrid_search import nexus_hybrid_search
from retrieval.vector_store import nexus_vector_store


TEST_FILE = r"D:\Advanced_rag\Introduction-of-Data-structure.pdf"

USERNAME = "aravind"
SESSION_ID = "context_builder_test"

TEST_QUERY = "what is stack?"


async def prepare_data():
    """
    Full ingestion pipeline test setup.
    """
    file_path = Path(TEST_FILE)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_FILE}"
        )

    print("=" * 100)
    print("PREPARING TEST DATA")
    print("=" * 100)

    # clean old test session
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


def print_retrieval_results(results):
    print("\n" + "=" * 100)
    print("RAW RETRIEVAL RESULTS")
    print("=" * 100)

    if not results:
        print("NO RETRIEVAL RESULTS")
        return

    print(f"Retrieved docs: {len(results)}")

    for idx, doc in enumerate(results, start=1):
        meta = doc.metadata or {}

        print("\n" + "-" * 100)
        print(f"RESULT #{idx}")
        print("-" * 100)

        print(
            f"Chunk ID         : {meta.get('chunk_id')}"
        )
        print(
            f"Source File      : {meta.get('source_file')}"
        )
        print(
            f"Page Number      : {meta.get('page_number')}"
        )
        print(
            f"Vector Score     : {meta.get('score')}"
        )
        print(
            f"BM25 Score       : {meta.get('bm25_score')}"
        )
        print(
            f"Rerank Score     : {meta.get('rerank_score')}"
        )
        print(
            f"Retrieval Source : {meta.get('retrieval_source')}"
        )

        print("\nCONTENT:")
        print(doc.page_content[:500])


def print_context(context):
    print("\n" + "=" * 100)
    print("CONTEXT BUILDER OUTPUT")
    print("=" * 100)

    if not context:
        print("NO CONTEXT BUILT")
        return

    print(
        f"Document Count : {context['document_count']}"
    )
    print(
        f"Total Chars    : {context['total_chars']}"
    )

    print("\nSOURCES:")
    for source in context["sources"]:
        print(source)

    print("\nCONTEXT TEXT:\n")
    print(context["context_text"])


async def main():
    required_env = [
        "LLAMA_CLOUD_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_EMBEDDING_DEPLOYMENT",
    ]

    for env_key in required_env:
        if not os.getenv(env_key):
            raise RuntimeError(
                f"{env_key} missing"
            )

    await prepare_data()

    print("\n" + "=" * 100)
    print("RUNNING HYBRID RETRIEVAL")
    print("=" * 100)

    results = nexus_hybrid_search.retrieve(
        query=TEST_QUERY,
        username=USERNAME,
        session_id=SESSION_ID,
    )

    print_retrieval_results(results)

    print("\n" + "=" * 100)
    print("BUILDING CONTEXT")
    print("=" * 100)

    context = nexus_context_builder.build_context(
        results
    )

    print_context(context)

    print("\n" + "=" * 100)
    print("CONTEXT BUILDER TEST COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        nexus_vector_store.close()