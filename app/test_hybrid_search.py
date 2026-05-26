import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from ingestion.pipeline import nexus_pipeline
from retrieval.bm25_store import nexus_bm25_store
from retrieval.hybrid_search import nexus_hybrid_search
from retrieval.vector_store import nexus_vector_store


TEST_FILE = r"D:\Advanced_rag\Introduction-of-Data-structure.pdf"

USERNAME = "aravind"
SESSION_ID = "chat_hybrid_test"

TEST_QUERIES = [
    "summarize the uploaded document",
    "what is algorithm definition?",
    "algorthm definion",
    "define data structure",
    "difference between primitive and non primitive data types",
    "what are linear data structures?",
    "what is a stack?",
    "what is a queue?",
    "explain linked list",
    "what is abstract data type?",
    "difference between tree and graph",
    "what operations are performed on data structures?",
]


async def prepare_data():
    """
    Parse -> chunk -> dense store -> BM25 index
    """
    file_path = Path(TEST_FILE)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_FILE}"
        )

    print("=" * 100)
    print("PREPARING TEST DATA")
    print("=" * 100)

    # clean previous session data
    nexus_vector_store.delete_session_documents(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    nexus_bm25_store.delete_session_documents(
        username=USERNAME,
        session_id=SESSION_ID,
    )

    ingestion_result = await nexus_pipeline.process_file(
        file_path=str(file_path),
        username=USERNAME,
        session_id=SESSION_ID,
    )

    print(
        f"Parsed blocks   : {ingestion_result['parsed_blocks']}"
    )
    print(
        f"Chunk count     : {ingestion_result['chunk_count']}"
    )
    print(
        f"Dense inserted  : {ingestion_result['dense_inserted']}"
    )
    print(
        f"BM25 indexed    : {ingestion_result['bm25_inserted']}"
    )


def print_results(query, results):
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    if not results:
        print("NO RESULTS")
        return

    print(f"Retrieved chunks: {len(results)}")

    for idx, doc in enumerate(results, start=1):
        metadata = doc.metadata or {}

        print("\n" + "-" * 100)
        print(f"RESULT #{idx}")
        print("-" * 100)

        print(
            f"Source File       : {metadata.get('source_file')}"
        )
        print(
            f"Page Number       : {metadata.get('page_number')}"
        )
        print(
            f"Chunk ID          : {metadata.get('chunk_id')}"
        )
        print(
            f"Vector Score      : {metadata.get('score')}"
        )
        print(
            f"BM25 Score        : {metadata.get('bm25_score')}"
        )
        print(
            f"Rerank Score      : {metadata.get('rerank_score')}"
        )
        print(
            f"Retrieval Query   : {metadata.get('retrieval_query')}"
        )
        print(
            f"Retrieval Source  : {metadata.get('retrieval_source')}"
        )

        print("\nCONTENT:")
        print(doc.page_content[:1000])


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
    print("RUNNING TRUE HYBRID SEARCH TESTS")
    print("=" * 100)

    for query in TEST_QUERIES:
        try:
            results = nexus_hybrid_search.retrieve(
                query=query,
                username=USERNAME,
                session_id=SESSION_ID,
            )

            print_results(query, results)

        except Exception as exc:
            print("\n" + "=" * 100)
            print(f"FAILED QUERY: {query}")
            print(f"ERROR: {str(exc)}")
            print("=" * 100)

    print("\n" + "=" * 100)
    print("HYBRID SEARCH TEST COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        nexus_vector_store.close()