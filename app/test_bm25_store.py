import asyncio
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from ingestion.pipeline import nexus_pipeline
from retrieval.bm25_store import nexus_bm25_store


TEST_FILE = r"D:\Advanced_rag\Introduction-of-Data-structure.pdf"

USERNAME = "aravind"
SESSION_ID = "bm25_test"

TEST_QUERIES = [
    "stack",
    "queue",
    "algorithm",
    "linked list",
    "graph",
]


async def main():
    file_path = Path(TEST_FILE)

    ingestion = await nexus_pipeline.process_file(
        file_path=str(file_path),
        username=USERNAME,
        session_id=SESSION_ID,
    )

    chunks = ingestion["chunks"]

    nexus_bm25_store.delete_session_documents(
        USERNAME,
        SESSION_ID,
    )

    count = nexus_bm25_store.index_documents(
        chunks
    )

    print(f"Indexed: {count}")

    for query in TEST_QUERIES:
        print("\n" + "=" * 80)
        print(query)
        print("=" * 80)

        results = nexus_bm25_store.search(
            query=query,
            username=USERNAME,
            session_id=SESSION_ID,
            top_k=3,
        )

        for doc in results:
            print(doc.metadata.get("bm25_score"))
            print(doc.page_content[:400])


if __name__ == "__main__":
    asyncio.run(main())