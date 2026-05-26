import os

from dotenv import load_dotenv

from retrieval.query_rewriter import get_query_rewriter

load_dotenv()


def test_simple_query(rewriter):
    print("=" * 80)
    print("TEST 1: SIMPLE QUERY")
    print("=" * 80)

    query = "summarize revenue"

    result = rewriter.rewrite_query(query)

    print(f"INPUT : {query}")
    print(f"OUTPUT: {result}")


def test_followup_query(rewriter):
    print("=" * 80)
    print("TEST 2: FOLLOW-UP QUERY")
    print("=" * 80)

    chat_history = [
        {
            "role": "user",
            "content": "Show me revenue details for 2023",
        },
        {
            "role": "assistant",
            "content": "Revenue for 2023 was discussed in section 4.",
        },
    ]

    query = "what about last year?"

    result = rewriter.rewrite_query(
        query=query,
        chat_history=chat_history,
    )

    print(f"INPUT : {query}")
    print(f"OUTPUT: {result}")


def test_typo_query(rewriter):
    print("=" * 80)
    print("TEST 3: TYPO QUERY")
    print("=" * 80)

    query = "reveneu growt"

    result = rewriter.rewrite_query(query)

    print(f"INPUT : {query}")
    print(f"OUTPUT: {result}")


def test_abbreviation_query(rewriter):
    print("=" * 80)
    print("TEST 4: ABBREVIATION QUERY")
    print("=" * 80)

    query = "rev growth qoq"

    result = rewriter.rewrite_query(query)

    print(f"INPUT : {query}")
    print(f"OUTPUT: {result}")


def test_query_variants(rewriter):
    print("=" * 80)
    print("TEST 5: QUERY VARIANTS")
    print("=" * 80)

    query = "Compare revenue growth between 2022 and 2023"

    rewritten = rewriter.rewrite_query(query)

    variants = rewriter.expand_query_variants(rewritten)

    print(f"REWRITTEN QUERY: {rewritten}")
    print()

    for idx, variant in enumerate(variants, start=1):
        print(f"VARIANT {idx}: {variant}")


def main():
    if not os.getenv("AZURE_OPENAI_API_KEY"):
        raise RuntimeError("AZURE_OPENAI_API_KEY missing")

    if not os.getenv("AZURE_OPENAI_ENDPOINT"):
        raise RuntimeError("AZURE_OPENAI_ENDPOINT missing")

    if not os.getenv("AZURE_OPENAI_TEXT_DEPLOYMENT"):
        raise RuntimeError("AZURE_OPENAI_TEXT_DEPLOYMENT missing")

    if not os.getenv("AZURE_OPENAI_API_VERSION"):
        raise RuntimeError("AZURE_OPENAI_API_VERSION missing")

    rewriter = get_query_rewriter()

    test_simple_query(rewriter)
    print()

    test_followup_query(rewriter)
    print()

    test_typo_query(rewriter)
    print()

    test_abbreviation_query(rewriter)
    print()

    test_query_variants(rewriter)
    print()

    print("=" * 80)
    print("QUERY REWRITER TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()