import traceback

from reasoning.math_handler import nexus_math_handler


def run_test(
    title: str,
    query: str,
    context: str,
):
    print("\n" + "=" * 100)
    print(f"TEST: {title}")
    print("=" * 100)

    print(f"\nQUERY:\n{query}")
    print(f"\nCONTEXT:\n{context}")

    try:
        result = nexus_math_handler.solve_from_context(
            query=query,
            context=context,
        )

        if result is None:
            print("\nNO RESULT RETURNED")
            return

        print("\nRESULT:")
        print(result)

    except Exception as exc:
        print("\nTEST FAILED")
        print(str(exc))
        traceback.print_exc()


def main():
    # ---------------------------------------------------------
    # SUM
    # ---------------------------------------------------------
    run_test(
        title="SUM",
        query="what is the total revenue?",
        context="""
        Revenue North = 120000
        Revenue South = 180000
        Revenue East = 100000
        """,
    )

    # ---------------------------------------------------------
    # AVERAGE
    # ---------------------------------------------------------
    run_test(
        title="AVERAGE",
        query="what is the average quarterly revenue?",
        context="""
        Q1 Revenue = 100
        Q2 Revenue = 200
        Q3 Revenue = 300
        """,
    )

    # ---------------------------------------------------------
    # PROFIT
    # ---------------------------------------------------------
    run_test(
        title="PROFIT",
        query="what is the profit?",
        context="""
        Revenue = 500000
        Expenses = 200000
        """,
    )

    # ---------------------------------------------------------
    # TAX
    # ---------------------------------------------------------
    run_test(
        title="TAX",
        query="what is the tax amount?",
        context="""
        Revenue = 120000
        Tax = 18%
        """,
    )

    # ---------------------------------------------------------
    # GROWTH
    # ---------------------------------------------------------
    run_test(
        title="GROWTH",
        query="what is the growth percentage?",
        context="""
        January Revenue = 100000
        February Revenue = 150000
        """,
    )

    # ---------------------------------------------------------
    # DIFFERENCE
    # ---------------------------------------------------------
    run_test(
        title="DIFFERENCE",
        query="what is the difference?",
        context="""
        Current Revenue = 90000
        Previous Revenue = 30000
        """,
    )

    # ---------------------------------------------------------
    # RATIO
    # ---------------------------------------------------------
    run_test(
        title="RATIO",
        query="what is the ratio?",
        context="""
        Completed Tasks = 80
        Pending Tasks = 20
        """,
    )

    # ---------------------------------------------------------
    # DIVISION
    # ---------------------------------------------------------
    run_test(
        title="DIVISION",
        query="divide the values",
        context="""
        Total Revenue = 1000
        Departments = 4
        """,
    )

    # ---------------------------------------------------------
    # MULTIPLICATION
    # ---------------------------------------------------------
    run_test(
        title="MULTIPLICATION",
        query="multiply these values",
        context="""
        Units = 25
        Price = 40
        """,
    )

    # ---------------------------------------------------------
    # NO NUMBERS
    # ---------------------------------------------------------
    run_test(
        title="NO NUMBERS",
        query="what is the total?",
        context="""
        Revenue increased significantly.
        Performance improved.
        """,
    )


if __name__ == "__main__":
    main()