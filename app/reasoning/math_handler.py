import logging
import re
from statistics import mean
from typing import List, Optional, Dict, Any

import sympy as sp


logger = logging.getLogger(__name__)


class MathHandlerError(Exception):
    """Raised when math processing fails."""


class NexusMathHandler:
    """
    Document-grounded deterministic math handler.

    Supports:
    - sum
    - average
    - percentage
    - ratio
    - difference
    - multiplication
    - division
    - growth %
    - profit/loss
    - tax
    - discount

    Works ONLY on retrieved grounded context.
    """

    MATH_KEYWORDS = {
        "sum",
        "total",
        "average",
        "avg",
        "mean",
        "percentage",
        "percent",
        "ratio",
        "difference",
        "subtract",
        "minus",
        "multiply",
        "product",
        "divide",
        "division",
        "growth",
        "increase",
        "decrease",
        "profit",
        "loss",
        "tax",
        "discount",
        "remaining",
    }

    NUMBER_PATTERN = r"\b\d+(?:,\d{3})*(?:\.\d+)?%?\b"

    def is_math_query(
        self,
        query: str,
    ) -> bool:
        """
        Detect whether query is math-related.
        """
        query = (query or "").lower().strip()

        if not query:
            return False

        if re.search(r"[\+\-\*/=]", query):
            return True

        return any(
            keyword in query
            for keyword in self.MATH_KEYWORDS
        )

    def _extract_numbers(
        self,
        context: str,
    ) -> List[float]:
        """
        Extract numeric values from grounded context.
        """
        matches = re.findall(
            self.NUMBER_PATTERN,
            context or "",
        )

        numbers = []

        for match in matches:
            cleaned = match.replace(",", "").replace("%", "")

            try:
                numbers.append(float(cleaned))
            except ValueError:
                continue

        return numbers

    def _compute_sum(
        self,
        numbers: List[float],
    ) -> float:
        return sum(numbers)

    def _compute_average(
        self,
        numbers: List[float],
    ) -> float:
        return mean(numbers)

    def _compute_difference(
        self,
        numbers: List[float],
    ) -> float:
        if len(numbers) < 2:
            raise MathHandlerError(
                "Difference requires at least 2 numbers."
            )

        result = numbers[0]

        for n in numbers[1:]:
            result -= n

        return result

    def _compute_product(
        self,
        numbers: List[float],
    ) -> float:
        if not numbers:
            raise MathHandlerError(
                "No numbers available."
            )

        result = 1

        for n in numbers:
            result *= n

        return result

    def _compute_division(
        self,
        numbers: List[float],
    ) -> float:
        if len(numbers) < 2:
            raise MathHandlerError(
                "Division requires at least 2 numbers."
            )

        result = numbers[0]

        for n in numbers[1:]:
            if n == 0:
                raise MathHandlerError(
                    "Division by zero."
                )
            result /= n

        return result

    def _compute_growth(
        self,
        numbers: List[float],
    ) -> float:
        if len(numbers) < 2:
            raise MathHandlerError(
                "Growth requires 2 numbers."
            )

        old = numbers[0]
        new = numbers[1]

        if old == 0:
            raise MathHandlerError(
                "Cannot calculate growth from zero."
            )

        return ((new - old) / old) * 100

    def _compute_percentage(
        self,
        numbers: List[float],
        query: str,
    ) -> float:
        """
        Example:
        tax 18% of 120000
        """
        if len(numbers) < 2:
            raise MathHandlerError(
                "Percentage calculation requires 2 numbers."
            )

        query = query.lower()

        if "%" in query or "percent" in query:
            percentage = numbers[1]
            base = numbers[0]
        else:
            percentage = numbers[0]
            base = numbers[1]

        return (percentage / 100) * base

    def _compute_ratio(
        self,
        numbers: List[float],
    ) -> float:
        if len(numbers) < 2:
            raise MathHandlerError(
                "Ratio requires 2 numbers."
            )

        if numbers[1] == 0:
            raise MathHandlerError(
                "Division by zero."
            )

        return numbers[0] / numbers[1]

    def _compute_profit(
        self,
        numbers: List[float],
    ) -> float:
        """
        revenue - cost
        """
        if len(numbers) < 2:
            raise MathHandlerError(
                "Profit calculation requires 2 numbers."
            )

        return numbers[0] - numbers[1]

    def solve_from_context(
        self,
        query: str,
        context: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Deterministic document-grounded math solver.
        """
        try:
            if not self.is_math_query(query):
                return None

            numbers = self._extract_numbers(
                context
            )

            if not numbers:
                logger.warning(
                    "No numbers found in grounded context."
                )
                return None

            q = query.lower()

            if any(
                k in q
                for k in [
                    "sum",
                    "total",
                ]
            ):
                result = self._compute_sum(numbers)

            elif any(
                k in q
                for k in [
                    "average",
                    "avg",
                    "mean",
                ]
            ):
                result = self._compute_average(numbers)

            elif any(
                k in q
                for k in [
                    "growth",
                    "increase",
                ]
            ):
                result = self._compute_growth(numbers)

            elif any(
                k in q
                for k in [
                    "difference",
                    "subtract",
                    "minus",
                ]
            ):
                result = self._compute_difference(numbers)

            elif any(
                k in q
                for k in [
                    "multiply",
                    "product",
                ]
            ):
                result = self._compute_product(numbers)

            elif any(
                k in q
                for k in [
                    "divide",
                    "division",
                ]
            ):
                result = self._compute_division(numbers)

            elif any(
                k in q
                for k in [
                    "ratio",
                ]
            ):
                result = self._compute_ratio(numbers)

            elif any(
                k in q
                for k in [
                    "profit",
                    "loss",
                ]
            ):
                result = self._compute_profit(numbers)

            elif any(
                k in q
                for k in [
                    "tax",
                    "discount",
                    "percentage",
                    "percent",
                ]
            ):
                result = self._compute_percentage(
                    numbers,
                    query,
                )

            else:
                logger.info(
                    "Math query detected but unsupported operation."
                )
                return None

            return {
                "success": True,
                "result": round(result, 4),
                "numbers_used": numbers,
                "operation": q,
            }

        except MathHandlerError:
            raise

        except Exception as exc:
            logger.exception(
                "Math computation failed"
            )
            raise MathHandlerError(
                f"Math computation failed: {str(exc)}"
            ) from exc


nexus_math_handler = NexusMathHandler()