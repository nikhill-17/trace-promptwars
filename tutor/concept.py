"""Binary Search Concept Card material and deterministic reference solver."""

from __future__ import annotations

import random
import secrets
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

PRACTICE_ARRAY: tuple[int, ...] = (3, 8, 12, 17, 23, 31, 38, 42, 56)
PRACTICE_TARGET: int = 31

CONCEPT_CARD_TEXT: str = (
    "Binary Search finds a target element in an ascending sorted collection of distinct "
    "elements using zero-based indexing.\n"
    "Algorithm:\n"
    "1. Initialise low = 0 and high = length - 1.\n"
    "2. Calculate mid = floor((low + high) / 2).\n"
    "3. Compare array[mid] with target:\n"
    "   - If array[mid] == target, the element is found at index mid.\n"
    "   - If array[mid] < target, search the right half by setting low = mid + 1.\n"
    "   - If array[mid] > target, search the left half by setting high = mid - 1.\n"
    "4. Repeat while low <= high.\n"
    "5. If low > high, the target is not present.\n"
    "Important points: Input must be sorted in ascending order; zero-based indexing; each "
    "iteration eliminates approximately half the remaining range; time complexity O(log n); "
    "iterative auxiliary space O(1); all elements are distinct."
)

_SYSTEM_RNG = random.SystemRandom()


def get_default_problem() -> dict[str, Any]:
    """Return a fresh copy of the official Concept Card practice problem."""
    return {"array": list(PRACTICE_ARRAY), "target": PRACTICE_TARGET}


def generate_random_problem(previous_array: Sequence[int] | None = None) -> dict[str, Any]:
    """Generate a sorted ascending 9-element distinct array and an in-array target."""
    prev = list(previous_array) if previous_array is not None else None
    arr = sorted(_SYSTEM_RNG.sample(range(1, 100), len(PRACTICE_ARRAY)))
    while prev is not None and arr == prev:
        arr = sorted(_SYSTEM_RNG.sample(range(1, 100), len(PRACTICE_ARRAY)))
    return {"array": arr, "target": secrets.choice(arr)}


@lru_cache(maxsize=64)
def _trace_cached(array: tuple[int, ...], target: int) -> dict[str, Any]:
    """Compute and memoize the exact Binary Search trace for immutable array inputs."""
    low = 0
    high = len(array) - 1
    steps: list[dict[str, Any]] = []
    found_index = -1

    while low <= high:
        mid = (low + high) // 2
        value = array[mid]
        step: dict[str, Any] = {
            "iteration": len(steps) + 1,
            "low": low,
            "high": high,
            "mid": mid,
            "value": value,
        }
        if value == target:
            step["decision"] = f"Target {target} found at index {mid}"
            steps.append(step)
            found_index = mid
            break
        if value < target:
            low = mid + 1
            step["decision"] = f"{target} is greater than {value}; set low = {low}"
        else:
            high = mid - 1
            step["decision"] = f"{target} is smaller than {value}; set high = {high}"
        steps.append(step)

    return {
        "steps": tuple(steps),
        "index": found_index,
        "inspected": len(steps),
        "found": found_index != -1,
    }


def trace_binary_search(array: Sequence[int], target: int) -> dict[str, Any]:
    """Compute the exact Binary Search trace for an ascending sorted array."""
    cached = _trace_cached(tuple(array), target)
    return {
        "steps": list(cached["steps"]),
        "index": cached["index"],
        "inspected": cached["inspected"],
        "found": cached["found"],
    }


def format_worked_solution(
    array: Sequence[int],
    target: int,
    *,
    trace_result: dict[str, Any] | None = None,
) -> str:
    """Format a concise, Concept-Card-aligned worked solution for the problem."""
    if not array:
        return (
            "Worked solution:\n"
            "Start with low = 0, high = -1. Since low > high immediately, "
            f"target {target} is not present (0 middle elements inspected)."
        )

    result = trace_result if trace_result is not None else _trace_cached(tuple(array), target)
    lines = [f"Worked solution (initial bounds: low = 0, high = {len(array) - 1}):"]
    for step in result["steps"]:
        lines.append(
            f"Iteration {step['iteration']}: low = {step['low']}, high = {step['high']} -> "
            f"mid = floor(({step['low']} + {step['high']}) / 2) = {step['mid']}, "
            f"array[{step['mid']}] = {step['value']}. {step['decision']}."
        )

    suffix = "s" if result["inspected"] != 1 else ""
    if result["found"]:
        lines.append(
            f"Final result: Target {target} found at index {result['index']} "
            f"after {result['inspected']} middle element{suffix} inspected."
        )
    else:
        lines.append(
            f"Final result: low > high, so target {target} is not present "
            f"({result['inspected']} middle element{suffix} inspected)."
        )
    return "\n".join(lines)
