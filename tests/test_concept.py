"""Tests for Binary Search Concept Card data and reference tracer."""

import unittest

from tutor.concept import (
    PRACTICE_ARRAY,
    PRACTICE_TARGET,
    format_worked_solution,
    generate_random_problem,
    get_default_problem,
    trace_binary_search,
)


class ConceptTests(unittest.TestCase):
    def test_official_practice_problem_trace(self) -> None:
        problem = get_default_problem()
        self.assertEqual(problem["array"], list(PRACTICE_ARRAY))
        self.assertEqual(problem["target"], PRACTICE_TARGET)

        result = trace_binary_search(problem["array"], problem["target"])
        self.assertEqual([step["mid"] for step in result["steps"]], [4, 6, 5])
        self.assertEqual([step["value"] for step in result["steps"]], [23, 38, 31])
        self.assertEqual(result["index"], 5)
        self.assertEqual(result["inspected"], 3)
        self.assertTrue(result["found"])

    def test_edge_cases_from_concept_card(self) -> None:
        self.assertEqual(trace_binary_search([2, 5, 9, 14, 18, 21, 27], 2)["index"], 0)
        self.assertEqual(trace_binary_search([2, 5, 9, 14, 18, 21, 27], 27)["index"], 6)

        absent = trace_binary_search([1, 4, 7, 10, 13], 6)
        self.assertEqual(absent["index"], -1)
        self.assertFalse(absent["found"])

        empty = trace_binary_search([], 9)
        self.assertEqual(empty["index"], -1)
        self.assertEqual(empty["inspected"], 0)

        singleton = trace_binary_search([8], 8)
        self.assertEqual(singleton["index"], 0)
        self.assertEqual(singleton["inspected"], 1)

    def test_worked_solution_formatting(self) -> None:
        text = format_worked_solution(PRACTICE_ARRAY, PRACTICE_TARGET)
        self.assertIn("low = 0, high = 8", text)
        self.assertIn("mid = floor((0 + 8) / 2) = 4", text)
        self.assertIn("index 5", text)
        self.assertIn("3 middle elements inspected", text)

        empty_text = format_worked_solution([], 9)
        self.assertIn("not present", empty_text)

    def test_generate_random_problem_produces_valid_distinct_sorted_arrays(self) -> None:
        prev = list(PRACTICE_ARRAY)
        for _ in range(25):
            problem = generate_random_problem(prev)
            arr = problem["array"]
            self.assertEqual(len(arr), 9)
            self.assertEqual(arr, sorted(set(arr)))
            self.assertNotEqual(arr, prev)
            self.assertIn(problem["target"], arr)
            self.assertEqual(trace_binary_search(arr, problem["target"])["index"], arr.index(problem["target"]))
            prev = arr


if __name__ == "__main__":
    unittest.main()
