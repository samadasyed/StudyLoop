from __future__ import annotations

import unittest
from unittest.mock import patch

from src.evaluation import run_full_experiment as full


class FullExperimentPlanTest(unittest.TestCase):
    def test_plan_has_exact_unique_factorial(self) -> None:
        ids = tuple(f"q{i:02d}" for i in range(30))
        plan = full.build_plan(ids)
        self.assertEqual(len(plan), 540)
        self.assertEqual(len({cell["cell_id"] for cell in plan}), 540)
        for question_id in ids:
            selected = [cell for cell in plan if cell["question_id"] == question_id]
            self.assertEqual(len(selected), 18)
            self.assertEqual(
                {
                    (cell["condition"], cell["max_tool_iterations"], cell["evaluation_thinking"])
                    for cell in selected
                },
                {
                    (condition, budget, thinking)
                    for condition in full.CONDITIONS
                    for _, budget in full.BUDGETS
                    for thinking in full.THINKING
                },
            )

    def test_state_freezes_reproducibility_configuration(self) -> None:
        with patch.object(full, "prompt_hashes", return_value={"p": "a" * 64}):
            state = full.new_state("commit")
        self.assertEqual(state["harness_commit"], "commit")
        self.assertEqual(state["configuration"]["seed"], 42)
        self.assertEqual(state["configuration"]["dataset_revision"], full.STUDYBENCH_REVISION)
        self.assertEqual(state["configuration"]["execution"], "sequential")
        self.assertEqual(state["cells"], [])


if __name__ == "__main__":
    unittest.main()
