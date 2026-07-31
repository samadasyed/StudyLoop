from unittest import TestCase

from src.evaluation.run_base_pilot import (
    MAX_TOOL_ITERATIONS,
    PILOT_QUESTION_IDS,
    PilotError,
    build_plan,
    create_state,
    validate_state,
)


class BasePilotTest(TestCase):
    def test_plan_is_fixed_and_interleaves_thinking_order(self) -> None:
        plan = build_plan()
        self.assertEqual(len(plan), 10)
        self.assertEqual(
            [cell["question_id"] for cell in plan],
            [
                question_id
                for question_id in PILOT_QUESTION_IDS
                for _ in range(2)
            ],
        )
        self.assertEqual(
            [cell["evaluation_thinking"] for cell in plan],
            [False, True, True, False, False, True, True, False, False, True],
        )
        self.assertEqual(
            [cell["sequence"] for cell in plan],
            list(range(1, 11)),
        )

    def test_state_records_the_frozen_configuration(self) -> None:
        state = create_state("abc123")
        self.assertEqual(state["harness_commit"], "abc123")
        self.assertEqual(
            state["configuration"]["question_ids"],
            list(PILOT_QUESTION_IDS),
        )
        self.assertEqual(
            state["configuration"]["max_tool_iterations"],
            MAX_TOOL_ITERATIONS,
        )
        validate_state(state, "abc123")

    def test_resume_rejects_a_different_harness_commit(self) -> None:
        state = create_state("abc123")
        with self.assertRaisesRegex(PilotError, "Harness commit changed"):
            validate_state(state, "different")

    def test_resume_rejects_changed_cell_order(self) -> None:
        state = create_state("abc123")
        state["cells"][0], state["cells"][1] = (
            state["cells"][1],
            state["cells"][0],
        )
        with self.assertRaisesRegex(PilotError, "frozen cell order"):
            validate_state(state, "abc123")
