from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.evaluation import run_joint_pilot
from src.evaluation.run_joint_pilot import (
    CELL_TEMPLATE,
    GUIDE_ORDER,
    MAX_TOOL_ITERATIONS,
    PILOT_NAME,
    QUESTION_IDS,
    ROTATION_OFFSETS,
    PilotError,
    build_plan,
    create_state,
    find_completed_trajectory,
    validate_state,
)


class JointPilotPlanTest(TestCase):
    def test_plan_is_the_exact_rotated_thirty_cell_factorial(self) -> None:
        plan = build_plan()
        self.assertEqual(len(plan), 30)
        self.assertEqual(
            [cell["sequence"] for cell in plan], list(range(1, 31))
        )
        self.assertEqual(len({cell["cell_id"] for cell in plan}), 30)

        for index, question_id in enumerate(QUESTION_IDS):
            question_cells = [
                cell for cell in plan if cell["question_id"] == question_id
            ]
            offset = ROTATION_OFFSETS[index]
            expected = CELL_TEMPLATE[offset:] + CELL_TEMPLATE[:offset]
            actual = tuple(
                (cell["condition"], cell["evaluation_thinking"])
                for cell in question_cells
            )
            self.assertEqual(actual, expected)
            self.assertEqual(
                set(actual),
                {
                    (condition, thinking)
                    for condition in ("base", "cheatsheet", "studyloop")
                    for thinking in (False, True)
                },
            )

    def test_state_freezes_order_models_and_guide_prerequisites(self) -> None:
        state = create_state("abc123")
        configuration = state["configuration"]
        self.assertEqual(state["pilot_name"], PILOT_NAME)
        self.assertEqual(state["harness_commit"], "abc123")
        self.assertEqual(
            configuration["guide_generation_order"], list(GUIDE_ORDER)
        )
        self.assertEqual(configuration["rotation_offsets"], list(ROTATION_OFFSETS))
        self.assertEqual(configuration["max_tool_iterations"], 5)
        self.assertEqual(configuration["answer_provider"], "ollama")
        self.assertEqual(configuration["grader_provider"], "openai")
        self.assertEqual(
            list(state["guides"]), ["cheatsheet", "studyloop"]
        )
        validate_state(state, "abc123")

    def test_resume_rejects_harness_or_protocol_changes(self) -> None:
        state = create_state("abc123")
        with self.assertRaisesRegex(PilotError, "harness commit"):
            validate_state(state, "different")

        state = create_state("abc123")
        state["cells"][0], state["cells"][1] = (
            state["cells"][1],
            state["cells"][0],
        )
        with self.assertRaisesRegex(PilotError, "cell order"):
            validate_state(state, "abc123")

        state = create_state("abc123")
        state["configuration"]["rotation_offsets"] = [0, 1, 2, 3, 4]
        with self.assertRaisesRegex(PilotError, "configuration"):
            validate_state(state, "abc123")

    def test_completed_guide_requires_both_artifact_and_content_hashes(self) -> None:
        state = create_state("abc123")
        state["guides"]["cheatsheet"] = {
            "status": "completed",
            "attempts": 1,
            "path": "guide.json",
            "artifact_sha256": "a" * 64,
        }
        with self.assertRaisesRegex(PilotError, "guide_sha256"):
            validate_state(state, "abc123")

        state = create_state("abc123")
        state["guides"]["studyloop"] = {
            "status": "completed",
            "attempts": 1,
            "path": "guide.json",
            "artifact_sha256": "a" * 64,
            "guide_sha256": "b" * 64,
        }
        with self.assertRaisesRegex(PilotError, "before.*Cheatsheet"):
            validate_state(state, "abc123")

    def test_completed_cell_requires_a_frozen_trajectory_identity(self) -> None:
        state = create_state("abc123")
        state["cells"][0]["status"] = "completed"
        with self.assertRaisesRegex(PilotError, "trajectory identity"):
            validate_state(state, "abc123")


class JointPilotExecutionTest(TestCase):
    def test_guide_generation_is_ordered_hashed_and_checkpointed(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "state.json"
            state = create_state("abc123")
            events: list[str] = []

            class FakeClient:
                model = run_joint_pilot.DEFAULT_OLLAMA_MODEL

                def health_check(self, *, expected_digest):
                    events.append("health")
                    self.assert_digest = expected_digest
                    return {"digest": expected_digest}

            def fake_generator(condition):
                def generate(settings, *, client, require_frozen_model):
                    events.append(condition)
                    self.assertEqual(settings.output_root, root)
                    self.assertTrue(require_frozen_model)
                    artifact = root / "studies" / condition / "guide.json"
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    artifact.write_text(f"{condition} artifact\n", encoding="utf-8")
                    guide = SimpleNamespace(guide_sha256=condition[0] * 64)
                    return guide, artifact

                return generate

            with (
                patch.object(
                    run_joint_pilot, "_study_client", return_value=FakeClient()
                ),
                patch.object(
                    run_joint_pilot,
                    "generate_cheatsheet",
                    side_effect=fake_generator("cheatsheet"),
                ),
                patch.object(
                    run_joint_pilot,
                    "generate_studyloop_guide",
                    side_effect=fake_generator("studyloop"),
                ),
            ):
                paths = run_joint_pilot.ensure_guides(
                    state,
                    state_path=state_path,
                    output_root=root,
                    harness_commit="abc123",
                )

            self.assertEqual(events, ["health", "cheatsheet", "studyloop"])
            self.assertEqual(set(paths), set(GUIDE_ORDER))
            for condition in GUIDE_ORDER:
                entry = state["guides"][condition]
                self.assertEqual(entry["status"], "completed")
                self.assertEqual(entry["attempts"], 1)
                self.assertEqual(entry["guide_sha256"], condition[0] * 64)
                self.assertEqual(len(entry["artifact_sha256"]), 64)
            validate_state(state, "abc123")

    def test_guides_are_ready_before_any_evaluation_and_arguments_are_isolated(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "state.json"
            guide_paths = {
                "cheatsheet": root / "studies" / "cheatsheet.json",
                "studyloop": root / "studies" / "studyloop.json",
            }
            events: list[tuple[str, object]] = []
            completed: set[tuple[str, str, bool]] = set()

            def fake_guides(*args, **kwargs):
                events.append(("guides", kwargs["output_root"]))
                state = args[0]
                for condition in GUIDE_ORDER:
                    state["guides"][condition].update(
                        {
                            "status": "completed",
                            "attempts": 1,
                            "path": str(guide_paths[condition]),
                            "artifact_sha256": "a" * 64,
                            "guide_sha256": condition[0] * 64,
                        }
                    )
                return guide_paths

            def fake_exam(arguments):
                events.append(("exam", list(arguments)))
                condition = arguments[arguments.index("--condition") + 1]
                question_id = arguments[arguments.index("--question-id") + 1]
                thinking = "--evaluation-thinking" in arguments
                completed.add((question_id, condition, thinking))
                return 0

            def fake_find(output_root, cell, harness_commit, expected_hash):
                key = (
                    cell["question_id"],
                    cell["condition"],
                    cell["evaluation_thinking"],
                )
                if key not in completed:
                    return None
                return {
                    "run_id": f"run-{cell['sequence']}",
                    "trajectory": f"raw/run-{cell['sequence']}.jsonl",
                }

            with (
                patch.object(
                    run_joint_pilot,
                    "require_clean_harness",
                    return_value="abc123",
                ),
                patch.object(run_joint_pilot, "preflight_environment"),
                patch.object(
                    run_joint_pilot, "ensure_guides", side_effect=fake_guides
                ),
                patch.object(run_joint_pilot, "preflight_evaluations"),
                patch.object(
                    run_joint_pilot.run_exam, "main", side_effect=fake_exam
                ),
                patch.object(
                    run_joint_pilot,
                    "find_completed_trajectory",
                    side_effect=fake_find,
                ),
            ):
                run_joint_pilot.run_pilot(state_path)

            self.assertEqual(events[0], ("guides", root.resolve()))
            exam_arguments = [value for name, value in events if name == "exam"]
            self.assertEqual(len(exam_arguments), 30)
            for arguments in exam_arguments:
                self.assertEqual(
                    arguments[arguments.index("--output-root") + 1],
                    str(root.resolve()),
                )
                self.assertEqual(
                    arguments[arguments.index("--max-tool-iterations") + 1],
                    str(MAX_TOOL_ITERATIONS),
                )
                condition = arguments[arguments.index("--condition") + 1]
                if condition == "base":
                    self.assertNotIn("--guide-path", arguments)
                else:
                    self.assertEqual(
                        arguments[arguments.index("--guide-path") + 1],
                        str(guide_paths[condition]),
                    )

            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertTrue(
                all(cell["status"] == "completed" for cell in saved["cells"])
            )

    def test_completed_trajectory_must_match_condition_commit_and_guide(self) -> None:
        with TemporaryDirectory() as temporary:
            output_root = Path(temporary)
            raw_root = output_root / "raw"
            raw_root.mkdir()
            cell = build_plan()[1]
            record = {
                "run_id": "run-1",
                "condition": cell["condition"],
                "evaluation_thinking": cell["evaluation_thinking"],
                "question_id": cell["question_id"],
                "model": run_joint_pilot.DEFAULT_OLLAMA_MODEL,
                "max_tool_iterations": MAX_TOOL_ITERATIONS,
                "metadata": {
                    "harness_commit": "abc123",
                    "guide_sha256": "c" * 64,
                    "dataset_revision": run_joint_pilot.STUDYBENCH_REVISION,
                    "repository_commit": run_joint_pilot.DSPY_COMMIT,
                    "prompt_hashes": run_joint_pilot._evaluation_prompt_hashes(),
                    "answer_provider": "ollama",
                    "grader_provider": "openai",
                    "grader_model": run_joint_pilot.DEFAULT_GRADER_MODEL,
                    "evaluation_thinking": cell["evaluation_thinking"],
                    "study_thinking": False,
                    "answerer_settings": {
                        "model_digest": (
                            run_joint_pilot.DEFAULT_OLLAMA_MODEL_DIGEST
                        ),
                        "base_url": run_joint_pilot.DEFAULT_OLLAMA_BASE_URL,
                        "temperature": run_joint_pilot.OLLAMA_TEMPERATURE,
                        "seed": run_joint_pilot.OLLAMA_SEED,
                        "context_length": (
                            run_joint_pilot.OLLAMA_CONTEXT_LENGTH
                        ),
                        "max_output_tokens": (
                            run_joint_pilot.OLLAMA_MAX_OUTPUT_TOKENS
                        ),
                        "max_tool_output_chars": (
                            run_joint_pilot.MAX_TOOL_OUTPUT_CHARS
                        ),
                    },
                    "grader_settings": {
                        "reasoning_effort": (
                            run_joint_pilot.GRADER_REASONING_EFFORT
                        ),
                        "max_output_tokens": (
                            run_joint_pilot.GRADER_MAX_OUTPUT_TOKENS
                        ),
                        "store": False,
                        "truncation": "disabled",
                    },
                },
            }
            rows = [
                {"event": "run_started", "payload": {}},
                {"event": "run_completed", "payload": {"record": record}},
            ]
            trajectory = raw_root / "run-1.jsonl"
            trajectory.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            found = find_completed_trajectory(
                output_root, cell, "abc123", "c" * 64
            )
            self.assertEqual(found["run_id"], "run-1")
            self.assertIsNone(
                find_completed_trajectory(
                    output_root, cell, "different", "c" * 64
                )
            )
            self.assertIsNone(
                find_completed_trajectory(
                    output_root, cell, "abc123", "d" * 64
                )
            )

            record["metadata"]["answerer_settings"]["seed"] = 7
            trajectory.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            self.assertIsNone(
                find_completed_trajectory(
                    output_root, cell, "abc123", "c" * 64
                )
            )

    def test_failed_terminal_event_is_not_reconciled_as_completed(self) -> None:
        with TemporaryDirectory() as temporary:
            output_root = Path(temporary)
            raw_root = output_root / "raw"
            raw_root.mkdir()
            cell = build_plan()[0]
            trajectory = raw_root / "run-1.jsonl"
            trajectory.write_text(
                "\n".join(
                    (
                        json.dumps(
                            {
                                "event": "run_completed",
                                "payload": {"record": {}},
                            }
                        ),
                        json.dumps(
                            {"event": "run_failed", "payload": {}}
                        ),
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                find_completed_trajectory(output_root, cell, "abc123", None)
            )
