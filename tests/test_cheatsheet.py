from __future__ import annotations

import inspect
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.agents.client import ModelResponse
from src.config import RunSettings
from src.evaluation.run_exam import execute
from src.studying.cheatsheet import (
    CHEATSHEET_TOOL_CALL_LIMIT,
    CheatsheetSettings,
    FrozenGuideError,
    generate_cheatsheet,
    load_frozen_guide,
)


FIXTURES = Path(__file__).parent / "fixtures"


class FakeClient:
    def __init__(
        self,
        model: str,
        responses: list[ModelResponse],
        *,
        thinking: bool = False,
        max_output_tokens: int = 2_048,
    ) -> None:
        self.model = model
        self.thinking = thinking
        self.max_output_tokens = max_output_tokens
        self._responses = iter(responses)
        self.calls: list[dict] = []

    def create_response(self, **kwargs) -> ModelResponse:
        self.calls.append(kwargs)
        return next(self._responses)


def response(
    *,
    text: str = "",
    outputs: list[dict] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
    continuation_items: list[dict] | None = None,
    requires_followup: bool = False,
    followup_reason: str | None = None,
) -> ModelResponse:
    items = outputs or []
    return ModelResponse(
        output_text=text,
        output_items=items,
        raw={"output": items, "output_text": text},
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        continuation_items=continuation_items,
        requires_followup=requires_followup,
        followup_reason=followup_reason,
    )


def tool_response(index: int) -> ModelResponse:
    return response(
        outputs=[
            {
                "type": "function_call",
                "call_id": f"call-{index}",
                "name": "glob",
                "arguments": json.dumps({"pattern": "**/*.py"}),
            }
        ],
        continuation_items=[
            {
                "type": "ollama_message",
                "message": {"role": "assistant", "content": "tool"},
                "call_ids": [f"call-{index}"],
                "call_names": ["glob"],
                "tool_protocol": "json_action",
            }
        ],
        output_tokens=1,
    )


def study_settings(
    output_root: Path, *, model: str = "fake-gemma"
) -> CheatsheetSettings:
    return CheatsheetSettings(
        repository_path=FIXTURES / "repo",
        output_root=output_root,
        require_source_grounding=False,
        model=model,
        model_digest=None,
        expected_repository_commit=None,
    )


def grading_response() -> ModelResponse:
    return response(
        text=json.dumps(
            {
                "claims": [
                    {
                        "claim_id": "c1",
                        "satisfied": True,
                        "reason": "Correct call.",
                    },
                    {
                        "claim_id": "c2",
                        "satisfied": True,
                        "reason": "Correct value.",
                    },
                ]
            }
        )
    )


class CheatsheetGenerationTest(TestCase):
    def test_generation_is_exam_agnostic_frozen_and_provenanced(self) -> None:
        guide_text = (
            "# Developer guide\n`sample.answer()` is defined in `sample.py` "
            "and returns 42."
        )
        client = FakeClient(
            "fake-gemma",
            [
                response(
                    outputs=[
                        {
                            "type": "function_call",
                            "call_id": "read-1",
                            "name": "read_file",
                            "arguments": json.dumps(
                                {
                                    "path": "sample.py",
                                    "start_line": 1,
                                    "end_line": 3,
                                }
                            ),
                        }
                    ],
                    continuation_items=[
                        {
                            "type": "ollama_message",
                            "message": {"role": "assistant", "content": "tool"},
                            "call_ids": ["read-1"],
                            "call_names": ["read_file"],
                            "tool_protocol": "json_action",
                        }
                    ],
                ),
                response(
                    continuation_items=[
                        {
                            "type": "ollama_message",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "final",
                                        "tool_name": "",
                                        "arguments": {},
                                    }
                                ),
                            },
                            "call_ids": [],
                            "call_names": [],
                            "tool_protocol": "json_action",
                        }
                    ],
                    requires_followup=True,
                    followup_reason="final_signal",
                ),
                response(text=guide_text, output_tokens=40),
            ],
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            guide, path = generate_cheatsheet(
                study_settings(output_root), client=client
            )
            loaded = load_frozen_guide(path)
            events = [
                json.loads(line)
                for line in Path(guide.raw_trajectory_path)
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(loaded, guide)
        self.assertEqual(guide.guide, guide_text)
        self.assertEqual(guide.final_guide_tokens, 40)
        self.assertEqual(guide.files_read, ("sample.py",))
        self.assertEqual(len(guide.tool_calls), 1)
        self.assertEqual(guide.recovery_events, ("final_signal",))
        self.assertFalse(guide.provenance.study_thinking)
        self.assertEqual(guide.provenance.max_tool_calls, 20)
        self.assertEqual(
            [event["event"] for event in events],
            [
                "study_started",
                "model_response",
                "tool_call",
                "model_response",
                "model_followup",
                "model_response",
                "study_completed",
            ],
        )
        first_request = json.dumps(client.calls[0], sort_keys=True)
        fixture = json.loads(
            (FIXTURES / "studybench.jsonl").read_text(encoding="utf-8")
        )
        self.assertNotIn(fixture["question"], first_request)
        self.assertNotIn(fixture["gold_answer"], first_request)
        self.assertNotIn(str(FIXTURES / "studybench.jsonl"), first_request)
        self.assertNotIn("dataset", inspect.signature(generate_cheatsheet).parameters)
        with self.assertRaises(FrozenInstanceError):
            guide.guide = "changed"  # type: ignore[misc]

    def test_over_limit_guide_is_rejected_after_raw_response_is_saved(self) -> None:
        client = FakeClient(
            "fake-gemma",
            [response(text="too long", output_tokens=2_049)],
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            with self.assertRaisesRegex(FrozenGuideError, "exceeds"):
                generate_cheatsheet(study_settings(output_root), client=client)
            trajectory = next((output_root / "raw").glob("*.jsonl"))
            events = [
                json.loads(line)["event"]
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
            artifacts = list((output_root / "studies").rglob("*.json"))
        self.assertEqual(events[-2:], ["model_response", "study_failed"])
        self.assertEqual(artifacts, [])

    def test_study_stops_at_twenty_repository_tool_calls(self) -> None:
        client = FakeClient(
            "fake-gemma",
            [tool_response(index) for index in range(21)],
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            with self.assertRaisesRegex(RuntimeError, "after the tool budget"):
                generate_cheatsheet(study_settings(output_root), client=client)
            trajectory = next((output_root / "raw").glob("*.jsonl"))
            events = [
                json.loads(line)["event"]
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(events.count("tool_call"), CHEATSHEET_TOOL_CALL_LIMIT)
        self.assertEqual(events[-1], "study_failed")

    def test_thinking_enabled_client_is_rejected(self) -> None:
        client = FakeClient(
            "fake-gemma",
            [response(text="unused")],
            thinking=True,
        )
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FrozenGuideError, "thinking disabled"):
                generate_cheatsheet(
                    study_settings(Path(directory) / "results"), client=client
                )
        self.assertEqual(client.calls, [])

    def test_modified_guide_fails_hash_validation(self) -> None:
        client = FakeClient(
            "fake-gemma",
            [response(text="Original guide", output_tokens=3)],
        )
        with TemporaryDirectory() as directory:
            _, path = generate_cheatsheet(
                study_settings(Path(directory) / "results"), client=client
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["guide"] = "Modified guide"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(FrozenGuideError, "SHA-256"):
                load_frozen_guide(path)


class CheatsheetEvaluationTest(TestCase):
    def test_same_guide_is_reused_across_questions_modes_and_budgets(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output_root = root / "results"
            study_client = FakeClient(
                "fake-gemma",
                [response(text="Frozen guide from source.", output_tokens=5)],
            )
            guide, guide_path = generate_cheatsheet(
                study_settings(output_root), client=study_client
            )
            original = json.loads(
                (FIXTURES / "studybench.jsonl").read_text(encoding="utf-8")
            )
            second = {
                **original,
                "id": "fixture-2",
                "question": "What value does the sample answer function return?",
            }
            dataset_path = root / "two-questions.jsonl"
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in (original, second)) + "\n",
                encoding="utf-8",
            )

            records = []
            answer_calls = []
            for max_tool_iterations in (0, 5, 20):
                for evaluation_thinking in (False, True):
                    answer_client = FakeClient(
                        "fake-gemma",
                        [
                            response(text="Call answer; it returns 42."),
                            response(text="Call answer; it returns 42."),
                        ],
                        thinking=evaluation_thinking,
                    )
                    grader_client = FakeClient(
                        "fake-grader",
                        [grading_response(), grading_response()],
                    )
                    settings = RunSettings(
                        dataset_path=dataset_path,
                        repository_path=FIXTURES / "repo",
                        output_root=output_root,
                        model="fake-gemma",
                        grader_model="fake-grader",
                        condition="cheatsheet",
                        question_limit=2,
                        max_tool_iterations=max_tool_iterations,
                        evaluation_thinking=evaluation_thinking,
                        ollama_model_digest=None,
                        expected_repository_commit=None,
                        expected_dataset_revision=None,
                        guide_path=guide_path,
                    )
                    records.extend(
                        execute(
                            settings,
                            answer_client=answer_client,
                            grader_client=grader_client,
                        )
                    )
                    answer_calls.extend(answer_client.calls)

        self.assertEqual(len(records), 12)
        self.assertEqual(
            {record.metadata["guide_sha256"] for record in records},
            {guide.guide_sha256},
        )
        self.assertEqual(
            {record.condition for record in records}, {"cheatsheet"}
        )
        self.assertEqual(
            {record.evaluation_thinking for record in records}, {False, True}
        )
        self.assertEqual(
            {record.max_tool_iterations for record in records}, {0, 5, 20}
        )
        for call in answer_calls:
            content = call["input_items"][0]["content"]
            self.assertIn(guide.guide, content)
            self.assertIn(guide.guide_sha256, content)

    def test_frozen_guide_is_loaded_before_benchmark_items(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study_client = FakeClient(
                "fake-gemma",
                [response(text="Frozen guide from source.", output_tokens=5)],
            )
            guide, guide_path = generate_cheatsheet(
                study_settings(root / "results"), client=study_client
            )
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=root / "results",
                model="fake-gemma",
                grader_model="fake-grader",
                condition="cheatsheet",
                ollama_model_digest=None,
                expected_repository_commit=None,
                expected_dataset_revision=None,
                guide_path=guide_path,
            )
            order: list[str] = []

            def load_guide(_path: Path):
                order.append("guide")
                return guide

            def load_benchmark(*_args, **_kwargs):
                order.append("benchmark")
                return []

            with (
                patch(
                    "src.evaluation.run_exam.load_frozen_guide",
                    side_effect=load_guide,
                ),
                patch(
                    "src.evaluation.run_exam.load_items",
                    side_effect=load_benchmark,
                ),
            ):
                records = execute(
                    settings,
                    answer_client=FakeClient("fake-gemma", []),
                    grader_client=FakeClient("fake-grader", []),
                )

        self.assertEqual(records, [])
        self.assertEqual(order, ["guide", "benchmark"])
