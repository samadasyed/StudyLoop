from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.agents.client import ModelResponse, OllamaResponseError
from src.config import RunSettings
from src.evaluation.run_exam import execute


FIXTURES = Path(__file__).parent / "fixtures"


class FakeClient:
    def __init__(self, model: str, responses: list[ModelResponse]) -> None:
        self.model = model
        self._responses = iter(responses)
        self.calls = []

    def create_response(self, **kwargs) -> ModelResponse:
        self.calls.append(kwargs)
        return next(self._responses)


class RawFailureClient:
    model = "fake-answer-model"

    def create_response(self, **kwargs) -> ModelResponse:
        raise OllamaResponseError(
            "invalid local response",
            raw={"message": {"role": "assistant", "content": "{}"}},
        )


def response(
    *,
    text: str = "",
    outputs: list[dict] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
    thinking: str = "",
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
        thinking_text=thinking,
        requires_followup=requires_followup,
        followup_reason=followup_reason,
    )


class RunExamTest(TestCase):
    def test_second_empty_final_response_fails_and_is_preserved(self) -> None:
        empty_final = response(
            continuation_items=[
                {
                    "type": "ollama_message",
                    "message": {
                        "role": "assistant",
                        "content": "",
                    },
                    "call_ids": [],
                    "call_names": [],
                    "tool_protocol": "json_action",
                }
            ],
            requires_followup=True,
            followup_reason="empty_final",
        )
        answer_client = FakeClient(
            "fake-answer-model",
            [empty_final, empty_final],
        )
        grader_client = FakeClient("unused-grader", [])
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=output_root,
                model=answer_client.model,
                grader_model=grader_client.model,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            with self.assertRaisesRegex(
                RuntimeError, "no visible response after the allowed follow-up"
            ):
                execute(
                    settings,
                    answer_client=answer_client,
                    grader_client=grader_client,
                )
            trajectory = next((output_root / "raw").glob("*.jsonl"))
            events = [
                json.loads(line)["event"]
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(answer_client.calls), 2)
        self.assertEqual(events[-1], "run_failed")

    def test_empty_final_response_gets_one_plain_text_followup(self) -> None:
        answer_client = FakeClient(
            "fake-answer-model",
            [
                response(
                    continuation_items=[
                        {
                            "type": "ollama_message",
                            "message": {
                                "role": "assistant",
                                "content": "",
                            },
                            "call_ids": [],
                            "call_names": [],
                            "tool_protocol": "json_action",
                        }
                    ],
                    requires_followup=True,
                    followup_reason="empty_final",
                ),
                response(text="Call `answer()`; it returns 42."),
            ],
        )
        grader_client = FakeClient(
            "fake-grader-model",
            [
                response(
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
            ],
        )
        with TemporaryDirectory() as directory:
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=Path(directory) / "results",
                model=answer_client.model,
                grader_model=grader_client.model,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            record = execute(
                settings,
                answer_client=answer_client,
                grader_client=grader_client,
            )[0]
        self.assertEqual(record.score_lenient, 100.0)
        self.assertEqual(len(answer_client.calls), 2)
        self.assertIn(
            {"type": "ollama_control", "thinking": False},
            answer_client.calls[1]["input_items"],
        )

    def test_embedded_final_signal_still_uses_plain_text_followup(self) -> None:
        answer_client = FakeClient(
            "fake-answer-model",
            [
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
                    followup_reason="final_signal_with_discarded_content",
                ),
                response(text="Call `answer()`; it returns 42."),
            ],
        )
        grader_client = FakeClient(
            "fake-grader-model",
            [
                response(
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
            ],
        )
        with TemporaryDirectory() as directory:
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=Path(directory) / "results",
                model=answer_client.model,
                grader_model=grader_client.model,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            record = execute(
                settings,
                answer_client=answer_client,
                grader_client=grader_client,
            )[0]
        self.assertEqual(record.score_lenient, 100.0)
        self.assertEqual(len(answer_client.calls), 2)
        self.assertTrue(
            any(
                "complete final answer as plain text" in item.get("content", "")
                for item in answer_client.calls[1]["input_items"]
            )
        )

    def test_one_question_runs_end_to_end(self) -> None:
        answer_client = FakeClient(
            "fake-answer-model",
            [
                response(
                    outputs=[
                        {
                            "type": "function_call",
                            "call_id": "call-1",
                            "name": "read_file",
                            "arguments": json.dumps(
                                {
                                    "path": "sample.py",
                                    "start_line": 1,
                                    "end_line": 3,
                                }
                            ),
                        }
                    ]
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
                response(
                    text=(
                        "Use `from sample import answer`, then call `answer()`; "
                        "it returns `42`."
                    )
                ),
            ],
        )
        grader_client = FakeClient(
            "fake-grader-model",
            [
                response(
                    text=json.dumps(
                        {
                            "claims": [
                                {
                                    "claim_id": "c1",
                                    "satisfied": True,
                                    "reason": "Correct import and call.",
                                },
                                {
                                    "claim_id": "c2",
                                    "satisfied": True,
                                    "reason": "Correct return value.",
                                },
                            ]
                        }
                    )
                )
            ],
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=output_root,
                model=answer_client.model,
                grader_model=grader_client.model,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            records = execute(
                settings,
                answer_client=answer_client,
                grader_client=grader_client,
            )
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record.score_lenient, 100.0)
            self.assertEqual(record.score_strict, 100.0)
            self.assertEqual(record.input_tokens, 30)
            self.assertEqual(record.output_tokens, 15)
            self.assertEqual(record.max_prompt_tokens, 10)
            self.assertFalse(record.evaluation_thinking)
            self.assertFalse(record.study_thinking)
            self.assertEqual(record.files_read, ["sample.py"])
            trajectory = output_root / "raw" / f"{record.run_id}.jsonl"
            events = [
                json.loads(line)["event"]
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                events,
                [
                    "run_started",
                    "model_response",
                    "tool_call",
                    "model_response",
                    "model_followup",
                    "model_response",
                    "grader_response",
                    "run_completed",
                ],
            )
            first_event = json.loads(
                trajectory.read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(
                first_event["payload"]["question"],
                "How do I call the sample answer function?",
            )
            self.assertEqual(
                first_event["payload"]["metadata"]["answerer_settings"][
                    "timeout_seconds"
                ],
                900.0,
            )
            with (output_root / "scores.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["score_strict"], "100.0")
            self.assertNotIn("gold_answer", answer_client.calls[0]["input_items"][0])
            self.assertEqual(
                grader_client.calls[0]["response_format"]["name"],
                "studybench_grade",
            )
            self.assertNotIn("tools", grader_client.calls[0])

    def test_thinking_is_logged_but_not_sent_to_grader(self) -> None:
        answer_client = FakeClient(
            "fake-answer-model",
            [
                response(
                    thinking="private Gemma reasoning",
                    continuation_items=[
                        {
                            "type": "ollama_message",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "thinking": "private Gemma reasoning",
                            },
                            "call_ids": [],
                            "call_names": [],
                            "tool_protocol": "json_action",
                        }
                    ],
                    requires_followup=True,
                    followup_reason="thinking_without_action",
                ),
                response(
                    text="Call `answer()`; it returns 42.",
                    thinking="short follow-up reasoning",
                )
            ],
        )
        grader_client = FakeClient(
            "fake-grader-model",
            [
                response(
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
            ],
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=output_root,
                model=answer_client.model,
                grader_model=grader_client.model,
                evaluation_thinking=True,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            record = execute(
                settings,
                answer_client=answer_client,
                grader_client=grader_client,
            )[0]
            self.assertTrue(record.evaluation_thinking)
            self.assertIn("-base-think-", record.run_id)
            self.assertEqual(
                record.metadata["answerer_thinking_output_chars"],
                len("private Gemma reasoning")
                + len("short follow-up reasoning"),
            )
            trajectory = output_root / "raw" / f"{record.run_id}.jsonl"
            events = [
                json.loads(line)
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
            self.assertIn("model_thinking", [event["event"] for event in events])
            self.assertIn("model_followup", [event["event"] for event in events])
            self.assertEqual(len(answer_client.calls), 2)
            retry_items = answer_client.calls[1]["input_items"]
            self.assertTrue(
                any(
                    "Return the required JSON action" in item.get("content", "")
                    for item in retry_items
                )
            )
            self.assertIn(
                {"type": "ollama_control", "thinking": False},
                retry_items,
            )
            grader_payload = grader_client.calls[0]["input_items"][0]["content"]
            self.assertNotIn("private Gemma reasoning", grader_payload)
            self.assertNotIn("evaluation_thinking", grader_payload)

    def test_failed_run_is_preserved(self) -> None:
        answer_client = FakeClient(
            "fake-answer-model",
            [response()],
        )
        grader_client = FakeClient("unused-grader", [])
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=output_root,
                model=answer_client.model,
                grader_model=grader_client.model,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            with self.assertRaisesRegex(RuntimeError, "neither a tool call"):
                execute(
                    settings,
                    answer_client=answer_client,
                    grader_client=grader_client,
                )
            logs = list((output_root / "raw").glob("*.jsonl"))
            self.assertEqual(len(logs), 1)
            events = [
                json.loads(line)["event"]
                for line in logs[0].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(events[-1], "run_failed")

    def test_parse_failure_logs_raw_response_before_failure(self) -> None:
        grader_client = FakeClient("unused-grader", [])
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=output_root,
                model=RawFailureClient.model,
                grader_model=grader_client.model,
                expected_repository_commit=None,
                expected_dataset_revision=None,
            )
            with self.assertRaises(OllamaResponseError):
                execute(
                    settings,
                    answer_client=RawFailureClient(),
                    grader_client=grader_client,
                )
            log = next((output_root / "raw").glob("*.jsonl"))
            rows = [
                json.loads(line)
                for line in log.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [row["event"] for row in rows[-2:]],
                ["model_response", "run_failed"],
            )
            self.assertEqual(
                rows[-2]["payload"]["raw"]["message"]["content"], "{}"
            )
