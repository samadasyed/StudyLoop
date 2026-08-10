from __future__ import annotations

import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import src.studying.studyloop as studyloop_module
from src.agents.client import ModelResponse
from src.config import RunSettings
from src.evaluation.run_exam import execute
from src.studying.cheatsheet import CheatsheetSettings, generate_cheatsheet
from src.studying.guides import FrozenGuideError, load_frozen_guide
from src.studying.studyloop import (
    STUDYLOOP_STAGE_BUDGETS,
    StudyLoopSettings,
    generate_studyloop_guide,
)


FIXTURES = Path(__file__).parent / "fixtures"
QUESTIONS = {
    "questions": [
        "How does abstraction one work?",
        "How do components one and two interact?",
        "What is the correct public API usage?",
        "Where is the primary responsibility boundary?",
        "What failure mode should callers handle?",
        "Which edge case changes normal behavior?",
        "How do two similar concepts differ?",
        "Which execution flow connects the major components?",
    ]
}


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


def tool_response(index: int, *, name: str = "read_file") -> ModelResponse:
    arguments = (
        {"path": "sample.py", "start_line": 1, "end_line": 3}
        if name == "read_file"
        else {"pattern": "**/*.py"}
    )
    return response(
        outputs=[
            {
                "type": "function_call",
                "call_id": f"call-{index}",
                "name": name,
                "arguments": json.dumps(arguments),
            }
        ],
        continuation_items=[
            {
                "type": "ollama_message",
                "message": {"role": "assistant", "content": "tool"},
                "call_ids": [f"call-{index}"],
                "call_names": [name],
                "tool_protocol": "json_action",
            }
        ],
        output_tokens=1,
    )


def settings(output_root: Path) -> StudyLoopSettings:
    return StudyLoopSettings(
        repository_path=FIXTURES / "repo",
        output_root=output_root,
        require_source_grounding=False,
        model="fake-gemma",
        model_digest=None,
        expected_repository_commit=None,
    )


def successful_responses(*, final_tokens: int = 40) -> list[ModelResponse]:
    grounded = {
        "answers": [
            {
                "question": question,
                "answer": (
                    "GROUNDED_ONLY: source-backed answer from sample.py."
                    if index == 0
                    else f"Source-backed answer {index + 1} from sample.py."
                ),
            }
            for index, question in enumerate(QUESTIONS["questions"])
        ]
    }
    return [
        response(text="SURVEY_ONLY: sample.py defines the central function."),
        response(text="CONCEPT_MAP_ONLY: caller -> sample.answer."),
        response(text=json.dumps(QUESTIONS)),
        tool_response(1),
        response(text=json.dumps(grounded)),
        tool_response(2),
        response(text="CRITIQUE_ONLY: retain the source-grounded return value."),
        response(
            text="FINAL_GUIDE_ONLY: `sample.answer()` returns 42.",
            output_tokens=final_tokens,
        ),
    ]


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


class StudyLoopGenerationTest(TestCase):
    def test_grounded_final_followup_reasserts_raw_json_contract(self) -> None:
        responses = successful_responses()
        responses.insert(
            4,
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
        )
        client = FakeClient("fake-gemma", responses)
        with TemporaryDirectory() as directory:
            generate_studyloop_guide(
                settings(Path(directory) / "results"), client=client
            )
        grounded_followup_items = client.calls[5]["input_items"]
        self.assertTrue(
            any(
                "Return only the complete raw JSON object" in item.get(
                    "content", ""
                )
                for item in grounded_followup_items
            )
        )

    def test_structured_stages_accept_one_complete_json_code_fence(self) -> None:
        questions_text = json.dumps(QUESTIONS, indent=2)
        parsed_questions = studyloop_module._parse_self_questions(
            f"```json\n{questions_text}\n```"
        )
        self.assertEqual(parsed_questions, tuple(QUESTIONS["questions"]))

        answers = {
            "answers": [
                {"question": question, "answer": f"Answer {index}."}
                for index, question in enumerate(parsed_questions, start=1)
            ]
        }
        parsed_answers = studyloop_module._parse_grounded_answers(
            f"```json\n{json.dumps(answers, indent=2)}\n```",
            parsed_questions,
        )
        self.assertEqual(len(parsed_answers), 8)
        with self.assertRaisesRegex(FrozenGuideError, "complete json code fence"):
            studyloop_module._parse_self_questions(
                f"```json\n{questions_text}"
            )

    def test_fixed_pipeline_records_every_stage_and_source_use(self) -> None:
        client = FakeClient("fake-gemma", successful_responses())
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            guide, path = generate_studyloop_guide(
                settings(output_root), client=client
            )
            loaded = load_frozen_guide(path)
            events = [
                json.loads(line)
                for line in Path(guide.raw_trajectory_path)
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(loaded, guide)
        self.assertEqual(guide.condition, "studyloop")
        self.assertEqual(
            [stage.name for stage in guide.stages],
            [
                "survey",
                "concept_map",
                "self_questions",
                "grounded_answers",
                "critique",
                "revision",
            ],
        )
        self.assertEqual(guide.provenance.stage_tool_budgets, STUDYLOOP_STAGE_BUDGETS)
        self.assertEqual(len(guide.provenance.study_prompt_hashes), 6)
        self.assertEqual(
            json.loads(guide.provenance.method_settings_json),
            {
                "self_question_count": 8,
                "treatment_protocol": "source-grounded-v2",
            },
        )
        self.assertEqual(len(guide.tool_calls), 2)
        self.assertEqual(guide.files_read, ("sample.py",))
        self.assertEqual(
            guide.stages[3].files_read,
            ("sample.py",),
        )
        self.assertEqual(guide.stages[4].files_read, ("sample.py",))
        self.assertEqual(guide.final_guide_tokens, 40)
        self.assertEqual(
            [
                event["payload"]["stage"]
                for event in events
                if event["event"] == "stage_completed"
            ],
            [stage.name for stage in guide.stages],
        )
        stage_starts = {
            event["payload"]["stage"]: event["payload"]["max_tool_calls"]
            for event in events
            if event["event"] == "stage_started"
        }
        self.assertEqual(
            stage_starts,
            {
                "survey": 5,
                "concept_map": 0,
                "self_questions": 0,
                "grounded_answers": 12,
                "critique": 3,
                "revision": 0,
            },
        )
        self.assertIsNotNone(client.calls[0]["tools"])
        self.assertIsNone(client.calls[1]["tools"])
        self.assertIsNone(client.calls[2]["tools"])
        self.assertIsNotNone(client.calls[3]["tools"])
        self.assertIsNotNone(client.calls[5]["tools"])
        self.assertIsNone(client.calls[7]["tools"])

    def test_generator_has_no_benchmark_interface_or_import(self) -> None:
        client = FakeClient("fake-gemma", successful_responses())
        with TemporaryDirectory() as directory:
            generate_studyloop_guide(
                settings(Path(directory) / "results"), client=client
            )
        request_text = json.dumps(client.calls, sort_keys=True)
        fixture = json.loads(
            (FIXTURES / "studybench.jsonl").read_text(encoding="utf-8")
        )
        self.assertNotIn(fixture["question"], request_text)
        self.assertNotIn(fixture["gold_answer"], request_text)
        self.assertNotIn(
            "dataset", inspect.signature(generate_studyloop_guide).parameters
        )
        self.assertNotIn("src.evaluation", inspect.getsource(studyloop_module))

    def test_self_question_parse_failure_preserves_raw_stage_failure(self) -> None:
        client = FakeClient(
            "fake-gemma",
            [
                response(text="survey"),
                response(text="concept map"),
                response(text=json.dumps({"questions": ["only one"]})),
            ],
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            with self.assertRaisesRegex(FrozenGuideError, "exactly 8"):
                generate_studyloop_guide(settings(output_root), client=client)
            trajectory = next((output_root / "raw").glob("*.jsonl"))
            events = [
                json.loads(line)
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(
            [event["event"] for event in events[-3:]],
            ["model_response", "stage_failed", "study_failed"],
        )
        self.assertEqual(events[-2]["payload"]["stage"], "self_questions")
        self.assertEqual(
            events[-1]["payload"]["completed_stages"],
            ["survey", "concept_map"],
        )

    def test_survey_stops_at_its_five_call_budget(self) -> None:
        client = FakeClient(
            "fake-gemma", [tool_response(index, name="glob") for index in range(6)]
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            with self.assertRaisesRegex(RuntimeError, "after the tool budget"):
                generate_studyloop_guide(settings(output_root), client=client)
            trajectory = next((output_root / "raw").glob("*.jsonl"))
            events = [
                json.loads(line)
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(
            sum(event["event"] == "tool_call" for event in events), 5
        )
        self.assertEqual(events[-2]["event"], "stage_failed")
        self.assertEqual(events[-1]["event"], "study_failed")

    def test_over_limit_revision_is_rejected_and_retained(self) -> None:
        client = FakeClient(
            "fake-gemma", successful_responses(final_tokens=2_049)
        )
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "results"
            with self.assertRaisesRegex(FrozenGuideError, "exceeds"):
                generate_studyloop_guide(settings(output_root), client=client)
            trajectory = next((output_root / "raw").glob("*.jsonl"))
            events = [
                json.loads(line)["event"]
                for line in trajectory.read_text(encoding="utf-8").splitlines()
            ]
            artifacts = list((output_root / "studies").rglob("*.json"))
        self.assertEqual(
            events[-3:], ["model_response", "stage_failed", "study_failed"]
        )
        self.assertEqual(artifacts, [])


class StudyLoopFairnessTest(TestCase):
    def test_only_final_guide_reaches_evaluation(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            guide, guide_path = generate_studyloop_guide(
                settings(root / "results"),
                client=FakeClient("fake-gemma", successful_responses()),
            )
            answer_client = FakeClient(
                "fake-gemma",
                [response(text="Call answer; it returns 42.")],
            )
            grader_client = FakeClient("fake-grader", [grading_response()])
            run_settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=root / "results",
                model="fake-gemma",
                grader_model="fake-grader",
                condition="studyloop",
                ollama_model_digest=None,
                expected_repository_commit=None,
                expected_dataset_revision=None,
                guide_path=guide_path,
            )
            record = execute(
                run_settings,
                answer_client=answer_client,
                grader_client=grader_client,
            )[0]

        evaluation_input = answer_client.calls[0]["input_items"][0]["content"]
        self.assertIn("FINAL_GUIDE_ONLY", evaluation_input)
        self.assertNotIn("SURVEY_ONLY", evaluation_input)
        self.assertNotIn("CONCEPT_MAP_ONLY", evaluation_input)
        self.assertNotIn("GROUNDED_ONLY", evaluation_input)
        self.assertNotIn("CRITIQUE_ONLY", evaluation_input)
        self.assertEqual(record.metadata["guide_sha256"], guide.guide_sha256)
        grader_input = grader_client.calls[0]["input_items"][0]["content"]
        self.assertNotIn("FINAL_GUIDE_ONLY", grader_input)
        self.assertNotIn("studyloop", grader_input.lower())

    def test_cheatsheet_and_studyloop_share_fixed_fairness_controls(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            common = {
                "repository_path": FIXTURES / "repo",
                "output_root": root / "results",
                "model": "fake-gemma",
                "model_digest": None,
                "expected_repository_commit": None,
            }
            cheatsheet, cheatsheet_path = generate_cheatsheet(
                CheatsheetSettings(**common),
                client=FakeClient(
                    "fake-gemma", [response(text="Cheatsheet final guide.")]
                ),
            )
            studyloop, studyloop_path = generate_studyloop_guide(
                StudyLoopSettings(**common),
                client=FakeClient("fake-gemma", successful_responses()),
            )
            evaluation_calls = {}
            for condition, guide_path in (
                ("cheatsheet", cheatsheet_path),
                ("studyloop", studyloop_path),
            ):
                answer_client = FakeClient(
                    "fake-gemma",
                    [response(text="Call answer; it returns 42.")],
                )
                execute(
                    RunSettings(
                        dataset_path=FIXTURES / "studybench.jsonl",
                        repository_path=FIXTURES / "repo",
                        output_root=root / "results",
                        model="fake-gemma",
                        grader_model="fake-grader",
                        condition=condition,
                        ollama_model_digest=None,
                        expected_repository_commit=None,
                        expected_dataset_revision=None,
                        guide_path=guide_path,
                    ),
                    answer_client=answer_client,
                    grader_client=FakeClient(
                        "fake-grader", [grading_response()]
                    ),
                )
                evaluation_calls[condition] = answer_client.calls[0]

        for field in (
            "source_commit",
            "model",
            "model_digest",
            "context_length",
            "temperature",
            "seed",
            "max_output_tokens",
            "max_tool_output_chars",
            "max_tool_calls",
            "study_thinking",
        ):
            self.assertEqual(
                getattr(cheatsheet.provenance, field),
                getattr(studyloop.provenance, field),
            )
        self.assertEqual(
            sum(
                item.max_tool_calls
                for item in cheatsheet.provenance.stage_tool_budgets
            ),
            20,
        )
        self.assertEqual(
            sum(
                item.max_tool_calls
                for item in studyloop.provenance.stage_tool_budgets
            ),
            20,
        )
        self.assertLessEqual(cheatsheet.final_guide_tokens, 2_048)
        self.assertLessEqual(studyloop.final_guide_tokens, 2_048)
        self.assertEqual(
            evaluation_calls["cheatsheet"]["instructions"],
            evaluation_calls["studyloop"]["instructions"],
        )
        self.assertEqual(
            evaluation_calls["cheatsheet"]["tools"],
            evaluation_calls["studyloop"]["tools"],
        )

    def test_evaluation_rejects_guide_from_the_other_condition(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, cheatsheet_path = generate_cheatsheet(
                CheatsheetSettings(
                    repository_path=FIXTURES / "repo",
                    output_root=root / "results",
                    model="fake-gemma",
                    model_digest=None,
                    expected_repository_commit=None,
                ),
                client=FakeClient(
                    "fake-gemma", [response(text="Cheatsheet final guide.")]
                ),
            )
            run_settings = RunSettings(
                dataset_path=FIXTURES / "studybench.jsonl",
                repository_path=FIXTURES / "repo",
                output_root=root / "results",
                model="fake-gemma",
                grader_model="fake-grader",
                condition="studyloop",
                ollama_model_digest=None,
                expected_repository_commit=None,
                expected_dataset_revision=None,
                guide_path=cheatsheet_path,
            )
            with self.assertRaisesRegex(FrozenGuideError, "condition"):
                execute(
                    run_settings,
                    answer_client=FakeClient("fake-gemma", []),
                    grader_client=FakeClient("fake-grader", []),
                )
