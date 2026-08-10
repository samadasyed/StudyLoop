from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from src.agents.client import ModelClient, OllamaChatClient, OllamaError
from src.agents.react_agent import run_agent
from src.agents.tools import RepositoryTools
from src.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_MODEL_DIGEST,
    DSPY_COMMIT,
    ConfigurationError,
    git_revision,
    optional_git_revision,
    prompt_text,
    require_clean_git,
    require_loopback_url,
    sha256_text,
)
from src.logging.trajectory import TrajectoryLogger
from src.studying.guides import (
    FROZEN_GUIDE_SCHEMA_VERSION,
    FROZEN_GUIDE_TOKEN_LIMIT,
    STUDY_TOOL_CALL_LIMIT,
    FrozenGuide,
    FrozenGuideError,
    FrozenPromptHash,
    FrozenStageBudget,
    FrozenStudyStage,
    GuideProvenance,
    freeze_tool_calls,
    write_frozen_guide,
    validate_source_grounding,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STUDYLOOP_SELF_QUESTION_COUNT = 8
STUDYLOOP_STAGE_BUDGETS = (
    FrozenStageBudget(name="survey", max_tool_calls=5),
    FrozenStageBudget(name="concept_map", max_tool_calls=0),
    FrozenStageBudget(name="self_questions", max_tool_calls=0),
    FrozenStageBudget(name="grounded_answers", max_tool_calls=12),
    FrozenStageBudget(name="critique", max_tool_calls=3),
    FrozenStageBudget(name="revision", max_tool_calls=0),
)
STUDYLOOP_PROMPT_PATHS = {
    "survey": PROJECT_ROOT / "prompts/studyloop_survey.txt",
    "concept_map": PROJECT_ROOT / "prompts/studyloop_concept_map.txt",
    "self_questions": PROJECT_ROOT / "prompts/studyloop_self_questions.txt",
    "grounded_answers": PROJECT_ROOT / "prompts/studyloop_grounded_answers.txt",
    "critique": PROJECT_ROOT / "prompts/studyloop_critique.txt",
    "revision": PROJECT_ROOT / "prompts/studyloop_revision.txt",
}
SURVEY_REQUEST = (
    "Inspect the available repository and produce the source-grounded survey "
    "described in the instructions."
)
GROUNDED_ANSWERS_FINAL_FOLLOWUP = (
    "Return only the complete raw JSON object required by the grounded-answer "
    "stage instructions. Do not use Markdown fences or explanatory prose."
)


@dataclass(frozen=True)
class StudyLoopSettings:
    repository_path: Path
    output_root: Path
    model: str = DEFAULT_OLLAMA_MODEL
    model_digest: str | None = DEFAULT_OLLAMA_MODEL_DIGEST
    expected_repository_commit: str | None = DSPY_COMMIT
    context_length: int = 32_768
    temperature: float = 0.0
    seed: int = 42
    max_output_tokens: int = FROZEN_GUIDE_TOKEN_LIMIT
    max_tool_output_chars: int = 4_000
    study_thinking: bool = False
    require_source_grounding: bool = True
    self_question_count: int = STUDYLOOP_SELF_QUESTION_COUNT
    stage_budgets: tuple[FrozenStageBudget, ...] = STUDYLOOP_STAGE_BUDGETS

    def validate(self, *, require_frozen_model: bool) -> None:
        if not self.repository_path.is_dir():
            raise ConfigurationError(
                f"Repository directory does not exist: {self.repository_path}"
            )
        if self.expected_repository_commit:
            actual = git_revision(self.repository_path)
            if actual != self.expected_repository_commit:
                raise ConfigurationError(
                    "DSPy repository revision mismatch: "
                    f"expected {self.expected_repository_commit}, got {actual}"
                )
            require_clean_git(self.repository_path, label="DSPy repository")
        if require_frozen_model and self.model != DEFAULT_OLLAMA_MODEL:
            raise ConfigurationError(
                f"The frozen study model is {DEFAULT_OLLAMA_MODEL}; "
                f"received {self.model}"
            )
        if (
            require_frozen_model
            and self.model_digest != DEFAULT_OLLAMA_MODEL_DIGEST
        ):
            raise ConfigurationError(
                "StudyLoop requires the frozen Gemma model digest"
            )
        if self.study_thinking:
            raise ConfigurationError(
                "The primary protocol fixes study_thinking=false"
            )
        if self.self_question_count != STUDYLOOP_SELF_QUESTION_COUNT:
            raise ConfigurationError("StudyLoop must generate exactly 8 questions")
        if self.stage_budgets != STUDYLOOP_STAGE_BUDGETS:
            raise ConfigurationError(
                "StudyLoop must use the frozen 5/12/3 stage allocation"
            )
        if sum(item.max_tool_calls for item in self.stage_budgets) != 20:
            raise ConfigurationError("StudyLoop stage budgets must total 20")
        if self.max_output_tokens != FROZEN_GUIDE_TOKEN_LIMIT:
            raise ConfigurationError(
                "StudyLoop must use the frozen 2048-token output limit"
            )
        if self.context_length != 32_768:
            raise ConfigurationError("StudyLoop context must be 32768 tokens")
        if self.temperature != 0.0 or self.seed != 42:
            raise ConfigurationError("StudyLoop must use temperature 0 and seed 42")
        if self.max_tool_output_chars != 4_000:
            raise ConfigurationError(
                "StudyLoop tool output must be capped at 4000 characters"
            )
        for path in STUDYLOOP_PROMPT_PATHS.values():
            prompt_text(path)


def generate_studyloop_guide(
    settings: StudyLoopSettings,
    *,
    client: ModelClient,
    require_frozen_model: bool = False,
) -> tuple[FrozenGuide, Path]:
    """Run the fixed six-stage study process without accepting benchmark data."""

    settings.validate(require_frozen_model=require_frozen_model)
    if client.model != settings.model:
        raise FrozenGuideError(
            "Study client model mismatch: "
            f"expected {settings.model}, got {client.model}"
        )
    if getattr(client, "thinking", None) is not False:
        raise FrozenGuideError("StudyLoop generation requires thinking disabled")
    if getattr(client, "max_output_tokens", None) != settings.max_output_tokens:
        raise FrozenGuideError(
            "Study client output limit does not match the frozen guide limit"
        )

    prompts = {
        name: prompt_text(path) for name, path in STUDYLOOP_PROMPT_PATHS.items()
    }
    prompt_hashes = tuple(
        FrozenPromptHash(name=name, sha256=sha256_text(prompts[name]))
        for name in STUDYLOOP_PROMPT_PATHS
    )
    study_id = _study_id()
    trajectory_path = settings.output_root / "raw" / f"{study_id}.jsonl"
    artifact_path = (
        settings.output_root / "studies" / "studyloop" / f"{study_id}.json"
    )
    logger = TrajectoryLogger(trajectory_path)
    started = time.monotonic()
    source_commit = settings.expected_repository_commit
    stages: list[FrozenStudyStage] = []

    logger.write(
        "study_started",
        {
            "study_id": study_id,
            "condition": "studyloop",
            "study_prompt_hashes": {
                item.name: item.sha256 for item in prompt_hashes
            },
            "repository_commit": source_commit,
            "model": client.model,
            "model_digest": settings.model_digest,
            "study_thinking": settings.study_thinking,
            "stage_tool_budgets": [
                {
                    "name": item.name,
                    "max_tool_calls": item.max_tool_calls,
                }
                for item in settings.stage_budgets
            ],
            "self_question_count": settings.self_question_count,
            "guide_token_limit": settings.max_output_tokens,
        },
    )

    try:
        survey = _run_stage(
            name="survey",
            question=SURVEY_REQUEST,
            instructions=prompts["survey"],
            max_tool_calls=5,
            settings=settings,
            client=client,
            logger=logger,
            minimum_distinct_reads=(
                2 if settings.require_source_grounding and require_frozen_model else 0
            ),
        )
        stages.append(survey)

        concept_map = _run_stage(
            name="concept_map",
            question=_artifact_input(repository_survey=survey.output),
            instructions=prompts["concept_map"],
            max_tool_calls=0,
            settings=settings,
            client=client,
            logger=logger,
        )
        stages.append(concept_map)

        self_questions = _run_stage(
            name="self_questions",
            question=_artifact_input(
                repository_survey=survey.output,
                concept_map=concept_map.output,
            ),
            instructions=prompts["self_questions"],
            max_tool_calls=0,
            settings=settings,
            client=client,
            logger=logger,
            output_validator=_parse_self_questions,
        )
        stages.append(self_questions)
        questions = _parse_self_questions(self_questions.output)
        question_payload = json.dumps(
            {"questions": list(questions)}, ensure_ascii=False
        )

        grounded_answers = _run_stage(
            name="grounded_answers",
            question=_artifact_input(
                repository_survey=survey.output,
                concept_map=concept_map.output,
                self_questions=question_payload,
            ),
            instructions=prompts["grounded_answers"],
            max_tool_calls=12,
            settings=settings,
            client=client,
            logger=logger,
            output_validator=lambda text: _parse_grounded_answers(
                text, questions
            ),
            final_followup_prompt=GROUNDED_ANSWERS_FINAL_FOLLOWUP,
            minimum_distinct_reads=(
                4 if settings.require_source_grounding and require_frozen_model else 0
            ),
            excluded_read_paths={
                str(json.loads(call.arguments_json).get("path"))
                for call in survey.tool_calls
                if call.name == "read_file" and call.error is None
            },
        )
        stages.append(grounded_answers)

        critique = _run_stage(
            name="critique",
            question=_artifact_input(
                repository_survey=survey.output,
                concept_map=concept_map.output,
                self_questions=question_payload,
                grounded_answers=grounded_answers.output,
            ),
            instructions=prompts["critique"],
            max_tool_calls=3,
            settings=settings,
            client=client,
            logger=logger,
        )
        stages.append(critique)

        revision = _run_stage(
            name="revision",
            question=_artifact_input(
                repository_survey=survey.output,
                concept_map=concept_map.output,
                self_questions=question_payload,
                grounded_answers=grounded_answers.output,
                critique=critique.output,
            ),
            instructions=prompts["revision"],
            max_tool_calls=0,
            settings=settings,
            client=client,
            logger=logger,
            max_final_tokens=FROZEN_GUIDE_TOKEN_LIMIT,
        )
        stages.append(revision)

        all_calls = tuple(
            call for stage in stages for call in stage.tool_calls
        )
        if len(all_calls) > STUDY_TOOL_CALL_LIMIT:
            raise FrozenGuideError("StudyLoop exceeded its 20-call study ceiling")
        all_files = tuple(
            sorted({path for stage in stages for path in stage.files_read})
        )
        recovery_events = tuple(
            f"{stage.name}:{reason}"
            for stage in stages
            for reason in stage.recovery_events
        )
        guide = FrozenGuide(
            schema_version=FROZEN_GUIDE_SCHEMA_VERSION,
            condition="studyloop",
            guide=revision.output,
            guide_sha256=sha256_text(revision.output),
            final_guide_tokens=revision.final_output_tokens,
            input_tokens=sum(stage.input_tokens for stage in stages),
            output_tokens=sum(stage.output_tokens for stage in stages),
            max_prompt_tokens=max(stage.max_prompt_tokens for stage in stages),
            tool_calls=all_calls,
            files_read=all_files,
            runtime_seconds=time.monotonic() - started,
            recovery_events=recovery_events,
            raw_trajectory_path=str(trajectory_path),
            created_at=datetime.now(UTC).isoformat(),
            provenance=GuideProvenance(
                study_prompt_hashes=prompt_hashes,
                stage_tool_budgets=settings.stage_budgets,
                method_settings_json=json.dumps(
                    {
                        "self_question_count": settings.self_question_count,
                        "treatment_protocol": "source-grounded-v2",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                source_commit=source_commit,
                harness_commit=optional_git_revision(PROJECT_ROOT),
                model=client.model,
                model_digest=settings.model_digest,
                context_length=settings.context_length,
                temperature=settings.temperature,
                seed=settings.seed,
                max_output_tokens=settings.max_output_tokens,
                max_tool_output_chars=settings.max_tool_output_chars,
                max_tool_calls=STUDY_TOOL_CALL_LIMIT,
                study_thinking=settings.study_thinking,
            ),
            stages=tuple(stages),
        )
        if settings.require_source_grounding and require_frozen_model:
            validate_source_grounding(guide)
        write_frozen_guide(artifact_path, guide)
        logger.write(
            "study_completed",
            {
                "study_id": study_id,
                "guide_path": str(artifact_path),
                "guide_sha256": guide.guide_sha256,
                "final_guide_tokens": guide.final_guide_tokens,
                "tool_call_count": len(guide.tool_calls),
            },
        )
        return guide, artifact_path
    except Exception as exc:
        logger.write(
            "study_failed",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "completed_stages": [stage.name for stage in stages],
                "runtime_seconds": time.monotonic() - started,
            },
        )
        raise


def _run_stage(
    *,
    name: str,
    question: str,
    instructions: str,
    max_tool_calls: int,
    settings: StudyLoopSettings,
    client: ModelClient,
    logger: TrajectoryLogger,
    output_validator: Callable[[str], Any] | None = None,
    max_final_tokens: int | None = None,
    final_followup_prompt: str | None = None,
    minimum_distinct_reads: int = 0,
    excluded_read_paths: set[str] | None = None,
) -> FrozenStudyStage:
    stage_started = time.monotonic()
    stage_recoveries: list[str] = []
    tools = RepositoryTools(
        settings.repository_path,
        max_output_chars=settings.max_tool_output_chars,
    )
    logger.write(
        "stage_started",
        {"stage": name, "max_tool_calls": max_tool_calls},
    )

    def record_event(event_type: str, payload: dict[str, Any]) -> None:
        logger.write(event_type, {"stage": name, **payload})
        if event_type == "model_followup":
            stage_recoveries.append(str(payload.get("reason", "unknown")))

    try:
        run_arguments: dict[str, Any] = {}
        if final_followup_prompt is not None:
            run_arguments["final_followup_prompt"] = final_followup_prompt
        if minimum_distinct_reads:
            def readiness(records: list[Any]) -> str | None:
                paths = {
                    str(call.arguments.get("path"))
                    for call in records
                    if call.name == "read_file"
                    and call.error is None
                    and isinstance(call.arguments, dict)
                    and call.arguments.get("path")
                }
                new_paths = paths - (excluded_read_paths or set())
                if len(new_paths) >= minimum_distinct_reads:
                    return None
                return (
                    f"This stage requires read_file on {minimum_distinct_reads} "
                    f"new distinct source files not read in earlier stages; only "
                    f"{len(new_paths)} are complete. Continue with read_file for "
                    "a different important path."
                )

            run_arguments["readiness_validator"] = readiness
        result = run_agent(
            client=client,
            question=question,
            instructions=instructions,
            tools=tools,
            max_tool_iterations=max_tool_calls,
            event_sink=record_event,
            **run_arguments,
        )
        if (
            result.input_tokens is None
            or result.output_tokens is None
            or result.max_prompt_tokens is None
            or result.final_answer_output_tokens is None
        ):
            raise FrozenGuideError(f"StudyLoop stage lacks token usage: {name}")
        if (
            max_final_tokens is not None
            and result.final_answer_output_tokens > max_final_tokens
        ):
            raise FrozenGuideError(
                "Generated StudyLoop guide exceeds the 2048-token limit"
            )
        if output_validator is not None:
            output_validator(result.answer)
        stage = FrozenStudyStage(
            name=name,
            output=result.answer,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            final_output_tokens=result.final_answer_output_tokens,
            max_prompt_tokens=result.max_prompt_tokens,
            tool_calls=freeze_tool_calls(result.tool_calls),
            files_read=tuple(sorted(tools.files_read)),
            runtime_seconds=time.monotonic() - stage_started,
            recovery_events=tuple(stage_recoveries),
        )
        logger.write(
            "stage_completed",
            {
                "stage": name,
                "output": stage.output,
                "input_tokens": stage.input_tokens,
                "output_tokens": stage.output_tokens,
                "final_output_tokens": stage.final_output_tokens,
                "tool_call_count": len(stage.tool_calls),
                "files_read": list(stage.files_read),
                "runtime_seconds": stage.runtime_seconds,
                "recovery_events": list(stage.recovery_events),
            },
        )
        return stage
    except Exception as exc:
        logger.write(
            "stage_failed",
            {
                "stage": name,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "runtime_seconds": time.monotonic() - stage_started,
            },
        )
        raise


def _parse_self_questions(text: str) -> tuple[str, ...]:
    payload = _parse_stage_json(text, label="Self-questions")
    if not isinstance(payload, dict) or set(payload) != {"questions"}:
        raise FrozenGuideError(
            "Self-questions must contain only the questions field"
        )
    questions = payload["questions"]
    if not isinstance(questions, list) or len(questions) != 8:
        raise FrozenGuideError("StudyLoop must produce exactly 8 self-questions")
    if any(not isinstance(item, str) or not item.strip() for item in questions):
        raise FrozenGuideError("Every StudyLoop self-question must be non-empty")
    normalized = tuple(item.strip() for item in questions)
    if len(set(normalized)) != len(normalized):
        raise FrozenGuideError("StudyLoop self-questions must be unique")
    return normalized


def _parse_grounded_answers(
    text: str, expected_questions: tuple[str, ...]
) -> tuple[str, ...]:
    payload = _parse_stage_json(text, label="Grounded answers")
    if not isinstance(payload, dict) or set(payload) != {"answers"}:
        raise FrozenGuideError("Grounded answers must contain only answers")
    answers = payload["answers"]
    if not isinstance(answers, list) or len(answers) != len(expected_questions):
        raise FrozenGuideError("StudyLoop must answer all 8 self-questions")
    normalized_answers: list[str] = []
    actual_questions: list[str] = []
    for item in answers:
        if not isinstance(item, dict) or set(item) != {"question", "answer"}:
            raise FrozenGuideError(
                "Each grounded answer must contain question and answer"
            )
        question = item["question"]
        answer = item["answer"]
        if not isinstance(question, str) or not isinstance(answer, str):
            raise FrozenGuideError("Grounded question and answer must be text")
        if not answer.strip():
            raise FrozenGuideError("Every grounded answer must be non-empty")
        actual_questions.append(question.strip())
        normalized_answers.append(answer.strip())
    if tuple(actual_questions) != expected_questions:
        raise FrozenGuideError(
            "Grounded answers must preserve all self-questions in order"
        )
    return tuple(normalized_answers)


def _parse_stage_json(text: str, *, label: str) -> Any:
    candidate = text.strip()
    if candidate.startswith("```") or candidate.endswith("```"):
        lines = candidate.splitlines()
        if (
            len(lines) < 3
            or lines[0].strip() != "```json"
            or lines[-1].strip() != "```"
        ):
            raise FrozenGuideError(
                f"{label} must be valid JSON or one complete json code fence"
            )
        candidate = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise FrozenGuideError(f"{label} must be valid JSON") from exc


def _artifact_input(**artifacts: str) -> str:
    sections = []
    for name, content in artifacts.items():
        sections.append(f"<{name}>\n{content}\n</{name}>")
    return "\n\n".join(sections)


def _study_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"study-studyloop-{timestamp}-{uuid.uuid4().hex[:8]}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate one frozen StudyLoop guide without benchmark data."
    )
    parser.add_argument(
        "--repository-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts/repos/dspy",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    try:
        require_loopback_url(base_url)
        settings = StudyLoopSettings(
            repository_path=args.repository_path,
            output_root=args.output_root,
            model=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            model_digest=os.environ.get(
                "OLLAMA_MODEL_DIGEST", DEFAULT_OLLAMA_MODEL_DIGEST
            ),
        )
        settings.validate(require_frozen_model=True)
        client = OllamaChatClient(
            model=settings.model,
            base_url=base_url,
            timeout_seconds=float(
                os.environ.get("STUDYLOOP_OLLAMA_TIMEOUT_SECONDS", "900")
            ),
            temperature=settings.temperature,
            seed=settings.seed,
            context_length=settings.context_length,
            max_output_tokens=settings.max_output_tokens,
            thinking=False,
        )
        health = client.health_check(expected_digest=settings.model_digest)
        guide, path = generate_studyloop_guide(
            settings,
            client=client,
            require_frozen_model=True,
        )
        print(f"guide: {path}")
        print(f"sha256: {guide.guide_sha256}")
        print(f"tokens: {guide.final_guide_tokens}")
        print(f"ollama: {health.get('version')}")
    except (ConfigurationError, FrozenGuideError, OllamaError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
