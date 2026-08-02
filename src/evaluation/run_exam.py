from __future__ import annotations

import argparse
import re
import sys
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from src.agents.client import (
    ModelClient,
    OllamaChatClient,
    OllamaError,
    OpenAIResponsesClient,
)
from src.agents.react_agent import run_agent
from src.agents.tools import RepositoryTools
from src.config import (
    ConfigurationError,
    RunSettings,
    from_environment,
    optional_git_revision,
    prompt_text,
    sha256_text,
)
from src.evaluation.dataset import DatasetError, load_items
from src.evaluation.grade import GradingError, grade_answer
from src.logging.trajectory import TrajectoryLogger, append_score
from src.models import RunRecord
from src.studying.guides import (
    FrozenGuide,
    FrozenGuideError,
    load_frozen_guide,
    validate_guide_for_evaluation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def execute(
    settings: RunSettings,
    *,
    answer_client: ModelClient,
    grader_client: ModelClient,
    answerer_health: dict | None = None,
) -> list[RunRecord]:
    settings.validate(require_credentials=False)
    base_prompt = prompt_text(PROJECT_ROOT / "prompts/base_evaluation.txt")
    grading_prompt = prompt_text(PROJECT_ROOT / "prompts/grading.txt")
    prompt_hashes = {
        "base_evaluation": sha256_text(base_prompt),
        "grading": sha256_text(grading_prompt),
    }
    frozen_guide = _load_run_guide(settings)
    items = load_items(
        settings.dataset_path,
        limit=None if settings.question_ids else settings.question_limit,
        item_ids=settings.question_ids,
    )
    records: list[RunRecord] = []
    for item in items:
        started = time.monotonic()
        run_id = _run_id(
            settings.condition,
            item.id,
            evaluation_thinking=settings.evaluation_thinking,
        )
        trajectory_path = settings.output_root / "raw" / f"{run_id}.jsonl"
        logger = TrajectoryLogger(trajectory_path)
        metadata = {
            "dataset_path": str(settings.dataset_path),
            "dataset_revision": settings.expected_dataset_revision,
            "repository_path": str(settings.repository_path),
            "repository_commit": settings.expected_repository_commit,
            "harness_commit": optional_git_revision(PROJECT_ROOT),
            "prompt_hashes": prompt_hashes,
            "answer_provider": "ollama",
            "grader_provider": "openai",
            "grader_model": grader_client.model,
            "evaluation_thinking": settings.evaluation_thinking,
            "study_thinking": settings.study_thinking,
            "question_selection": list(settings.question_ids) or None,
            "guide_sha256": (
                frozen_guide.guide_sha256 if frozen_guide is not None else None
            ),
            "guide_provenance": (
                asdict(frozen_guide.provenance)
                if frozen_guide is not None
                else None
            ),
            "answerer_settings": {
                "model_digest": settings.ollama_model_digest,
                "base_url": settings.ollama_base_url,
                "timeout_seconds": settings.ollama_timeout_seconds,
                "temperature": settings.ollama_temperature,
                "seed": settings.ollama_seed,
                "context_length": settings.ollama_context_length,
                "max_output_tokens": settings.ollama_max_output_tokens,
                "max_tool_output_chars": settings.max_tool_output_chars,
            },
            "answerer_health": answerer_health,
            "grader_settings": {
                "reasoning_effort": settings.grader_reasoning_effort,
                "max_output_tokens": settings.grader_max_output_tokens,
                "store": False,
                "truncation": "disabled",
            },
        }
        logger.write(
            "run_started",
            {
                "run_id": run_id,
                "condition": settings.condition,
                "question_id": item.id,
                "question": item.question,
                "model": answer_client.model,
                "max_tool_iterations": settings.max_tool_iterations,
                "evaluation_thinking": settings.evaluation_thinking,
                "study_thinking": settings.study_thinking,
                "metadata": metadata,
            },
        )
        try:
            repository_tools = RepositoryTools(
                settings.repository_path,
                max_output_chars=settings.max_tool_output_chars,
            )
            agent = run_agent(
                client=answer_client,
                question=_evaluation_input(item.question, frozen_guide),
                instructions=base_prompt,
                tools=repository_tools,
                max_tool_iterations=settings.max_tool_iterations,
                event_sink=logger.write,
            )
            grade = grade_answer(
                client=grader_client,
                item=item,
                candidate_answer=agent.answer,
                instructions=grading_prompt,
                event_sink=logger.write,
            )
            metadata["grader_input_tokens"] = grade.input_tokens
            metadata["grader_output_tokens"] = grade.output_tokens
            metadata["claim_grades"] = [asdict(claim) for claim in grade.claims]
            metadata["answerer_thinking_output_chars"] = (
                agent.thinking_output_chars
            )
            record = RunRecord(
                run_id=run_id,
                condition=settings.condition,
                evaluation_thinking=settings.evaluation_thinking,
                study_thinking=settings.study_thinking,
                question_id=item.id,
                model=answer_client.model,
                max_tool_iterations=settings.max_tool_iterations,
                answer=agent.answer,
                input_tokens=agent.input_tokens,
                output_tokens=agent.output_tokens,
                max_prompt_tokens=agent.max_prompt_tokens,
                tool_calls=agent.tool_calls,
                files_read=sorted(repository_tools.files_read),
                runtime_seconds=time.monotonic() - started,
                score_lenient=grade.score_lenient,
                score_strict=grade.score_strict,
                metadata=metadata,
            )
            logger.write("run_completed", {"record": record.to_dict()})
            append_score(settings.output_root / "scores.csv", record, trajectory_path)
            records.append(record)
            print(
                f"{item.id}: lenient={grade.score_lenient:.1f} "
                f"strict={grade.score_strict:.1f} "
                f"tools={len(agent.tool_calls)}"
            )
            print(f"trajectory: {trajectory_path}")
        except Exception as exc:
            logger.write(
                "run_failed",
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "runtime_seconds": time.monotonic() - started,
                },
            )
            raise
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the StudyLoop evaluation harness."
    )
    parser.add_argument(
        "--condition",
        choices=["base", "cheatsheet", "studyloop"],
        default="base",
    )
    parser.add_argument("--question-limit", type=int, default=1)
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Run one exact StudyBench id; repeat to select multiple ids.",
    )
    parser.add_argument("--max-tool-iterations", type=int, default=5)
    parser.add_argument(
        "--evaluation-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Gemma thinking during exam answering only.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts/datasets/studybench/dspy.jsonl",
    )
    parser.add_argument(
        "--repository-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts/repos/dspy",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results"
    )
    parser.add_argument("--model")
    parser.add_argument("--grader-model")
    parser.add_argument("--ollama-context-length", type=int)
    parser.add_argument("--ollama-max-output-tokens", type=int)
    parser.add_argument("--max-tool-output-chars", type=int)
    parser.add_argument(
        "--guide-path",
        type=Path,
        help="Existing frozen guide artifact required by study-condition runs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = from_environment(
        dataset_path=args.dataset_path,
        repository_path=args.repository_path,
        output_root=args.output_root,
        model=args.model,
        grader_model=args.grader_model,
        condition=args.condition,
        question_limit=args.question_limit,
        question_ids=tuple(args.question_id),
        max_tool_iterations=args.max_tool_iterations,
        evaluation_thinking=args.evaluation_thinking,
        ollama_context_length=args.ollama_context_length,
        ollama_max_output_tokens=args.ollama_max_output_tokens,
        max_tool_output_chars=args.max_tool_output_chars,
        guide_path=args.guide_path,
    )
    try:
        settings.validate(require_credentials=True)
        assert settings.grader_api_key is not None
        answer_client = OllamaChatClient(
            model=settings.model,
            base_url=settings.ollama_base_url,
            timeout_seconds=settings.ollama_timeout_seconds,
            temperature=settings.ollama_temperature,
            seed=settings.ollama_seed,
            context_length=settings.ollama_context_length,
            max_output_tokens=settings.ollama_max_output_tokens,
            thinking=settings.evaluation_thinking,
        )
        answerer_health = answer_client.health_check(
            expected_digest=settings.ollama_model_digest
        )
        grader_client = OpenAIResponsesClient(
            model=settings.grader_model,
            api_key=settings.grader_api_key,
            reasoning_effort=settings.grader_reasoning_effort,
            max_output_tokens=settings.grader_max_output_tokens,
            base_url=settings.grader_base_url,
        )
        execute(
            settings,
            answer_client=answer_client,
            grader_client=grader_client,
            answerer_health=answerer_health,
        )
    except (
        ConfigurationError,
        DatasetError,
        FrozenGuideError,
        GradingError,
        OllamaError,
        RuntimeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _load_run_guide(settings: RunSettings) -> FrozenGuide | None:
    if settings.condition == "base":
        return None
    assert settings.guide_path is not None
    guide = load_frozen_guide(settings.guide_path)
    validate_guide_for_evaluation(
        guide,
        condition=settings.condition,
        model=settings.model,
        model_digest=settings.ollama_model_digest,
        repository_commit=settings.expected_repository_commit,
        context_length=settings.ollama_context_length,
        temperature=settings.ollama_temperature,
        seed=settings.ollama_seed,
        max_tool_output_chars=settings.max_tool_output_chars,
        max_output_tokens=settings.ollama_max_output_tokens,
    )
    return guide


def _evaluation_input(question: str, guide: FrozenGuide | None) -> str:
    if guide is None:
        return question
    return (
        "Use the frozen pre-exam study guide below as optional context. "
        "Ground the answer in repository source when tools are available.\n\n"
        f"<frozen_study_guide sha256=\"{guide.guide_sha256}\">\n"
        f"{guide.guide}\n"
        "</frozen_study_guide>\n\n"
        "<evaluation_question>\n"
        f"{question}\n"
        "</evaluation_question>"
    )


def _run_id(
    condition: str, question_id: str, *, evaluation_thinking: bool
) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    safe_question = re.sub(r"[^A-Za-z0-9_.-]+", "-", question_id).strip("-")
    thinking_label = "think" if evaluation_thinking else "no-think"
    return (
        f"{timestamp}-{condition}-{thinking_label}-{safe_question}-"
        f"{uuid.uuid4().hex[:8]}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
