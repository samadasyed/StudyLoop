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
from typing import Any, Sequence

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
    load_frozen_guide,
    write_frozen_guide,
    validate_source_grounding,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHEATSHEET_PROMPT_PATH = PROJECT_ROOT / "prompts/cheatsheet_study.txt"
CHEATSHEET_STUDY_REQUEST = (
    "Inspect the available repository and create the one-pass developer guide "
    "described in the study instructions."
)
CHEATSHEET_TOOL_CALL_LIMIT = STUDY_TOOL_CALL_LIMIT
CHEATSHEET_FINAL_FOLLOWUP = (
    "Now provide the complete final guide as plain text. Do not wrap it in JSON. "
    "The guide must contain at least four exact repository-relative path strings "
    "copied from successful read_file results (for example, a/b.py, not a dotted "
    "module name). This is required for the source-grounding audit."
)


def _source_readiness(records: list[Any]) -> str | None:
    paths = {
        str(call.arguments.get("path"))
        for call in records
        if call.name == "read_file"
        and call.error is None
        and isinstance(call.arguments, dict)
        and call.arguments.get("path")
    }
    if len(paths) >= 6:
        return None
    return (
        "The source-grounded v2 treatment is not ready: you have explicitly "
        f"read {len(paths)} of 6 required distinct files. Continue with a "
        "read_file action for a new important source path; do not signal final."
    )


@dataclass(frozen=True)
class CheatsheetSettings:
    repository_path: Path
    output_root: Path
    model: str = DEFAULT_OLLAMA_MODEL
    model_digest: str | None = DEFAULT_OLLAMA_MODEL_DIGEST
    expected_repository_commit: str | None = DSPY_COMMIT
    prompt_path: Path = CHEATSHEET_PROMPT_PATH
    context_length: int = 32_768
    temperature: float = 0.0
    seed: int = 42
    max_output_tokens: int = FROZEN_GUIDE_TOKEN_LIMIT
    max_tool_output_chars: int = 4_000
    max_tool_calls: int = CHEATSHEET_TOOL_CALL_LIMIT
    study_thinking: bool = False
    require_source_grounding: bool = True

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
                "Cheatsheet study requires the frozen Gemma model digest"
            )
        if self.study_thinking:
            raise ConfigurationError(
                "The primary protocol fixes study_thinking=false"
            )
        if self.max_tool_calls != CHEATSHEET_TOOL_CALL_LIMIT:
            raise ConfigurationError(
                f"Cheatsheet study must use the frozen {CHEATSHEET_TOOL_CALL_LIMIT} "
                "tool-call ceiling"
            )
        if self.max_output_tokens != FROZEN_GUIDE_TOKEN_LIMIT:
            raise ConfigurationError(
                f"Cheatsheet guides must use the frozen {FROZEN_GUIDE_TOKEN_LIMIT} "
                "generated-token limit"
            )
        if self.context_length != 32_768:
            raise ConfigurationError("Cheatsheet study context must be 32768 tokens")
        if self.temperature != 0.0 or self.seed != 42:
            raise ConfigurationError(
                "Cheatsheet study must use temperature 0 and seed 42"
            )
        if self.max_tool_output_chars != 4_000:
            raise ConfigurationError(
                "Cheatsheet study tool output must be capped at 4000 characters"
            )
        prompt_text(self.prompt_path)


def generate_cheatsheet(
    settings: CheatsheetSettings,
    *,
    client: ModelClient,
    require_frozen_model: bool = False,
) -> tuple[FrozenGuide, Path]:
    """Generate one guide without accepting or importing benchmark data."""

    settings.validate(require_frozen_model=require_frozen_model)
    if client.model != settings.model:
        raise FrozenGuideError(
            "Study client model mismatch: "
            f"expected {settings.model}, got {client.model}"
        )
    if getattr(client, "thinking", None) is not False:
        raise FrozenGuideError("Cheatsheet generation requires thinking disabled")
    if getattr(client, "max_output_tokens", None) != settings.max_output_tokens:
        raise FrozenGuideError(
            "Study client output limit does not match the frozen guide limit"
        )

    study_id = _study_id()
    trajectory_path = settings.output_root / "raw" / f"{study_id}.jsonl"
    artifact_path = (
        settings.output_root / "studies" / "cheatsheet" / f"{study_id}.json"
    )
    logger = TrajectoryLogger(trajectory_path)
    instructions = prompt_text(settings.prompt_path)
    prompt_hash = sha256_text(instructions)
    # Use the revision that was explicitly validated. Calling `git rev-parse`
    # on an unversioned fixture nested inside this repository would otherwise
    # incorrectly attribute the outer harness commit to the studied source.
    source_commit = settings.expected_repository_commit
    recovery_events: list[str] = []
    started = time.monotonic()

    logger.write(
        "study_started",
        {
            "study_id": study_id,
            "condition": "cheatsheet",
            "study_prompt_sha256": prompt_hash,
            "repository_commit": source_commit,
            "model": client.model,
            "model_digest": settings.model_digest,
            "study_thinking": settings.study_thinking,
            "max_tool_calls": settings.max_tool_calls,
            "guide_token_limit": settings.max_output_tokens,
        },
    )

    def record_event(event_type: str, payload: dict[str, Any]) -> None:
        logger.write(event_type, payload)
        if event_type == "model_followup":
            recovery_events.append(str(payload.get("reason", "unknown")))

    try:
        repository_tools = RepositoryTools(
            settings.repository_path,
            max_output_chars=settings.max_tool_output_chars,
        )
        result = run_agent(
            client=client,
            question=CHEATSHEET_STUDY_REQUEST,
            instructions=instructions,
            tools=repository_tools,
            max_tool_iterations=settings.max_tool_calls,
            event_sink=record_event,
            final_followup_prompt=CHEATSHEET_FINAL_FOLLOWUP,
            readiness_validator=(
                _source_readiness
                if settings.require_source_grounding and require_frozen_model
                else None
            ),
        )
        if result.final_answer_output_tokens is None:
            raise FrozenGuideError(
                "Cannot verify guide length because final output usage is missing"
            )
        if result.final_answer_output_tokens > settings.max_output_tokens:
            raise FrozenGuideError(
                "Generated guide exceeds the 2048-token frozen guide limit"
            )
        if result.input_tokens is None or result.output_tokens is None:
            raise FrozenGuideError("Study trajectory is missing token accounting")
        if result.max_prompt_tokens is None:
            raise FrozenGuideError(
                "Study trajectory is missing prompt-token accounting"
            )

        frozen_calls = freeze_tool_calls(result.tool_calls)
        runtime_seconds = time.monotonic() - started
        stage = FrozenStudyStage(
            name="cheatsheet",
            output=result.answer,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            final_output_tokens=result.final_answer_output_tokens,
            max_prompt_tokens=result.max_prompt_tokens,
            tool_calls=frozen_calls,
            files_read=tuple(sorted(repository_tools.files_read)),
            runtime_seconds=runtime_seconds,
            recovery_events=tuple(recovery_events),
        )
        guide = FrozenGuide(
            schema_version=FROZEN_GUIDE_SCHEMA_VERSION,
            condition="cheatsheet",
            guide=result.answer,
            guide_sha256=sha256_text(result.answer),
            final_guide_tokens=result.final_answer_output_tokens,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            max_prompt_tokens=result.max_prompt_tokens,
            tool_calls=frozen_calls,
            files_read=tuple(sorted(repository_tools.files_read)),
            runtime_seconds=runtime_seconds,
            recovery_events=tuple(recovery_events),
            raw_trajectory_path=str(trajectory_path),
            created_at=datetime.now(UTC).isoformat(),
            provenance=GuideProvenance(
                study_prompt_hashes=(
                    FrozenPromptHash(
                        name="cheatsheet_study", sha256=prompt_hash
                    ),
                ),
                stage_tool_budgets=(
                    FrozenStageBudget(
                        name="cheatsheet",
                        max_tool_calls=CHEATSHEET_TOOL_CALL_LIMIT,
                    ),
                ),
                method_settings_json=json.dumps(
                    {"treatment_protocol": "source-grounded-v2"},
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
                max_tool_calls=settings.max_tool_calls,
                study_thinking=settings.study_thinking,
            ),
            stages=(stage,),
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
            },
        )
        return guide, artifact_path
    except Exception as exc:
        logger.write(
            "study_failed",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "runtime_seconds": time.monotonic() - started,
            },
        )
        raise


def _study_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"study-cheatsheet-{timestamp}-{uuid.uuid4().hex[:8]}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate one frozen Cheatsheet guide without benchmark data."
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
        settings = CheatsheetSettings(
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
        guide, path = generate_cheatsheet(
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
