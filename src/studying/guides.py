from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.config import sha256_text


STUDY_TOOL_CALL_LIMIT = 20
FROZEN_GUIDE_TOKEN_LIMIT = 2_048
FROZEN_GUIDE_SCHEMA_VERSION = 1
GUIDE_CONDITIONS = {"cheatsheet", "studyloop"}
MIN_EXPLICIT_SOURCE_READS = 6
MIN_GUIDE_SOURCE_CITATIONS = 4


class FrozenGuideError(RuntimeError):
    """Raised when guide generation or frozen-guide validation is invalid."""


def validate_source_grounding(guide: "FrozenGuide") -> None:
    """Enforce the v2 condition-neutral treatment-fidelity manipulation."""
    explicit_paths: set[str] = set()
    for call in guide.tool_calls:
        if call.name != "read_file" or call.error is not None:
            continue
        try:
            arguments = json.loads(call.arguments_json)
        except json.JSONDecodeError:
            continue
        path = arguments.get("path")
        if isinstance(path, str) and path.strip():
            explicit_paths.add(path.strip())
    if len(explicit_paths) < MIN_EXPLICIT_SOURCE_READS:
        raise FrozenGuideError(
            "Frozen guide failed source grounding: expected at least "
            f"{MIN_EXPLICIT_SOURCE_READS} distinct successful read_file paths, "
            f"got {len(explicit_paths)}"
        )
    cited_paths = {path for path in explicit_paths if path in guide.guide}
    if len(cited_paths) < MIN_GUIDE_SOURCE_CITATIONS:
        raise FrozenGuideError(
            "Frozen guide failed source grounding: expected at least "
            f"{MIN_GUIDE_SOURCE_CITATIONS} explicitly read paths in the final guide, "
            f"got {len(cited_paths)}"
        )


@dataclass(frozen=True)
class FrozenToolCall:
    name: str
    arguments_json: str
    output: str
    started_at: str
    finished_at: str
    error: str | None


@dataclass(frozen=True)
class FrozenPromptHash:
    name: str
    sha256: str


@dataclass(frozen=True)
class FrozenStageBudget:
    name: str
    max_tool_calls: int


@dataclass(frozen=True)
class FrozenStudyStage:
    name: str
    output: str
    input_tokens: int
    output_tokens: int
    final_output_tokens: int
    max_prompt_tokens: int
    tool_calls: tuple[FrozenToolCall, ...]
    files_read: tuple[str, ...]
    runtime_seconds: float
    recovery_events: tuple[str, ...]


@dataclass(frozen=True)
class GuideProvenance:
    study_prompt_hashes: tuple[FrozenPromptHash, ...]
    stage_tool_budgets: tuple[FrozenStageBudget, ...]
    method_settings_json: str
    source_commit: str | None
    harness_commit: str | None
    model: str
    model_digest: str | None
    context_length: int
    temperature: float
    seed: int
    max_output_tokens: int
    max_tool_output_chars: int
    max_tool_calls: int
    study_thinking: bool


@dataclass(frozen=True)
class FrozenGuide:
    schema_version: int
    condition: str
    guide: str
    guide_sha256: str
    final_guide_tokens: int
    input_tokens: int
    output_tokens: int
    max_prompt_tokens: int
    tool_calls: tuple[FrozenToolCall, ...]
    files_read: tuple[str, ...]
    runtime_seconds: float
    recovery_events: tuple[str, ...]
    raw_trajectory_path: str
    created_at: str
    provenance: GuideProvenance
    stages: tuple[FrozenStudyStage, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def freeze_tool_calls(tool_calls: list[Any]) -> tuple[FrozenToolCall, ...]:
    return tuple(
        FrozenToolCall(
            name=call.name,
            arguments_json=json.dumps(
                call.arguments, ensure_ascii=False, sort_keys=True
            ),
            output=call.output,
            started_at=call.started_at,
            finished_at=call.finished_at,
            error=call.error,
        )
        for call in tool_calls
    )


def load_frozen_guide(path: Path) -> FrozenGuide:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        provenance_payload = payload["provenance"]
        prompt_hashes = tuple(
            FrozenPromptHash(**item)
            for item in provenance_payload["study_prompt_hashes"]
        )
        stage_budgets = tuple(
            FrozenStageBudget(**item)
            for item in provenance_payload["stage_tool_budgets"]
        )
        provenance = GuideProvenance(
            study_prompt_hashes=prompt_hashes,
            stage_tool_budgets=stage_budgets,
            method_settings_json=provenance_payload["method_settings_json"],
            source_commit=provenance_payload["source_commit"],
            harness_commit=provenance_payload["harness_commit"],
            model=provenance_payload["model"],
            model_digest=provenance_payload["model_digest"],
            context_length=provenance_payload["context_length"],
            temperature=provenance_payload["temperature"],
            seed=provenance_payload["seed"],
            max_output_tokens=provenance_payload["max_output_tokens"],
            max_tool_output_chars=provenance_payload["max_tool_output_chars"],
            max_tool_calls=provenance_payload["max_tool_calls"],
            study_thinking=provenance_payload["study_thinking"],
        )
        stages = tuple(
            FrozenStudyStage(
                name=stage["name"],
                output=stage["output"],
                input_tokens=stage["input_tokens"],
                output_tokens=stage["output_tokens"],
                final_output_tokens=stage["final_output_tokens"],
                max_prompt_tokens=stage["max_prompt_tokens"],
                tool_calls=tuple(
                    FrozenToolCall(**call) for call in stage["tool_calls"]
                ),
                files_read=tuple(stage["files_read"]),
                runtime_seconds=stage["runtime_seconds"],
                recovery_events=tuple(stage["recovery_events"]),
            )
            for stage in payload["stages"]
        )
        guide = FrozenGuide(
            schema_version=payload["schema_version"],
            condition=payload["condition"],
            guide=payload["guide"],
            guide_sha256=payload["guide_sha256"],
            final_guide_tokens=payload["final_guide_tokens"],
            input_tokens=payload["input_tokens"],
            output_tokens=payload["output_tokens"],
            max_prompt_tokens=payload["max_prompt_tokens"],
            tool_calls=tuple(
                FrozenToolCall(**call) for call in payload["tool_calls"]
            ),
            files_read=tuple(payload["files_read"]),
            runtime_seconds=payload["runtime_seconds"],
            recovery_events=tuple(payload["recovery_events"]),
            raw_trajectory_path=payload["raw_trajectory_path"],
            created_at=payload["created_at"],
            provenance=provenance,
            stages=stages,
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise FrozenGuideError(f"Cannot load frozen guide: {path}") from exc
    validate_frozen_guide(guide)
    return guide


def validate_guide_for_evaluation(
    guide: FrozenGuide,
    *,
    condition: str,
    model: str,
    model_digest: str | None,
    repository_commit: str | None,
    context_length: int,
    temperature: float,
    seed: int,
    max_tool_output_chars: int,
    max_output_tokens: int,
) -> None:
    validate_frozen_guide(guide)
    if guide.condition != condition:
        raise FrozenGuideError(
            "Frozen guide condition does not match the evaluation condition"
        )
    expected = {
        "model": model,
        "model_digest": model_digest,
        "source_commit": repository_commit,
        "context_length": context_length,
        "temperature": temperature,
        "seed": seed,
        "max_tool_output_chars": max_tool_output_chars,
        "max_output_tokens": max_output_tokens,
    }
    actual = {
        "model": guide.provenance.model,
        "model_digest": guide.provenance.model_digest,
        "source_commit": guide.provenance.source_commit,
        "context_length": guide.provenance.context_length,
        "temperature": guide.provenance.temperature,
        "seed": guide.provenance.seed,
        "max_tool_output_chars": guide.provenance.max_tool_output_chars,
        "max_output_tokens": guide.provenance.max_output_tokens,
    }
    if actual != expected:
        raise FrozenGuideError(
            "Frozen guide provenance does not match the evaluation configuration"
        )


def validate_frozen_guide(guide: FrozenGuide) -> None:
    if guide.schema_version != FROZEN_GUIDE_SCHEMA_VERSION:
        raise FrozenGuideError("Frozen guide has an unsupported schema version")
    if guide.condition not in GUIDE_CONDITIONS:
        raise FrozenGuideError("Frozen guide belongs to an unsupported condition")
    if not guide.guide.strip():
        raise FrozenGuideError("Frozen guide is empty")
    if sha256_text(guide.guide) != guide.guide_sha256:
        raise FrozenGuideError("Frozen guide SHA-256 does not match its content")
    if not 0 < guide.final_guide_tokens <= FROZEN_GUIDE_TOKEN_LIMIT:
        raise FrozenGuideError("Frozen guide violates the generated-token limit")
    if guide.provenance.study_thinking:
        raise FrozenGuideError("Frozen guide was generated with thinking enabled")
    if guide.provenance.max_tool_calls != STUDY_TOOL_CALL_LIMIT:
        raise FrozenGuideError("Frozen guide used a different study tool ceiling")
    if len(guide.tool_calls) > STUDY_TOOL_CALL_LIMIT:
        raise FrozenGuideError("Frozen guide trajectory exceeds its tool ceiling")
    if guide.provenance.max_output_tokens != FROZEN_GUIDE_TOKEN_LIMIT:
        raise FrozenGuideError("Frozen guide used a different output limit")
    if not guide.provenance.study_prompt_hashes:
        raise FrozenGuideError("Frozen guide has no study prompt hashes")
    prompt_names = [item.name for item in guide.provenance.study_prompt_hashes]
    if len(set(prompt_names)) != len(prompt_names):
        raise FrozenGuideError("Frozen guide has duplicate study prompt names")
    if any(
        not item.name or len(item.sha256) != 64
        for item in guide.provenance.study_prompt_hashes
    ):
        raise FrozenGuideError("Frozen guide contains an invalid prompt hash")
    budget_names = [item.name for item in guide.provenance.stage_tool_budgets]
    if len(set(budget_names)) != len(budget_names):
        raise FrozenGuideError("Frozen guide has duplicate stage budgets")
    if any(item.max_tool_calls < 0 for item in guide.provenance.stage_tool_budgets):
        raise FrozenGuideError("Frozen guide has a negative stage tool budget")
    if sum(
        item.max_tool_calls for item in guide.provenance.stage_tool_budgets
    ) != STUDY_TOOL_CALL_LIMIT:
        raise FrozenGuideError("Frozen guide stage budgets do not total 20")
    try:
        method_settings = json.loads(guide.provenance.method_settings_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise FrozenGuideError("Frozen guide method settings are invalid") from exc
    if not isinstance(method_settings, dict):
        raise FrozenGuideError("Frozen guide method settings must be an object")
    if not guide.stages:
        raise FrozenGuideError("Frozen guide has no recorded study stages")
    stage_names = [stage.name for stage in guide.stages]
    if len(set(stage_names)) != len(stage_names):
        raise FrozenGuideError("Frozen guide has duplicate study stages")
    expected_final_stage = (
        "cheatsheet" if guide.condition == "cheatsheet" else "revision"
    )
    if guide.stages[-1].name != expected_final_stage:
        raise FrozenGuideError("Frozen guide has an invalid final study stage")
    if stage_names != budget_names:
        raise FrozenGuideError("Frozen guide stages do not match stage budgets")
    for stage, budget in zip(
        guide.stages, guide.provenance.stage_tool_budgets, strict=True
    ):
        if len(stage.tool_calls) > budget.max_tool_calls:
            raise FrozenGuideError(
                f"Frozen guide stage exceeds its tool budget: {stage.name}"
            )
    stage_calls = tuple(
        call for stage in guide.stages for call in stage.tool_calls
    )
    if stage_calls != guide.tool_calls:
        raise FrozenGuideError("Frozen guide stage tool calls do not match totals")
    stage_files = tuple(
        sorted({path for stage in guide.stages for path in stage.files_read})
    )
    if stage_files != guide.files_read:
        raise FrozenGuideError("Frozen guide stage files do not match totals")
    if sum(stage.input_tokens for stage in guide.stages) != guide.input_tokens:
        raise FrozenGuideError("Frozen guide stage input tokens do not match totals")
    if sum(stage.output_tokens for stage in guide.stages) != guide.output_tokens:
        raise FrozenGuideError("Frozen guide stage output tokens do not match totals")
    if (
        max(stage.max_prompt_tokens for stage in guide.stages)
        != guide.max_prompt_tokens
    ):
        raise FrozenGuideError("Frozen guide max prompt tokens do not match stages")
    if guide.stages[-1].final_output_tokens != guide.final_guide_tokens:
        raise FrozenGuideError("Frozen guide final-stage tokens do not match")


def write_frozen_guide(path: Path, guide: FrozenGuide) -> None:
    validate_frozen_guide(guide)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(guide.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
    except OSError as exc:
        raise FrozenGuideError(f"Cannot persist frozen guide: {path}") from exc
