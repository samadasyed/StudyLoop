"""Run the frozen Base/Cheatsheet/StudyLoop pilot with resumable checkpoints.

This runner deliberately owns a separate output directory.  Historical Base
pilot rows therefore cannot be mistaken for cells in the joint comparison.
Both study guides are generated and frozen before the first dataset-backed
evaluation cell is attempted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agents.client import OllamaChatClient, OllamaError
from src.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_MODEL_DIGEST,
    DEFAULT_GRADER_MODEL,
    DSPY_COMMIT,
    STUDYBENCH_REVISION,
    ConfigurationError,
    RunSettings,
    from_environment,
    prompt_text,
    require_loopback_url,
    sha256_text,
)
from src.evaluation import run_exam
from src.evaluation.dataset import DatasetError, load_items
from src.studying.cheatsheet import CheatsheetSettings, generate_cheatsheet
from src.studying.guides import (
    FrozenGuide,
    FrozenGuideError,
    load_frozen_guide,
    validate_guide_for_evaluation,
)
from src.studying.studyloop import (
    STUDYLOOP_PROMPT_PATHS,
    STUDYLOOP_SELF_QUESTION_COUNT,
    STUDYLOOP_STAGE_BUDGETS,
    StudyLoopSettings,
    generate_studyloop_guide,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_NAME = "joint-search5-five-question-v1"
PILOT_ROOT = PROJECT_ROOT / "results" / "pilots" / PILOT_NAME
DEFAULT_STATE_PATH = PILOT_ROOT / "state.json"
QUESTION_IDS = (
    "dspy_db6c58a4b861",
    "dspy_024049972dfc",
    "dspy_89c0e8c85588",
    "dspy_52b34e22e3eb",
    "dspy_9e8d3c68af73",
)
GUIDE_ORDER = ("cheatsheet", "studyloop")
MAX_TOOL_ITERATIONS = 5
OLLAMA_CONTEXT_LENGTH = 32_768
OLLAMA_MAX_OUTPUT_TOKENS = 2_048
OLLAMA_TEMPERATURE = 0.0
OLLAMA_SEED = 42
MAX_TOOL_OUTPUT_CHARS = 4_000
GRADER_REASONING_EFFORT = "high"
GRADER_MAX_OUTPUT_TOKENS = 8_192

# Each question uses a rotation of this six-cell template.  The offsets were
# fixed before the pilot so every condition appears once in each thinking mode
# per question while order effects are spread across the five questions.
CELL_TEMPLATE = (
    ("base", False),
    ("cheatsheet", True),
    ("studyloop", False),
    ("base", True),
    ("cheatsheet", False),
    ("studyloop", True),
)
ROTATION_OFFSETS = (0, 3, 1, 4, 2)


class PilotError(RuntimeError):
    """Raised when the frozen pilot cannot safely continue."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _stored_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_plan() -> list[dict[str, Any]]:
    """Return the exact preregistered 30-cell execution order."""
    cells: list[dict[str, Any]] = []
    sequence = 1
    for question_id, offset in zip(QUESTION_IDS, ROTATION_OFFSETS, strict=True):
        rotated = CELL_TEMPLATE[offset:] + CELL_TEMPLATE[:offset]
        for condition, evaluation_thinking in rotated:
            thinking_label = "thinking" if evaluation_thinking else "no-thinking"
            cells.append(
                {
                    "sequence": sequence,
                    "cell_id": (
                        f"{question_id}::{condition}::{thinking_label}"
                    ),
                    "question_id": question_id,
                    "condition": condition,
                    "evaluation_thinking": evaluation_thinking,
                    "status": "pending",
                    "attempts": 0,
                }
            )
            sequence += 1
    return cells


def create_state(harness_commit: str) -> dict[str, Any]:
    now = _now()
    evaluation_prompt_hashes = _evaluation_prompt_hashes()
    study_prompt_hashes = _study_prompt_hashes()
    return {
        "schema_version": 1,
        "pilot_name": PILOT_NAME,
        "harness_commit": harness_commit,
        "created_at": now,
        "updated_at": now,
        "configuration": {
            "question_ids": list(QUESTION_IDS),
            "dataset_revision": STUDYBENCH_REVISION,
            "repository_commit": DSPY_COMMIT,
            "conditions": ["base", "cheatsheet", "studyloop"],
            "evaluation_thinking": [False, True],
            "max_tool_iterations": MAX_TOOL_ITERATIONS,
            "guide_generation_order": list(GUIDE_ORDER),
            "cell_template": [
                {
                    "condition": condition,
                    "evaluation_thinking": evaluation_thinking,
                }
                for condition, evaluation_thinking in CELL_TEMPLATE
            ],
            "rotation_offsets": list(ROTATION_OFFSETS),
            "answer_provider": "ollama",
            "answer_model": DEFAULT_OLLAMA_MODEL,
            "answer_model_digest": DEFAULT_OLLAMA_MODEL_DIGEST,
            "answer_context_length": OLLAMA_CONTEXT_LENGTH,
            "answer_max_output_tokens": OLLAMA_MAX_OUTPUT_TOKENS,
            "answer_temperature": OLLAMA_TEMPERATURE,
            "answer_seed": OLLAMA_SEED,
            "max_tool_output_chars": MAX_TOOL_OUTPUT_CHARS,
            "grader_provider": "openai",
            "grader_model": DEFAULT_GRADER_MODEL,
            "grader_reasoning_effort": GRADER_REASONING_EFFORT,
            "grader_max_output_tokens": GRADER_MAX_OUTPUT_TOKENS,
            "study_thinking": False,
            "evaluation_prompt_hashes": evaluation_prompt_hashes,
            "study_prompt_hashes": study_prompt_hashes,
            "studyloop_self_question_count": STUDYLOOP_SELF_QUESTION_COUNT,
            "studyloop_stage_budgets": [
                {
                    "name": budget.name,
                    "max_tool_calls": budget.max_tool_calls,
                }
                for budget in STUDYLOOP_STAGE_BUDGETS
            ],
        },
        "guides": {
            condition: {"status": "pending", "attempts": 0}
            for condition in GUIDE_ORDER
        },
        "cells": build_plan(),
    }


def _evaluation_prompt_hashes() -> dict[str, str]:
    return {
        "base_evaluation": sha256_text(
            prompt_text(PROJECT_ROOT / "prompts/base_evaluation.txt")
        ),
        "grading": sha256_text(
            prompt_text(PROJECT_ROOT / "prompts/grading.txt")
        ),
    }


def _study_prompt_hashes() -> dict[str, dict[str, str]]:
    return {
        "cheatsheet": {
            "cheatsheet_study": sha256_text(
                prompt_text(PROJECT_ROOT / "prompts/cheatsheet_study.txt")
            )
        },
        "studyloop": {
            name: sha256_text(prompt_text(path))
            for name, path in STUDYLOOP_PROMPT_PATHS.items()
        },
    }


def _expected_configuration() -> dict[str, Any]:
    return create_state("unused")["configuration"]


def validate_state(state: dict[str, Any], harness_commit: str) -> None:
    if state.get("schema_version") != 1:
        raise PilotError("Unsupported joint pilot checkpoint schema.")
    if state.get("pilot_name") != PILOT_NAME:
        raise PilotError("Checkpoint belongs to a different pilot.")
    if state.get("harness_commit") != harness_commit:
        raise PilotError(
            "Checkpoint harness commit does not match the current committed harness."
        )
    if state.get("configuration") != _expected_configuration():
        raise PilotError("Checkpoint configuration differs from the frozen protocol.")

    expected_cells = build_plan()
    cells = state.get("cells")
    if not isinstance(cells, list) or len(cells) != len(expected_cells):
        raise PilotError("Checkpoint does not contain the frozen 30-cell plan.")
    immutable_cell_keys = (
        "sequence",
        "cell_id",
        "question_id",
        "condition",
        "evaluation_thinking",
    )
    for actual, expected in zip(cells, expected_cells, strict=True):
        if not isinstance(actual, dict) or any(
            actual.get(key) != expected[key] for key in immutable_cell_keys
        ):
            raise PilotError("Checkpoint cell order differs from the frozen plan.")
        if actual.get("status") not in {"pending", "running", "failed", "completed"}:
            raise PilotError(f"Invalid status for cell {expected['cell_id']}.")
        if not isinstance(actual.get("attempts"), int) or actual["attempts"] < 0:
            raise PilotError(f"Invalid attempt count for cell {expected['cell_id']}.")
        if actual["status"] == "completed" and (
            not isinstance(actual.get("run_id"), str)
            or not actual["run_id"]
            or not isinstance(actual.get("trajectory"), str)
            or not actual["trajectory"]
        ):
            raise PilotError(
                f"Completed cell {expected['cell_id']} is missing its trajectory identity."
            )

    guides = state.get("guides")
    if not isinstance(guides, dict) or set(guides) != set(GUIDE_ORDER):
        raise PilotError("Checkpoint guide records differ from the frozen protocol.")
    for condition in GUIDE_ORDER:
        entry = guides[condition]
        if not isinstance(entry, dict):
            raise PilotError(f"Invalid {condition} guide checkpoint.")
        if entry.get("status") not in {"pending", "running", "failed", "completed"}:
            raise PilotError(f"Invalid status for the {condition} guide.")
        if not isinstance(entry.get("attempts"), int) or entry["attempts"] < 0:
            raise PilotError(f"Invalid attempt count for the {condition} guide.")
        if entry["status"] == "completed":
            if not isinstance(entry.get("path"), str) or not entry["path"]:
                raise PilotError(f"Completed {condition} guide is missing its path.")
            for field in ("artifact_sha256", "guide_sha256"):
                sha256 = entry.get(field)
                if not isinstance(sha256, str) or len(sha256) != 64:
                    raise PilotError(
                        f"Completed {condition} guide has an invalid {field}."
                    )
    if (
        guides["studyloop"]["status"] == "completed"
        and guides["cheatsheet"]["status"] != "completed"
    ):
        raise PilotError(
            "StudyLoop cannot be completed before the preregistered Cheatsheet guide."
        )


def write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = _now()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_or_create_state(path: Path, harness_commit: str) -> dict[str, Any]:
    if path.exists():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PilotError(f"Could not read checkpoint {path}: {exc}") from exc
        if not isinstance(state, dict):
            raise PilotError("Joint pilot checkpoint must contain a JSON object.")
        validate_state(state, harness_commit)
        return state

    state = create_state(harness_commit)
    write_state(path, state)
    return state


def require_clean_harness() -> str:
    """Return HEAD only when all harness files are committed and unchanged."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PilotError("Could not verify the committed harness revision.") from exc
    if status:
        raise PilotError(
            "Commit all harness changes before starting or resuming the joint pilot."
        )
    return commit


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero.")
    return value


def _study_client(*, thinking: bool = False) -> OllamaChatClient:
    base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    require_loopback_url(base_url)
    return OllamaChatClient(
        base_url=base_url,
        model=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        timeout_seconds=_float_env("STUDYLOOP_OLLAMA_TIMEOUT_SECONDS", 900.0),
        context_length=OLLAMA_CONTEXT_LENGTH,
        max_output_tokens=OLLAMA_MAX_OUTPUT_TOKENS,
        temperature=OLLAMA_TEMPERATURE,
        seed=OLLAMA_SEED,
        thinking=thinking,
    )


def _run_settings(
    *, condition: str, output_root: Path, guide_path: Path | None
) -> RunSettings:
    return from_environment(
        dataset_path=PROJECT_ROOT / "artifacts/datasets/studybench/dspy.jsonl",
        repository_path=PROJECT_ROOT / "artifacts/repos/dspy",
        output_root=output_root,
        model=None,
        grader_model=None,
        condition=condition,
        question_limit=1,
        question_ids=QUESTION_IDS,
        max_tool_iterations=MAX_TOOL_ITERATIONS,
        evaluation_thinking=False,
        ollama_context_length=None,
        ollama_max_output_tokens=None,
        max_tool_output_chars=None,
        guide_path=guide_path,
    )


def preflight_environment(output_root: Path) -> None:
    """Reject configuration drift before either long guide-generation run."""
    settings = _run_settings(
        condition="base", output_root=output_root, guide_path=None
    )
    settings.validate(require_credentials=True)
    actual = {
        "model": settings.model,
        "model_digest": settings.ollama_model_digest,
        "base_url": settings.ollama_base_url,
        "context_length": settings.ollama_context_length,
        "max_output_tokens": settings.ollama_max_output_tokens,
        "temperature": settings.ollama_temperature,
        "seed": settings.ollama_seed,
        "max_tool_output_chars": settings.max_tool_output_chars,
        "grader_model": settings.grader_model,
        "grader_reasoning_effort": settings.grader_reasoning_effort,
        "grader_max_output_tokens": settings.grader_max_output_tokens,
        "grader_base_url": settings.grader_base_url,
    }
    expected = {
        "model": DEFAULT_OLLAMA_MODEL,
        "model_digest": DEFAULT_OLLAMA_MODEL_DIGEST,
        "base_url": DEFAULT_OLLAMA_BASE_URL,
        "context_length": OLLAMA_CONTEXT_LENGTH,
        "max_output_tokens": OLLAMA_MAX_OUTPUT_TOKENS,
        "temperature": OLLAMA_TEMPERATURE,
        "seed": OLLAMA_SEED,
        "max_tool_output_chars": MAX_TOOL_OUTPUT_CHARS,
        "grader_model": DEFAULT_GRADER_MODEL,
        "grader_reasoning_effort": GRADER_REASONING_EFFORT,
        "grader_max_output_tokens": GRADER_MAX_OUTPUT_TOKENS,
        "grader_base_url": None,
    }
    if actual != expected:
        changed = ", ".join(
            key for key in expected if actual[key] != expected[key]
        )
        raise PilotError(
            f"Environment differs from the frozen joint protocol: {changed}."
        )

    # Thinking capability is checked now because half of the cells require it.
    _study_client(thinking=True).health_check(
        expected_digest=DEFAULT_OLLAMA_MODEL_DIGEST
    )


def preflight_evaluations(
    *, guide_paths: dict[str, Path], output_root: Path
) -> None:
    """Validate both guides and all question ids before the first paid cell."""
    base_settings = _run_settings(
        condition="base", output_root=output_root, guide_path=None
    )
    for condition in GUIDE_ORDER:
        settings = _run_settings(
            condition=condition,
            output_root=output_root,
            guide_path=guide_paths[condition],
        )
        settings.validate(require_credentials=True)
        guide = load_frozen_guide(guide_paths[condition])
        validate_guide_for_evaluation(
            guide,
            condition=condition,
            model=settings.model,
            model_digest=settings.ollama_model_digest,
            repository_commit=settings.expected_repository_commit,
            context_length=settings.ollama_context_length,
            temperature=settings.ollama_temperature,
            seed=settings.ollama_seed,
            max_tool_output_chars=settings.max_tool_output_chars,
            max_output_tokens=settings.ollama_max_output_tokens,
        )
    selected = load_items(
        base_settings.dataset_path, limit=None, item_ids=QUESTION_IDS
    )
    if tuple(item.id for item in selected) != QUESTION_IDS:
        raise PilotError("Dataset question order differs from the frozen pilot.")


def _validate_completed_guide(
    entry: dict[str, Any], condition: str, harness_commit: str
) -> tuple[FrozenGuide, Path]:
    path = _stored_path(entry["path"])
    if not path.is_file():
        raise PilotError(f"Frozen {condition} guide is missing: {path}")
    actual_sha256 = _sha256(path)
    if actual_sha256 != entry["artifact_sha256"]:
        raise PilotError(f"Frozen {condition} guide hash no longer matches checkpoint.")
    guide = load_frozen_guide(path)
    if guide.condition != condition:
        raise PilotError(f"Frozen guide at {path} is not a {condition} guide.")
    if guide.provenance.harness_commit != harness_commit:
        raise PilotError(
            f"Frozen {condition} guide was made by a different harness commit."
        )
    if guide.guide_sha256 != entry["guide_sha256"]:
        raise PilotError(f"Frozen {condition} guide content hash is inconsistent.")
    return guide, path


def _record_guide(
    state: dict[str, Any], condition: str, guide: FrozenGuide, path: Path
) -> Path:
    path = path.resolve()
    state["guides"][condition].update(
        {
            "status": "completed",
            "path": _display_path(path),
            "artifact_sha256": _sha256(path),
            "guide_sha256": guide.guide_sha256,
            "completed_at": _now(),
        }
    )
    state["guides"][condition].pop("error", None)
    return path


def ensure_guides(
    state: dict[str, Any],
    *,
    state_path: Path,
    output_root: Path,
    harness_commit: str,
) -> dict[str, Path]:
    """Load or generate both frozen guides in the preregistered order."""
    paths: dict[str, Path] = {}
    pending: list[str] = []
    for condition in GUIDE_ORDER:
        entry = state["guides"][condition]
        if entry["status"] == "completed":
            _, path = _validate_completed_guide(entry, condition, harness_commit)
            paths[condition] = path
        else:
            pending.append(condition)

    if not pending:
        return paths

    client = _study_client()
    pinned_digest = os.environ.get(
        "OLLAMA_MODEL_DIGEST", DEFAULT_OLLAMA_MODEL_DIGEST
    )
    client.health_check(expected_digest=pinned_digest)

    repository_path = PROJECT_ROOT / "artifacts" / "repos" / "dspy"
    for condition in GUIDE_ORDER:
        if condition not in pending:
            continue
        entry = state["guides"][condition]
        entry["status"] = "running"
        entry["attempts"] += 1
        entry["started_at"] = _now()
        entry.pop("error", None)
        write_state(state_path, state)
        try:
            if condition == "cheatsheet":
                guide_result = generate_cheatsheet(
                    CheatsheetSettings(
                        repository_path=repository_path,
                        output_root=output_root,
                        model=client.model,
                        model_digest=pinned_digest,
                    ),
                    client=client,
                    require_frozen_model=True,
                )
            else:
                guide_result = generate_studyloop_guide(
                    StudyLoopSettings(
                        repository_path=repository_path,
                        output_root=output_root,
                        model=client.model,
                        model_digest=pinned_digest,
                    ),
                    client=client,
                    require_frozen_model=True,
                )
            guide, artifact_path = guide_result
            paths[condition] = _record_guide(
                state, condition, guide, artifact_path
            )
            write_state(state_path, state)
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            write_state(state_path, state)
            raise

    return paths


def find_completed_trajectory(
    output_root: Path,
    cell: dict[str, Any],
    harness_commit: str,
    expected_guide_sha256: str | None,
) -> dict[str, Any] | None:
    raw_root = output_root / "raw"
    if not raw_root.exists():
        return None
    candidates = sorted(
        raw_root.glob("*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for trajectory_path in candidates:
        try:
            rows = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError):
            continue
        terminal = next(
            (
                row
                for row in reversed(rows)
                if row.get("event") in {"run_completed", "run_failed"}
            ),
            None,
        )
        if terminal is None or terminal.get("event") != "run_completed":
            continue
        record = terminal.get("payload", {}).get("record", {})
        metadata = record.get("metadata", {})
        expected_answerer_settings = {
            "model_digest": DEFAULT_OLLAMA_MODEL_DIGEST,
            "base_url": DEFAULT_OLLAMA_BASE_URL,
            "temperature": OLLAMA_TEMPERATURE,
            "seed": OLLAMA_SEED,
            "context_length": OLLAMA_CONTEXT_LENGTH,
            "max_output_tokens": OLLAMA_MAX_OUTPUT_TOKENS,
            "max_tool_output_chars": MAX_TOOL_OUTPUT_CHARS,
        }
        answerer_settings = metadata.get("answerer_settings", {})
        expected_grader_settings = {
            "reasoning_effort": GRADER_REASONING_EFFORT,
            "max_output_tokens": GRADER_MAX_OUTPUT_TOKENS,
            "store": False,
            "truncation": "disabled",
        }
        if (
            record.get("question_id") == cell["question_id"]
            and record.get("condition") == cell["condition"]
            and record.get("model") == DEFAULT_OLLAMA_MODEL
            and record.get("evaluation_thinking")
            == cell["evaluation_thinking"]
            and record.get("max_tool_iterations") == MAX_TOOL_ITERATIONS
            and metadata.get("harness_commit") == harness_commit
            and metadata.get("guide_sha256") == expected_guide_sha256
            and metadata.get("dataset_revision") == STUDYBENCH_REVISION
            and metadata.get("repository_commit") == DSPY_COMMIT
            and metadata.get("prompt_hashes") == _evaluation_prompt_hashes()
            and metadata.get("answer_provider") == "ollama"
            and metadata.get("grader_provider") == "openai"
            and metadata.get("grader_model") == DEFAULT_GRADER_MODEL
            and metadata.get("evaluation_thinking")
            == cell["evaluation_thinking"]
            and metadata.get("study_thinking") is False
            and isinstance(answerer_settings, dict)
            and all(
                answerer_settings.get(key) == value
                for key, value in expected_answerer_settings.items()
            )
            and metadata.get("grader_settings") == expected_grader_settings
        ):
            return {
                "run_id": str(record.get("run_id", "")),
                "trajectory": _display_path(trajectory_path),
            }
    return None


def _cell_arguments(
    cell: dict[str, Any], output_root: Path, guide_paths: dict[str, Path]
) -> list[str]:
    arguments = [
        "--condition",
        cell["condition"],
        "--question-id",
        cell["question_id"],
        "--max-tool-iterations",
        str(MAX_TOOL_ITERATIONS),
        "--output-root",
        str(output_root),
    ]
    if cell["evaluation_thinking"]:
        arguments.append("--evaluation-thinking")
    else:
        arguments.append("--no-evaluation-thinking")
    if cell["condition"] in GUIDE_ORDER:
        arguments.extend(["--guide-path", str(guide_paths[cell["condition"]])])
    return arguments


def run_pilot(state_path: Path = DEFAULT_STATE_PATH) -> None:
    harness_commit = require_clean_harness()
    state = load_or_create_state(state_path, harness_commit)
    output_root = state_path.parent.resolve()

    print(f"Joint pilot: {PILOT_NAME}")
    print(f"Harness commit: {harness_commit}")
    print(f"Checkpoint: {state_path}")
    print("Validating frozen environment and local model...")
    preflight_environment(output_root)
    print("Preparing frozen guides before dataset-backed evaluation...")
    guide_paths = ensure_guides(
        state,
        state_path=state_path,
        output_root=output_root,
        harness_commit=harness_commit,
    )
    preflight_evaluations(guide_paths=guide_paths, output_root=output_root)
    print("Frozen guides ready: cheatsheet, studyloop")

    completed = sum(cell["status"] == "completed" for cell in state["cells"])
    print(f"Completed evaluation cells: {completed}/{len(state['cells'])}")
    for cell in state["cells"]:
        condition = cell["condition"]
        expected_hash = (
            state["guides"][condition]["guide_sha256"]
            if condition in GUIDE_ORDER
            else None
        )
        existing = find_completed_trajectory(
            output_root, cell, harness_commit, expected_hash
        )
        if existing is not None:
            if cell["status"] == "completed":
                if any(
                    cell.get(key) != existing[key]
                    for key in ("run_id", "trajectory")
                ):
                    raise PilotError(
                        f"Cell {cell['cell_id']} checkpoint trajectory identity "
                        "does not match the latest valid isolated trajectory."
                    )
            else:
                cell["status"] = "completed"
                cell.update(existing)
                cell["completed_at"] = _now()
                cell.pop("error", None)
                write_state(state_path, state)
            continue
        if cell["status"] == "completed":
            raise PilotError(
                f"Cell {cell['cell_id']} is marked completed but its isolated "
                "trajectory is missing."
            )

        cell["status"] = "running"
        cell["attempts"] += 1
        cell["started_at"] = _now()
        cell.pop("error", None)
        write_state(state_path, state)
        print(
            f"[{cell['sequence']:02d}/30] {cell['question_id']} | "
            f"{condition} | thinking={cell['evaluation_thinking']}"
        )
        try:
            exit_code = run_exam.main(
                _cell_arguments(cell, output_root, guide_paths)
            )
            if exit_code != 0:
                raise PilotError(
                    f"Cell {cell['cell_id']} exited with status {exit_code}."
                )
            record = find_completed_trajectory(
                output_root, cell, harness_commit, expected_hash
            )
            if record is None:
                raise PilotError(
                    f"Cell {cell['cell_id']} returned without a completed trajectory."
                )
            cell["status"] = "completed"
            cell.update(record)
            cell["completed_at"] = _now()
            write_state(state_path, state)
        except Exception as exc:
            cell["status"] = "failed"
            cell["error"] = f"{type(exc).__name__}: {exc}"
            write_state(state_path, state)
            raise

    print(f"Joint pilot complete: {output_root}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    parse_args(argv)
    try:
        run_pilot(DEFAULT_STATE_PATH.resolve())
    except (
        ConfigurationError,
        DatasetError,
        FrozenGuideError,
        OllamaError,
        PilotError,
    ) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
