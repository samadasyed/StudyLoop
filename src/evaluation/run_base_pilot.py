from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

from src.config import ConfigurationError, optional_git_revision
from src.evaluation import run_exam


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_NAME = "base-search5-five-question-v2"
PILOT_QUESTION_IDS = (
    "dspy_db6c58a4b861",
    "dspy_024049972dfc",
    "dspy_89c0e8c85588",
    "dspy_52b34e22e3eb",
    "dspy_9e8d3c68af73",
)
MAX_TOOL_ITERATIONS = 5
DEFAULT_STATE_PATH = PROJECT_ROOT / "results" / "pilots" / f"{PILOT_NAME}.json"


class PilotError(RuntimeError):
    """Raised when a pilot cannot be resumed without mixing configurations."""


def build_plan() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    sequence = 1
    for question_index, question_id in enumerate(PILOT_QUESTION_IDS):
        thinking_order = (
            (False, True) if question_index % 2 == 0 else (True, False)
        )
        for evaluation_thinking in thinking_order:
            thinking_label = "think" if evaluation_thinking else "no-think"
            cells.append(
                {
                    "sequence": sequence,
                    "cell_id": f"{sequence:02d}-{question_id}-{thinking_label}",
                    "question_id": question_id,
                    "evaluation_thinking": evaluation_thinking,
                    "status": "pending",
                    "attempts": 0,
                }
            )
            sequence += 1
    return cells


def create_state(harness_commit: str) -> dict[str, Any]:
    now = _utc_now()
    return {
        "schema_version": 1,
        "pilot_name": PILOT_NAME,
        "harness_commit": harness_commit,
        "created_at": now,
        "updated_at": now,
        "configuration": {
            "condition": "base",
            "question_ids": list(PILOT_QUESTION_IDS),
            "max_tool_iterations": MAX_TOOL_ITERATIONS,
            "answerer_provider": "ollama",
            "grader_provider": "openai",
        },
        "cells": build_plan(),
    }


def validate_state(state: dict[str, Any], harness_commit: str) -> None:
    if state.get("schema_version") != 1:
        raise PilotError("Pilot state has an unsupported schema version")
    if state.get("pilot_name") != PILOT_NAME:
        raise PilotError("Pilot state belongs to a different experiment")
    if state.get("harness_commit") != harness_commit:
        raise PilotError(
            "Harness commit changed after the pilot started; restore the "
            "recorded commit or start a separately named pilot"
        )
    expected_cells = build_plan()
    actual_cells = state.get("cells")
    if not isinstance(actual_cells, list) or len(actual_cells) != len(
        expected_cells
    ):
        raise PilotError("Pilot state does not contain the frozen ten-cell plan")
    fixed_fields = (
        "sequence",
        "cell_id",
        "question_id",
        "evaluation_thinking",
    )
    for actual, expected in zip(actual_cells, expected_cells, strict=True):
        if not isinstance(actual, dict) or any(
            actual.get(field) != expected[field] for field in fixed_fields
        ):
            raise PilotError("Pilot state differs from the frozen cell order")
        if actual.get("status") not in {"pending", "running", "failed", "completed"}:
            raise PilotError(f"Invalid pilot cell status: {actual.get('status')}")
    expected_configuration = create_state(harness_commit)["configuration"]
    if state.get("configuration") != expected_configuration:
        raise PilotError("Pilot state differs from the frozen configuration")


def load_or_create_state(
    path: Path, harness_commit: str
) -> dict[str, Any]:
    if not path.exists():
        state = create_state(harness_commit)
        write_state(path, state)
        return state
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotError(f"Cannot read pilot state: {path}") from exc
    if not isinstance(state, dict):
        raise PilotError("Pilot state must be a JSON object")
    validate_state(state, harness_commit)
    return state


def write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = _utc_now()
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def require_clean_harness() -> str:
    harness_commit = optional_git_revision(PROJECT_ROOT)
    if harness_commit is None:
        raise PilotError("StudyLoop must be a Git repository")
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(PROJECT_ROOT),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PilotError("Cannot inspect the StudyLoop working tree") from exc
    if result.stdout.strip():
        raise PilotError(
            "Commit tracked harness changes before starting or resuming the pilot"
        )
    return harness_commit


def find_completed_trajectory(
    *,
    output_root: Path,
    cell: dict[str, Any],
    harness_commit: str,
    after: str,
) -> dict[str, str] | None:
    try:
        after_timestamp = datetime.fromisoformat(after).timestamp()
    except ValueError as exc:
        raise PilotError(f"Invalid attempt timestamp in pilot state: {after}") from exc
    raw_root = output_root / "raw"
    if not raw_root.is_dir():
        return None
    candidates = sorted(
        raw_root.glob("*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if path.stat().st_mtime < after_timestamp - 1:
            break
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError):
            continue
        completed = next(
            (row for row in reversed(rows) if row.get("event") == "run_completed"),
            None,
        )
        if completed is None:
            continue
        record = completed.get("payload", {}).get("record", {})
        metadata = record.get("metadata", {})
        if (
            record.get("question_id") == cell["question_id"]
            and record.get("evaluation_thinking")
            == cell["evaluation_thinking"]
            and record.get("max_tool_iterations") == MAX_TOOL_ITERATIONS
            and metadata.get("harness_commit") == harness_commit
        ):
            try:
                relative_path = path.relative_to(PROJECT_ROOT)
            except ValueError:
                relative_path = path
            return {
                "run_id": str(record.get("run_id", "")),
                "trajectory": str(relative_path),
            }
    return None


def run_pilot(state_path: Path = DEFAULT_STATE_PATH) -> int:
    harness_commit = require_clean_harness()
    state = load_or_create_state(state_path, harness_commit)
    output_root = PROJECT_ROOT / "results"
    cells = state["cells"]
    completed_count = sum(cell["status"] == "completed" for cell in cells)
    print(
        f"{PILOT_NAME}: {completed_count}/{len(cells)} cells already complete",
        flush=True,
    )
    for cell in cells:
        if cell["status"] == "completed":
            continue
        attempt_started_at = cell.get("attempt_started_at")
        if isinstance(attempt_started_at, str):
            recovered = find_completed_trajectory(
                output_root=output_root,
                cell=cell,
                harness_commit=harness_commit,
                after=attempt_started_at,
            )
            if recovered is not None:
                cell.update(recovered)
                cell["status"] = "completed"
                cell["completed_at"] = _utc_now()
                write_state(state_path, state)
                print(
                    f"[{cell['sequence']}/10] recovered completed "
                    f"{cell['cell_id']}",
                    flush=True,
                )
                continue

        cell["status"] = "running"
        cell["attempts"] = int(cell.get("attempts", 0)) + 1
        cell["attempt_started_at"] = _utc_now()
        cell.pop("error", None)
        write_state(state_path, state)
        print(
            f"[{cell['sequence']}/10] starting {cell['cell_id']} "
            f"(attempt {cell['attempts']})",
            flush=True,
        )
        arguments = [
            "--condition",
            "base",
            "--question-id",
            cell["question_id"],
            "--max-tool-iterations",
            str(MAX_TOOL_ITERATIONS),
        ]
        arguments.append(
            "--evaluation-thinking"
            if cell["evaluation_thinking"]
            else "--no-evaluation-thinking"
        )
        exit_code = run_exam.main(arguments)
        if exit_code != 0:
            cell["status"] = "failed"
            cell["error"] = f"run_exam exited with status {exit_code}"
            cell["failed_at"] = _utc_now()
            write_state(state_path, state)
            print(
                f"[{cell['sequence']}/10] failed; rerun the same command "
                "to resume from this cell",
                file=sys.stderr,
                flush=True,
            )
            return exit_code
        completed = find_completed_trajectory(
            output_root=output_root,
            cell=cell,
            harness_commit=harness_commit,
            after=cell["attempt_started_at"],
        )
        if completed is None:
            cell["status"] = "failed"
            cell["error"] = "completed trajectory could not be reconciled"
            cell["failed_at"] = _utc_now()
            write_state(state_path, state)
            print(f"[{cell['sequence']}/10] {cell['error']}", file=sys.stderr)
            return 1
        cell.update(completed)
        cell["status"] = "completed"
        cell["completed_at"] = _utc_now()
        write_state(state_path, state)
        print(f"[{cell['sequence']}/10] completed {cell['run_id']}", flush=True)
    print(f"{PILOT_NAME}: all ten cells complete", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the frozen, resumable five-question Base pilot."
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help="Ignored JSON checkpoint used to resume interrupted runs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_pilot(args.state_path)
    except (ConfigurationError, PilotError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
