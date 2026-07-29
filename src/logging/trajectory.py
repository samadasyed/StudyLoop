from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.models import RunRecord


SCORE_FIELDS = [
    "run_id",
    "condition",
    "evaluation_thinking",
    "study_thinking",
    "question_id",
    "model",
    "grader_model",
    "max_tool_iterations",
    "score_lenient",
    "score_strict",
    "input_tokens",
    "output_tokens",
    "max_prompt_tokens",
    "grader_input_tokens",
    "grader_output_tokens",
    "tool_call_count",
    "files_read_count",
    "runtime_seconds",
    "trajectory_path",
]


class TrajectoryLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event_type,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def append_score(path: Path, record: RunRecord, trajectory_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "run_id": record.run_id,
        "condition": record.condition,
        "evaluation_thinking": record.evaluation_thinking,
        "study_thinking": record.study_thinking,
        "question_id": record.question_id,
        "model": record.model,
        "grader_model": record.metadata.get("grader_model"),
        "max_tool_iterations": record.max_tool_iterations,
        "score_lenient": record.score_lenient,
        "score_strict": record.score_strict,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "max_prompt_tokens": record.max_prompt_tokens,
        "grader_input_tokens": record.metadata.get("grader_input_tokens"),
        "grader_output_tokens": record.metadata.get("grader_output_tokens"),
        "tool_call_count": len(record.tool_calls),
        "files_read_count": len(record.files_read),
        "runtime_seconds": f"{record.runtime_seconds:.6f}",
        "trajectory_path": str(trajectory_path),
    }
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
