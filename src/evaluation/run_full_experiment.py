"""Run the source-grounded-v2 540-trajectory factorial experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import (
    DEFAULT_GRADER_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_MODEL_DIGEST,
    DSPY_COMMIT,
    STUDYBENCH_REVISION,
    from_environment,
    prompt_text,
    sha256_text,
)
from src.evaluation.dataset import load_items
from src.evaluation.run_exam import main as run_exam_main
from src.studying.cheatsheet import CheatsheetSettings, generate_cheatsheet
from src.studying.guides import (
    FrozenGuide,
    load_frozen_guide,
    validate_source_grounding,
)
from src.studying.studyloop import StudyLoopSettings, generate_studyloop_guide
from src.agents.client import OllamaChatClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_NAME = "studyloop-full-source-grounded-v2-final"
DEFAULT_ROOT = PROJECT_ROOT / "results" / "experiments" / EXPERIMENT_NAME
STATE_NAME = "state.json"
CONDITIONS = ("base", "cheatsheet", "studyloop")
BUDGETS = (("direct", 0), ("search-5", 5), ("search-20", 20))
THINKING = (False, True)
MAX_ATTEMPTS = 3
SEED = 42
CONTEXT_LENGTH = 32_768
MAX_OUTPUT_TOKENS = 2_048
MAX_TOOL_OUTPUT_CHARS = 4_000


class FullExperimentError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(UTC).isoformat()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def git_commit() -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    if dirty:
        raise FullExperimentError("Commit all harness changes before launch")
    return commit


def prompt_hashes() -> dict[str, str]:
    paths = sorted((PROJECT_ROOT / "prompts").glob("*.txt"))
    return {path.name: sha256_text(prompt_text(path)) for path in paths}


def question_ids() -> tuple[str, ...]:
    path = PROJECT_ROOT / "artifacts/datasets/studybench/dspy.jsonl"
    items = load_items(path, limit=None)
    if len(items) != 30:
        raise FullExperimentError(f"Expected 30 questions, found {len(items)}")
    return tuple(item.id for item in items)


def build_plan(ids: tuple[str, ...]) -> list[dict[str, Any]]:
    template = [
        (condition, label, budget, thinking)
        for label, budget in BUDGETS
        for condition in CONDITIONS
        for thinking in THINKING
    ]
    cells: list[dict[str, Any]] = []
    sequence = 1
    for index, question_id in enumerate(ids):
        offset = (index * 5) % len(template)
        for condition, label, budget, thinking in template[offset:] + template[:offset]:
            cells.append({
                "sequence": sequence,
                "cell_id": f"{question_id}::{condition}::{label}::thinking-{int(thinking)}",
                "question_id": question_id,
                "condition": condition,
                "budget": label,
                "max_tool_iterations": budget,
                "evaluation_thinking": thinking,
                "status": "pending",
                "attempts": 0,
            })
            sequence += 1
    if len(cells) != 540 or len({cell["cell_id"] for cell in cells}) != 540:
        raise FullExperimentError("Full plan is not exactly 540 unique cells")
    return cells


def new_state(commit: str) -> dict[str, Any]:
    timestamp = now()
    return {
        "schema_version": 1,
        "experiment_name": EXPERIMENT_NAME,
        "status": "preparing",
        "harness_commit": commit,
        "created_at": timestamp,
        "updated_at": timestamp,
        "configuration": {
            "conditions": list(CONDITIONS),
            "budgets": [{"label": x, "max_tool_iterations": y} for x, y in BUDGETS],
            "evaluation_thinking": list(THINKING), "study_thinking": False,
            "seed": SEED, "temperature": 0.0, "context_length": CONTEXT_LENGTH,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_tool_output_chars": MAX_TOOL_OUTPUT_CHARS,
            "answer_model": DEFAULT_OLLAMA_MODEL,
            "answer_model_digest": DEFAULT_OLLAMA_MODEL_DIGEST,
            "grader_model": DEFAULT_GRADER_MODEL,
            "dataset_revision": STUDYBENCH_REVISION,
            "repository_commit": DSPY_COMMIT,
            "prompt_hashes": prompt_hashes(),
            "max_attempts": MAX_ATTEMPTS,
            "execution": "sequential",
        },
        "guides": {name: {"status": "pending", "attempts": 0} for name in ("cheatsheet", "studyloop")},
        "cells": [],
        "failures": [],
    }


def load_state(path: Path, commit: str) -> dict[str, Any]:
    if not path.exists():
        state = new_state(commit)
        atomic_json(path, state)
        return state
    state = json.loads(path.read_text())
    if state.get("experiment_name") != EXPERIMENT_NAME:
        raise FullExperimentError("Checkpoint belongs to another experiment")
    if state.get("harness_commit") != commit:
        raise FullExperimentError("Checkpoint harness commit differs from HEAD")
    expected = new_state(commit)
    actual_configuration = dict(state.get("configuration", {}))
    frozen_ids = actual_configuration.pop("question_ids", None)
    if actual_configuration != expected["configuration"]:
        raise FullExperimentError("Checkpoint configuration drift detected")
    if state.get("cells"):
        if not isinstance(frozen_ids, list) or len(frozen_ids) != 30:
            raise FullExperimentError("Checkpoint has no frozen 30-question order")
        expected_ids = [cell["cell_id"] for cell in build_plan(tuple(frozen_ids))]
        if [cell.get("cell_id") for cell in state["cells"]] != expected_ids:
            raise FullExperimentError("Checkpoint cell plan drift detected")
    return state


def save(path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = now()
    atomic_json(path, state)


def client(*, thinking: bool = False) -> OllamaChatClient:
    return OllamaChatClient(
        model=DEFAULT_OLLAMA_MODEL, base_url=DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds=float(os.environ.get("STUDYLOOP_OLLAMA_TIMEOUT_SECONDS", "900")),
        temperature=0.0, seed=SEED, context_length=CONTEXT_LENGTH,
        max_output_tokens=MAX_OUTPUT_TOKENS, thinking=thinking,
    )


def preflight(root: Path) -> None:
    settings = from_environment(
        dataset_path=PROJECT_ROOT / "artifacts/datasets/studybench/dspy.jsonl",
        repository_path=PROJECT_ROOT / "artifacts/repos/dspy",
        output_root=root, model=None, grader_model=None, condition="base",
        question_limit=1, question_ids=(), max_tool_iterations=0,
        evaluation_thinking=False, ollama_context_length=None,
        ollama_max_output_tokens=None, max_tool_output_chars=None,
    )
    settings.validate(require_credentials=True)
    expected = {
        "model": DEFAULT_OLLAMA_MODEL, "digest": DEFAULT_OLLAMA_MODEL_DIGEST,
        "url": DEFAULT_OLLAMA_BASE_URL, "context": CONTEXT_LENGTH,
        "output": MAX_OUTPUT_TOKENS, "seed": SEED, "temperature": 0.0,
        "tool_output": MAX_TOOL_OUTPUT_CHARS, "grader": DEFAULT_GRADER_MODEL,
    }
    actual = {
        "model": settings.model, "digest": settings.ollama_model_digest,
        "url": settings.ollama_base_url, "context": settings.ollama_context_length,
        "output": settings.ollama_max_output_tokens, "seed": settings.ollama_seed,
        "temperature": settings.ollama_temperature,
        "tool_output": settings.max_tool_output_chars, "grader": settings.grader_model,
    }
    if actual != expected:
        raise FullExperimentError(
            "Environment drift: " + ", ".join(key for key in expected if actual[key] != expected[key])
        )
    client(thinking=True).health_check(expected_digest=DEFAULT_OLLAMA_MODEL_DIGEST)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_guides(state: dict[str, Any], state_path: Path, root: Path, commit: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    model_client = client()
    model_client.health_check(expected_digest=DEFAULT_OLLAMA_MODEL_DIGEST)
    repository = PROJECT_ROOT / "artifacts/repos/dspy"
    for condition in ("cheatsheet", "studyloop"):
        entry = state["guides"][condition]
        if entry["status"] == "completed":
            path = Path(entry["path"])
            guide = load_frozen_guide(path)
            validate_source_grounding(guide)
            if sha256_file(path) != entry["artifact_sha256"] or guide.provenance.harness_commit != commit:
                raise FullExperimentError(f"Frozen {condition} guide provenance changed")
            paths[condition] = path
            continue
        while entry["attempts"] < MAX_ATTEMPTS:
            entry.update(status="running", started_at=now(), attempts=entry["attempts"] + 1)
            save(state_path, state)
            try:
                settings_args = dict(
                    repository_path=repository, output_root=root,
                    model=DEFAULT_OLLAMA_MODEL, model_digest=DEFAULT_OLLAMA_MODEL_DIGEST,
                )
                if condition == "cheatsheet":
                    guide, path = generate_cheatsheet(
                        CheatsheetSettings(**settings_args), client=model_client,
                        require_frozen_model=True,
                    )
                else:
                    guide, path = generate_studyloop_guide(
                        StudyLoopSettings(**settings_args), client=model_client,
                        require_frozen_model=True,
                    )
                validate_source_grounding(guide)
                entry.update(status="completed", completed_at=now(), path=str(path.resolve()),
                             guide_sha256=guide.guide_sha256, artifact_sha256=sha256_file(path))
                entry.pop("error", None)
                save(state_path, state)
                paths[condition] = path.resolve()
                break
            except Exception as exc:
                entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                save(state_path, state)
        if condition not in paths:
            raise FullExperimentError(f"Could not produce valid {condition} guide after {MAX_ATTEMPTS} attempts")
    return paths


def terminal_record(path: Path) -> dict[str, Any] | None:
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return None
    for row in reversed(rows):
        if row.get("event") == "run_completed":
            return row.get("payload", {}).get("record")
        if row.get("event") == "run_failed":
            return None
    return None


def find_completed(root: Path, cell: dict[str, Any], commit: str, guide_hash: str | None) -> tuple[Path, dict[str, Any]] | None:
    for path in sorted((root / "raw").glob("*.jsonl"), reverse=True):
        record = terminal_record(path)
        if not record:
            continue
        metadata = record.get("metadata", {})
        if (
            record.get("question_id") == cell["question_id"]
            and record.get("condition") == cell["condition"]
            and record.get("evaluation_thinking") == cell["evaluation_thinking"]
            and record.get("max_tool_iterations") == cell["max_tool_iterations"]
            and metadata.get("harness_commit") == commit
            and metadata.get("guide_sha256") == guide_hash
            and metadata.get("dataset_revision") == STUDYBENCH_REVISION
            and metadata.get("repository_commit") == DSPY_COMMIT
        ):
            return path, record
    return None


def run_cell(cell: dict[str, Any], root: Path, guides: dict[str, Path]) -> int:
    args = ["--condition", cell["condition"], "--question-id", cell["question_id"],
            "--max-tool-iterations", str(cell["max_tool_iterations"]),
            "--output-root", str(root),
            "--evaluation-thinking" if cell["evaluation_thinking"] else "--no-evaluation-thinking"]
    if cell["condition"] != "base":
        args += ["--guide-path", str(guides[cell["condition"]])]
    return run_exam_main(args)


def write_canonical_scores(root: Path, cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cell in cells:
        if cell["status"] == "completed":
            record = terminal_record(Path(cell["trajectory"]))
            if record:
                records.append(record)
    fields = ["run_id", "question_id", "condition", "budget", "max_tool_iterations",
              "evaluation_thinking", "score_lenient", "score_strict", "input_tokens",
              "output_tokens", "tool_calls", "files_read", "runtime_seconds", "trajectory"]
    temporary = root / "scores.canonical.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        by_id = {cell["run_id"]: cell for cell in cells if cell.get("run_id")}
        for record in records:
            cell = by_id[record["run_id"]]
            writer.writerow({
                "run_id": record["run_id"], "question_id": record["question_id"],
                "condition": record["condition"], "budget": cell["budget"],
                "max_tool_iterations": record["max_tool_iterations"],
                "evaluation_thinking": record["evaluation_thinking"],
                "score_lenient": record["score_lenient"], "score_strict": record["score_strict"],
                "input_tokens": record["input_tokens"], "output_tokens": record["output_tokens"],
                "tool_calls": len(record["tool_calls"]), "files_read": len(record["files_read"]),
                "runtime_seconds": record["runtime_seconds"], "trajectory": cell["trajectory"],
            })
    temporary.replace(root / "scores.canonical.csv")
    return records


def finalize(root: Path, state: dict[str, Any]) -> None:
    records = write_canonical_scores(root, state["cells"])
    analysis = root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, int, bool], list[float]] = {}
    for record in records:
        key = (record["condition"], record["max_tool_iterations"], record["evaluation_thinking"])
        groups.setdefault(key, []).append(float(record["score_lenient"]))
    rng = random.Random(SEED)
    rows = []
    for key, values in sorted(groups.items()):
        boots = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(10_000)]
        boots.sort()
        rows.append((*key, len(values), statistics.mean(values), boots[249], boots[9749]))
    with (analysis / "expertise_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["condition", "budget", "thinking", "n", "mean_lenient", "ci_low", "ci_high"]); writer.writerows(rows)
    failures = [cell for cell in state["cells"] if cell["status"] != "completed"]
    (analysis / "failure_analysis.json").write_text(json.dumps(failures, indent=2) + "\n")
    compute = [{"run_id": r["run_id"], "condition": r["condition"],
                "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                "runtime_seconds": r["runtime_seconds"], "score_lenient": r["score_lenient"]} for r in records]
    (analysis / "performance_vs_compute.json").write_text(json.dumps(compute, indent=2) + "\n")
    (analysis / "cost_compute_table.json").write_text(json.dumps(compute, indent=2) + "\n")
    points = []
    max_tokens = max((int(r["input_tokens"] or 0) + int(r["output_tokens"] or 0) for r in records), default=1)
    for r in records:
        tokens = int(r["input_tokens"] or 0) + int(r["output_tokens"] or 0)
        x = 50 + 700 * tokens / max_tokens
        y = 550 - 5 * float(r["score_lenient"] or 0)
        points.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" opacity="0.45"/>')
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="400" y="25" text-anchor="middle">Performance vs generated compute</text>'
        '<line x1="50" y1="550" x2="750" y2="550" stroke="black"/>'
        '<line x1="50" y1="50" x2="50" y2="550" stroke="black"/>'
        '<text x="400" y="585" text-anchor="middle">Input + output tokens</text>'
        '<text x="15" y="300" transform="rotate(-90 15 300)" text-anchor="middle">Lenient score</text>'
        + ''.join(points) + '</svg>\n'
    )
    (analysis / "performance_vs_compute.svg").write_text(svg)
    manifest = {"experiment": EXPERIMENT_NAME, "completed_at": now(),
                "harness_commit": state["harness_commit"], "configuration": state["configuration"],
                "guides": state["guides"], "successful": len(records), "failed": len(failures)}
    atomic_json(root / "run_manifest.json", manifest)


def run(root: Path, *, prepare_only: bool = False) -> None:
    commit = git_commit()
    state_path = root / STATE_NAME
    state = load_state(state_path, commit)
    preflight(root)
    state["status"] = "preparing"; save(state_path, state)
    guides = prepare_guides(state, state_path, root, commit)
    if not state["cells"]:
        ids = question_ids()
        state["configuration"]["question_ids"] = list(ids)
        state["cells"] = build_plan(ids)
        save(state_path, state)
    if prepare_only:
        state["status"] = "prepared"
        save(state_path, state)
        return
    state["status"] = "running"; state.setdefault("run_started_at", now()); save(state_path, state)
    for cell in state["cells"]:
        guide_hash = state["guides"].get(cell["condition"], {}).get("guide_sha256")
        found = find_completed(root, cell, commit, guide_hash)
        if found:
            path, record = found
            cell.update(status="completed", run_id=record["run_id"], trajectory=str(path.resolve()))
            save(state_path, state); continue
        while cell["attempts"] < MAX_ATTEMPTS:
            cell.update(status="running", started_at=now(), attempts=cell["attempts"] + 1)
            state["current_cell_id"] = cell["cell_id"]; save(state_path, state)
            print(f"[{cell['sequence']}/540] {cell['cell_id']} attempt {cell['attempts']}", flush=True)
            try:
                code = run_cell(cell, root, guides)
                if code != 0: raise RuntimeError(f"run_exam exited {code}")
                found = find_completed(root, cell, commit, guide_hash)
                if not found: raise RuntimeError("completed trajectory was not reconcilable")
                path, record = found
                cell.update(status="completed", completed_at=now(), run_id=record["run_id"], trajectory=str(path.resolve()))
                cell.pop("error", None); save(state_path, state); break
            except Exception as exc:
                cell.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_at=now())
                save(state_path, state)
                if cell["attempts"] < MAX_ATTEMPTS: time.sleep(10)
        if cell["status"] != "completed":
            state["failures"].append({"cell_id": cell["cell_id"], "error": cell.get("error")})
            save(state_path, state)
    state.pop("current_cell_id", None)
    finalize(root, state)
    state["status"] = "completed_with_failures" if state["failures"] else "completed"
    state["completed_at"] = now(); save(state_path, state)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="Generate/audit guides and freeze the 540-cell plan without evaluation.",
    )
    args = parser.parse_args()
    try:
        run(args.output_root.resolve(), prepare_only=args.prepare_only)
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
