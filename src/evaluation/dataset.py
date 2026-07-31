from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from src.models import EvaluationItem, EvidenceSpan, RubricClaim


class DatasetError(ValueError):
    """Raised when StudyBench data does not match the pinned schema."""


def load_items(
    path: Path,
    *,
    limit: int | None = None,
    item_ids: Sequence[str] | None = None,
) -> list[EvaluationItem]:
    requested_ids = tuple(item_ids or ())
    if len(set(requested_ids)) != len(requested_ids):
        raise DatasetError("Requested evaluation ids must be unique")
    items: list[EvaluationItem] = []
    seen_ids: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"Cannot read dataset: {path}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            item = _normalize(row)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise DatasetError(
                f"Invalid dataset row at {path}:{line_number}: {exc}"
            ) from exc
        if item.id in seen_ids:
            raise DatasetError(f"Duplicate evaluation id: {item.id}")
        seen_ids.add(item.id)
        items.append(item)
        if not requested_ids and limit is not None and len(items) >= limit:
            break
    if not items:
        raise DatasetError(f"Dataset contains no evaluation items: {path}")
    if requested_ids:
        items_by_id = {item.id: item for item in items}
        missing = [
            item_id for item_id in requested_ids if item_id not in items_by_id
        ]
        if missing:
            raise DatasetError(
                f"Requested evaluation ids not found: {', '.join(missing)}"
            )
        return [items_by_id[item_id] for item_id in requested_ids]
    return items


def _normalize(row: dict[str, Any]) -> EvaluationItem:
    required = {"id", "question", "gold_answer", "rubric", "evidence"}
    missing = sorted(required - row.keys())
    if missing:
        raise DatasetError(f"Missing fields: {', '.join(missing)}")
    rubric = [
        RubricClaim(
            claim_id=_nonempty(claim["claim_id"], "claim_id"),
            claim_type=_claim_type(claim["claim_type"]),
            weight=_weight(claim["weight"]),
            statement=_nonempty(claim["statement"], "statement"),
            span_ids=[_nonempty(value, "span_id") for value in claim["span_ids"]],
        )
        for claim in row["rubric"]
    ]
    evidence = [
        EvidenceSpan(
            span_id=_nonempty(span["span_id"], "span_id"),
            path=_nonempty(span["path"], "path"),
            start_line=int(span["start_line"]),
            end_line=int(span["end_line"]),
            excerpt=_nonempty(span["excerpt"], "excerpt"),
        )
        for span in row["evidence"]
    ]
    if not rubric:
        raise DatasetError("rubric cannot be empty")
    if sum(claim.weight for claim in rubric) != 100:
        raise DatasetError("rubric weights must sum to 100")
    claim_ids = [claim.claim_id for claim in rubric]
    if len(set(claim_ids)) != len(claim_ids):
        raise DatasetError("rubric claim ids must be unique")
    span_ids = {span.span_id for span in evidence}
    unresolved = {
        span_id
        for claim in rubric
        for span_id in claim.span_ids
        if span_id not in span_ids
    }
    if unresolved:
        raise DatasetError(
            f"rubric references missing evidence: {sorted(unresolved)}"
        )
    return EvaluationItem(
        id=_nonempty(row["id"], "id"),
        topic=_optional_string(row.get("topic")),
        question=_nonempty(row["question"], "question"),
        gold_answer=_optional_string(row["gold_answer"]),
        rubric=rubric,
        evidence=evidence,
    )


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{field} must be a non-empty string")
    return value


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DatasetError("optional text field must be a string or null")
    return value


def _claim_type(value: Any) -> str:
    result = _nonempty(value, "claim_type")
    if result not in {"core", "supporting"}:
        raise DatasetError(f"unsupported claim_type: {result}")
    return result


def _weight(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DatasetError("claim weight must be a positive integer")
    return value
