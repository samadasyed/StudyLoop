from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from src.agents.client import ModelClient
from src.models import ClaimGrade, EvaluationItem, GradeResult


class GradingError(ValueError):
    """Raised when a judge response cannot be applied consistently."""


def grade_answer(
    *,
    client: ModelClient,
    item: EvaluationItem,
    candidate_answer: str,
    instructions: str,
    event_sink,
) -> GradeResult:
    if item.gold_answer is None or item.rubric is None or item.evidence is None:
        raise GradingError("Gold answer, rubric, and evidence are required for grading")
    payload = {
        "question": item.question,
        "candidate_answer": candidate_answer,
        "gold_answer": item.gold_answer,
        "rubric": [asdict(claim) for claim in item.rubric],
        "evidence": [asdict(span) for span in item.evidence],
    }
    response = client.create_response(
        instructions=instructions,
        input_items=[
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False),
            }
        ],
        response_format=_grade_response_format(),
    )
    event_sink("grader_response", {"raw": response.raw})
    try:
        decoded = json.loads(response.output_text)
        raw_claims = decoded["claims"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise GradingError("Judge returned invalid structured grade") from exc
    if not isinstance(raw_claims, list):
        raise GradingError("Judge grade 'claims' must be a list")
    expected = {claim.claim_id: claim for claim in item.rubric}
    grades: list[ClaimGrade] = []
    seen: set[str] = set()
    for raw in raw_claims:
        if not isinstance(raw, dict):
            raise GradingError("Every judge claim decision must be an object")
        claim_id = raw.get("claim_id")
        if claim_id not in expected or claim_id in seen:
            raise GradingError(f"Unexpected or duplicate claim grade: {claim_id}")
        if not isinstance(raw.get("satisfied"), bool):
            raise GradingError(f"Claim {claim_id} lacks a boolean decision")
        reason = raw.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise GradingError(f"Claim {claim_id} lacks a reason")
        seen.add(claim_id)
        grades.append(
            ClaimGrade(
                claim_id=claim_id,
                satisfied=raw["satisfied"],
                reason=reason,
            )
        )
    missing = expected.keys() - seen
    if missing:
        raise GradingError(f"Judge omitted claims: {sorted(missing)}")
    satisfied = {grade.claim_id for grade in grades if grade.satisfied}
    lenient = float(
        sum(claim.weight for claim in item.rubric if claim.claim_id in satisfied)
    )
    every_core = all(
        claim.claim_id in satisfied
        for claim in item.rubric
        if claim.claim_type == "core"
    )
    strict = lenient if every_core else 0.0
    return GradeResult(
        claims=grades,
        score_lenient=lenient,
        score_strict=strict,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )


def _grade_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "studybench_grade",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim_id": {"type": "string"},
                            "satisfied": {"type": "boolean"},
                            "reason": {"type": "string"},
                        },
                        "required": ["claim_id", "satisfied", "reason"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["claims"],
            "additionalProperties": False,
        },
    }
