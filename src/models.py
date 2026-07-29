from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RubricClaim:
    claim_id: str
    claim_type: str
    weight: int
    statement: str
    span_ids: list[str]


@dataclass(frozen=True)
class EvidenceSpan:
    span_id: str
    path: str
    start_line: int
    end_line: int
    excerpt: str


@dataclass(frozen=True)
class EvaluationItem:
    id: str
    question: str
    gold_answer: str | None
    rubric: list[RubricClaim] | None
    evidence: list[EvidenceSpan] | None
    topic: str | None = None


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    output: str
    started_at: str
    finished_at: str
    error: str | None = None


@dataclass(frozen=True)
class ClaimGrade:
    claim_id: str
    satisfied: bool
    reason: str


@dataclass(frozen=True)
class GradeResult:
    claims: list[ClaimGrade]
    score_lenient: float
    score_strict: float
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    condition: str
    evaluation_thinking: bool
    study_thinking: bool
    question_id: str
    model: str
    max_tool_iterations: int
    answer: str
    input_tokens: int | None
    output_tokens: int | None
    max_prompt_tokens: int | None
    tool_calls: list[ToolCallRecord]
    files_read: list[str]
    runtime_seconds: float
    score_lenient: float | None
    score_strict: float | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
