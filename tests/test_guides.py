from __future__ import annotations

import json
import unittest
from dataclasses import replace

from src.studying.guides import (
    FrozenGuide,
    FrozenGuideError,
    FrozenToolCall,
    GuideProvenance,
    validate_source_grounding,
)


def tool_call(path: str, *, error: str | None = None) -> FrozenToolCall:
    return FrozenToolCall(
        name="read_file",
        arguments_json=json.dumps({"path": path}),
        output="source",
        started_at="start",
        finished_at="finish",
        error=error,
    )


def guide() -> FrozenGuide:
    paths = tuple(f"dspy/file_{index}.py" for index in range(6))
    provenance = GuideProvenance(
        study_prompt_hashes=(),
        stage_tool_budgets=(),
        method_settings_json="{}",
        source_commit="commit",
        harness_commit="harness",
        model="model",
        model_digest="digest",
        context_length=32_768,
        temperature=0.0,
        seed=42,
        max_output_tokens=2_048,
        max_tool_output_chars=4_000,
        max_tool_calls=20,
        study_thinking=False,
    )
    return FrozenGuide(
        schema_version=1,
        condition="cheatsheet",
        guide="\n".join(paths[:4]),
        guide_sha256="hash",
        final_guide_tokens=100,
        input_tokens=100,
        output_tokens=100,
        max_prompt_tokens=100,
        tool_calls=tuple(tool_call(path) for path in paths),
        files_read=paths,
        runtime_seconds=1.0,
        recovery_events=(),
        raw_trajectory_path="raw.jsonl",
        created_at="now",
        provenance=provenance,
        stages=(),
    )


class SourceGroundingValidationTest(unittest.TestCase):
    def test_accepts_six_distinct_reads_and_four_citations(self) -> None:
        validate_source_grounding(guide())

    def test_rejects_fewer_than_six_successful_distinct_reads(self) -> None:
        candidate = guide()
        calls = candidate.tool_calls[:5] + (tool_call("dspy/file_0.py"),)
        with self.assertRaisesRegex(FrozenGuideError, "at least 6 distinct"):
            validate_source_grounding(replace(candidate, tool_calls=calls))

    def test_rejects_fewer_than_four_cited_read_paths(self) -> None:
        candidate = replace(guide(), guide="dspy/file_0.py\ndspy/file_1.py")
        with self.assertRaisesRegex(FrozenGuideError, "at least 4 explicitly"):
            validate_source_grounding(candidate)

    def test_failed_read_does_not_count(self) -> None:
        candidate = guide()
        calls = candidate.tool_calls[:5] + (
            tool_call("dspy/file_5.py", error="read failed"),
        )
        with self.assertRaisesRegex(FrozenGuideError, "at least 6 distinct"):
            validate_source_grounding(replace(candidate, tool_calls=calls))


if __name__ == "__main__":
    unittest.main()
