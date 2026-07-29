from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Callable

from src.agents.client import ModelClient, OllamaResponseError
from src.agents.tools import RepositoryToolError, RepositoryTools
from src.models import ToolCallRecord


EventSink = Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True)
class AgentResult:
    answer: str
    input_tokens: int | None
    output_tokens: int | None
    max_prompt_tokens: int | None
    thinking_output_chars: int
    tool_calls: list[ToolCallRecord]


def run_agent(
    *,
    client: ModelClient,
    question: str,
    instructions: str,
    tools: RepositoryTools,
    max_tool_iterations: int,
    event_sink: EventSink,
) -> AgentResult:
    input_items: list[dict[str, Any]] = [
        {"role": "user", "content": question}
    ]
    tool_records: list[ToolCallRecord] = []
    input_tokens = 0
    output_tokens = 0
    has_input_usage = True
    has_output_usage = True
    max_prompt_tokens: int | None = None
    thinking_output_chars = 0

    for iteration in range(max_tool_iterations + 1):
        available_tools = tools.schemas if iteration < max_tool_iterations else None
        try:
            response = client.create_response(
                instructions=instructions,
                input_items=input_items,
                tools=available_tools,
            )
        except OllamaResponseError as exc:
            event_sink(
                "model_response",
                {
                    "iteration": iteration,
                    "raw": exc.raw,
                    "parse_error": str(exc),
                },
            )
            raise
        event_sink(
            "model_response",
            {"iteration": iteration, "raw": response.raw},
        )
        if response.thinking_text:
            thinking_output_chars += len(response.thinking_text)
            event_sink(
                "model_thinking",
                {"iteration": iteration, "text": response.thinking_text},
            )
        if response.input_tokens is None:
            has_input_usage = False
        else:
            input_tokens += response.input_tokens
            max_prompt_tokens = max(
                max_prompt_tokens or response.input_tokens,
                response.input_tokens,
            )
        if response.output_tokens is None:
            has_output_usage = False
        else:
            output_tokens += response.output_tokens

        calls = [
            item for item in response.output_items
            if item.get("type") == "function_call"
        ]
        if not calls:
            answer = response.output_text.strip()
            if not answer:
                raise RuntimeError("Model returned neither a tool call nor final text")
            return AgentResult(
                answer=answer,
                input_tokens=input_tokens if has_input_usage else None,
                output_tokens=output_tokens if has_output_usage else None,
                max_prompt_tokens=max_prompt_tokens if has_input_usage else None,
                thinking_output_chars=thinking_output_chars,
                tool_calls=tool_records,
            )
        if iteration >= max_tool_iterations:
            raise RuntimeError("Model attempted a tool call after the tool budget")
        if len(calls) != 1:
            raise RuntimeError(
                "Expected at most one tool call per iteration; parallel calls are "
                f"disabled, but received {len(calls)}"
            )

        input_items.extend(response.continuation_items or response.output_items)
        call = calls[0]
        started_at = _now()
        error: str | None = None
        arguments: dict[str, Any] | None = None
        try:
            decoded_arguments = json.loads(call["arguments"])
            if not isinstance(decoded_arguments, dict):
                raise RepositoryToolError("Tool arguments must decode to an object")
            arguments = decoded_arguments
            output = tools.call(str(call["name"]), arguments)
        except (KeyError, TypeError, json.JSONDecodeError, RepositoryToolError) as exc:
            arguments = (
                arguments
                if isinstance(arguments, dict)
                else {"raw": call.get("arguments")}
            )
            error = f"{type(exc).__name__}: {exc}"
            output = json.dumps({"error": error})
        finished_at = _now()
        record = ToolCallRecord(
            name=str(call.get("name", "")),
            arguments=arguments,
            output=output,
            started_at=started_at,
            finished_at=finished_at,
            error=error,
        )
        tool_records.append(record)
        event_sink("tool_call", {"iteration": iteration, "record": record.__dict__})
        input_items.append(
            {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": output,
            }
        )

    raise AssertionError("Agent loop exhausted unexpectedly")


def _now() -> str:
    return datetime.now(UTC).isoformat()
