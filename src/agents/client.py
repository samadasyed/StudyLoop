from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ModelResponse:
    output_text: str
    output_items: list[dict[str, Any]]
    raw: dict[str, Any]
    input_tokens: int | None
    output_tokens: int | None
    continuation_items: list[dict[str, Any]] | None = None
    thinking_text: str = ""
    requires_followup: bool = False
    followup_reason: str | None = None


class ModelClient(Protocol):
    model: str

    def create_response(
        self,
        *,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelResponse: ...


class OpenAIResponsesClient:
    """Small adapter around the Responses API; imported lazily for offline tests."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        reasoning_effort: str,
        max_output_tokens: int,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI, OpenAIError
        except ImportError as exc:
            raise RuntimeError(
                "The openai package is required for live runs. Install the project "
                "with `python -m pip install -e .`."
            ) from exc
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._error_type = OpenAIError
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens

    def create_response(
        self,
        *,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": input_items,
            "store": False,
            "truncation": "disabled",
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": self.max_output_tokens,
        }
        if tools:
            request["tools"] = tools
            request["parallel_tool_calls"] = False
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        if response_format is not None:
            request["text"] = {"format": response_format}
        try:
            response = self._client.responses.create(**request)
        except self._error_type as exc:
            raise RuntimeError(f"OpenAI grader request failed: {exc}") from exc
        status = getattr(response, "status", None)
        if status not in {None, "completed"}:
            raise RuntimeError(f"OpenAI grader response was not completed: {status}")
        raw = response.model_dump(mode="json", exclude_none=True)
        output_items = [
            item.model_dump(mode="json", exclude_none=True)
            for item in response.output
        ]
        usage = response.usage
        return ModelResponse(
            output_text=response.output_text or "",
            output_items=output_items,
            raw=raw,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            continuation_items=output_items,
        )


class OllamaError(RuntimeError):
    """Raised when the private Ollama dependency is unavailable or invalid."""


class OllamaResponseError(OllamaError):
    """Raised after retaining a malformed Ollama response for trajectory logging."""

    def __init__(self, message: str, *, raw: dict[str, Any]) -> None:
        super().__init__(message)
        self.raw = raw


JsonRequester = Callable[
    [str, str, dict[str, Any] | None, float], dict[str, Any]
]


def _require_loopback_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise OllamaError(
            "Ollama requests require an HTTP(S) loopback URL without embedded "
            "credentials"
        )


class OllamaChatClient:
    """Ollama chat adapter used only for Gemma studying and answering."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout_seconds: float,
        temperature: float,
        seed: int,
        context_length: int,
        max_output_tokens: int,
        thinking: bool,
        requester: JsonRequester | None = None,
    ) -> None:
        _require_loopback_http_url(base_url)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.seed = seed
        self.context_length = context_length
        self.max_output_tokens = max_output_tokens
        self.thinking = thinking
        self._requester = requester or _request_json

    def health_check(self, *, expected_digest: str | None) -> dict[str, Any]:
        version = self._requester(
            "GET",
            f"{self.base_url}/api/version",
            None,
            self.timeout_seconds,
        )
        tags = self._requester(
            "GET",
            f"{self.base_url}/api/tags",
            None,
            self.timeout_seconds,
        )
        show = self._requester(
            "POST",
            f"{self.base_url}/api/show",
            {"model": self.model, "verbose": False},
            self.timeout_seconds,
        )
        models = tags.get("models")
        if not isinstance(models, list):
            raise OllamaError("Ollama /api/tags response lacks a models list")
        selected = next(
            (
                item
                for item in models
                if isinstance(item, dict)
                and (item.get("name") == self.model or item.get("model") == self.model)
            ),
            None,
        )
        if selected is None:
            raise OllamaError(
                f"Required Ollama model is not installed: {self.model}"
            )
        digest = selected.get("digest")
        if expected_digest and digest != expected_digest:
            raise OllamaError(
                "Ollama model digest mismatch: "
                f"expected {expected_digest}, got {digest}"
            )
        capabilities = show.get("capabilities", selected.get("capabilities", []))
        if not isinstance(capabilities, list):
            raise OllamaError("Ollama model capabilities are not a list")
        if "tools" not in capabilities:
            raise OllamaError(f"Ollama model lacks tool support: {self.model}")
        if self.thinking and "thinking" not in capabilities:
            raise OllamaError(f"Ollama model lacks thinking support: {self.model}")
        return {
            "version": version.get("version"),
            "model": self.model,
            "digest": digest,
            "details": selected.get("details"),
            "capabilities": capabilities,
        }

    def runtime_status(self) -> dict[str, Any]:
        return self._requester(
            "GET",
            f"{self.base_url}/api/ps",
            None,
            self.timeout_seconds,
        )

    def create_response(
        self,
        *,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelResponse:
        if tool_choice is not None:
            raise OllamaError("Ollama answerer does not support forced tool choice")
        if response_format is not None:
            raise OllamaError(
                "Structured grading output is reserved for the OpenAI grader"
            )
        request_thinking = self.thinking
        for item in input_items:
            if item.get("type") == "ollama_control":
                control = item.get("thinking")
                if not isinstance(control, bool):
                    raise OllamaError("Ollama thinking control must be boolean")
                request_thinking = control
        action_instructions, action_schema, tool_names = _ollama_action_protocol(
            instructions,
            tools,
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _ollama_messages(action_instructions, input_items),
            "stream": False,
            "think": request_thinking,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.context_length,
                "num_predict": self.max_output_tokens,
            },
        }
        if action_schema is not None:
            payload["format"] = action_schema
        raw = self._requester(
            "POST",
            f"{self.base_url}/api/chat",
            payload,
            self.timeout_seconds,
        )
        try:
            message = raw.get("message")
            if not isinstance(message, dict):
                raise OllamaError("Ollama chat response lacks an assistant message")
            content = message.get("content", "")
            thinking = message.get("thinking", "")
            if not isinstance(content, str) or not isinstance(thinking, str):
                raise OllamaError("Ollama assistant content/thinking must be text")
            if not content.strip() and (
                (thinking.strip() and request_thinking) or not tool_names
            ):
                if thinking.strip() and request_thinking:
                    followup_reason = (
                        "thinking_without_action"
                        if tool_names
                        else "thinking_without_final"
                    )
                else:
                    followup_reason = "empty_final"
                return ModelResponse(
                    output_text="",
                    output_items=[],
                    raw=raw,
                    input_tokens=_optional_int(raw.get("prompt_eval_count")),
                    output_tokens=_optional_int(raw.get("eval_count")),
                    continuation_items=[
                        {
                            "type": "ollama_message",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "thinking": thinking,
                            },
                            "call_ids": [],
                            "call_names": [],
                            "tool_protocol": "json_action",
                        }
                    ],
                    thinking_text=thinking,
                    requires_followup=True,
                    followup_reason=followup_reason,
                )
            if tool_names:
                action = _parse_ollama_action(content)
            else:
                if not content.strip():
                    raise OllamaError("Ollama final answer must be non-empty text")
                action = {
                    "action": "final",
                    "tool_name": "",
                    "arguments": {},
                    "answer": content,
                }
        except OllamaError as exc:
            raise OllamaResponseError(str(exc), raw=raw) from exc
        output_items: list[dict[str, Any]] = []
        call_ids: list[str] = []
        call_names: list[str] = []
        try:
            if action["action"] == "tool":
                name = action["tool_name"]
                arguments = action["arguments"]
                if name not in tool_names:
                    raise OllamaError(f"Ollama requested unavailable tool: {name}")
                if not isinstance(arguments, dict):
                    raise OllamaError(
                        f"Ollama tool {name} arguments must be an object"
                    )
                call_id = f"ollama-{uuid.uuid4().hex}"
                call_ids.append(call_id)
                call_names.append(name)
                output_items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    }
                )
                output_text = ""
            elif tool_names:
                discarded_content = action.get(
                    "_discarded_final_content", False
                )
                continuation_content = content
                if discarded_content:
                    continuation_content = json.dumps(
                        {
                            "action": "final",
                            "tool_name": "",
                            "arguments": {},
                        }
                    )
                continuation = {
                    "type": "ollama_message",
                    "message": {
                        "role": "assistant",
                        "content": continuation_content,
                    },
                    "call_ids": [],
                    "call_names": [],
                    "tool_protocol": "json_action",
                }
                return ModelResponse(
                    output_text="",
                    output_items=[],
                    raw=raw,
                    input_tokens=_optional_int(raw.get("prompt_eval_count")),
                    output_tokens=_optional_int(raw.get("eval_count")),
                    continuation_items=[continuation],
                    thinking_text=thinking,
                    requires_followup=True,
                    followup_reason=(
                        "final_signal_with_discarded_content"
                        if discarded_content
                        else "final_signal"
                    ),
                )
            else:
                output_text = action["answer"]
        except OllamaError as exc:
            raise OllamaResponseError(str(exc), raw=raw) from exc
        continuation = {
            "type": "ollama_message",
            "message": {"role": "assistant", "content": content},
            "call_ids": call_ids,
            "call_names": call_names,
            "tool_protocol": "json_action",
        }
        return ModelResponse(
            output_text=output_text,
            output_items=output_items,
            raw=raw,
            input_tokens=_optional_int(raw.get("prompt_eval_count")),
            output_tokens=_optional_int(raw.get("eval_count")),
            continuation_items=[continuation],
            thinking_text=thinking,
        )


def _ollama_messages(
    instructions: str, input_items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": instructions}
    ]
    call_names: dict[str, str] = {}
    call_protocols: dict[str, str] = {}
    for item in input_items:
        item_type = item.get("type")
        if item_type == "ollama_control":
            continue
        if item_type == "ollama_message":
            message = item.get("message")
            call_ids = item.get("call_ids")
            if not isinstance(message, dict) or not isinstance(call_ids, list):
                raise OllamaError("Invalid stored Ollama continuation message")
            messages.append(message)
            if item.get("tool_protocol") == "json_action":
                stored_names = item.get("call_names")
                if not isinstance(stored_names, list):
                    raise OllamaError("Invalid stored JSON-action tool names")
                if len(stored_names) != len(call_ids):
                    raise OllamaError("JSON-action call IDs and names do not align")
                for call_id, name in zip(call_ids, stored_names, strict=True):
                    call_names[str(call_id)] = str(name)
                    call_protocols[str(call_id)] = "json_action"
            else:
                calls = message.get("tool_calls") or []
                if len(calls) != len(call_ids):
                    raise OllamaError("Ollama continuation call IDs do not align")
                for call_id, call in zip(call_ids, calls, strict=True):
                    try:
                        call_names[str(call_id)] = str(call["function"]["name"])
                    except (KeyError, TypeError) as exc:
                        raise OllamaError("Invalid stored Ollama tool call") from exc
            continue
        if item_type == "function_call_output":
            call_id = str(item.get("call_id", ""))
            tool_name = call_names.get(call_id)
            if not tool_name:
                raise OllamaError(f"Unknown Ollama tool call ID: {call_id}")
            if call_protocols.get(call_id) == "json_action":
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "tool_result": {
                                    "name": tool_name,
                                    "output": str(item.get("output", "")),
                                }
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            else:
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": str(item.get("output", "")),
                    }
                )
            continue
        role = item.get("role")
        if role in {"user", "assistant", "system", "tool"}:
            messages.append(
                {
                    key: value
                    for key, value in item.items()
                    if key in {"role", "content", "tool_name"}
                }
            )
            continue
        raise OllamaError(f"Unsupported Ollama conversation item: {item_type}")
    return messages


def _ollama_action_protocol(
    instructions: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[str, dict[str, Any] | None, set[str]]:
    tool_definitions = tools or []
    try:
        tool_names = {str(tool["name"]) for tool in tool_definitions}
    except KeyError as exc:
        raise OllamaError(f"Invalid repository tool schema: missing {exc}") from exc
    if tool_definitions:
        name_values = ["", *sorted(tool_names)]
        availability = (
            "The available repository tool schemas are:\n"
            f"{json.dumps(tool_definitions, ensure_ascii=False)}"
        )
        protocol = (
            "\n\nRepository action protocol:\n"
            f"{availability}\n"
            "Return exactly one short JSON object with the keys action, "
            "tool_name, and arguments. Use action \"tool\" to request one tool "
            "or action \"final\" to signal that you are ready to answer. For a "
            "final action, set tool_name to an empty string and arguments to an "
            "empty object. Do not put the substantive final answer in this JSON "
            "object; it will be requested on a separate tool-free turn."
        )
        schema = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["tool", "final"]},
                "tool_name": {"type": "string", "enum": name_values},
                "arguments": {"type": "object"},
            },
            "required": ["action", "tool_name", "arguments"],
            "additionalProperties": False,
        }
    else:
        availability = "No repository tools are available on this turn."
        protocol = (
            "\n\nFinal-answer protocol:\n"
            f"{availability}\n"
            "Return the complete, non-empty final answer as plain text. Do not "
            "wrap it in JSON or request another tool."
        )
        schema = None
    return instructions + protocol, schema, tool_names


def _parse_ollama_action(content: str) -> dict[str, Any]:
    try:
        action = json.loads(content)
    except json.JSONDecodeError as exc:
        stripped = content.strip()
        if stripped and not stripped.startswith(("{", "[")):
            return {
                "action": "final",
                "tool_name": "",
                "arguments": {},
                "_discarded_final_content": True,
            }
        raise OllamaError("Ollama returned an invalid JSON action") from exc
    if not isinstance(action, dict):
        raise OllamaError("Ollama action must be a JSON object")
    expected_keys = {"action", "tool_name", "arguments"}
    if set(action) != expected_keys:
        raise OllamaError("Ollama action has unexpected or missing fields")
    action_type = action["action"]
    tool_name = action["tool_name"]
    arguments = action["arguments"]
    if action_type not in {"tool", "final"}:
        raise OllamaError(f"Ollama returned unknown action: {action_type}")
    if not isinstance(tool_name, str) or not isinstance(arguments, dict):
        raise OllamaError("Ollama action tool_name/arguments have invalid types")
    if action_type == "tool":
        if not tool_name:
            raise OllamaError("Ollama tool action fields are inconsistent")
    elif tool_name:
        raise OllamaError("Ollama final action fields are inconsistent")
    elif arguments:
        embedded_key = next(
            (
                key
                for key in (
                    "content",
                    "answer",
                    "guide",
                    "survey",
                    "grounded_answers",
                    "answers",
                    "critique",
                )
                if set(arguments) == {key}
            ),
            None,
        )
        embedded_content = (
            arguments.get(embedded_key) if embedded_key is not None else None
        )
        if (
            isinstance(embedded_content, str)
            and embedded_content.strip()
        ):
            return {
                "action": "final",
                "tool_name": "",
                "arguments": {},
                "_discarded_final_content": True,
            }
        raise OllamaError("Ollama final action fields are inconsistent")
    return action


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise OllamaError("Ollama token usage fields must be integers")
    return value


def _request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    _require_loopback_http_url(url)
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        # URL scheme, host, and embedded credentials are constrained above.
        with urllib.request.urlopen(  # nosec B310
            request, timeout=timeout_seconds
        ) as response:
            raw_body = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise OllamaError(f"Ollama HTTP {exc.code}: {body}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise OllamaError(
            f"Ollama request timed out after {timeout_seconds:g} seconds: {url}"
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise OllamaError(
                f"Ollama request timed out after {timeout_seconds:g} seconds: {url}"
            ) from exc
        raise OllamaError(
            f"Cannot reach Ollama at {url}. Confirm the SSH tunnel is running."
        ) from exc
    try:
        decoded = json.loads(raw_body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OllamaError("Ollama returned invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise OllamaError("Ollama response must be a JSON object")
    if "error" in decoded:
        raise OllamaError(f"Ollama error: {decoded['error']}")
    return decoded
