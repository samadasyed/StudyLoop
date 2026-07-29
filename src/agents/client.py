from __future__ import annotations

import json
import socket
import urllib.error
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


JsonRequester = Callable[
    [str, str, dict[str, Any] | None, float], dict[str, Any]
]


class OllamaChatClient:
    """Native Ollama chat adapter used only for Gemma studying and answering."""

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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _ollama_messages(instructions, input_items),
            "stream": False,
            "think": self.thinking,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.context_length,
                "num_predict": self.max_output_tokens,
            },
        }
        if tools:
            payload["tools"] = [_ollama_tool_schema(tool) for tool in tools]
        raw = self._requester(
            "POST",
            f"{self.base_url}/api/chat",
            payload,
            self.timeout_seconds,
        )
        message = raw.get("message")
        if not isinstance(message, dict):
            raise OllamaError("Ollama chat response lacks an assistant message")
        content = message.get("content", "")
        thinking = message.get("thinking", "")
        if not isinstance(content, str) or not isinstance(thinking, str):
            raise OllamaError("Ollama assistant content/thinking must be text")
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise OllamaError("Ollama assistant tool_calls must be a list")
        output_items: list[dict[str, Any]] = []
        call_ids: list[str] = []
        for raw_call in raw_calls:
            try:
                function = raw_call["function"]
                name = function["name"]
                arguments = function["arguments"]
            except (KeyError, TypeError) as exc:
                raise OllamaError("Ollama returned a malformed tool call") from exc
            if not isinstance(name, str):
                raise OllamaError("Ollama tool name must be text")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise OllamaError(
                        f"Ollama tool {name} returned invalid JSON arguments"
                    ) from exc
            if not isinstance(arguments, dict):
                raise OllamaError(f"Ollama tool {name} arguments must be an object")
            call_id = f"ollama-{uuid.uuid4().hex}"
            call_ids.append(call_id)
            output_items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                }
            )
        continuation = {
            "type": "ollama_message",
            "message": message,
            "call_ids": call_ids,
        }
        return ModelResponse(
            output_text=content,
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
    for item in input_items:
        item_type = item.get("type")
        if item_type == "ollama_message":
            message = item.get("message")
            call_ids = item.get("call_ids")
            if not isinstance(message, dict) or not isinstance(call_ids, list):
                raise OllamaError("Invalid stored Ollama continuation message")
            messages.append(message)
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


def _ollama_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    try:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
    except KeyError as exc:
        raise OllamaError(f"Invalid repository tool schema: missing {exc}") from exc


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
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw_body = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise OllamaError(f"Ollama HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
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
