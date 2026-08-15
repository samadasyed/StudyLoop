from __future__ import annotations

import json
from unittest import TestCase

from src.agents.client import OllamaChatClient, OllamaError, OllamaResponseError


MODEL = "gemma4:12b-it-qat"
DIGEST = "digest-123"


class FakeRequester:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, str, dict | None, float]] = []

    def __call__(
        self, method: str, url: str, payload: dict | None, timeout: float
    ) -> dict:
        self.calls.append((method, url, payload, timeout))
        return next(self.responses)


def client(requester: FakeRequester, *, thinking: bool = False) -> OllamaChatClient:
    return OllamaChatClient(
        model=MODEL,
        base_url="http://127.0.0.1:11435",
        timeout_seconds=30,
        temperature=0,
        seed=42,
        context_length=32_768,
        max_output_tokens=1_024,
        thinking=thinking,
        requester=requester,
    )


class OllamaChatClientTest(TestCase):
    def test_client_rejects_non_loopback_or_non_http_urls(self) -> None:
        requester = FakeRequester([])
        for base_url in (
            "file:///tmp/ollama",
            "http://example.com:11434",
            "http://user:password@127.0.0.1:11434",
        ):
            with self.subTest(base_url=base_url):
                with self.assertRaisesRegex(OllamaError, "loopback URL"):
                    OllamaChatClient(
                        model=MODEL,
                        base_url=base_url,
                        timeout_seconds=30,
                        temperature=0,
                        seed=42,
                        context_length=32_768,
                        max_output_tokens=1_024,
                        thinking=False,
                        requester=requester,
                    )

    def test_health_check_pins_digest_and_capabilities(self) -> None:
        requester = FakeRequester(
            [
                {"version": "0.32.5"},
                {
                    "models": [
                        {
                            "name": MODEL,
                            "digest": DIGEST,
                            "details": {"parameter_size": "11.9B"},
                        }
                    ]
                },
                {"capabilities": ["completion", "tools", "thinking"]},
            ]
        )
        health = client(requester, thinking=True).health_check(
            expected_digest=DIGEST
        )
        self.assertEqual(health["digest"], DIGEST)
        self.assertIn("thinking", health["capabilities"])
        self.assertEqual([call[0] for call in requester.calls], ["GET", "GET", "POST"])

    def test_health_check_rejects_wrong_digest(self) -> None:
        requester = FakeRequester(
            [
                {"version": "0.32.5"},
                {"models": [{"name": MODEL, "digest": "wrong"}]},
                {"capabilities": ["tools"]},
            ]
        )
        with self.assertRaisesRegex(OllamaError, "digest mismatch"):
            client(requester).health_check(expected_digest=DIGEST)

    def test_tool_loop_uses_structured_json_actions(self) -> None:
        requester = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "action": "tool",
                                "tool_name": "read_file",
                                "arguments": {
                                    "path": "sample.py",
                                    "start_line": 1,
                                    "end_line": 3,
                                },
                            }
                        ),
                        "thinking": "I should inspect the source.",
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                    "done": True,
                },
                {
                    "message": {
                        "role": "assistant",
                        "content": "The function returns 42.",
                    },
                    "prompt_eval_count": 180,
                    "eval_count": 12,
                    "done": True,
                },
            ]
        )
        ollama = client(requester, thinking=True)
        tools = [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a source file.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": ["integer", "null"]},
                        "end_line": {"type": ["integer", "null"]},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            }
        ]
        first = ollama.create_response(
            instructions="Use source.",
            input_items=[{"role": "user", "content": "What does it return?"}],
            tools=tools,
        )
        call = first.output_items[0]
        self.assertEqual(call["name"], "read_file")
        self.assertEqual(first.thinking_text, "I should inspect the source.")
        first_payload = requester.calls[0][2]
        assert first_payload is not None
        self.assertTrue(first_payload["think"])
        self.assertEqual(first_payload["options"]["num_ctx"], 32_768)
        self.assertNotIn("tools", first_payload)
        self.assertEqual(
            first_payload["format"]["properties"]["tool_name"]["enum"],
            ["", "read_file"],
        )
        self.assertIn("read_file", first_payload["messages"][0]["content"])

        second = ollama.create_response(
            instructions="Use source.",
            input_items=[
                {"role": "user", "content": "What does it return?"},
                *(first.continuation_items or []),
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": json.dumps({"content": "return 42"}),
                },
            ],
        )
        self.assertEqual(second.output_text, "The function returns 42.")
        second_payload = requester.calls[1][2]
        assert second_payload is not None
        self.assertEqual(
            [message["role"] for message in second_payload["messages"]],
            ["system", "user", "assistant", "user"],
        )
        tool_result = json.loads(second_payload["messages"][-1]["content"])
        self.assertEqual(
            tool_result["tool_result"]["name"], "read_file"
        )
        self.assertNotIn("format", second_payload)

    def test_rejects_unavailable_structured_tool_action(self) -> None:
        requester = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "action": "tool",
                                "tool_name": "read_file",
                                "arguments": {"path": "sample.py"},
                            }
                        ),
                    },
                    "done": True,
                }
            ]
        )
        with self.assertRaisesRegex(OllamaError, "unavailable tool"):
            client(requester).create_response(
                instructions="Use source.",
                input_items=[{"role": "user", "content": "What does it return?"}],
                tools=[
                    {
                        "type": "function",
                        "name": "glob",
                        "description": "List files.",
                        "parameters": {"type": "object"},
                    }
                ],
            )

    def test_malformed_action_retains_raw_response(self) -> None:
        raw = {
            "message": {
                "role": "assistant",
                "content": None,
            },
            "done": True,
        }
        requester = FakeRequester([raw])
        with self.assertRaises(OllamaResponseError) as raised:
            client(requester).create_response(
                instructions="Answer directly.",
                input_items=[{"role": "user", "content": "What does it return?"}],
            )
        self.assertEqual(raised.exception.raw, raw)

    def test_empty_final_response_requests_one_visible_followup(self) -> None:
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
            },
            "prompt_eval_count": 50,
            "eval_count": 12,
            "done": True,
            "done_reason": "stop",
        }
        requester = FakeRequester([raw])
        response = client(requester).create_response(
            instructions="Answer directly.",
            input_items=[{"role": "user", "content": "What does it return?"}],
        )
        self.assertTrue(response.requires_followup)
        self.assertEqual(response.followup_reason, "empty_final")
        self.assertEqual(response.raw, raw)

    def test_thinking_only_response_requests_followup(self) -> None:
        raw = {
            "message": {
                "role": "assistant",
                "content": "",
                "thinking": "I should inspect the source first.",
            },
            "prompt_eval_count": 50,
            "eval_count": 12,
            "done": True,
            "done_reason": "stop",
        }
        requester = FakeRequester([raw])
        response = client(requester, thinking=True).create_response(
            instructions="Use source.",
            input_items=[{"role": "user", "content": "What does it return?"}],
        )
        self.assertTrue(response.requires_followup)
        self.assertEqual(response.followup_reason, "thinking_without_final")
        self.assertEqual(response.thinking_text, "I should inspect the source first.")
        self.assertEqual(response.raw, raw)

    def test_final_signal_requests_plain_text_followup(self) -> None:
        raw = {
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {"action": "final", "tool_name": "", "arguments": {}}
                ),
            },
            "done": True,
        }
        requester = FakeRequester([raw])
        response = client(requester).create_response(
            instructions="Use source.",
            input_items=[{"role": "user", "content": "What does it return?"}],
            tools=[
                {
                    "type": "function",
                    "name": "glob",
                    "description": "List files.",
                    "parameters": {"type": "object"},
                }
            ],
        )
        self.assertTrue(response.requires_followup)
        self.assertEqual(response.followup_reason, "final_signal")
        self.assertEqual(response.output_text, "")

    def test_final_signal_discards_embedded_answer_before_followup(self) -> None:
        for field in ("content", "answer"):
            with self.subTest(field=field):
                raw_content = json.dumps(
                    {
                        "action": "final",
                        "tool_name": "",
                        "arguments": {
                            field: "A long answer in the wrong field."
                        },
                    }
                )
                requester = FakeRequester(
                    [
                        {
                            "message": {
                                "role": "assistant",
                                "content": raw_content,
                            },
                            "done": True,
                        }
                    ]
                )
                response = client(requester).create_response(
                    instructions="Use source.",
                    input_items=[
                        {"role": "user", "content": "What does it return?"}
                    ],
                    tools=[
                        {
                            "type": "function",
                            "name": "glob",
                            "description": "List files.",
                            "parameters": {"type": "object"},
                        }
                    ],
                )
                self.assertTrue(response.requires_followup)
                self.assertEqual(
                    response.followup_reason,
                    "final_signal_with_discarded_content",
                )
                self.assertEqual(response.raw["message"]["content"], raw_content)
                continuation = response.continuation_items[0]
                self.assertEqual(
                    json.loads(continuation["message"]["content"]),
                    {"action": "final", "tool_name": "", "arguments": {}},
                )

    def test_plain_text_action_is_discarded_but_malformed_json_is_rejected(
        self,
    ) -> None:
        tools = [
            {
                "type": "function",
                "name": "glob",
                "description": "List files.",
                "parameters": {"type": "object"},
            }
        ]
        requester = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Call the public API and return the result.",
                    },
                    "done": True,
                }
            ]
        )
        response = client(requester).create_response(
            instructions="Use source.",
            input_items=[{"role": "user", "content": "What does it return?"}],
            tools=tools,
        )
        self.assertTrue(response.requires_followup)
        self.assertEqual(
            response.followup_reason,
            "final_signal_with_discarded_content",
        )

        malformed = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"action": "final"',
                    },
                    "done": True,
                }
            ]
        )
        with self.assertRaisesRegex(
            OllamaResponseError, "invalid JSON action"
        ):
            client(malformed).create_response(
                instructions="Use source.",
                input_items=[
                    {"role": "user", "content": "What does it return?"}
                ],
                tools=tools,
            )

    def test_final_signal_discards_embedded_guide_before_followup(self) -> None:
        raw_content = json.dumps(
            {
                "action": "final",
                "tool_name": "",
                "arguments": {"guide": "Do not use this embedded guide."},
            }
        )
        requester = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": raw_content,
                    },
                    "done": True,
                }
            ]
        )
        response = client(requester).create_response(
            instructions="Use source.",
            input_items=[{"role": "user", "content": "Write a guide."}],
            tools=[
                {
                    "type": "function",
                    "name": "glob",
                    "description": "List files.",
                    "parameters": {"type": "object"},
                }
            ],
        )
        self.assertTrue(response.requires_followup)
        self.assertEqual(
            response.followup_reason,
            "final_signal_with_discarded_content",
        )
        continuation = response.continuation_items[0]
        self.assertEqual(
            json.loads(continuation["message"]["content"]),
            {"action": "final", "tool_name": "", "arguments": {}},
        )

    def test_final_signal_discards_embedded_study_stage_before_followup(
        self,
    ) -> None:
        for field in ("survey", "grounded_answers", "answers", "critique"):
            with self.subTest(field=field):
                requester = FakeRequester(
                    [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "final",
                                        "tool_name": "",
                                        "arguments": {
                                            field: "Discard this embedded artifact."
                                        },
                                    }
                                ),
                            },
                            "done": True,
                        }
                    ]
                )
                response = client(requester).create_response(
                    instructions="Use source.",
                    input_items=[
                        {"role": "user", "content": "Complete the stage."}
                    ],
                    tools=[
                        {
                            "type": "function",
                            "name": "glob",
                            "description": "List files.",
                            "parameters": {"type": "object"},
                        }
                    ],
                )
                self.assertTrue(response.requires_followup)
                self.assertEqual(
                    response.followup_reason,
                    "final_signal_with_discarded_content",
                )

    def test_final_signal_rejects_other_nonempty_arguments(self) -> None:
        requester = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "action": "final",
                                "tool_name": "",
                                "arguments": {"path": "sample.py"},
                            }
                        ),
                    },
                    "done": True,
                }
            ]
        )
        with self.assertRaisesRegex(
            OllamaResponseError, "final action fields are inconsistent"
        ):
            client(requester).create_response(
                instructions="Use source.",
                input_items=[
                    {"role": "user", "content": "What does it return?"}
                ],
                tools=[
                    {
                        "type": "function",
                        "name": "glob",
                        "description": "List files.",
                        "parameters": {"type": "object"},
                    }
                ],
            )

    def test_request_control_disables_thinking_without_sending_a_message(self) -> None:
        requester = FakeRequester(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "action": "tool",
                                "tool_name": "glob",
                                "arguments": {"pattern": "**/*.py"},
                            }
                        ),
                    },
                    "done": True,
                }
            ]
        )
        response = client(requester, thinking=True).create_response(
            instructions="Use source.",
            input_items=[
                {"role": "user", "content": "Find Python files."},
                {"type": "ollama_control", "thinking": False},
            ],
            tools=[
                {
                    "type": "function",
                    "name": "glob",
                    "description": "List files.",
                    "parameters": {"type": "object"},
                }
            ],
        )
        self.assertEqual(response.output_items[0]["name"], "glob")
        payload = requester.calls[0][2]
        assert payload is not None
        self.assertFalse(payload["think"])
        self.assertEqual(
            [message["role"] for message in payload["messages"]],
            ["system", "user"],
        )
