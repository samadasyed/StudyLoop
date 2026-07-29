from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase

from src.agents.client import OpenAIResponsesClient


class FakeResponses:
    def __init__(self) -> None:
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(
            output_text='{"claims":[]}',
            output=[],
            usage=SimpleNamespace(input_tokens=20, output_tokens=10),
            model_dump=lambda **_: {
                "model": "gpt-5.6-sol",
                "output_text": '{"claims":[]}',
            },
        )


class OpenAIGraderClientTest(TestCase):
    def test_sol_grader_uses_fixed_reasoning_and_structured_output(self) -> None:
        responses = FakeResponses()
        client = OpenAIResponsesClient(
            model="gpt-5.6-sol",
            api_key="test-key",
            reasoning_effort="high",
            max_output_tokens=8_192,
        )
        client._client = SimpleNamespace(responses=responses)
        response_format = {
            "type": "json_schema",
            "name": "grade",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
        result = client.create_response(
            instructions="Grade.",
            input_items=[{"role": "user", "content": "{}"}],
            response_format=response_format,
        )
        request = responses.request
        self.assertEqual(request["model"], "gpt-5.6-sol")
        self.assertEqual(request["reasoning"], {"effort": "high"})
        self.assertEqual(request["text"]["format"], response_format)
        self.assertEqual(request["max_output_tokens"], 8_192)
        self.assertFalse(request["store"])
        self.assertEqual(request["truncation"], "disabled")
        self.assertNotIn("tools", request)
        self.assertEqual(result.input_tokens, 20)
