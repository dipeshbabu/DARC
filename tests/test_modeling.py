from __future__ import annotations

import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from darc.modeling import (
    BudgetExceeded,
    BudgetLedger,
    ModelConfig,
    ModelRequest,
    RequestBudget,
)
from darc.modeling.providers import (
    AnthropicMessagesProvider,
    GeminiGenerateContentProvider,
    MissingCredential,
    OpenAIResponsesProvider,
    build_provider,
)


class FakeTransport:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post_json(self, url, *, headers, payload, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "payload": payload,
                "timeout": timeout,
            }
        )
        return self.response


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}},
}


class ModelingTests(unittest.TestCase):
    def test_portkey_uses_its_own_credential_header(self):
        transport = FakeTransport({"id": "gateway-id", "choices": [
            {"message": {"content": '{"ok":true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 4}})
        config = ModelConfig("portkey", "gemini-2.5-flash-lite", api_key_env="DARC_TEST_KEY",
                             base_url="https://api.portkey.ai/v1")
        with patch.dict(os.environ, {"DARC_TEST_KEY": "test-only-secret"}):
            response = build_provider(config, transport=transport).generate(ModelRequest("s", "u"))
        self.assertEqual(transport.calls[0]["headers"], {"x-portkey-api-key": "test-only-secret"})
        self.assertEqual(transport.calls[0]["url"], "https://api.portkey.ai/v1/chat/completions")
        self.assertEqual(response.response_id, "gateway-id")

    def test_missing_key_fails_without_transport_call(self) -> None:
        transport = FakeTransport({})
        config = ModelConfig(
            provider="openai", model="gpt-test", api_key_env="DARC_TEST_MISSING"
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DARC_TEST_MISSING", None)
            with self.assertRaises(MissingCredential):
                OpenAIResponsesProvider(config, transport).generate(
                    ModelRequest("system", "user")
                )
        self.assertEqual(transport.calls, [])

    def test_openai_responses_payload_and_parse(self) -> None:
        transport = FakeTransport(
            {
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": '{"ok":true}'}],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "total_tokens": 14,
                },
            }
        )
        config = ModelConfig(
            provider="openai",
            model="gpt-test",
            api_key_env="DARC_TEST_KEY",
            reasoning_effort="low",
        )
        with patch.dict(os.environ, {"DARC_TEST_KEY": "secret-value"}):
            response = OpenAIResponsesProvider(config, transport).generate(
                ModelRequest("system", "user", "answer", SCHEMA)
            )
        call = transport.calls[0]
        self.assertEqual(call["url"], "https://api.openai.com/v1/responses")
        self.assertEqual(call["payload"]["text"]["format"]["type"], "json_schema")
        self.assertTrue(call["payload"]["text"]["format"]["strict"])
        self.assertFalse(call["payload"]["store"])
        self.assertEqual(response.parsed, {"ok": True})
        self.assertNotIn("secret-value", str(response.public_dict()))

    def test_anthropic_structured_output_payload(self) -> None:
        transport = FakeTransport(
            {
                "id": "msg_1",
                "content": [{"type": "text", "text": '{"ok":true}'}],
                "usage": {"input_tokens": 8, "output_tokens": 3},
                "stop_reason": "end_turn",
            }
        )
        config = ModelConfig(
            provider="anthropic",
            model="claude-test",
            api_key_env="DARC_TEST_KEY",
        )
        with patch.dict(os.environ, {"DARC_TEST_KEY": "secret-value"}):
            response = AnthropicMessagesProvider(config, transport).generate(
                ModelRequest("system", "user", "answer", SCHEMA)
            )
        call = transport.calls[0]
        self.assertEqual(call["payload"]["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(call["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(response.parsed, {"ok": True})

    def test_gemini_structured_output_payload(self) -> None:
        transport = FakeTransport(
            {
                "responseId": "gemini-response-id",
                "modelVersion": "gemini-test-version",
                "candidates": [
                    {
                        "content": {"parts": [{"text": '{"ok":true}'}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 8,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 11,
                },
            }
        )
        config = ModelConfig(
            provider="gemini",
            model="gemini-test",
            api_key_env="DARC_TEST_KEY",
        )
        with patch.dict(os.environ, {"DARC_TEST_KEY": "secret-value"}):
            response = GeminiGenerateContentProvider(config, transport).generate(
                ModelRequest("system", "user", "answer", SCHEMA)
            )
        call = transport.calls[0]
        self.assertEqual(
            call["payload"]["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertEqual(
            call["payload"]["generationConfig"]["responseJsonSchema"], SCHEMA
        )
        self.assertEqual(response.parsed, {"ok": True})
        self.assertEqual(response.response_id, "gemini-response-id")
        self.assertEqual(response.raw_metadata["model_version"], "gemini-test-version")

    def test_budget_fails_before_paid_call(self) -> None:
        transport = FakeTransport({})
        ledger = BudgetLedger(RequestBudget(0, 0, 0))
        config = ModelConfig(
            provider="openai",
            model="gpt-test",
            api_key_env="DARC_TEST_KEY",
        )
        with patch.dict(os.environ, {"DARC_TEST_KEY": "secret-value"}):
            with self.assertRaises(BudgetExceeded):
                OpenAIResponsesProvider(config, transport, ledger).generate(
                    ModelRequest("system", "user")
                )
        self.assertEqual(transport.calls, [])

    def test_budget_persists_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            budget = RequestBudget(1, 10000, 100)
            first = BudgetLedger(budget, state_path=path)
            request = ModelRequest("system", "user", max_output_tokens=100)
            first.reserve(request, 100)
            first.commit_failure(request.stable_id())
            second = BudgetLedger(budget, state_path=path)
            with self.assertRaises(BudgetExceeded):
                second.reserve(request, 100)


if __name__ == "__main__":
    unittest.main()
