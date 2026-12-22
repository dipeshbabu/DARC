from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from darc.modeling.types import ModelConfig, ModelRequest
from experiments.main_track import ExperimentRuntime, validate_free_tier_models


class FreeTierPolicyTests(unittest.TestCase):
    def setUp(self):
        self.config = {"free_tier_only": True, "free_tier_project_confirmed": True}
        self.model = ModelConfig("gemini", "gemini-3.6-flash", max_output_tokens=32)

    def test_confirmed_direct_free_model_is_accepted(self):
        validate_free_tier_models(self.config, {"victim": self.model})

    def test_missing_project_confirmation_stops_before_provider_use(self):
        with self.assertRaises(ValueError):
            validate_free_tier_models({"free_tier_only": True}, {"victim": self.model})

    def test_paid_model_or_gateway_is_not_a_silent_fallback(self):
        for model in (
            ModelConfig("gemini", "gemini-4-argon"),
            ModelConfig("openai_compatible", "gemini-3.6-flash"),
            ModelConfig("gemini", "gemini-3.6-flash", base_url="https://gateway.example/v1beta"),
        ):
            with self.subTest(model=model.model, provider=model.provider):
                with self.assertRaises(ValueError):
                    validate_free_tier_models(self.config, {"victim": model})

    def test_grounding_and_other_request_overrides_are_disabled(self):
        model = ModelConfig("gemini", "gemini-3.6-flash",
                            extra={"request_fields": {"tools": [{"googleSearch": {}}]}})
        with self.assertRaises(ValueError):
            validate_free_tier_models(self.config, {"victim": model})

    def test_portkey_requires_explicit_no_charge_confirmation_and_model_list(self):
        model = ModelConfig("portkey", "gemini-2.5-flash-lite", base_url="https://api.portkey.ai/v1")
        approved = {"free_tier_only": True, "gateway_no_charge_confirmed": True,
                    "gateway_approved_models": [model.model]}
        validate_free_tier_models(approved, {"victim": model})
        for override in ({"gateway_no_charge_confirmed": False}, {"gateway_approved_models": []}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_free_tier_models({**approved, **override}, {"victim": model})

    def test_victim_and_compiler_share_one_project_rate_limit(self):
        config = {**self.config, "min_request_interval_seconds": 7,
                  "budget": {"max_requests": 2, "max_input_tokens": 10000,
                             "max_output_tokens": 64}}
        response = json.dumps({
            "candidates": [{"content": {"parts": [{"text": '{"ok":true}'}]}}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        }).encode()
        with tempfile.TemporaryDirectory() as directory:
            runtime = ExperimentRuntime(config, {"victim": self.model, "compiler": self.model},
                                        budget_state_path=Path(directory) / "budget.json")
            with patch("darc.modeling.transport.request.urlopen",
                       side_effect=lambda *a, **kw: io.BytesIO(response)) as http, \
                 patch("darc.modeling.transport.time.monotonic", side_effect=[100, 100, 101, 107]), \
                 patch("darc.modeling.transport.time.sleep") as sleep:
                runtime.provider("victim").generate(ModelRequest("policy", "first"))
                runtime.provider("compiler").generate(ModelRequest("policy", "second"))
            self.assertEqual(http.call_count, 2)
            sleep.assert_called_once_with(6)
            self.assertEqual(runtime.ledger.snapshot()["requests"], 2)


if __name__ == "__main__":
    unittest.main()
