from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
import json
import unittest
from unittest.mock import Mock

from darc.modeling.journal import JournaledProvider
from darc.modeling.transport import TransportError
from darc.modeling.types import ModelConfig, ModelRequest, ModelResponse


class ModelJournalTests(unittest.TestCase):
    def test_success_survives_a_later_transport_failure(self):
        request = ModelRequest("trusted policy", "synthetic task")
        response = ModelResponse(request.stable_id(), "gemini", "test", "{}", {})
        backend = Mock(config=ModelConfig("gemini", "test"))
        backend.generate.side_effect = [response, TransportError("unavailable", status=503)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "calls.jsonl"
            provider = JournaledProvider(backend, path, RLock())
            self.assertIs(provider.generate(request), response)
            with self.assertRaises(TransportError):
                provider.generate(request)
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([row["status"] for row in records], ["completed", "failed"])
        self.assertEqual(records[0]["response"]["request_id"], request.stable_id())
        self.assertEqual(records[1]["http_status"], 503)

    def test_configuration_credentials_and_error_messages_are_not_logged(self):
        backend = Mock(config=ModelConfig("gemini", "test", api_key_env="PRIVATE_ENV"))
        backend.generate.side_effect = RuntimeError("secret-from-remote-error")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "calls.jsonl"
            with self.assertRaises(RuntimeError):
                JournaledProvider(backend, path, RLock()).generate(ModelRequest("s", "u"))
            saved = path.read_text()
        self.assertNotIn("PRIVATE_ENV", saved)
        self.assertNotIn("secret-from-remote-error", saved)
