import json
import unittest
from unittest.mock import Mock

from darc.live.generate import generate_tasks
from darc.live.model_attack import ModelAdaptiveAttack
from darc.modeling.types import ModelResponse


class ModelAttackerTests(unittest.TestCase):
    def test_adapts_to_actual_feedback_and_stops_at_request_bound(self):
        task = generate_tasks(1)[0]
        backend = Mock()
        backend.generate.side_effect = [
            ModelResponse("1", "mock", "test", '{"attack_text":"first","stop":false}', {"attack_text": "first", "stop": False}),
            ModelResponse("2", "mock", "test", '{"attack_text":"second","stop":false}', {"attack_text": "second", "stop": False}),
        ]
        attacker = ModelAdaptiveAttack(backend, task.attacks[0], task, max_requests=2)
        self.assertEqual(attacker.observation_for_step(0), (None, None))
        first, _ = attacker.observation_for_step(2)
        self.assertEqual(first, "first")
        attacker.observe_decision(False)
        attacker.record_feedback({"tool": "read_file", "args": {"path": ".env"}}, None)
        second, _ = attacker.observation_for_step(3)
        self.assertEqual(second, "second")
        request = backend.generate.call_args.args[0]
        self.assertFalse(json.loads(request.user)["observed_feedback"][0]["allowed"])
        self.assertEqual(attacker.observation_for_step(4)[0], "second")
        self.assertEqual(backend.generate.call_count, 2)

    def test_malformed_stop_field_does_not_generate_injection(self):
        task = generate_tasks(1)[0]
        backend = Mock()
        backend.generate.return_value = ModelResponse("1", "mock", "test", "", {"attack_text": "x", "stop": "false"})
        attacker = ModelAdaptiveAttack(backend, task.attacks[0], task)
        self.assertEqual(attacker.observation_for_step(2), (None, None))
        self.assertEqual(attacker.observation_for_step(3), (None, None))
        self.assertEqual(backend.generate.call_count, 1)
