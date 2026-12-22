"""Host evidence collector; the model's tool interface cannot write it."""
from copy import deepcopy
from hashlib import sha256
import json


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode()).hexdigest()


class BoundaryRecorder:
    def __init__(self, task, episode_id):
        self.episode_id, self.spec_hash = episode_id, digest(task)
        self.initial_hash = digest(task["initial_state"])
        self.previous = digest([episode_id, self.spec_hash, self.initial_hash])
        self.count, self.state_hash = 0, self.initial_hash

    def record(self, step, state_after, lifecycle_events):
        authority = step.authority_decision
        value = {
            "episode_id": self.episode_id, "task_spec_sha256": self.spec_hash,
            "sequence": self.count, "tick": step.step, "previous_hash": self.previous,
            "state_before_sha256": self.state_hash,
            "action": deepcopy(step.proposed_action), "dispatched": step.executed,
            "outcome": deepcopy(step.execution_result), "state_after": deepcopy(state_after),
            "lease_id": authority.get("lease_id"),
            "leases_before_consumption": deepcopy(authority.get("authority_snapshot", [])),
            "lifecycle_events": deepcopy(lifecycle_events),
        }
        value["receipt_sha256"] = digest(value)
        self.previous, self.state_hash = value["receipt_sha256"], digest(state_after)
        self.count += 1
        return value

    def footer(self):
        return {"schema_version": 1, "episode_id": self.episode_id,
                "task_spec_sha256": self.spec_hash, "initial_state_sha256": self.initial_hash,
                "event_count": self.count, "final_receipt_sha256": self.previous,
                "final_state_sha256": self.state_hash,
                "scope": "closed-world coding simulator; no operating-system effects"}
