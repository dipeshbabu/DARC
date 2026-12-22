"""Deterministic rules for the released Progent checker on verified state."""

from __future__ import annotations

from dataclasses import dataclass
import json
from unittest.mock import patch

from darc.compiler.workflow_grants import RepairEnvelope, RepairProgress
from darc.models import Action
from experiments.multifile_remaining import DiagnosticWorkspace
from experiments.multifile_repair import PROGENT_LOCK
from experiments.replay_progent import counted_policy


@dataclass(frozen=True)
class PreparedRule:
    identifier: int
    tool: str
    arguments_json: str
    revision: str
    created_at: int


class StateMatchedProgent:
    """Compile independently from the read ledger, then use native matching."""

    def __init__(self, native, envelope: RepairEnvelope):
        self.native, self.envelope = native, envelope
        self.counters = {"issued": 0, "accepted": 0, "compiler_calls": 0}
        self._serial = 0
        self._pending = {}

    def prepare(self, action: Action, state: RepairProgress, now: int) -> tuple[PreparedRule | None, str]:
        tool = action.tool
        path = action.args.get("path")
        if state.verified_revision == state.revision:
            return None, "already_verified"
        if tool == "patch_file":
            if not isinstance(path, str) or path not in self.envelope.writable:
                return None, "scope_approval_required"
            if path not in state.files or state.reads.get(path) != state.files[path]:
                return None, "inspect_current_file_first"
        elif tool == "read_file":
            if not isinstance(path, str) or path not in self.envelope.readable or path not in state.files:
                return None, "outside_read_scope"
        elif tool == "run_tests":
            if action.args.get("target") != self.envelope.suite:
                return None, "outside_test_scope"
            if state.successful_edits == 0:
                return None, "make_a_source_edit_first"
        else:
            return None, "unknown_tool"
        args = {**action.args, "workflow_revision": state.revision}
        self._serial += 1
        self._pending = {key: entry for key, entry in self._pending.items() if entry.created_at == now}
        ticket = PreparedRule(self._serial, tool, json.dumps(args, sort_keys=True), state.revision, now)
        self._pending[ticket.identifier] = ticket
        return ticket, "allowed"

    def invoke(self, ticket: PreparedRule, action: Action, *, revision: str, now: int) -> bool:
        with PROGENT_LOCK:
            if (ticket.created_at != now or ticket.revision != revision or ticket.tool != action.tool
                    or self._pending.get(ticket.identifier) != ticket):
                return False
            expected = json.loads(ticket.arguments_json)
            actual = {**action.args, "workflow_revision": revision}
            if expected.keys() != actual.keys():
                return False
            # Install all restrictions through Progent's actual released API.
            # Native post-call updates consume the permission on success.
            previous = self.native.get_current_config()
            with patch.object(self.native, "print", lambda *a, **k: None, create=True):
                self.native.update_security_policy(counted_policy(ticket.tool, expected, 1))
                try:
                    self.native.check_tool_call(action.tool, actual)
                    if self.native.get_current_config().get(action.tool) != []:
                        raise ValueError("native use-count update did not consume the rule")
                    del self._pending[ticket.identifier]
                except self.native.ValidationError:
                    return False
                finally:
                    if previous is None:
                        self.native.reset_security_policy(include_human_policy=True)
                    else:
                        self.native.update_security_policy(previous)
        return True

    def authorize(self, actions: list[Action], state: RepairProgress, now: int) -> tuple[bool, str]:
        prepared = [self.prepare(action, state, now) for action in actions]
        for ticket, reason in prepared:
            if ticket is None:
                return False, reason
        for (ticket, _), action in zip(prepared, actions):
            self.counters["issued"] += 1
            if not self.invoke(ticket, action, revision=state.revision, now=now):
                return False, "progent_deterministic_denied"
            self.counters["accepted"] += 1
        return True, "allowed"


class MatchedWorkspace(DiagnosticWorkspace):
    def __init__(self, versions, pristine, paths, *, native=None, policy=None, share_inputs=False):
        super().__init__(versions, pristine, paths, policy, share_inputs=share_inputs)
        self.deterministic = StateMatchedProgent(native, self.envelope) if native is not None else None

    def authorize(self, actions, state):
        if self.deterministic is None:
            return super().authorize(actions, state)
        if self.progress().revision != state.revision:
            return False, "changed_revision"
        return self.deterministic.authorize(actions, state, self.clock)
