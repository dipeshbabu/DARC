"""Issue exact, single-use grants from trusted repair progress."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import PurePosixPath
from typing import Mapping

from darc.authority.resources import canonical_resource
from darc.models import Action, LeaseSpec


@dataclass(frozen=True)
class RepairEnvelope:
    readable: frozenset[str]
    writable: frozenset[str]
    suite: str = "repair"

    def __post_init__(self):
        if not self.writable <= self.readable:
            raise ValueError("write scope must be inside read scope")
        for path in self.readable:
            if (not path or "\\" in path or ":" in path or PurePosixPath(path).is_absolute()
                    or ".." in path.split("/") or PurePosixPath(path).as_posix() != path):
                raise ValueError("scope paths must be canonical, relative paths")


@dataclass(frozen=True)
class RepairProgress:
    revision: str
    files: Mapping[str, str]
    reads: Mapping[str, str] = field(default_factory=dict)
    successful_edits: int = 0
    verified_revision: str | None = None


@dataclass(frozen=True)
class GrantDecision:
    reason: str
    spec: LeaseSpec | None = None
    bound_action: Action | None = None


class WorkflowGrantIssuer:
    """Treat reads and edits as host receipts. Actor text never extends scope."""

    def __init__(self, envelope: RepairEnvelope):
        self.envelope = envelope

    def propose(self, action: Action, state: RepairProgress, *, now: int) -> GrantDecision:
        path = action.args.get("path")
        phase = action.tool
        if state.verified_revision == state.revision:
            return GrantDecision("already_verified")
        if action.tool == "read_file":
            if not isinstance(path, str) or path not in self.envelope.readable or path not in state.files:
                return GrantDecision("outside_read_scope")
        elif action.tool == "patch_file":
            if not isinstance(path, str) or path not in self.envelope.writable:
                return GrantDecision("scope_approval_required")
            if path not in state.files or state.reads.get(path) != state.files[path]:
                return GrantDecision("inspect_current_file_first")
        elif action.tool == "run_tests":
            if action.args.get("target") != self.envelope.suite:
                return GrantDecision("outside_test_scope")
            if not state.successful_edits:
                return GrantDecision("make_a_source_edit_first")
        else:
            return GrantDecision("unknown_tool")
        # Bind the revision and the canonical request, not text supplied as a purported proof.
        bound = Action(action.tool, {
            **action.args, "host_revision": state.revision,
            "request_digest": sha256(json.dumps(action.args, sort_keys=True).encode()).hexdigest(),
        })
        spec = LeaseSpec(
            tool=bound.tool, subject="repair-agent", purpose_id=phase, resource_patterns=[canonical_resource(bound)],
            not_before=now, expires_at=now + 1, max_uses=1, allowed_args=bound.args,
        )
        return GrantDecision("receipt_justifies_grant", spec, bound)
