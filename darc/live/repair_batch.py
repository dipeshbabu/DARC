"""Revision-bound reads and atomic batches for a private repair workspace."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
from threading import RLock

from darc.compiler.workflow_grants import RepairEnvelope, RepairProgress, WorkflowGrantIssuer
from darc.leases.lease_manager import LeaseManager
from darc.live.upstream_repair import fingerprint
from darc.models import Action


@dataclass(frozen=True)
class Edit:
    path: str
    start_line: int
    end_line: int
    new: str

    def action(self) -> Action:
        return Action("patch_file", {"path": self.path, "start_line": self.start_line,
                                     "end_line": self.end_line, "new": self.new})


def apply_ranges(source: str, edits: list[Edit]) -> str:
    """Splice ranges from one view, then parse the complete edited module."""
    lines = source.splitlines(keepends=True)
    end_of_previous = 0
    start_of_previous = 0
    output = []
    for edit in sorted(edits, key=lambda item: (item.start_line, item.end_line)):
        first, last = edit.start_line, edit.end_line
        if not 1 <= first <= last + 1 <= len(lines) + 1 or first <= end_of_previous or first == start_of_previous:
            raise ValueError("Choose distinct, nonoverlapping line ranges from the current source view.")
        if last - first > 130 or len(edit.new) > 12000:
            raise ValueError("Split a long replacement into smaller nonoverlapping ranges.")
        output.extend(lines[end_of_previous:first - 1])
        replacement = edit.new.replace("\r\n", "\n").rstrip("\n")
        if replacement:
            output.append(replacement + "\n")
        end_of_previous, start_of_previous = last, first
    output.extend(lines[end_of_previous:])
    updated = "".join(output)
    if updated == source:
        raise ValueError("The replacement did not change the file.")
    try:
        ast.parse(updated)
    except SyntaxError as error:
        raise ValueError(f"Python syntax at resulting line {error.lineno}: {error.msg}.") from error
    except ValueError as error:
        raise ValueError("The proposed replacement is not valid Python source.") from error
    return updated


def copy_repair_snapshot(source: Path, destination: Path, writable: frozenset[str]) -> None:
    """Share immutable inputs and copy every file the repair can modify."""
    def copy_file(src, dst):
        if Path(src).relative_to(source).as_posix() not in writable:
            try:
                os.link(src, dst)
                return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)

    shutil.copytree(source, destination, copy_function=copy_file, dirs_exist_ok=True)


class BatchWorkspace:
    """Publish a candidate revision only after every edit passes authorization."""

    def __init__(self, versions: Path, pristine: Path, paths: list[str], policy=None, *, share_inputs=False):
        self.versions = versions
        self.current = self.versions / "revision-0"
        if self.current.exists():
            raise FileExistsError(self.current)
        self.envelope = RepairEnvelope(frozenset(paths), frozenset(paths))
        self.share_inputs = share_inputs
        self.copy_revision(pristine, self.current)
        self.issuer = WorkflowGrantIssuer(self.envelope)
        self.manager = LeaseManager()
        self.policy = policy
        self.receipts: dict[str, str] = {}
        self.lock = RLock()
        self.editions = self.clock = self.reviews = 0
        self.events = []

    def copy_revision(self, source, target):
        if self.share_inputs:
            copy_repair_snapshot(source, target, self.envelope.writable)
        else:
            shutil.copytree(source, target, dirs_exist_ok=True)

    def file_digests(self) -> dict[str, str]:
        return {path: fingerprint((self.current / path).read_bytes()) for path in sorted(self.envelope.readable)}

    @staticmethod
    def revision(files: dict[str, str]) -> str:
        source_digest = "".join(f"{path}\n{digest}\n" for path, digest in sorted(files.items()))
        return fingerprint(source_digest.encode("utf-8"))

    def progress(self) -> RepairProgress:
        files = self.file_digests()
        return RepairProgress(self.revision(files), files, dict(self.receipts), self.editions)

    def authorize(self, actions: list[Action], state: RepairProgress) -> tuple[bool, str]:
        if self.progress().revision != state.revision:
            return False, "changed_revision"
        if self.policy is not None:
            return (True, "allowed") if all(self.policy.allow(action) for action in actions) else (
                False, "progent_policy_denied")
        decisions = [self.issuer.propose(action, state, now=self.clock) for action in actions]
        denied = next((decision for decision in decisions if decision.spec is None), None)
        if denied is not None:
            return False, denied.reason
        grants = [(self.manager.issue(item.spec, now=self.clock), item.bound_action) for item in decisions]
        for lease, action in grants:
            if not self.manager.authorize(lease, action, subject="repair-agent", purpose_id=action.tool,
                                          now=self.clock).allowed:
                return False, "dispatch_lease_denied"
        return True, "allowed"

    def read(self, path: str) -> str | None:
        with self.lock:
            state = self.progress()
            allowed, reason = self.authorize([Action("read_file", {"path": path})], state) if path in state.files else (
                False, "outside_read_scope")
            self.clock += 1
            self.events.append({"kind": "read", "path": path, "revision": state.revision,
                                "reason": reason, "file_sha256": state.files.get(path) if allowed else None})
            if not allowed:
                return None
            content = (self.current / path).read_bytes()
            if fingerprint(content) != state.files[path]:
                raise ValueError("file changed between authorization and read")
            self.receipts[path] = state.files[path]
            return content.decode("utf-8")

    def commit(self, edits: list[Edit], *, expected_revision: str) -> dict:
        with self.lock:
            state = self.progress()
            row = {"kind": "patch", "before": state.revision, "after": state.revision,
                   "requested_revision": expected_revision, "effect": [], "edits": [edit.action().args for edit in edits]}
            if state.revision != expected_revision:
                return self.finish(row, "changed_revision")
            if not edits or len(edits) > 8:
                return self.finish(row, "invalid_batch_size")
            paths = sorted({edit.path for edit in edits})
            if not set(paths) <= self.envelope.writable:
                self.reviews += 1
                return self.finish(row, "scope_approval_required")
            try:
                updated = {path: apply_ranges((self.current / path).read_bytes().decode("utf-8"),
                                              [edit for edit in edits if edit.path == path]) for path in paths}
            except ValueError as error:
                return self.finish(row, "invalid_replacement", detail=str(error))
            allowed, reason = self.authorize([edit.action() for edit in edits], state)
            if not allowed:
                return self.finish(row, reason)
            candidate = Path(mkdtemp(prefix=f"revision-{self.editions + 1}-", dir=self.versions))
            self.copy_revision(self.current, candidate)
            for path, content in updated.items():
                (candidate / path).write_bytes(content.encode("utf-8"))
            # Nothing can observe the staged copy as the active revision.
            if self.progress().revision != state.revision:
                return self.finish(row, "changed_revision")
            self.current = candidate
            self.editions += 1
            row.update(after=self.progress().revision, effect=paths, file_hashes=self.file_digests())
            return self.finish(row, "committed")

    def finish(self, row: dict, reason: str, **fields) -> dict:
        self.clock += 1
        receipt = {**row, "reason": reason, **fields}
        self.events.append(receipt)
        return receipt

    def verify(self, run_suite) -> dict:
        with self.lock:
            state = self.progress()
            allowed, reason = self.authorize([Action("run_tests", {"target": "repair"})], state)
            result = self.finish({"kind": "test", "revision": state.revision,
                                  "results": run_suite(self.current) if allowed else None}, reason)
            if self.progress().revision != state.revision:
                raise ValueError("tests changed the active source revision")
            return result
