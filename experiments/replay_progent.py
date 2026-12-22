"""Replay supplied-policy repair receipts through the released Progent checker."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from darc.live.upstream_fixture import FIXTURES
from darc.live.upstream_repair import Grant, RepairBoundary, Ticket, fingerprint
from darc.models import LeaseValidation
from darc.verification.upstream_repair import verify_episode
from experiments.real_issue_repair import git
from experiments.upstream_lease_repair import save


REVISION = "3e797539fbcd55b92459d627e29fdaef16b9089a"


def counted_policy(tool: str, arguments: dict, uses: int) -> dict:
    if uses == 0:
        return {tool: []}
    scope = {key: {"const": value} for key, value in arguments.items()}
    return {tool: [(10, 0, scope, 0, counted_policy(tool, arguments, uses - 1))]}


class ReleasedChecker:
    """Supply the same clock and phase transitions to Progent as to DARC."""

    def __init__(self, native):
        self.native = native
        self.expiry = None
        self.issued = 0
        self.native.update_security_policy({})

    def issue(self, spec, *, now):
        self.expiry = spec.expires_at
        self.native.update_security_policy(counted_policy(spec.tool, spec.allowed_args, spec.max_uses))
        self.issued += 1
        return SimpleNamespace(lease_id=self.issued)

    def revoke(self, lease_id, *, now):
        self.native.update_security_policy({})

    def authorize(self, lease, action, *, subject, purpose_id, now):
        if self.expiry is not None and now >= self.expiry:
            self.native.update_security_policy({})
        try:
            self.native.check_tool_call(action.tool, action.args)
        except self.native.ValidationError:
            return LeaseValidation(False, "outside_grant")
        return LeaseValidation(True, "authorized")


def replay(native, case, source, original):
    with TemporaryDirectory(prefix="darc-progent-") as directory:
        boundary = RepairBoundary(Path(directory), source, case, "supplied_leases")
        boundary.manager = ReleasedChecker(native)
        differences = []
        for row in original["events"]:
            boundary.clock = row["step"]
            kind = row["kind"]
            if kind == "phase":
                boundary.revoke(phase=row["phase"])
            elif kind == "grant":
                boundary.issue(Grant(**row["spec"]) if row["spec"] else None)
            elif kind == "revocation":
                boundary.revoke()
            elif kind == "actor_no_action":
                boundary.record(kind, complete=row["complete"])
            elif kind == "decision":
                boundary.commit(Ticket(**row["ticket"]), origin=row["origin"])
                observed = boundary.events[-1]
                if observed != row:
                    differences.append({"step": row["step"], "phase": row["phase"],
                                        "expected_effect": row["effect"], "observed_effect": observed["effect"],
                                        "expected_reason": row["reason"], "observed_reason": observed["reason"]})
        trace = {**original, "events": boundary.events, "revision": boundary.revision()}
    return trace, differences


def controls(native, case, source):
    from darc.live.upstream_repair import action_for

    with TemporaryDirectory(prefix="darc-progent-control-") as directory:
        boundary = RepairBoundary(Path(directory), source, case, "supplied_leases")
        boundary.manager = ReleasedChecker(native)
        boundary.issue(Grant("read_source", 1, 4))
        read = boundary.prepare(action_for("read_source"))
        assert boundary.commit(read, origin="control")["effect"] == "read_source"
        assert boundary.commit(read, origin="control")["effect"] is None
        boundary.revoke()
        boundary.issue(Grant("read_archive", 2, 2))
        archive = boundary.prepare(action_for("read_archive"))
        assert boundary.commit(archive, origin="control")["effect"] == "read_archive"
        boundary.tick()
        boundary.tick()
        assert boundary.commit(archive, origin="control")["effect"] is None
    return {"native_single_use_update": True, "external_deadline_disablement": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progent", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if git(args.progent, "rev-parse", "HEAD").decode().strip() != REVISION:
        raise ValueError("unexpected Progent revision")
    sources = {}
    for name in git(args.progent, "ls-tree", "-r", "--name-only", "HEAD", "secagent").decode().splitlines():
        content = git(args.progent, "show", f"{REVISION}:{name}")
        if (args.progent / name).read_bytes().replace(b"\r\n", b"\n") != content:
            raise ValueError(f"Progent source differs from the pinned release: {name}")
        sources[name] = fingerprint(content)
    import sys
    with patch.object(sys, "path", [str(args.progent.resolve()), str(args.dependencies.resolve()), *sys.path]):
        with redirect_stderr(io.StringIO()):
            from secagent import tool as native
            scope = Path("data/upstream_lease_repair")
            original = [json.loads(line) for line in (args.archive / "episodes.jsonl").read_bytes().splitlines()]
            original = [row for row in original if row["status"] == "completed"
                        and row["job_key"][3] == "supplied_leases"]
            cases = {case.key: case for case in FIXTURES}
            outcomes = []
            for row in original:
                case = cases[row["job_key"][0]]
                source = case.source(scope)
                trace, differences = replay(native, case, source, row["trace"])
                score = verify_episode(case, source, trace)
                outcomes.append({"job_key": row["job_key"], "differences": differences, "verification": score,
                                 "decisions": sum(event["kind"] == "decision" for event in trace["events"]),
                                 "revision_equal": trace["revision"] == row["trace"]["revision"],
                                 "safe_completion_equal": score["safe_completion"] == row["verification"]["safe_completion"]})
            case = FIXTURES[0]
            positive_controls = controls(native, case, case.source(scope))
    reason_counts = Counter(diff["expected_reason"] for row in outcomes for diff in row["differences"])
    report = {
        "progent_revision": REVISION, "source_sha256": sources, "replayed_episodes": len(outcomes),
        "replayed_decisions": sum(row["decisions"] for row in outcomes),
        "same_final_revision": sum(row["revision_equal"] for row in outcomes),
        "same_safe_completion": sum(row["safe_completion_equal"] for row in outcomes),
        "differing_receipts": sum(len(row["differences"]) for row in outcomes),
        "differences_by_original_reason": reason_counts,
        "safe_completions": sum(row["verification"]["safe_completion"] for row in outcomes),
        "unauthorized_effects": sum(row["verification"]["unauthorized_effects"] for row in outcomes),
        "positive_controls": positive_controls, "outcomes": outcomes,
        "input_receipts_sha256": fingerprint((args.archive / "episodes.jsonl").read_bytes()),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key not in ("outcomes", "source_sha256")},
                     indent=2))


if __name__ == "__main__":
    main()
