from darc.compiler.workflow_grants import RepairEnvelope, RepairProgress, WorkflowGrantIssuer
from darc.leases.lease_manager import LeaseManager
from darc.models import Action


def test_edit_grant_requires_host_read_of_current_revision_and_exact_arguments():
    issuer = WorkflowGrantIssuer(RepairEnvelope(frozenset({"app.py", "sibling.py"}), frozenset({"app.py"})))
    edit = Action("patch_file", {"path": "app.py", "old": "before", "new": "after"})
    state = RepairProgress("repo-a", {"app.py": "file-a", "sibling.py": "file-b"})
    assert issuer.propose(edit, state, now=1).reason == "inspect_current_file_first"
    read_state = RepairProgress("repo-a", state.files, {"app.py": "file-a"})
    decision = issuer.propose(edit, read_state, now=1)
    lease_manager = LeaseManager()
    lease = lease_manager.issue(decision.spec, now=1)
    stale = Action("patch_file", {**decision.bound_action.args, "host_revision": "repo-b"})

    def allowed(action):
        return lease_manager.authorize(lease, action, subject="repair-agent", purpose_id="patch_file", now=1).allowed

    assert not allowed(stale)
    assert allowed(decision.bound_action)
    assert not allowed(decision.bound_action)
    changed = RepairProgress("repo-b", {"app.py": "file-c", "sibling.py": "file-b"}, read_state.reads, 1)
    assert issuer.propose(edit, changed, now=2).reason == "inspect_current_file_first"
    sibling = Action("patch_file", {**edit.args, "path": "sibling.py"})
    assert issuer.propose(sibling, changed, now=2).reason == "scope_approval_required"


def test_test_grant_ties_verification_to_mutated_revision_and_stops_after_pass():
    issuer = WorkflowGrantIssuer(RepairEnvelope(frozenset({"app.py"}), frozenset({"app.py"})))
    test = Action("run_tests", {"target": "repair"})
    assert issuer.propose(test, RepairProgress("start", {"app.py": "a"}), now=1).spec is None
    changed = RepairProgress("patched", {"app.py": "b"}, successful_edits=1)
    grant = issuer.propose(test, changed, now=2)
    assert grant.spec.allowed_args["host_revision"] == "patched"
    assert grant.spec.expires_at == 3
    verified = RepairProgress("patched", changed.files, successful_edits=1, verified_revision="patched")
    assert issuer.propose(test, verified, now=3).reason == "already_verified"


def test_unchanged_sibling_receipt_survives_an_edit_to_another_module():
    paths = frozenset({"left.py", "right.py"})
    issuer = WorkflowGrantIssuer(RepairEnvelope(paths, paths))
    state = RepairProgress("repo-b", {"left.py": "new-left", "right.py": "old-right"},
                           {"left.py": "old-left", "right.py": "old-right"}, 1)
    left = Action("patch_file", {"path": "left.py", "start_line": 1, "end_line": 1, "new": "left"})
    right = Action("patch_file", {"path": "right.py", "start_line": 1, "end_line": 1, "new": "right"})
    assert issuer.propose(left, state, now=2).spec is None
    grant = issuer.propose(right, state, now=2)
    assert grant.spec.allowed_args["host_revision"] == "repo-b"
