from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import hmac
import json
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from experiments import github_approval_trial as live
from darc.compiler.timed_approval_planner import ReviewArrival, choose_request
from experiments.github_approval_trial import (
    ApprovalReceipt, GitHub, Journal, Portfolio, Reviewer, ReviewState, Runner, Scope, load_trial, report,
    valid_delivery,
)
from experiments.prospective_approval_trial import freeze


NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
REVIEWER = Reviewer("approved-reviewer", 10, 0.1, 0.8)
HEAD = "a" * 40
FIRST = Scope("example/docs", 1, HEAD, "main", NOW + timedelta(hours=2), (REVIEWER,))
SECOND = replace(FIRST, number=2)
PENDING = ReviewState(True, False, frozenset(), frozenset())
READY = ReviewState(True, True, frozenset({10}), frozenset(),
                    receipts=(ApprovalReceipt(22, 10, HEAD, NOW.isoformat()),))


class Provider:
    def __init__(self, state=PENDING):
        self.state = state
        self.actions = []
        self.uncertain_request = False

    def snapshot(self, scope):
        return self.state

    def verify_reviewer(self, reviewer):
        assert reviewer == REVIEWER

    def request_review(self, scope, reviewer):
        self.actions.append(("request", scope.identity, reviewer.account_id))
        if self.uncertain_request:
            raise TimeoutError("provider acknowledgement lost")

    def merge(self, scope):
        self.actions.append(("merge", scope.identity, scope.revision))
        self.state = ReviewState(False, False, frozenset(), frozenset(), NOW.isoformat())
        return True


@pytest.fixture
def trial(tmp_path):
    journal = Journal(tmp_path / "trial.sqlite")
    journal.bind("frozen")
    yield journal
    journal.db.close()


def test_one_request_survives_timeout_and_restart(tmp_path):
    provider = Provider()
    provider.uncertain_request = True
    portfolio = Portfolio("docs", "documentation", "event_driven", (FIRST, SECOND))
    path = tmp_path / "trial.sqlite"
    first = Journal(path)
    first.bind("frozen")
    Runner(provider, first, 0.5, NOW, clock=lambda: NOW).tick(portfolio)
    first.db.close()
    restarted = Journal(path)
    restarted.bind("frozen")
    Runner(provider, restarted, 0.5, NOW, clock=lambda: NOW).perform(portfolio, SECOND, REVIEWER)
    assert restarted.spent("docs")
    assert provider.actions == [("request", FIRST.identity, 10)]
    with pytest.raises(ValueError, match="different frozen assignment"):
        restarted.bind("different")
    restarted.db.close()


def test_event_driven_dispatch_and_authoritative_deadline(trial):
    portfolio = Portfolio("docs", "documentation", "event_driven", (FIRST,))
    provider = Provider(READY)
    runner = Runner(provider, trial, 0.5, NOW, clock=lambda: NOW)
    runner.tick(portfolio)
    runner.tick(portfolio)
    assert provider.actions == [("merge", FIRST.identity, HEAD)]
    result = report((portfolio,), provider, trial)[0]
    assert result["workflows"][0]["outcome"] == "completed_by_deadline"
    assert [row["review_id"] for row in result["workflows"][0]["observed_approvals"]] == [22]
    assert result["confirmation_spent"] is False


def test_scope_and_revision_gates(trial):
    expired = replace(SECOND, deadline=NOW)
    portfolio = Portfolio("docs", "documentation", "event_driven", (FIRST, expired))
    provider = Provider(READY)
    runner = Runner(provider, trial, 0.5, NOW, clock=lambda: NOW)
    runner.perform(portfolio, replace(FIRST, number=7))
    runner.perform(portfolio, expired)
    provider.state = replace(PENDING, eligible=False, revision_changed=True)
    runner.perform(portfolio, FIRST, REVIEWER)
    provider.state = READY
    runner.perform(portfolio, FIRST)
    assert trial.retired(FIRST.identity)
    assert provider.actions == []
    assert not trial.spent("docs")


def test_github_approval_binds_account_and_revision():
    github = GitHub(Path("unused"))
    pr = {"number": 1, "head": {"sha": HEAD}, "base": {"ref": "main", "repo": {"full_name": "example/docs"}},
          "state": "open", "draft": False, "mergeable": True, "mergeable_state": "clean",
          "requested_reviewers": []}
    vote = {"id": 22, "state": "APPROVED", "user": {"id": 10},
            "submitted_at": NOW.isoformat(), "commit_id": HEAD}
    rows = [{**vote, "commit_id": "b" * 40}, {**vote, "user": {"id": 11}}]
    github.api = lambda path, *_: rows if "/reviews?" in path else pr
    assert not github.snapshot(FIRST).ready(FIRST)
    rows.append(vote)
    assert github.snapshot(FIRST).ready(FIRST)
    rows.append({**vote, "state": "DISMISSED"})
    assert not github.snapshot(FIRST).ready(FIRST)


def test_webhook_signature_and_sha_conditional_merge():
    secret, payload = b"local-test-key", b'{"repository":{"full_name":"example/docs"}}'
    sig = "sha256=" + hmac.new(secret, payload, sha256).hexdigest()
    assert valid_delivery(payload, sig, secret)
    assert not valid_delivery(payload + b" ", sig, secret)
    assert not valid_delivery(payload, None, secret)
    calls = []
    github = GitHub(Path("unused"))

    def api(*args):
        calls.append(args)
        return {"merged": True}

    github.api = api
    assert github.merge(FIRST)
    assert github.merge(replace(FIRST, merge_method="squash"))
    assert calls == [
        ("/repos/example/docs/pulls/1/merge", "PUT", {"sha": HEAD, "merge_method": "merge"}),
        ("/repos/example/docs/pulls/1/merge", "PUT", {"sha": HEAD, "merge_method": "squash"}),
    ]


def test_local_webhook_round_trip(monkeypatch, tmp_path):
    address = Queue()
    asked, merged = Event(), Event()
    base = live.ThreadingHTTPServer

    class LoopbackServer(base):
        def __init__(self, *args):
            super().__init__(*args)
            address.put(self.server_address)

    class LocalProvider(Provider):
        def request_review(self, scope, reviewer):
            super().request_review(scope, reviewer)
            asked.set()

        def merge(self, scope):
            result = super().merge(scope)
            merged.set()
            return result

    monkeypatch.setattr(live, "ThreadingHTTPServer", LoopbackServer)
    provider = LocalProvider()
    origin = live.utc_now()
    scope = replace(FIRST, deadline=origin + timedelta(seconds=4))
    portfolio = Portfolio("docs", "documentation", "event_driven", (scope,))
    path = tmp_path / "round-trip.sqlite"
    secret = b"local-webhook-test"
    worker = Thread(target=live.serve,
                    args=((portfolio,), provider, path, "fixture", 0.5, origin, secret, 0), daemon=True)
    worker.start()
    host, port = address.get(timeout=2)
    assert asked.wait(2)
    payload = json.dumps({"repository": {"full_name": scope.repo}}).encode()
    url = f"http://{host}:{port}/github"

    def send(signature):
        request = Request(url, data=payload, headers={
            "X-Hub-Signature-256": signature, "X-GitHub-Event": "pull_request_review",
        })
        with urlopen(request, timeout=2) as response:
            return response.status

    with pytest.raises(HTTPError) as error:
        send("sha256=invalid")
    assert error.value.code == 403
    provider.state = READY
    assert send("sha256=" + hmac.new(secret, payload, sha256).hexdigest()) == 202
    assert merged.wait(2)
    worker.join(timeout=5)
    assert not worker.is_alive(), "Trial server must stop at the final enrolled deadline"
    assert provider.actions == [("request", scope.identity, 10), ("merge", scope.identity, HEAD)]
    journal = Journal(path)
    assert journal.spent("docs")
    assert journal.receipts(scope.identity)[0]["review_id"] == 22
    journal.db.close()


def test_planners_ask_for_likely_on_time_completion():
    weak = ReviewArrival("a", "1", 0.25, 0, 0.1, True)
    strong = ReviewArrival("b", "2", 1.0, 0, 0.9, True)
    for one_step in (False, True):
        assert choose_request([weak, strong], tick_hours=0.5, one_step=one_step) == strong
        assert choose_request([weak, replace(strong, can_request=False)],
                              tick_hours=0.5, one_step=one_step) == weak


def test_github_pilot_uses_frozen_scopes_and_equal_arm_assignment(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({
        "required_domains": ["documentation", "code_review"],
        "arms": ["darc_pooled_planning", "one_step_replanning", "event_driven"],
        "confirmation_cap_per_portfolio": 1,
        "decision_interval_hours": 0.5,
    }), encoding="utf-8")
    roster = {}
    for domain in ("documentation", "code_review"):
        site = f"https://github.com/example/{domain}"
        batches = []
        for batch in range(3):
            workflows = [{"resource_url": f"{site}/pull/{n}", "initial_revision": HEAD, "base_ref": "main",
                          "merge_method": "squash",
                          "allowed_effect": "merge_pr",
                          "deadline": (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat(),
                          "approvals": [{"type": "github_review", "authorized_reviewer": REVIEWER.login,
                                         "github_user_id": REVIEWER.account_id, "participation_record": "fixture",
                                         "organic_per_hour": 0.1, "requested_per_hour": 0.8}]}
                         for n in (2 * batch + 1, 2 * batch + 2)]
            batches.append({"id": f"{domain}-{batch}", "workflows": workflows})
        roster[domain] = {"site_url": site, "participation_record": "fixture", "event_source": "github",
                          "blocks": [{"id": domain, "portfolios": batches}]}
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps(roster), encoding="utf-8")
    assignments = tmp_path / "assignments.json"
    freeze(protocol, roster_path, assignments)
    portfolios, interval = load_trial(protocol, roster_path, assignments)
    assert interval == 0.5 and len(portfolios) == 6
    assert all(len({item.arm for item in portfolios if item.domain == domain}) == 3 for domain in roster)
    assert all(len(batch.scopes) == 2 for batch in portfolios)
    assert all(scope.merge_method == "squash" for batch in portfolios for scope in batch.scopes)
    roster["documentation"]["participation_record"] = "modified"
    roster_path.write_text(json.dumps(roster), encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen roster digest mismatch"):
        load_trial(protocol, roster_path, assignments)
