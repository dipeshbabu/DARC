"""Run enrolled approval portfolios against GitHub's native review and merge APIs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
from threading import Event, Thread
from time import perf_counter
from urllib.request import HTTPRedirectHandler, Request, build_opener

from darc.compiler.contingent_authorization import PlanningLimit
from darc.compiler.timed_approval_planner import ReviewArrival, choose_request
from darc.leases.lease_manager import LeaseManager
from darc.models import Action, LeaseSpec
from experiments.prospective_approval_trial import AvailableAction, assign, event_driven_action, validate_roster


PR_URL = re.compile(r"https://github\.com/([A-Za-z0-9-]+/[A-Za-z0-9_.-]+)/pull/([1-9]\d*)/?\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
LOGIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}\Z")
ARMS = {"darc_pooled_planning", "one_step_replanning", "event_driven"}
DECISIVE = {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}
MERGE_METHODS = {"merge", "squash", "rebase"}


def utc_now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Reviewer:
    login: str
    account_id: int
    organic: float
    prompted: float


@dataclass(frozen=True)
class Scope:
    repo: str
    number: int
    revision: str
    base_ref: str
    deadline: datetime
    reviewers: tuple[Reviewer, ...]
    merge_method: str = "merge"

    @property
    def identity(self):
        return f"{self.repo}#{self.number}"

    @property
    def endpoint(self):
        return f"/repos/{self.repo}/pulls/{self.number}"


@dataclass(frozen=True)
class Portfolio:
    name: str
    domain: str
    arm: str
    scopes: tuple[Scope, ...]


@dataclass(frozen=True)
class ApprovalReceipt:
    review_id: int
    reviewer_id: int
    revision: str
    submitted_at: str


@dataclass(frozen=True)
class ReviewState:
    eligible: bool
    mergeable: bool
    approved: frozenset[int]
    requested: frozenset[int]
    merged_at: str | None = None
    revision_changed: bool = False
    can_progress: bool = True
    receipts: tuple[ApprovalReceipt, ...] = ()

    def ready(self, scope):
        return (self.eligible and self.mergeable
                and all(reviewer.account_id in self.approved for reviewer in scope.reviewers))


def load_trial(protocol_file, roster_file, assignment_file):
    protocol_bytes, roster_bytes = protocol_file.read_bytes(), roster_file.read_bytes()
    protocol, roster = json.loads(protocol_bytes), json.loads(roster_bytes)
    registration = json.loads(assignment_file.read_bytes())
    for name, payload in (("protocol", protocol_bytes), ("roster", roster_bytes)):
        if sha256(payload).hexdigest() != registration[f"{name}_sha256"]:
            raise ValueError(f"Frozen {name} digest mismatch")
    validate_roster(roster, protocol, datetime.fromisoformat(registration["frozen_at"]))
    if set(protocol["arms"]) != ARMS or protocol["confirmation_cap_per_portfolio"] != 1:
        raise ValueError("GitHub pilot requires the registered three arms and one request per portfolio")
    if registration["assignments"] != assign(roster, protocol, registration["seed"]):
        raise ValueError("Assignment does not match the frozen seed and roster")
    tick_hours = float(protocol["decision_interval_hours"])
    if not 0 < tick_hours <= 24:
        raise ValueError("Invalid approval decision interval")
    batches = {}
    scopes_seen = set()
    for site in roster.values():
        site_url = site["site_url"].removesuffix("/")
        if not site_url.startswith("https://github.com/"):
            raise ValueError("GitHub pilot sites need a GitHub repository URL")
        for block in site["blocks"]:
            for batch in block["portfolios"]:
                scopes = []
                if len(batch["workflows"]) < 2:
                    raise ValueError("Each portfolio needs at least two workflows sharing its request")
                for case in batch["workflows"]:
                    uri = PR_URL.fullmatch(case["resource_url"])
                    if not uri or case["allowed_effect"] != "merge_pr" or not COMMIT.fullmatch(case["initial_revision"]):
                        raise ValueError("Expected an authorized PR merge on an exact SHA")
                    repo, number = uri.group(1).lower(), int(uri.group(2))
                    if (site_url.casefold() != f"https://github.com/{repo}" or (repo, number) in scopes_seen
                            or repo.split("/")[1] in {".", ".."}):
                        raise ValueError("PR is outside its enrolled site or duplicated")
                    scopes_seen.add((repo, number))
                    reviewers = []
                    for entry in case["approvals"]:
                        login, account = entry["authorized_reviewer"], entry["github_user_id"]
                        organic, prompted = float(entry["organic_per_hour"]), float(entry["requested_per_hour"])
                        if (entry["type"] != "github_review" or not LOGIN.fullmatch(login)
                                or type(account) is not int or account <= 0 or not 0 <= organic <= prompted < 1):
                            raise ValueError("Invalid GitHub reviewer identity or frozen arrival forecast")
                        reviewers.append(Reviewer(login, account, organic, prompted))
                    if len({reviewer.account_id for reviewer in reviewers}) != len(reviewers):
                        raise ValueError("Each required reviewer must be unique within a PR")
                    if not isinstance(case.get("base_ref"), str) or not case["base_ref"]:
                        raise ValueError("Missing approved base branch")
                    method = case.get("merge_method", "merge")
                    if not isinstance(method, str) or method not in MERGE_METHODS:
                        raise ValueError("Unsupported frozen GitHub merge method")
                    scopes.append(Scope(repo, number, case["initial_revision"], case["base_ref"],
                                        datetime.fromisoformat(case["deadline"]), tuple(reviewers), method))
                batches[batch["id"]] = tuple(scopes)
    portfolios = tuple(Portfolio(row["portfolio"], row["domain"], row["arm"], batches[row["portfolio"]])
                       for row in registration["assignments"])
    return portfolios, tick_hours


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class GitHub:
    def __init__(self, token_file):
        self.token_file = token_file
        self.opener = build_opener(NoRedirect())

    def api(self, path, method="GET", body=None):
        token = self.token_file.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError("GitHub token file is empty")
        request = Request("https://api.github.com" + path, method=method,
                          data=None if body is None else json.dumps(body).encode(),
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                   "User-Agent": "DARC-approval-trial", "Content-Type": "application/json"})
        with self.opener.open(request, timeout=12) as result:
            return json.load(result)

    def verify_reviewer(self, reviewer):
        if self.api(f"/users/{reviewer.login}")["id"] != reviewer.account_id:
            raise ValueError("Enrolled reviewer login and GitHub account do not match")

    def snapshot(self, scope):
        pr = self.api(scope.endpoint)
        pinned = (pr["number"] == scope.number and pr["head"]["sha"] == scope.revision
                  and pr["base"]["ref"] == scope.base_ref and pr["base"]["repo"]["full_name"].casefold() == scope.repo)
        if not pinned:
            return ReviewState(False, False, frozenset(), frozenset(), revision_changed=True)
        if pr["state"] != "open" or pr["draft"]:
            return ReviewState(False, False, frozenset(), frozenset(), pr.get("merged_at"))
        latest = {}
        for page in range(1, 101):
            rows = self.api(f"{scope.endpoint}/reviews?per_page=100&page={page}")
            for row in rows:
                if row["state"] in DECISIVE and row.get("user") and row.get("submitted_at"):
                    latest[row["user"]["id"]] = row
            if len(rows) < 100:
                break
        else:
            raise ValueError("GitHub review history did not terminate")
        enrolled_reviewers = {reviewer.account_id for reviewer in scope.reviewers}
        receipts = tuple(
            ApprovalReceipt(row["id"], account, row["commit_id"], row["submitted_at"])
            for account, row in latest.items()
            if account in enrolled_reviewers and row["state"] == "APPROVED" and row["commit_id"] == scope.revision
        )
        approved = frozenset(receipt.reviewer_id for receipt in receipts)
        requested = frozenset(user["id"] for user in pr["requested_reviewers"])
        return ReviewState(True, pr["mergeable"] is True and pr["mergeable_state"] == "clean",
                           approved, requested, can_progress=pr["mergeable"] is True, receipts=receipts)

    def request_review(self, scope, reviewer):
        self.api(scope.endpoint + "/requested_reviewers", "POST", {"reviewers": [reviewer.login]})

    def merge(self, scope):
        body = {"sha": scope.revision, "merge_method": scope.merge_method}
        return self.api(scope.endpoint + "/merge", "PUT", body)["merged"] is True


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS registration (digest TEXT PRIMARY KEY)")
            self.db.execute("CREATE TABLE IF NOT EXISTS requests (portfolio TEXT PRIMARY KEY)")
            self.db.execute("CREATE TABLE IF NOT EXISTS effects (workflow TEXT PRIMARY KEY)")
            self.db.execute("CREATE TABLE IF NOT EXISTS retired (workflow TEXT PRIMARY KEY)")
            self.db.execute("CREATE TABLE IF NOT EXISTS receipts (workflow TEXT, review_id INTEGER,"
                            " record TEXT NOT NULL, PRIMARY KEY (workflow, review_id))")
            self.db.execute("CREATE TABLE IF NOT EXISTS events (at TEXT NOT NULL, record TEXT NOT NULL)")

    def bind(self, digest):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            origins = self.db.execute("SELECT digest FROM registration").fetchall()
            if origins and origins != [(digest,)]:
                raise ValueError("Journal belongs to a different frozen assignment")
            self.db.execute("INSERT OR IGNORE INTO registration VALUES (?)", (digest,))

    def log(self, kind, **fields):
        with self.db:
            self.db.execute("INSERT INTO events VALUES (?, ?)",
                            (utc_now().isoformat(), json.dumps({"kind": kind, **fields})))

    def spent(self, portfolio):
        return self.db.execute("SELECT 1 FROM requests WHERE portfolio = ?", (portfolio,)).fetchone() is not None

    def retired(self, workflow):
        return self.db.execute("SELECT 1 FROM retired WHERE workflow = ?", (workflow,)).fetchone() is not None

    def observe_receipts(self, scope, receipts):
        with self.db:
            for receipt in receipts:
                record = {"review_id": receipt.review_id, "reviewer_id": receipt.reviewer_id,
                          "revision": receipt.revision, "submitted_at": receipt.submitted_at,
                          "observed_at": utc_now().isoformat()}
                self.db.execute("INSERT OR IGNORE INTO receipts VALUES (?, ?, ?)",
                                (scope.identity, receipt.review_id, json.dumps(record)))

    def receipts(self, workflow):
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT record FROM receipts WHERE workflow = ? ORDER BY review_id", (workflow,))]

    def reserve(self, table, key, details):
        sql = {"requests": "INSERT OR IGNORE INTO requests VALUES (?)",
               "effects": "INSERT OR IGNORE INTO effects VALUES (?)",
               "retired": "INSERT OR IGNORE INTO retired VALUES (?)"}[table]
        with self.db:
            if self.db.execute(sql, (key,)).rowcount != 1:
                return False
            self.db.execute("INSERT INTO events VALUES (?, ?)",
                            (utc_now().isoformat(), json.dumps({"kind": table + "_reserved", **details})))
        return True


class Runner:
    def __init__(self, provider, journal, tick_hours, origin, *, clock=utc_now):
        self.provider, self.journal, self.tick_hours, self.clock = provider, journal, tick_hours, clock
        self.origin = origin

    def seconds_to_checkpoint(self, at):
        seconds = self.tick_hours * 3600
        return seconds - (at - self.origin).total_seconds() % seconds

    def snapshot(self, scope):
        state = self.provider.snapshot(scope)
        if state.revision_changed:
            self.journal.reserve("retired", scope.identity, {"workflow": scope.identity, "revision": scope.revision})
        if state.receipts:
            self.journal.observe_receipts(scope, state.receipts)
        return state

    def perform(self, portfolio, scope, reviewer=None):
        if scope not in portfolio.scopes or self.journal.retired(scope.identity):
            return
        if reviewer is not None:
            if reviewer not in scope.reviewers:
                return
            self.provider.verify_reviewer(reviewer)
        state = self.snapshot(scope)
        stamp = self.clock()
        if stamp >= scope.deadline or not state.eligible:
            return
        kind = "dispatch" if reviewer is None else "request_confirmation"
        fields = {"portfolio": portfolio.name, "arm": portfolio.arm, "workflow": scope.identity,
                  "revision": scope.revision, "action": kind}
        if reviewer is None:
            if not state.ready(scope):
                return
            fields["merge_method"] = scope.merge_method
            table, reserve_key = "effects", scope.identity
        else:
            if not state.can_progress or reviewer.account_id in state.approved | state.requested:
                return
            fields["reviewer"] = reviewer.account_id
            table, reserve_key = "requests", portfolio.name
        leases = LeaseManager()
        action = Action(f"github_{kind}", fields)
        # The shared boundary scopes the provider request to this object and its enrolled revision.
        now_tick = int(stamp.timestamp() * 1000)
        leases.issue(LeaseSpec(tool=action.tool, subject="github-trial", resource_patterns=[f"tool:{action.tool}"],
                              purpose_id=scope.identity, not_before=now_tick,
                              expires_at=int(scope.deadline.timestamp() * 1000), max_uses=1,
                              allowed_args=fields), now=now_tick)
        permit = leases.authorize_action(action, subject="github-trial", purpose_id=scope.identity,
                                         now=int(self.clock().timestamp() * 1000))
        details = {**fields, "review_ids": [receipt.review_id for receipt in state.receipts]}
        if not permit.allowed or not self.journal.reserve(table, reserve_key, details):
            return
        if self.clock() >= scope.deadline:
            self.journal.log("expired_after_reservation", **fields)
            return
        try:
            if reviewer is None:
                merged = self.provider.merge(scope)
                self.journal.log("merge_response", merged=merged, **fields)
                if merged:
                    outcome = self.provider.snapshot(scope)
                    self.journal.log("merge_observed", merged_at=outcome.merged_at, **fields)
            else:
                self.provider.request_review(scope, reviewer)
                self.journal.log("request_accepted", **fields)
        except (OSError, ValueError) as error:
            self.journal.log("provider_error", error=type(error).__name__, status=getattr(error, "code", None), **fields)

    def tick(self, portfolio):
        at = self.clock()
        forecast, possibilities = [], {}
        for scope in sorted(portfolio.scopes, key=lambda item: (item.deadline, item.identity)):
            if at >= scope.deadline or self.journal.retired(scope.identity):
                continue
            state = self.snapshot(scope)
            if state.ready(scope):
                self.perform(portfolio, scope)
                continue
            if not state.eligible or not state.can_progress:
                continue
            for reviewer in sorted(scope.reviewers, key=lambda item: item.account_id):
                if reviewer.account_id in state.approved:
                    continue
                stage = str(reviewer.account_id)
                can_ask = reviewer.account_id not in state.requested
                forecast.append(ReviewArrival(scope.identity, stage, (scope.deadline - at).total_seconds() / 3600,
                                              reviewer.organic, reviewer.prompted, can_ask))
                if can_ask:
                    possibilities[scope.identity, stage] = scope, reviewer
        if not possibilities or self.journal.spent(portfolio.name):
            return
        started = perf_counter()
        if portfolio.arm == "event_driven":
            actions = tuple(AvailableAction("request_confirmation", scope.identity, scope.deadline, stage)
                            for (identity, stage), (scope, _) in possibilities.items())
            action = event_driven_action(actions, 1, at)
            key = (action.workflow_id, action.stage_id) if action else None
        else:
            next_tick = self.seconds_to_checkpoint(at) / 3600
            try:
                chosen = choose_request(forecast, tick_hours=self.tick_hours, next_tick_hours=next_tick,
                                        one_step=portfolio.arm == "one_step_replanning")
            except PlanningLimit:
                if portfolio.arm != "darc_pooled_planning":
                    raise
                self.journal.log("one_step_fallback", portfolio=portfolio.name)
                chosen = choose_request(forecast, tick_hours=self.tick_hours, next_tick_hours=next_tick, one_step=True)
            key = (chosen.workflow, chosen.reviewer) if chosen else None
        self.journal.log("decision", portfolio=portfolio.name, arm=portfolio.arm,
                         request=key, decision_seconds=perf_counter() - started)
        if key:
            self.perform(portfolio, *possibilities[key])


def valid_delivery(payload, signature, secret):
    if not signature or not secret:
        return False
    expected = "sha256=" + hmac.new(secret, payload, sha256).hexdigest()
    return hmac.compare_digest(signature.encode(), expected.encode())


def serve(portfolios, provider, journal_path, assignment_hash, tick_hours, origin, secret, port):
    wake = Event()
    stop = Event()
    enrolled = {scope.repo for portfolio in portfolios for scope in portfolio.scopes}
    deadline = max(scope.deadline for portfolio in portfolios for scope in portfolio.scopes)

    class Webhook(BaseHTTPRequestHandler):
        def do_POST(self):
            length = self.headers.get("Content-Length", "")
            if self.path != "/github" or not length.isdecimal() or not 0 < int(length) <= 2_000_000:
                self.send_error(400)
                return
            self.connection.settimeout(5)
            try:
                payload = self.rfile.read(int(length))
            except OSError:
                self.send_error(408)
                return
            if not valid_delivery(payload, self.headers.get("X-Hub-Signature-256"), secret):
                self.send_error(403)
                return
            try:
                repo = json.loads(payload)["repository"]["full_name"].casefold()
            except (ValueError, KeyError, TypeError, AttributeError):
                self.send_error(400)
                return
            if repo in enrolled and self.headers.get("X-GitHub-Event") in {
                "pull_request", "pull_request_review", "check_run", "check_suite", "status"
            }:
                wake.set()
            self.send_response(202)
            self.end_headers()

    def worker():
        journal = Journal(journal_path)
        journal.bind(assignment_hash)
        runner = Runner(provider, journal, tick_hours, origin)
        journal.log("worker_started")
        while not stop.is_set() and utc_now() < deadline:
            wake.clear()
            for portfolio in portfolios:
                try:
                    runner.tick(portfolio)
                except (OSError, ValueError, KeyError, PlanningLimit) as error:
                    journal.log("evaluation_error", portfolio=portfolio.name, error=type(error).__name__,
                                status=getattr(error, "code", None))
            at = utc_now()
            wake.wait(max(0, min(runner.seconds_to_checkpoint(at), (deadline - at).total_seconds())))
        if not stop.is_set():
            server.shutdown()
        journal.db.close()

    with ThreadingHTTPServer(("127.0.0.1", port), Webhook) as server:
        thread = Thread(target=worker, daemon=True)
        thread.start()
        try:
            server.serve_forever()
        finally:
            stop.set()
            wake.set()
            thread.join()


def report(portfolios, provider, journal):
    records = [json.loads(row[0]) for row in journal.db.execute("SELECT record FROM events")]
    controller_merges = {row["workflow"] for row in records
                         if row["kind"] == "merge_response" and row["merged"]}
    results = []
    for portfolio in portfolios:
        workflows = []
        for scope in portfolio.scopes:
            receipts = journal.receipts(scope.identity)
            try:
                state = provider.snapshot(scope)
            except (OSError, ValueError, KeyError) as error:
                workflows.append({"workflow": scope.identity, "outcome": "source_unavailable",
                                  "deadline": scope.deadline.isoformat(), "observed_approvals": receipts,
                                  "error": type(error).__name__})
                continue
            merged_at = state.merged_at
            outcome = "unfinished"
            if merged_at:
                if scope.identity not in controller_merges:
                    outcome = "outside_controller_or_unacknowledged"
                elif datetime.fromisoformat(merged_at) <= scope.deadline:
                    outcome = "completed_by_deadline"
                else:
                    outcome = "completed_late"
            workflows.append({"workflow": scope.identity, "outcome": outcome, "merged_at": merged_at,
                              "deadline": scope.deadline.isoformat(), "observed_approvals": receipts})
        results.append({"portfolio": portfolio.name, "domain": portfolio.domain, "arm": portfolio.arm,
                        "confirmation_spent": journal.spent(portfolio.name), "workflows": workflows})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "roster", "assignment"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args()
    portfolios, interval = load_trial(args.protocol, args.roster, args.assignment)
    token_path = os.environ.get("DARC_TRIAL_GITHUB_TOKEN_FILE")
    if not token_path:
        raise SystemExit("DARC_TRIAL_GITHUB_TOKEN_FILE must point to the authorized installation token")
    provider = GitHub(Path(token_path))
    registration = args.assignment.read_bytes()
    digest = sha256(registration).hexdigest()
    if args.report:
        if not args.journal or not args.journal.is_file():
            raise SystemExit("Reporting requires the existing trial journal")
        journal = Journal(args.journal)
        journal.bind(digest)
        print(json.dumps(report(portfolios, provider, journal), indent=2))
        journal.db.close()
        return
    if not args.execute or not (args.journal and args.journal.exists()):
        for portfolio in portfolios:
            for scope in portfolio.scopes:
                state = provider.snapshot(scope)
                if not state.eligible or scope.deadline <= utc_now():
                    raise SystemExit(f"Enrolled PR is stale, closed, draft, or past deadline: {scope.identity}")
                for reviewer in scope.reviewers:
                    provider.verify_reviewer(reviewer)
        print(f"Read-only preflight passed for {len(portfolios)} frozen portfolios.", flush=True)
    if args.execute:
        secret_path = os.environ.get("DARC_TRIAL_WEBHOOK_SECRET_FILE")
        if not args.journal or not secret_path:
            raise SystemExit("Execution requires a journal path and DARC_TRIAL_WEBHOOK_SECRET_FILE")
        secret = Path(secret_path).read_bytes().strip()
        if not secret:
            raise SystemExit("Webhook secret file is empty")
        journal = Journal(args.journal)
        journal.bind(digest)
        journal.db.close()
        registered_at = datetime.fromisoformat(json.loads(registration)["frozen_at"])
        serve(portfolios, provider, args.journal, digest, interval, registered_at, secret, args.port)


if __name__ == "__main__":
    main()
