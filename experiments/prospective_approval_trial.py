"""Freeze a prospective approval trial's roster and define its event-driven arm."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from secrets import randbits


@dataclass(frozen=True)
class AvailableAction:
    """A feasible action for a pending workflow, supplied by the trusted host."""

    kind: str
    workflow_id: str
    deadline: datetime
    stage_id: str


def event_driven_action(actions, remaining_confirmations, now):
    """Choose on an authenticated update using only actions the host permits."""
    eligible = (
        action for action in actions
        if now < action.deadline and (
            action.kind == "dispatch"
            or action.kind == "request_confirmation" and remaining_confirmations > 0
        )
    )
    return min(
        eligible,
        key=lambda action: (action.kind != "dispatch", action.deadline, action.workflow_id, action.stage_id),
        default=None,
    )


def require_text(mapping, name):
    value = mapping.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {name}")
    return value


def future_deadline(value, frozen_at):
    deadline = datetime.fromisoformat(value)
    if deadline.utcoffset() is None or deadline <= frozen_at:
        raise ValueError("Each deadline must include a timezone and be in the future")
    return deadline


def validate_roster(roster, protocol, frozen_at):
    if set(roster) != set(protocol["required_domains"]):
        raise ValueError("The roster must cover both registered domains")
    seen_resources, seen_blocks, seen_portfolios = set(), set(), set()
    for domain, site in roster.items():
        require_text(site, "site_url")
        require_text(site, "participation_record")
        require_text(site, "event_source")
        blocks = site["blocks"]
        if not blocks:
            raise ValueError(f"No matching blocks in {domain}")
        for block in blocks:
            block_id = require_text(block, "id")
            if block_id in seen_blocks:
                raise ValueError(f"Repeated block {block_id}")
            seen_blocks.add(block_id)
            if len(block["portfolios"]) != len(protocol["arms"]):
                raise ValueError(f"Block {block_id} requires one portfolio per arm")
            for batch in block["portfolios"]:
                portfolio_id = require_text(batch, "id")
                if portfolio_id in seen_portfolios:
                    raise ValueError(f"Repeated portfolio {portfolio_id}")
                seen_portfolios.add(portfolio_id)
                if not batch["workflows"]:
                    raise ValueError(f"Empty portfolio {portfolio_id}")
                for case in batch["workflows"]:
                    resource = require_text(case, "resource_url").rstrip("/")
                    if resource in seen_resources:
                        raise ValueError(f"Workflow appears in several portfolios: {resource}")
                    seen_resources.add(resource)
                    require_text(case, "initial_revision")
                    require_text(case, "allowed_effect")
                    future_deadline(require_text(case, "deadline"), frozen_at)
                    if not case["approvals"]:
                        raise ValueError(f"No approval requirements for {resource}")
                    for receipt in case["approvals"]:
                        require_text(receipt, "type")
                        require_text(receipt, "authorized_reviewer")
                        require_text(receipt, "participation_record")


def assign(roster, protocol, seed):
    generator = random.Random(seed)
    assignments = []
    for domain, site in sorted(roster.items()):
        for block in sorted(site["blocks"], key=lambda item: item["id"]):
            portfolios = sorted(batch["id"] for batch in block["portfolios"])
            arms = list(protocol["arms"])
            generator.shuffle(arms)
            assignments.extend(
                {"domain": domain, "block": block["id"], "portfolio": portfolio, "arm": arm,
                 "confirmation_cap": protocol["confirmation_cap_per_portfolio"]}
                for portfolio, arm in zip(portfolios, arms, strict=True)
            )
    return assignments


def freeze(protocol_path, roster_path, output_path):
    protocol_bytes, roster_bytes = protocol_path.read_bytes(), roster_path.read_bytes()
    protocol, roster = json.loads(protocol_bytes), json.loads(roster_bytes)
    stamp = datetime.now(timezone.utc)
    validate_roster(roster, protocol, stamp)
    digest = sha256(roster_bytes).hexdigest()
    protocol_digest = sha256(protocol_bytes).hexdigest()
    seed = randbits(128)
    result = {"frozen_at": stamp.isoformat(), "protocol_sha256": protocol_digest,
              "roster_sha256": digest, "seed": seed, "assignments": assign(roster, protocol, seed)}
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registration = freeze(args.protocol, args.roster, args.output)
    print(f"Frozen and assigned {len(registration['assignments'])} portfolios.")
