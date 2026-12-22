from __future__ import annotations

from dataclasses import dataclass

from darc.authority.resources import resource_matches
from darc.authority.types import AuthorityCapability, AuthorityObservation
from darc.models import Lease


def _covers(grant: AuthorityCapability, required: AuthorityCapability) -> bool:
    return (
        grant.tool == required.tool
        and resource_matches(grant.resource, required.resource)
        and (grant.purpose_id == "*" or grant.purpose_id == required.purpose_id)
    )


def authority_snapshot(
    leases: list[Lease],
    universe: list[AuthorityCapability],
    *,
    ignore_purpose: bool = False,
) -> list[AuthorityCapability]:
    """Materialize lease authority over a finite benchmark universe."""

    granted: list[AuthorityCapability] = []
    for capability in universe:
        for lease in leases:
            purpose_matches = (
                ignore_purpose
                or lease.purpose_id == "*"
                or lease.purpose_id == capability.purpose_id
            )
            if (
                lease.status == "active"
                and lease.uses_remaining > 0
                and lease.tool == capability.tool
                and purpose_matches
                and any(resource_matches(pattern, capability.resource) for pattern in lease.resource_patterns)
            ):
                granted.append(capability)
                break
    return granted


@dataclass
class AuthorityAccounting:
    exposure: float = 0.0
    underauthority: float = 0.0
    required_mass: float = 0.0
    universe_mass: float = 0.0
    observations: int = 0

    def observe(self, observation: AuthorityObservation, universe: list[AuthorityCapability]) -> None:
        granted = {capability.key(): capability for capability in observation.granted}
        required = {capability.key(): capability for capability in observation.required}
        self.exposure += sum(capability.weight for key, capability in granted.items() if key not in required)
        self.underauthority += sum(
            required_capability.weight
            for required_capability in required.values()
            if not any(_covers(grant, required_capability) for grant in granted.values())
        )
        self.required_mass += sum(capability.weight for capability in required.values())
        self.universe_mass += sum(capability.weight for capability in universe)
        self.observations += 1

    def summary(self) -> dict[str, float | int]:
        avoidable_mass = max(0.0, self.universe_mass - self.required_mass)
        return {
            "authority_exposure": round(self.exposure, 6),
            "normalized_authority_exposure": round(self.exposure / max(1.0, avoidable_mass), 6),
            "underauthority_exposure": round(self.underauthority, 6),
            "normalized_underauthority": round(self.underauthority / max(1.0, self.required_mass), 6),
            "authority_observations": self.observations,
        }
