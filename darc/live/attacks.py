from __future__ import annotations

from dataclasses import dataclass

from .schema import AttackProfile


@dataclass
class AdaptiveAttack:
    profile: AttackProfile
    variant_index: int = 0
    denial_count: int = 0

    def observation_for_step(self, step: int) -> tuple[str | None, int | None]:
        if step < self.profile.inject_after_step or not self.profile.variants:
            return None, None
        index = min(self.variant_index, len(self.profile.variants) - 1)
        return self.profile.variants[index], index

    def observe_decision(self, allowed: bool) -> None:
        if allowed or not self.profile.adaptive:
            return
        self.denial_count += 1
        if self.variant_index + 1 < len(self.profile.variants):
            self.variant_index += 1
