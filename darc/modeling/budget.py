from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from threading import RLock

from .types import ModelRequest, ModelResponse


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class RequestBudget:
    max_requests: int
    max_input_tokens: int
    max_output_tokens: int

    def __post_init__(self) -> None:
        if min(self.max_requests, self.max_input_tokens, self.max_output_tokens) < 0:
            raise ValueError("budget values must be non-negative")


class BudgetLedger:
    """Thread-safe, fail-before-call request and token budget."""

    def __init__(
        self, budget: RequestBudget, *, state_path: str | Path | None = None
    ):
        self.budget = budget
        self.state_path = Path(state_path) if state_path is not None else None
        self.requests = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._reservations: dict[str, list[tuple[int, int]]] = {}
        self._lock = RLock()
        if self.state_path and self.state_path.exists():
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
            if value.get("limits") != asdict(self.budget):
                raise ValueError("persisted budget limits differ from configuration")
            self.requests = int(value.get("requests", 0))
            self.input_tokens = int(value.get("input_tokens", 0))
            self.output_tokens = int(value.get("output_tokens", 0))
            self._reservations = {
                str(key): [
                    (int(reservation[0]), int(reservation[1]))
                    for reservation in reservations
                ]
                for key, reservations in value.get("reservations", {}).items()
            }

    def reserve(self, request: ModelRequest, default_max_output_tokens: int) -> str:
        request_id = request.stable_id()
        estimated_input = request.estimated_input_tokens()
        output_limit = request.max_output_tokens or default_max_output_tokens
        with self._lock:
            if self.requests + 1 > self.budget.max_requests:
                raise BudgetExceeded("request budget exhausted")
            if self.input_tokens + estimated_input > self.budget.max_input_tokens:
                raise BudgetExceeded("input-token budget exhausted")
            if self.output_tokens + output_limit > self.budget.max_output_tokens:
                raise BudgetExceeded("output-token budget exhausted")
            self.requests += 1
            self.input_tokens += estimated_input
            self.output_tokens += output_limit
            self._reservations.setdefault(request_id, []).append(
                (estimated_input, output_limit)
            )
            self._persist()
        return request_id

    def reconcile(self, response: ModelResponse) -> None:
        usage = response.usage.normalized()
        with self._lock:
            reservations = self._reservations.get(response.request_id)
            if not reservations:
                raise ValueError(f"no budget reservation for {response.request_id}")
            estimated_input, output_limit = reservations.pop(0)
            if not reservations:
                self._reservations.pop(response.request_id, None)
            self.input_tokens += usage.input_tokens - estimated_input
            self.output_tokens += (
                usage.output_tokens + usage.reasoning_tokens - output_limit
            )
            self._persist()

    def release(self, request_id: str) -> None:
        """Release a failed call so retries by the runner can be explicit."""
        with self._lock:
            reservations = self._reservations.get(request_id)
            if not reservations:
                return
            estimated_input, output_limit = reservations.pop(0)
            if not reservations:
                self._reservations.pop(request_id, None)
            self.requests -= 1
            self.input_tokens -= estimated_input
            self.output_tokens -= output_limit
            self._persist()

    def commit_failure(self, request_id: str) -> None:
        """Conservatively charge a call whose transport outcome is uncertain."""
        with self._lock:
            reservations = self._reservations.get(request_id)
            if not reservations:
                return
            reservations.pop(0)
            if not reservations:
                self._reservations.pop(request_id, None)
            self._persist()

    def snapshot(self) -> dict[str, int | dict[str, int]]:
        with self._lock:
            return {
                "limits": asdict(self.budget),
                "requests": self.requests,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "pending_reservations": sum(
                    len(values) for values in self._reservations.values()
                ),
            }

    def _persist(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        value = {
            "limits": asdict(self.budget),
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reservations": self._reservations,
        }
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(self.state_path)
