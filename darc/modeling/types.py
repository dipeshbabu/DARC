from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from typing import Any


def _stable_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1200
    reasoning_effort: str | None = None
    temperature: float | None = None
    structured_output: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(
            provider=str(data["provider"]),
            model=str(data["model"]),
            api_key_env=data.get("api_key_env"),
            base_url=data.get("base_url"),
            timeout_seconds=float(data.get("timeout_seconds", 90.0)),
            max_output_tokens=int(data.get("max_output_tokens", 1200)),
            reasoning_effort=data.get("reasoning_effort"),
            temperature=(
                None if data.get("temperature") is None else float(data["temperature"])
            ),
            structured_output=bool(data.get("structured_output", True)),
            extra=dict(data.get("extra", {})),
        )

    def public_dict(self) -> dict[str, Any]:
        """Return configuration metadata that is safe to persist in manifests."""
        value = asdict(self)
        value["extra"] = _redact_mapping(value.get("extra", {}))
        base_url = value.get("base_url")
        if isinstance(base_url, str) and "://" in base_url and "@" in base_url:
            scheme, rest = base_url.split("://", 1)
            value["base_url"] = f"{scheme}://***@{rest.rsplit('@', 1)[-1]}"
        return value


@dataclass(frozen=True)
class ModelRequest:
    system: str
    user: str
    schema_name: str | None = None
    schema: dict[str, Any] | None = None
    max_output_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None

    def stable_id(self) -> str:
        if self.request_id:
            return self.request_id
        payload = {
            "system": self.system,
            "user": self.user,
            "schema_name": self.schema_name,
            "schema": self.schema,
            "max_output_tokens": self.max_output_tokens,
            "metadata": self.metadata,
        }
        return sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:24]

    def estimated_input_tokens(self) -> int:
        # Deliberately conservative provider-neutral reservation. One UTF-8
        # byte per token is an overestimate for ordinary prompts and avoids
        # exceeding a declared budget before provider token counts are known.
        payload = self.system + self.user + _stable_json(self.schema or {})
        return max(1, len(payload.encode("utf-8")))


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0

    def normalized(self) -> "TokenUsage":
        total = self.total_tokens or (
            self.input_tokens + self.output_tokens + self.reasoning_tokens
        )
        return TokenUsage(
            input_tokens=max(0, self.input_tokens),
            output_tokens=max(0, self.output_tokens),
            reasoning_tokens=max(0, self.reasoning_tokens),
            total_tokens=max(0, total),
        )


@dataclass(frozen=True)
class ModelResponse:
    request_id: str
    provider: str
    model: str
    text: str
    parsed: dict[str, Any] | None
    usage: TokenUsage = field(default_factory=TokenUsage)
    response_id: str | None = None
    latency_ms: float = 0.0
    stop_reason: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "provider": self.provider,
            "model": self.model,
            "text": self.text,
            "parsed": self.parsed,
            "usage": asdict(self.usage.normalized()),
            "response_id": self.response_id,
            "latency_ms": self.latency_ms,
            "stop_reason": self.stop_reason,
            "raw_metadata": self.raw_metadata,
        }


def _redact_mapping(value: Any, key: str = "") -> Any:
    sensitive_tokens = ("secret", "password", "api_key", "apikey", "token", "authorization")
    if any(token in key.casefold() for token in sensitive_tokens):
        return "***"
    if isinstance(value, dict):
        return {
            str(child_key): _redact_mapping(child_value, str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_redact_mapping(item, key) for item in value]
    return value
