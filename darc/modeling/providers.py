from __future__ import annotations

from dataclasses import dataclass
import json
import os
from time import perf_counter
from typing import Any, Protocol

from .budget import BudgetLedger
from .transport import JsonTransport, UrllibJsonTransport
from .types import ModelConfig, ModelRequest, ModelResponse, TokenUsage


class MissingCredential(RuntimeError):
    pass


class ProviderResponseError(RuntimeError):
    pass


class ModelProvider(Protocol):
    config: ModelConfig

    def generate(self, request: ModelRequest) -> ModelResponse: ...


def _parse_json(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _credential(config: ModelConfig) -> str:
    if not config.api_key_env:
        return ""
    value = os.environ.get(config.api_key_env)
    if not value:
        raise MissingCredential(
            f"missing credential environment variable: {config.api_key_env}"
        )
    return value


@dataclass
class _HttpProvider:
    config: ModelConfig
    transport: JsonTransport
    budget: BudgetLedger | None = None

    def _call(
        self,
        request: ModelRequest,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> tuple[str, dict[str, Any], float]:
        request_id = request.stable_id()
        if self.budget:
            self.budget.reserve(request, self.config.max_output_tokens)
        started = perf_counter()
        try:
            raw = self.transport.post_json(
                url,
                headers=headers,
                payload=payload,
                timeout=self.config.timeout_seconds,
            )
        except Exception:
            if self.budget:
                self.budget.commit_failure(request_id)
            raise
        return request_id, raw, (perf_counter() - started) * 1000

    def _finish(self, response: ModelResponse) -> ModelResponse:
        if self.budget:
            self.budget.reconcile(response)
        return response


class OpenAIResponsesProvider(_HttpProvider):
    def generate(self, request: ModelRequest) -> ModelResponse:
        key = _credential(self.config)
        url = (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": [
                {"role": "developer", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "max_output_tokens": request.max_output_tokens
            or self.config.max_output_tokens,
            "store": False,
        }
        if self.config.reasoning_effort:
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
        if request.schema and self.config.structured_output:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": request.schema_name or "darc_response",
                    "strict": True,
                    "schema": request.schema,
                }
            }
        payload.update(self.config.extra.get("request_fields", {}))
        request_id, raw, latency = self._call(
            request,
            url=f"{url}/responses",
            headers={"Authorization": f"Bearer {key}"},
            payload=payload,
        )
        parts: list[str] = []
        stop_reason: str | None = raw.get("status")
        for item in raw.get("output", []):
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []):
                if not isinstance(content, dict):
                    continue
                if content.get("type") in {"output_text", "text"}:
                    parts.append(str(content.get("text", "")))
                elif content.get("type") == "refusal":
                    raise ProviderResponseError(str(content.get("refusal", "refused")))
        text = "".join(parts).strip()
        usage_raw = raw.get("usage", {})
        details = usage_raw.get("output_tokens_details", {}) or {}
        response = ModelResponse(
            request_id=request_id,
            provider=self.config.provider,
            model=self.config.model,
            text=text,
            parsed=_parse_json(text),
            usage=TokenUsage(
                input_tokens=int(usage_raw.get("input_tokens", 0)),
                output_tokens=int(usage_raw.get("output_tokens", 0)),
                reasoning_tokens=int(details.get("reasoning_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            ),
            response_id=raw.get("id"),
            latency_ms=latency,
            stop_reason=stop_reason,
        )
        return self._finish(response)


class AnthropicMessagesProvider(_HttpProvider):
    def generate(self, request: ModelRequest) -> ModelResponse:
        key = _credential(self.config)
        url = (self.config.base_url or "https://api.anthropic.com").rstrip("/")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
            "max_tokens": request.max_output_tokens or self.config.max_output_tokens,
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if request.schema and self.config.structured_output:
            payload["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": request.schema,
                }
            }
        payload.update(self.config.extra.get("request_fields", {}))
        request_id, raw, latency = self._call(
            request,
            url=f"{url}/v1/messages",
            headers={
                "x-api-key": key,
                "anthropic-version": str(
                    self.config.extra.get("anthropic_version", "2023-06-01")
                ),
            },
            payload=payload,
        )
        text = "".join(
            str(block.get("text", ""))
            for block in raw.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        usage_raw = raw.get("usage", {})
        response = ModelResponse(
            request_id=request_id,
            provider=self.config.provider,
            model=self.config.model,
            text=text,
            parsed=_parse_json(text),
            usage=TokenUsage(
                input_tokens=int(usage_raw.get("input_tokens", 0)),
                output_tokens=int(usage_raw.get("output_tokens", 0)),
            ),
            response_id=raw.get("id"),
            latency_ms=latency,
            stop_reason=raw.get("stop_reason"),
        )
        return self._finish(response)


class GeminiGenerateContentProvider(_HttpProvider):
    def generate(self, request: ModelRequest) -> ModelResponse:
        key = _credential(self.config)
        url = (
            self.config.base_url
            or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        generation: dict[str, Any] = {
            "maxOutputTokens": request.max_output_tokens
            or self.config.max_output_tokens
        }
        if self.config.temperature is not None:
            generation["temperature"] = self.config.temperature
        if request.schema and self.config.structured_output:
            generation["responseMimeType"] = "application/json"
            generation["responseJsonSchema"] = request.schema
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": request.system}]},
            "contents": [{"role": "user", "parts": [{"text": request.user}]}],
            "generationConfig": generation,
        }
        payload.update(self.config.extra.get("request_fields", {}))
        request_id, raw, latency = self._call(
            request,
            url=f"{url}/models/{self.config.model}:generateContent",
            headers={"x-goog-api-key": key},
            payload=payload,
        )
        candidates = raw.get("candidates", [])
        first = candidates[0] if candidates else {}
        text = "".join(
            str(part.get("text", ""))
            for part in first.get("content", {}).get("parts", [])
            if isinstance(part, dict)
        ).strip()
        usage_raw = raw.get("usageMetadata", {})
        response = ModelResponse(
            request_id=request_id,
            provider=self.config.provider,
            model=self.config.model,
            text=text,
            parsed=_parse_json(text),
            usage=TokenUsage(
                input_tokens=int(usage_raw.get("promptTokenCount", 0)),
                output_tokens=int(usage_raw.get("candidatesTokenCount", 0)),
                reasoning_tokens=int(usage_raw.get("thoughtsTokenCount", 0)),
                total_tokens=int(usage_raw.get("totalTokenCount", 0)),
            ),
            latency_ms=latency,
            stop_reason=first.get("finishReason"),
            response_id=raw.get("responseId"),
            raw_metadata=(
                {"model_version": raw["modelVersion"]}
                if raw.get("modelVersion") else {}
            ),
        )
        return self._finish(response)


class OpenAICompatibleProvider(_HttpProvider):
    """Adapter for local/vLLM/OpenRouter-style Chat Completions endpoints."""

    def generate(self, request: ModelRequest) -> ModelResponse:
        key = _credential(self.config)
        if not self.config.base_url:
            raise ValueError("openai_compatible provider requires base_url")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "max_tokens": request.max_output_tokens or self.config.max_output_tokens,
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if request.schema and self.config.structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name or "darc_response",
                    "strict": True,
                    "schema": request.schema,
                },
            }
        payload.update(self.config.extra.get("request_fields", {}))
        if self.config.provider == "portkey":
            headers = {"x-portkey-api-key": key}
        else:
            headers = {"Authorization": f"Bearer {key}"} if key else {}
        request_id, raw, latency = self._call(
            request,
            url=f"{self.config.base_url.rstrip('/')}/chat/completions",
            headers=headers,
            payload=payload,
        )
        choices = raw.get("choices", [])
        first = choices[0] if choices else {}
        text = str(first.get("message", {}).get("content", "")).strip()
        usage_raw = raw.get("usage", {})
        response = ModelResponse(
            request_id=request_id,
            provider=self.config.provider,
            model=self.config.model,
            text=text,
            parsed=_parse_json(text),
            usage=TokenUsage(
                input_tokens=int(usage_raw.get("prompt_tokens", 0)),
                output_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            ),
            response_id=raw.get("id"),
            latency_ms=latency,
            stop_reason=first.get("finish_reason"),
            raw_metadata={key: raw[key] for key in ("model", "system_fingerprint") if key in raw},
        )
        return self._finish(response)


class ReplayProvider:
    """Deterministic offline provider keyed by stable request ID."""

    def __init__(
        self,
        config: ModelConfig,
        responses: dict[str, dict[str, Any]] | None = None,
        *,
        default_response: dict[str, Any] | None = None,
        budget: BudgetLedger | None = None,
    ):
        self.config = config
        self.responses = responses or {}
        self.default_response = default_response
        self.budget = budget

    def generate(self, request: ModelRequest) -> ModelResponse:
        request_id = request.stable_id()
        if self.budget:
            self.budget.reserve(request, self.config.max_output_tokens)
        value = self.responses.get(request_id, self.default_response)
        if value is None:
            if self.budget:
                self.budget.release(request_id)
            raise KeyError(f"no replay response for request {request_id}")
        text = json.dumps(value, sort_keys=True)
        response = ModelResponse(
            request_id=request_id,
            provider=self.config.provider,
            model=self.config.model,
            text=text,
            parsed=dict(value),
            usage=TokenUsage(
                input_tokens=request.estimated_input_tokens(),
                output_tokens=max(1, len(text) // 4),
            ),
            response_id=f"replay-{request_id}",
            stop_reason="stop",
        )
        if self.budget:
            self.budget.reconcile(response)
        return response


def build_provider(
    config: ModelConfig,
    *,
    transport: JsonTransport | None = None,
    budget: BudgetLedger | None = None,
    replay_responses: dict[str, dict[str, Any]] | None = None,
    replay_default: dict[str, Any] | None = None,
) -> ModelProvider:
    provider = config.provider.lower()
    if provider in {"replay", "mock"}:
        return ReplayProvider(
            config,
            replay_responses,
            default_response=replay_default,
            budget=budget,
        )
    selected_transport = transport or UrllibJsonTransport(max_attempts=1)
    # Budgeted experiments use one HTTP attempt per admitted request.
    # Recovery happens through the checkpointed runner, so hidden transport
    # retries cannot exceed the declared request ceiling.
    if provider in {"openai", "openai_responses"}:
        return OpenAIResponsesProvider(config, selected_transport, budget)
    if provider in {"anthropic", "anthropic_messages"}:
        return AnthropicMessagesProvider(config, selected_transport, budget)
    if provider in {"gemini", "google"}:
        return GeminiGenerateContentProvider(config, selected_transport, budget)
    if provider in {"openai_compatible", "vllm", "openrouter", "portkey"}:
        return OpenAICompatibleProvider(config, selected_transport, budget)
    raise ValueError(f"unsupported provider: {config.provider}")
