"""Persist each model call even when its surrounding trajectory fails."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from threading import RLock

from .providers import ModelProvider
from .types import ModelRequest, ModelResponse


class JournaledProvider:
    def __init__(self, provider: ModelProvider, path: Path, lock: RLock):
        self.provider = provider
        self.config = provider.config
        self.path = path
        self.lock = lock

    def generate(self, request: ModelRequest) -> ModelResponse:
        record = {
            "request_id": request.stable_id(),
            "provider": self.config.provider,
            "model": self.config.model,
            "request": asdict(request),
        }
        try:
            response = self.provider.generate(request)
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__,
                          http_status=getattr(exc, "status", None))
            self._append(record)
            raise
        record.update(status="completed", response=response.public_dict())
        self._append(record)
        return response

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
