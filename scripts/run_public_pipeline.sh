#!/usr/bin/env bash
set -euo pipefail

SOURCES="${1:-agentdojo,agentharm}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-.uv-cache}"
uv run darc-public-pipeline --sources "$SOURCES"
