#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-standard}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-.uv-cache}"
uv run python -m experiments.run_all --mode "$MODE"
