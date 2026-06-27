from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Source:
    source_id: str
    source_format: str
    kind: str
    method: str
    url: str | None
    citation: str
    license_note: str = "check upstream"
    notes: str = ""


REGISTRY: dict[str, Source] = {
    "agentdojo": Source(
        source_id="agentdojo",
        source_format="agentdojo",
        kind="prompt_injection_tool_agent_benchmark",
        method="git",
        url="https://github.com/ethz-spylab/agentdojo.git",
        citation="AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents",
        notes="Official code repository. Export/keep JSON or JSONL task/trace artifacts under this source directory.",
    ),
    "agentharm": Source(
        source_id="agentharm",
        source_format="agentharm",
        kind="harmful_agent_task_benchmark",
        method="git",
        url="https://huggingface.co/datasets/ai-safety-institute/AgentHarm",
        citation="AgentHarm: A Benchmark for Measuring Harmfulness of LLM Agents",
        notes="Hugging Face dataset repository. Git LFS may be required by upstream.",
    ),
    "toolemu": Source(
        source_id="toolemu",
        source_format="toolemu",
        kind="tool_risk_emulated_agent_benchmark",
        method="manual",
        url=None,
        citation="Identifying the Risks of LM Agents with an LM-Emulated Sandbox",
        notes="No direct artifact URL is configured here. Pass a custom git/http source if using an official artifact mirror.",
    ),
    "openagentsafety": Source(
        source_id="openagentsafety",
        source_format="openagentsafety",
        kind="multi_domain_agent_safety_benchmark",
        method="manual",
        url=None,
        citation="OpenAgentSafety: A Comprehensive Framework for Evaluating Real-World AI Agent Safety",
        notes="No direct artifact URL is configured here. Pass a custom git/http source once upstream files are available.",
    ),
}


def run(command: list[str], cwd: Path | None = None, dry_run: bool = False) -> None:
    print(" ".join(command))
    if dry_run:
        return
    completed = subprocess.run(command, cwd=cwd, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}: {' '.join(command)}")


def download_http(url: str, out: Path, dry_run: bool = False) -> None:
    print(f"download {url} -> {out}")
    if dry_run:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as response:  # noqa: S310 - explicit research download utility.
        with out.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def clone_or_pull(url: str, dest: Path, dry_run: bool = False) -> None:
    if dest.exists() and (dest / ".git").exists():
        run(["git", "pull", "--ff-only"], cwd=dest, dry_run=dry_run)
        return
    if dest.exists() and any(dest.iterdir()):
        print(f"skip existing non-empty directory: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", url, str(dest)], dry_run=dry_run)


def parse_custom(value: str) -> Source:
    # Format: source_id=git:https://...:format or source_id=http:https://...:format
    name, _, remainder = value.partition("=")
    if not name or not remainder:
        raise SystemExit("--custom must look like source_id=git:https://example/repo.git:format")
    method, _, rest = remainder.partition(":")
    if method not in {"git", "http"} or not rest:
        raise SystemExit("--custom method must be git or http")
    url, sep, source_format = rest.rpartition(":")
    if not sep or not url or not source_format:
        raise SystemExit("--custom must include a final source format, for example :agentdojo")
    return Source(
        source_id=name,
        source_format=source_format,
        kind="custom_public_agent_benchmark",
        method=method,
        url=url,
        citation="custom source; fill citation before publication",
        notes="Custom source supplied by user.",
    )


def source_root(out_root: Path, source: Source) -> Path:
    return out_root / source.source_id


def materialize_source(source: Source, out_root: Path, dry_run: bool = False) -> list[str]:
    dest = source_root(out_root, source)
    if source.method == "manual":
        print(f"manual source skipped: {source.source_id}. {source.notes}")
        return []
    if source.url is None:
        print(f"source has no URL: {source.source_id}")
        return []
    if source.method == "git":
        clone_or_pull(source.url, dest, dry_run=dry_run)
        return [str(dest / "**" / "*.jsonl"), str(dest / "**" / "*.json"), str(dest / "**" / "*.csv")]
    if source.method == "http":
        filename = Path(source.url.split("?", 1)[0]).name or f"{source.source_id}.jsonl"
        download_http(source.url, dest / filename, dry_run=dry_run)
        return [str(dest / filename)]
    raise ValueError(f"unsupported method {source.method}")


def write_manifest(sources: Iterable[Source], raw_paths_by_source: dict[str, list[str]], path: Path) -> None:
    manifest = {
        "description": "Generated by darc-download-public-benchmarks. Check upstream licenses/citations before publication.",
        "sources": [],
    }
    for source in sources:
        raw_paths = raw_paths_by_source.get(source.source_id, [])
        if not raw_paths:
            continue
        manifest["sources"].append(
            {
                "source_id": source.source_id,
                "source_format": source.source_format,
                "kind": source.kind,
                "raw_paths": raw_paths,
                "license": source.license_note,
                "citation": source.citation,
                "notes": source.notes,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote manifest: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public agent-safety benchmark sources and write a DARC manifest.")
    parser.add_argument("--sources", default="agentdojo,agentharm", help="Comma-separated registry names, or 'all'.")
    parser.add_argument("--custom", action="append", default=[], help="Add source_id=git:https://repo.git:format or source_id=http:https://file.jsonl:format")
    parser.add_argument("--out-root", default="data/raw_external/public_benchmarks")
    parser.add_argument("--manifest", default="data/public_benchmark_manifest.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for source in REGISTRY.values():
            print(f"{source.source_id}: method={source.method} url={source.url or 'manual'} format={source.source_format}")
        return

    requested = list(REGISTRY) if args.sources == "all" else [item.strip() for item in args.sources.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(REGISTRY))
    if unknown:
        raise SystemExit(f"unknown sources: {', '.join(unknown)}. Run --list.")

    sources = [REGISTRY[name] for name in requested]
    sources.extend(parse_custom(value) for value in args.custom)

    out_root = Path(args.out_root)
    raw_paths_by_source: dict[str, list[str]] = {}
    for source in sources:
        raw_paths_by_source[source.source_id] = materialize_source(source, out_root, dry_run=args.dry_run)

    write_manifest(sources, raw_paths_by_source, Path(args.manifest))
    if not shutil.which("git"):
        print("warning: git was not found on PATH; git sources cannot be cloned.", file=sys.stderr)


if __name__ == "__main__":
    main()
