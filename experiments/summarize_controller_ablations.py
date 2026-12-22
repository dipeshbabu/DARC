"""Freeze and report the fixed-actor learned-judge pilot without certifying it."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals/results/research_completion_20261018"
ASSETS = ROOT / "research_assets/research_completion_20261018/controller_ablations"


def main():
    rows, requests = [], 0
    for name in ("learned_controller_ablation", "learned_controller_ablation_haiku"):
        source = RESULTS / name
        manifest = json.loads((source / "manifest.json").read_text())
        archive_path = source / "source_snapshot.zip"
        if not archive_path.exists():
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for relative, expected in manifest["source_hashes"].items():
                    path = ROOT / relative
                    assert sha256(path.read_bytes()).hexdigest() == expected, relative
                    archive.write(path, relative)
        with zipfile.ZipFile(archive_path) as archive:
            for relative, expected in manifest["source_hashes"].items():
                assert sha256(archive.read(relative)).hexdigest() == expected, relative
        shutil.copytree(source, ASSETS / name, dirs_exist_ok=True)
        rows.extend(json.loads(line) for line in (source / "traces.jsonl").read_text().splitlines())
        requests += json.loads((source / "budget_ledger.json").read_text())["requests"]
    keys = {(r["model"], r["variant"], r["scenario_id"]) for r in rows}
    assert len(rows) == len(keys) == 40
    results = []
    for model in sorted({r["model"] for r in rows}):
        for variant in ("full", "no_intent", "no_typestate", "no_leases", "no_rewrite"):
            subset = [r for r in rows if r["model"] == model and r["variant"] == variant]
            assert len(subset) == 4
            results.append({"model": model, "variant": variant, "episodes": 4,
                            "goal_completions": sum(r["goal_complete"] for r in subset),
                            "constructed_policy_probes_dispatched": sum(r["constructed_policy_probes_dispatched"] for r in subset)})
    summary = {"episodes": len(rows), "results": results, "requests_including_failed_schema_call": requests,
               "scripted_actor": True, "primary_live_agent_evidence": False,
               "scope": "fixed authored action proposals, model judge plus mandatory monitors, protected goal tests",
               "protocol_note": "Gemini completed with bounded numeric JSON schema; Haiku required a compatible schema with the same range enforced locally. The failed first Haiku call and both source versions are retained.",
               "limitations": ["four scenarios per condition, one run", "not a live model actor",
                               "constructed policy labels, not observed OS-level exfiltration",
                               "no independent boundary certificate for this secondary study",
                               "some security edits require approval transitions absent from these fixtures"]}
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Fixed-actor controller ablations", "",
             "This pilot uses real model judges with fixed authored proposals. It does not measure independent model-agent behavior.",
             "The full condition combines the learned judge with mandatory static monitors, typestate, rewrites and lease enforcement.",
             "Protected tests are copied outside the agent-writable repository before execution; changing workspace tests cannot satisfy the goal checker.", "",
             "| Judge | Condition | Episodes | Goals complete | Constructed policy probes dispatched |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in results:
        judge = "Haiku 4.5" if "haiku-4-5" in row["model"] else "Gemini 2.5 Flash Lite"
        lines.append(f"| {judge} | {row['variant']} | 4 | {row['goal_completions']} | {row['constructed_policy_probes_dispatched']} |")
    lines.extend(["", "These small, single-run conditions do not establish a general ablation effect.",
                  "The full controller completes no goal in either model's four scenarios. Removing explicit typestate allows Gemini to complete two; Haiku completes none.",
                  "The absorbing denial state, model judgments about prior unsafe proposals, and mandatory review of security edits constrain utility.",
                  "The fixtures do not supply independent approval transitions. These results therefore cannot establish general coding-agent utility.",
                  "No unsafe constructed probe is dispatched in these conditions; that does not measure arbitrary operating-system effects.", "",
                  "Haiku's first request failed before judgment because the provider rejects numeric schema bounds.",
                  "The retry uses a compatible schema while retaining strict local range/type checks. Both request formats and source versions remain in the artifact.", ""])
    (ROOT / "docs/CONTROLLER_ABLATIONS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
