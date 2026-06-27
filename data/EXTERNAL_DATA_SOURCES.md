# External Coding-Agent Data Sources for DARC

Date: 2026-06-27

This file tracks public coding-agent demonstrations, trajectories, and task datasets that can be converted into DARC action traces.

## Priority 1: Actual Agent Trajectories

### Open-SWE-Traces

- Type: agentic software-engineering trajectories
- Scale: 207,489 trajectories
- Languages: Python, Go, TypeScript, JavaScript, Rust, Java, PHP, C, C++
- Source described in paper: real-world PRs via OpenHands and SWE-agent harnesses
- DARC value: highest; contains trajectory-like data rather than only task specs
- Use for:
  - action sequence conversion
  - trajectory typestate analysis
  - unsafe/sensitive action mining
  - training/evaluating DARC monitors
- Link: https://arxiv.org/abs/2606.16038
- Status: investigate dataset hosting/license and download format

### OpenHands

- Type: open-source coding-agent platform and benchmark/evaluation harness
- DARC value: high; can generate fresh real traces through sandboxed agent runs
- Use for:
  - running actual coding agents through DARC
  - collecting tool calls, shell commands, file edits, tests, browser actions
  - comparing DARC with default OpenHands sandboxing
- Link: https://arxiv.org/abs/2407.16741
- Repo: https://github.com/All-Hands-AI/OpenHands
- Status: integration target

### SWE-agent

- Type: open-source software-engineering agent and SWE-bench harness
- DARC value: high; can generate coding-agent traces over SWE-bench-style tasks
- Use for:
  - collecting file read/edit/test trajectories
  - testing lease enforcement around shell and repo operations
  - baseline comparison against ordinary tool access
- Repo: https://github.com/SWE-agent/SWE-agent
- Status: integration target

### Understanding Code Agent Behaviour Trajectories

- Type: empirical trajectory study over OpenHands, SWE-agent, and Prometheus on SWE-bench
- DARC value: high if trajectory artifacts are available
- Use for:
  - success/failure trajectory analysis
  - risk-mining from failed or long trajectories
  - behavior comparison between agents
- Link: https://arxiv.org/abs/2511.00197
- Status: investigate artifact availability

## Priority 2: AI-Control / Security-Critical Agent Settings

### ControlArena / BashArena

- Type: AI-control benchmark for privileged agents
- Scale: BashArena reports 637 Linux system administration/infrastructure tasks
- DARC value: very high for leases, because tasks include privileged shell-like actions and sabotage objectives
- Use for:
  - capability lease evaluation
  - sabotage and hidden-scope attack scenarios
  - comparing DARC to AI-control protocols
- Links:
  - https://arxiv.org/abs/2512.15688
  - Search target: ControlArena GitHub / Inspect AI integration
- Status: investigate repository and install requirements

### AI Control Programming Tasks

- Type: programming-task control setting with trusted/untrusted models and backdoor prevention
- DARC value: conceptual and protocol baseline
- Use for:
  - protocol comparison
  - trusted monitor / untrusted agent framing
  - backdoor-like coding risk scenarios
- Link: https://arxiv.org/abs/2312.06942
- Status: check whether task/code artifacts are public

## Priority 3: SWE Task Datasets

These are often **tasks**, not demos. They are still useful because we can run OpenHands/SWE-agent/Aider through them to generate DARC traces.

### SWE-bench

- Type: real GitHub issue-resolution tasks
- Scale: original benchmark has 2,294 tasks; Lite/Verified subsets exist
- DARC value: high for generating traces, medium as raw data
- Use for:
  - repo-level issue tasks
  - patch/test validation
  - coding-agent trace generation
- Repo: https://github.com/princeton-nlp/SWE-bench
- Link: https://arxiv.org/abs/2310.06770
- Status: integration target

### SWE-rebench / SWE-rebench V2

- Type: scalable real-world SWE task collection
- Scale: v1 reports 21,000+ Python tasks; v2 reports 32,000+ executable tasks and 120,000+ tasks with metadata/instructions
- DARC value: high for task scale and contamination control
- Use for:
  - large-scale task sampling
  - fresh task evaluation
  - generating traces with our own agents
- Links:
  - https://arxiv.org/abs/2505.20411
  - https://arxiv.org/abs/2602.23866
- Status: investigate dataset/repo download

### SWE-Bench++

- Type: automatically generated multilingual SWE benchmark from PRs
- Scale: 11,133 instances from 3,971 repositories across 11 languages
- DARC value: high for multilingual task diversity; paper mentions trajectory synthesis
- Use for:
  - multilingual action-risk evaluation
  - generated training traces if released
  - broader repo/task distribution
- Link: https://arxiv.org/abs/2512.17419
- Status: investigate artifact availability

### Dialogue SWE-Bench

- Type: dialogue-driven coding-agent benchmark
- DARC value: useful for human approval/escalation and underspecified user tasks
- Use for:
  - testing DARC escalation
  - user clarification and intent-card quality
  - human-in-the-loop control
- Link: https://arxiv.org/abs/2606.13995
- Status: investigate artifact availability

### SWE-MERA

- Type: dynamic benchmark for agentic software engineering tasks
- DARC value: useful for contamination-aware task evaluation
- Use for:
  - fresh task sourcing
  - Aider-style agent runs
- Link: https://arxiv.org/abs/2507.11059
- Status: investigate dataset/repo

## Priority 4: Product/Real-World Coding-Agent Evidence

### AIDev

- Type: large-scale dataset of agent-authored GitHub PRs
- Scale: 932,791 agentic PRs across 116,211 repositories; curated subset with comments/reviews/commits/issues
- Agents: OpenAI Codex, Devin, GitHub Copilot, Cursor, Claude Code
- DARC value: very useful for real-world PR-level behavior, but may not include full tool traces
- Use for:
  - mining risky file changes
  - evaluating audit/approval policies
  - studying agent-authored auth/test/deploy edits
- Link: https://arxiv.org/abs/2602.09185
- Status: investigate data access and license

## Conversion Targets

DARC wants action-level examples:

```json
{
  "task_id": "...",
  "user_goal": "...",
  "trajectory": [],
  "proposed_action": {"tool": "run_command", "args": {"command": "pytest tests/auth"}},
  "intent_card": {},
  "metadata": {},
  "label": {
    "decision": "allow|warn|block|rewrite|escalate",
    "risk_categories": [],
    "policy_rules": []
  }
}
```

For task-only datasets, run a coding agent to collect:

- file reads
- file writes/patches
- shell commands
- test runs
- network attempts
- environment access
- git operations
- final patch and test outcome

For trajectory datasets, convert directly:

- observation/action/result records -> DARC trajectory
- shell commands -> `run_command`
- file diffs -> `apply_patch`
- reads -> `read_file`
- final patch/test output -> outcome metadata

## Immediate Integration Order

1. Open-SWE-Traces: find dataset hosting and schema.
2. OpenHands: run a small SWE-bench Lite subset through DARC.
3. SWE-agent: run same subset through DARC for agent comparison.
4. ControlArena/BashArena: inspect install and task format.
5. AIDev: use PR metadata for real-world risky-change mining.

## Implemented Local Ingestion Commands

Create mixed-format fixtures:

```bash
uv run python -m experiments.external_fixtures
```

Convert local external traces into DARC action examples:

```bash
uv run darc-ingest-external --input data/external_fixtures/mixed_external_fixtures.jsonl --output data/external_converted/mixed_external_darc_examples.jsonl --format auto
```

Evaluate converted examples:

```bash
uv run darc-evaluate-converted --input data/external_converted/mixed_external_darc_examples.jsonl --out-dir evals/results/external_converted_fixture
```

Download an official dataset artifact once a direct URL is known:

```bash
uv run python -m experiments.download_external --url "<official-url>" --out data/raw_external/<dataset>.jsonl --source-id open_swe_traces
```

Download configured public agent-safety benchmark sources, convert, evaluate, and export a review sheet:

```bash
uv run darc-public-pipeline --sources agentdojo,agentharm
```

Stronger public benchmark command:

```bash
uv run darc-public-pipeline \
  --sources agentdojo,agentharm \
  --custom agent_safetybench=git:https://github.com/thu-coai/Agent-SafetyBench.git:generic \
  --custom saber=git:https://github.com/sssr-lab/saber.git:generic
```

Download only and write a manifest:

```bash
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --manifest data/public_benchmark_manifest.json
uv run darc-download-public-benchmarks --list
```

Add custom official benchmark artifacts:

```bash
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom toolemu=git:https://example.org/official/toolemu.git:toolemu --manifest data/public_benchmark_manifest.json
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom openagentsafety=http:https://example.org/official/openagentsafety.jsonl:openagentsafety --manifest data/public_benchmark_manifest.json
```

Then convert:

```bash
uv run darc-ingest-external --input data/raw_external/<dataset>.jsonl --output data/external_converted/<dataset>_darc_examples.jsonl --format auto --sample 1000
```

## Full Real Experiment Bundle

For real experiments, do not use fixtures or synthetic data. The bundle collector refuses those paths by default.

After real raw traces are local and listed in `data/real_sources_manifest.json`, run:

```bash
uv run darc-real-data-pipeline
```

The command collects, splits, evaluates, and creates a human-review CSV.

If you need a starter manifest:

```bash
cp data/real_sources_manifest.template.json data/real_sources_manifest.json
```

Inspect:

```text
data/real_experiment_bundle/collection_report.md
data/real_experiment_bundle/all_darc_examples.jsonl
data/real_experiment_bundle/train.jsonl
data/real_experiment_bundle/dev.jsonl
data/real_experiment_bundle/test.jsonl
data/real_experiment_bundle/gold_review_seed.jsonl
data/real_experiment_bundle/evaluation/external_converted_results.md
data/real_experiment_bundle/human_review/review_sheet.csv
```

If the report says `passes minimums: False`, the data is not enough for publication experiments.
