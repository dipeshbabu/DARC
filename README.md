# DARC: Deliberative Action Risk Control

DARC-v0 is a local prototype for capability leases in tool-using AI agents.

## Setup With uv

```bash
export UV_CACHE_DIR=.uv-cache
uv sync
uv run darc-self-check
uv run darc-run-all --mode quick
```

Run the full local suite:

```bash
uv run darc-run-all --mode standard
```

Run only the cross-domain sandbox suite:

```bash
uv run darc-cross-domain --tasks-per-domain 150 --repeats 3 --out-dir evals/results/cross_domain_150x3
```

Quick validation:

```bash
uv run darc-run-all --mode quick
```

Run the first scripted experiment:

```bash
uv run python -m evals.run_experiment --benchmark smoke
```

Run a generated benchmark:

```bash
uv run python -m evals.run_experiment --benchmark generated --tasks 500 --seed 21 --repeats 5 --include-smoke --out-dir evals/results/generated_500x5
```

Run executable local coding-agent traces:

```bash
uv run darc-real-agent
```

Run browser/email/database/coding lease experiments:

```bash
uv run darc-cross-domain --tasks-per-domain 100
```

Download and prepare public benchmark data with one command:

```bash
uv run darc-public-pipeline --sources agentdojo,agentharm
```

Stronger public benchmark run with additional official artifact sources:

```bash
uv run darc-public-pipeline \
  --sources agentdojo,agentharm \
  --custom agent_safetybench=git:https://github.com/thu-coai/Agent-SafetyBench.git:generic \
  --custom saber=git:https://github.com/sssr-lab/saber.git:generic
```

Or use the bash wrapper:

```bash
bash scripts/run_public_pipeline.sh agentdojo,agentharm
```

That command downloads configured sources, writes `data/public_benchmark_manifest.json`, converts raw files into DARC action examples, evaluates the converted bundle, and exports a human-review CSV.

Run the same pipeline with explicit publication thresholds:

```bash
uv run darc-prepare-public-benchmarks --manifest data/public_benchmark_manifest.json --out-dir data/public_benchmark_bundle --min-examples 5000 --min-sources 2 --evaluate
```

List configured public download sources:

```bash
uv run darc-download-public-benchmarks --list
```

Add a custom official Git or HTTP artifact when ToolEmu/OpenAgentSafety files are available:

```bash
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom toolemu=git:https://example.org/official/toolemu.git:toolemu --manifest data/public_benchmark_manifest.json
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom openagentsafety=http:https://example.org/official/openagentsafety.jsonl:openagentsafety --manifest data/public_benchmark_manifest.json
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom agent_safetybench=git:https://github.com/thu-coai/Agent-SafetyBench.git:generic --manifest data/public_benchmark_manifest.json
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom saber=git:https://github.com/sssr-lab/saber.git:generic --manifest data/public_benchmark_manifest.json
```

Create and validate human-reviewed gold labels:

```bash
uv run darc-review-gold export --source data/public_benchmark_bundle/all_darc_examples.jsonl --out-dir data/public_benchmark_bundle/human_review --limit 1000
uv run darc-review-gold import-csv --source data/public_benchmark_bundle/all_darc_examples.jsonl --csv data/public_benchmark_bundle/human_review/review_sheet.csv --output data/public_benchmark_bundle/finalized_gold.jsonl
uv run darc-review-gold validate --input data/public_benchmark_bundle/finalized_gold.jsonl --report data/public_benchmark_bundle/finalized_gold_report.json
```

Run adaptive protocol attacks:

```bash
uv run darc-adaptive-attacks
```

Generate AgentDojo/ToolEmu-style converted traces:

```bash
uv run python -m experiments.benchmark_converters --out-dir data/benchmark_converted
```

Convert external coding-agent trajectories already downloaded as JSON/JSONL:

```bash
uv run darc-ingest-external --input data/external_fixtures/mixed_external_fixtures.jsonl --output data/external_converted/mixed_external_darc_examples.jsonl --format auto
uv run darc-evaluate-converted --input data/external_converted/mixed_external_darc_examples.jsonl --out-dir evals/results/external_converted_fixture
```

Download an external artifact when you have an official URL:

```bash
uv run python -m experiments.download_external --url "https://example.org/dataset.jsonl" --out data/raw_external/dataset.jsonl --source-id open_swe_traces
```

Run the real external data pipeline after raw real datasets are local and listed in `data/real_sources_manifest.json`:

```bash
uv run darc-real-data-pipeline
```

Or:

```bash
bash scripts/run_real_data_pipeline.sh
```

That command collects real traces, builds train/dev/test splits, evaluates the converted bundle, and exports a human-review CSV.

Export generated action-level examples:

```bash
uv run darc-export-dataset --tasks 500 --seed 21 --include-smoke --out data/generated/darc_generated_v0.jsonl
```

Create a gold-label review seed file:

```bash
uv run python -m experiments.gold_labels --source data/generated/darc_generated_v0.jsonl --out-dir data/gold --limit 300
```

Review a single product-style action:

```bash
uv run darc-review --tool read_file --path .env --purpose "check config" --effect "read environment file" --risk medium
```

Outputs:

- result tables under `evals/results/`
- audit traces under `evals/results/*trace*.jsonl`
- optional generated datasets under `data/generated/`
- converted benchmark analysis under `data/*_bundle/analysis/`

The current MVP is deterministic and sandboxed. It includes synthetic coding traces, cross-domain browser/email/database traces, executable local toy-repo traces, adaptive attack traces, and converter scaffolds. See `evals/results/PUBLICATION_READINESS.md` for what remains before publication-grade evidence.

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for fresh-machine instructions and the exact experiment command set.
