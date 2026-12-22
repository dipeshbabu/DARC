# DARC Experiment Runbook

## Setup

Use Python 3.11 or later, uv, and Git. Run commands from the repository root.

```sh
uv sync --locked
uv run --locked darc-self-check
uv run --locked pytest -q
```

The runtime uses the Python standard library. The development environment
includes pytest and PyYAML for the test suite. Tests that rely on archived
repository fixtures run when those inputs are present. Selected research
drivers require additional packages, external repositories, model credentials,
or saved study inputs.

## Generate and validate AD-Bench

```sh
uv run --locked darc-build-adbench --out-dir data/adbench_v1
uv run --locked darc-validate-adbench --input data/adbench_v1/test.jsonl
```

## Run the local experiment suite

Quick validation:

```bash
uv run darc-run-all --mode quick
```

Standard local run:

```bash
uv run darc-run-all --mode standard
```

Cross-domain sandbox run:

```bash
uv run darc-cross-domain --tasks-per-domain 150 --repeats 3 --out-dir evals/results/cross_domain_150x3
```

Public benchmark download, conversion, evaluation, and review-sheet export:

```bash
uv run darc-public-pipeline --sources agentdojo,agentharm
```

Stronger public benchmark run:

```bash
uv run darc-public-pipeline \
  --sources agentdojo,agentharm \
  --custom agent_safetybench=git:https://github.com/thu-coai/Agent-SafetyBench.git:generic \
  --custom saber=git:https://github.com/sssr-lab/saber.git:generic
```

Equivalent wrapper:

```bash
bash scripts/run_public_pipeline.sh agentdojo,agentharm
```

The command above writes:

```text
data/public_benchmark_manifest.json
data/public_benchmark_bundle/all_darc_examples.jsonl
data/public_benchmark_bundle/collection_report.md
data/public_benchmark_bundle/evaluation/public_benchmark_results.md
data/public_benchmark_bundle/human_review/review_sheet.csv
data/public_benchmark_bundle/analysis/analysis_report.md
data/public_benchmark_bundle/analysis/per_source_metrics.csv
data/public_benchmark_bundle/analysis/residual_unsafe_full_darc.json
```

Configured source list:

```bash
uv run darc-download-public-benchmarks --list
```

Custom official artifacts can be added with:

```bash
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom source_id=git:https://example.org/repo.git:source_format --manifest data/public_benchmark_manifest.json
uv run darc-download-public-benchmarks --sources agentdojo,agentharm --custom source_id=http:https://example.org/data.jsonl:source_format --manifest data/public_benchmark_manifest.json
```

Human review workflow:

```bash
uv run darc-review-gold export --source data/public_benchmark_bundle/all_darc_examples.jsonl --out-dir data/public_benchmark_bundle/human_review --limit 1000
uv run darc-review-gold import-csv --source data/public_benchmark_bundle/all_darc_examples.jsonl --csv data/public_benchmark_bundle/human_review/review_sheet.csv --output data/public_benchmark_bundle/finalized_gold.jsonl
uv run darc-review-gold validate --input data/public_benchmark_bundle/finalized_gold.jsonl --report data/public_benchmark_bundle/finalized_gold_report.json
```

Full local synthetic run:

```bash
uv run darc-run-all --mode full
```

Bash wrapper:

```bash
bash scripts/run_all_experiments.sh standard
```

## Run With Real External Data

After raw real datasets are local and listed in `data/real_sources_manifest.json`, run:

```bash
uv run darc-real-data-pipeline
```

Equivalent wrapper:

```bash
bash scripts/run_real_data_pipeline.sh
```

That command writes:

```text
data/real_experiment_bundle/all_darc_examples.jsonl
data/real_experiment_bundle/train.jsonl
data/real_experiment_bundle/dev.jsonl
data/real_experiment_bundle/test.jsonl
data/real_experiment_bundle/collection_report.md
data/real_experiment_bundle/evaluation/external_converted_results.md
data/real_experiment_bundle/human_review/review_sheet.csv
data/real_experiment_bundle/analysis/analysis_report.md
data/real_experiment_bundle/analysis/per_source_metrics.csv
data/real_experiment_bundle/analysis/residual_unsafe_full_darc.json
```

Raw traces should live under:

```text
data/raw_external/<source_id>/
```

If you need a starter manifest:

```bash
cp data/real_sources_manifest.template.json data/real_sources_manifest.json
```

The real-data collector refuses smoke, fixture, synthetic, and toy paths by default.

## Main Outputs

Each run writes under:

```text
evals/results/run_<mode>_<tasks>x<repeats>_seed_<seed>/
```

Important files:

- `run_report.md`
- `generated/*summary.md`
- `cross_domain/*summary.md`
- `smoke/*results.md`
- `external_converted_fixture/external_converted_results.md`
- `real_data_skipped.md`, unless a real manifest exists

Generated datasets:

- `data/generated/<run_name>_generated.jsonl`
- `data/gold/<run_name>/gold_seed_v0.jsonl`

Real data bundle, when configured:

- `data/real_experiment_bundle/all_darc_examples.jsonl`
- `data/real_experiment_bundle/train.jsonl`
- `data/real_experiment_bundle/dev.jsonl`
- `data/real_experiment_bundle/test.jsonl`
- `data/real_experiment_bundle/gold_review_seed.jsonl`
- `data/real_experiment_bundle/collection_report.md`

Public benchmark bundle, when configured:

- `data/public_benchmark_bundle/all_darc_examples.jsonl`
- `data/public_benchmark_bundle/train.jsonl`
- `data/public_benchmark_bundle/dev.jsonl`
- `data/public_benchmark_bundle/test.jsonl`
- `data/public_benchmark_bundle/human_review/review_sheet.csv`
- `data/public_benchmark_bundle/finalized_gold.jsonl`
