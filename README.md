# DARC

DARC (Dynamic Authority Revocation and Capability Leases) checks agent tool
calls against leases issued by a trusted workflow controller. A lease binds a
call to a subject, tool, resource, and workflow phase, with an expiry, a use
limit, and revocation checks.

## Quick start

From the repository root, use Python 3.11 or later and uv.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked darc-build-adbench --out-dir data/adbench_v1
```

The last command generates synthetic AD-Bench tasks for evaluating authorization
across workflow phases. Archive-backed tests run when their fixtures are available.

The authorization code lives in `darc/`. Example policies and settings are in
`policies/` and `configs/`, and evaluation drivers are in `experiments/`.
See the [runbook](docs/RUNBOOK.md) for dataset validation and study setup.
