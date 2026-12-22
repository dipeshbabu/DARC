# DARC

DARC (Dynamic Authority Revocation and Capability Leases) checks agent tool
calls against leases issued by a trusted workflow controller. A lease binds a
call to a subject, tool, resource, and workflow phase, with an expiry, a use
limit, and revocation checks.

## Quick start

Use Python 3.11 or later and uv.

```sh
uv sync
uv run --with pytest pytest -q
uv run darc-build-adbench --out-dir data/adbench_v1
```

Archive-backed tests run when their fixtures are available. The last command
generates local AD-Bench tasks for evaluating authorization across workflow phases.
