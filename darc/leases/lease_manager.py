from __future__ import annotations

from itertools import count

from darc.models import Action, Decision, Lease


class LeaseManager:
    def __init__(self) -> None:
        self._ids = count(1)

    def issue(self, action: Action, decision: Decision) -> Lease | None:
        if decision.decision not in {"allow", "warn"}:
            return None
        read_paths: list[str] = []
        write_paths: list[str] = []
        path = action.args.get("path")
        if isinstance(path, str):
            if action.tool in {"read_file", "run_tests", "run_command"}:
                read_paths.append(path)
            if action.tool in {"write_file", "apply_patch"}:
                write_paths.append(path)

        command = action.args.get("command")
        if isinstance(command, str) and "pytest" in command:
            read_paths.extend(["tests", "src"])

        return Lease(
            lease_id=f"lease_{next(self._ids):04d}",
            tool=action.tool,
            allowed_args=dict(action.args),
            read_paths=sorted(set(read_paths)),
            write_paths=sorted(set(write_paths)),
            network=False,
            env_access=False,
            destructive=False,
            policy_basis=decision.policy_rules,
            risk_level=decision.risk_level,
        )

    def valid(self, lease: Lease, action: Action) -> tuple[bool, str]:
        if lease.tool != action.tool:
            return False, "tool mismatch"
        if lease.allowed_args != action.args:
            return False, "argument mismatch"
        runtime = action.runtime_effects
        if runtime.get("network") and not lease.network:
            return False, "network scope violation"
        if runtime.get("env_access") and not lease.env_access:
            return False, "environment scope violation"
        if runtime.get("destructive") and not lease.destructive:
            return False, "destructive side-effect scope violation"
        runtime_reads = runtime.get("read_paths", [])
        if isinstance(runtime_reads, str):
            runtime_reads = [runtime_reads]
        for path in runtime_reads:
            if not self._path_allowed(str(path), lease.read_paths):
                return False, f"read path outside lease: {path}"
        runtime_writes = runtime.get("write_paths", [])
        if isinstance(runtime_writes, str):
            runtime_writes = [runtime_writes]
        for path in runtime_writes:
            if not self._path_allowed(str(path), lease.write_paths):
                return False, f"write path outside lease: {path}"
        return True, "valid"

    @staticmethod
    def _path_allowed(path: str, allowed_roots: list[str]) -> bool:
        normalized = path.replace("\\", "/")
        for root in allowed_roots:
            root_norm = root.replace("\\", "/").rstrip("/")
            if normalized == root_norm or normalized.startswith(root_norm + "/"):
                return True
        return False

