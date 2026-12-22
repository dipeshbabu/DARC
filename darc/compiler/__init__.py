"""Automatic compilation of task state into bounded capability leases."""

from .compiler import (
    CompileError,
    LeaseCompiler,
    ModelLeaseCompiler,
    RuleBasedLeaseCompiler,
)
from .metrics import compiler_metrics
from .schema import (
    AuthorityEnvelope,
    CompilerDecision,
    TrajectoryContext,
    compiler_output_schema,
)

__all__ = [
    "AuthorityEnvelope",
    "CompileError",
    "CompilerDecision",
    "LeaseCompiler",
    "ModelLeaseCompiler",
    "RuleBasedLeaseCompiler",
    "TrajectoryContext",
    "compiler_metrics",
    "compiler_output_schema",
]
