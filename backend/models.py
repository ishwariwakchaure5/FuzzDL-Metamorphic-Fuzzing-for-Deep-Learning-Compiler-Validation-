"""Core immutable pipeline records for FuzzDL v2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MutationRecord:
    """Single mutation applied during an iteration."""

    node_name: str
    target_op_type: str
    trap_applied: str


@dataclass(frozen=True, slots=True)
class IterationResult:
    """Outcome and bookkeeping for one fuzzing iteration."""

    iteration_num: int
    passed: bool
    delta: float
    time_taken: float
    ledger: list[MutationRecord]
