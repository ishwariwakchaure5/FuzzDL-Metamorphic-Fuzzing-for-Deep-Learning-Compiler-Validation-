"""Core immutable pipeline records for FuzzDL v2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MutationRecord:
    """Single mutation applied during an iteration."""

    node_name: str
    target_op_type: str
    trap_applied: str

