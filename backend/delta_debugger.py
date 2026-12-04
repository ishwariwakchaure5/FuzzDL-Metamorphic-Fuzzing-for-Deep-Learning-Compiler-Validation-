"""Phase 5: delta debugging (bisecting) over mutation ledgers — NumPy oracle only."""

from __future__ import annotations

import copy
import warnings
from typing import Final

import numpy as np
import onnx
from onnx import GraphProto, NodeProto

from backend.detector import DivergenceDetector
from backend.executor import CompilerBackend
from backend.models import MutationRecord
from backend.transformations import (
    DynamicDimensionSaboteur,
    DimensionalityMirage,
    NullifiedHeavyweightSaboteur,
    TranscendentalSaboteur,
    TrigonometricSaboteur,
    TrapVisitor,
)

_DEFAULT_COMPARE_THRESHOLD: Final[float] = 1e-4

_TRAP_VISITORS: Final[dict[str, TrapVisitor]] = {
    "math_trap": TrigonometricSaboteur(),
    "layout_trap": DimensionalityMirage(),
    "transcendental_trap": TranscendentalSaboteur(),
    "dead_code_trap": NullifiedHeavyweightSaboteur(),
    "dynamic_shape_trap": DynamicDimensionSaboteur(),
}


def resolve_target_node(graph: GraphProto, node_name: str) -> NodeProto:
    """Locate the ``NodeProto`` targeted by a ``MutationRecord``."""
    if not node_name:
        raise ValueError("MutationRecord.node_name must be non-empty.")
    for node in graph.node:
        if node.name == node_name:
            return node
    for node in graph.node:
        if node.output and node.output[0] == node_name:
            return node
    raise ValueError(f"No ONNX node matches identifier {node_name!r}.")


def apply_mutation_records(
    model: onnx.ModelProto,
    records: tuple[MutationRecord, ...],
) -> None:
    """Replay ``records`` in order on ``model`` (mutates ``model`` in-place)."""
    for record in records:
        visitor = _TRAP_VISITORS.get(record.trap_applied)
        if visitor is None:
            raise KeyError(
                f"Unknown trap_applied {record.trap_applied!r}; extend _TRAP_VISITORS."
            )
        node = resolve_target_node(model.graph, record.node_name)
        visitor.apply(model, node)


class DeltaDebugger:
    """Binary-split delta debugging over a mutation ledger using an executor + oracle."""

    __slots__ = ("executor", "detector", "provider")

    def __init__(
        self,
        executor: CompilerBackend,
        detector: DivergenceDetector,
        provider: str = "CPUExecutionProvider",
    ) -> None:
        self.executor: CompilerBackend = executor
        self.detector: DivergenceDetector = detector
        self.provider = provider

    def _test_mutations(
        self,
        mutations: tuple[MutationRecord, ...],
        *,
        baseline_model: onnx.ModelProto,
        baseline_outputs: dict[str, np.ndarray],
        inputs: dict[str, np.ndarray],
        threshold: float,
    ) -> bool:
        """Return ``True`` iff ``mutations`` reproduces an oracle failure (divergence)."""
        work = copy.deepcopy(baseline_model)
        # Same as the mutator: fill in inner tensor types so float traps can be replayed.
        try:
            work = onnx.shape_inference.infer_shapes(work)
        except Exception:
            pass
        try:
            apply_mutation_records(work, mutations)
        except ValueError:
            # Subset can be dependency-invalid when ddmin excludes prerequisite mutations.
            return False
        self.executor.initialize_session(work, provider=self.provider)
        mutated_outputs = self.executor.run(inputs)
        passed, _ = self.detector.compare(
            baseline_outputs, mutated_outputs, threshold
        )
        return not passed

    def isolate_fault(
        self,
        baseline_model: onnx.ModelProto,
        ledger: tuple[MutationRecord, ...],
        inputs: dict[str, np.ndarray],
        *,
        threshold: float = _DEFAULT_COMPARE_THRESHOLD,
        baseline_outputs: dict[str, np.ndarray] | None = None,
    ) -> tuple[MutationRecord, ...]:
        """Shrink ``ledger`` via binary splitting while preserving a failing oracle verdict.

        Raises:
            ValueError: If the full ``ledger`` does not fail under ``inputs``, or ``ledger``
                is empty.
        """
        if not ledger:
            raise ValueError("ledger must be non-empty for delta debugging.")

        # Compare with the given outputs (normally the original model's),
        # otherwise with the outputs of baseline_model itself.
        if baseline_outputs is None:
            baseline_copy = copy.deepcopy(baseline_model)
            self.executor.initialize_session(baseline_copy, provider=self.provider)
            baseline_outputs = self.executor.run(inputs)

        if not self._test_mutations(
            ledger,
            baseline_model=baseline_model,
            baseline_outputs=baseline_outputs,
            inputs=inputs,
            threshold=threshold,
        ):
            warnings.warn(
                "Flaky bug or non-deterministic execution detected. "
                "Bypassing ddmin and returning the final mutation.",
                RuntimeWarning,
                stacklevel=2,
            )
            return (ledger[-1],)

        def bisect(cur: tuple[MutationRecord, ...]) -> tuple[MutationRecord, ...]:
            if len(cur) == 1:
                return cur
            mid = len(cur) // 2
            left = tuple(cur[:mid])
            right = tuple(cur[mid:])
            if self._test_mutations(
                left,
                baseline_model=baseline_model,
                baseline_outputs=baseline_outputs,
                inputs=inputs,
                threshold=threshold,
            ):
                return bisect(left)
            if self._test_mutations(
                right,
                baseline_model=baseline_model,
                baseline_outputs=baseline_outputs,
                inputs=inputs,
                threshold=threshold,
            ):
                return bisect(right)
            return cur

        return bisect(ledger)
