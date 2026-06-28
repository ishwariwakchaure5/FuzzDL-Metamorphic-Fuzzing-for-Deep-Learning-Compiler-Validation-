"""Phase 4: strict numerical oracle over NumPy outputs only."""

from __future__ import annotations


import numpy as np


def _compare_output_maps(
    baseline_outputs: dict[str, np.ndarray],
    mutated_outputs: dict[str, np.ndarray],
    threshold: float,
) -> tuple[bool, float]:
    base_keys = set(baseline_outputs)
    mut_keys = set(mutated_outputs)
    if base_keys != mut_keys:
        raise ValueError(
            "Output key sets differ: "
            f"only_in_baseline={sorted(base_keys - mut_keys)!r}, "
            f"only_in_mutated={sorted(mut_keys - base_keys)!r}"
        )

    deltas: list[float] = []
    for key in baseline_outputs:
        base = baseline_outputs[key]
        mut = mutated_outputs[key]
        if base.shape != mut.shape:
            raise ValueError(
                f"Shape mismatch for output {key!r}: {base.shape} vs {mut.shape}"
            )

        orig64 = np.asarray(base, dtype=np.float64)
        mut64 = np.asarray(mut, dtype=np.float64)
        diff = np.abs(orig64 - mut64)
        deltas.append(float(np.max(diff)) if diff.size else 0.0)

    max_delta = (
        float(np.max(np.asarray(deltas, dtype=np.float64))) if deltas else 0.0
    )

    if np.isnan(max_delta) or np.isinf(max_delta):
        return False, max_delta
    if max_delta > threshold:
        return False, max_delta
    return True, max_delta


class DivergenceDetector:
    """NumPy-only strict oracle: max absolute element-wise error across outputs."""

    __slots__ = ()

    @staticmethod
    def compare(
        baseline_outputs: dict[str, np.ndarray],
        mutated_outputs: dict[str, np.ndarray],
        threshold: float = 1e-4,
    ) -> tuple[bool, float]:
        """Return ``(passed, max_delta)`` over all outputs.

        ``max_delta`` is the largest per-output
        ``max(abs(baseline - mutated))`` in ``float64``, then maximized across keys.

        Raises:
            ValueError: If output names differ or tensor shapes differ for a key.
        """
        return _compare_output_maps(baseline_outputs, mutated_outputs, threshold)
