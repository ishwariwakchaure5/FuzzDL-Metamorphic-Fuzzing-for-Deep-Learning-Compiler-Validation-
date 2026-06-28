"""Phase 2: guided omni-mutation via a weighted heuristic engine and trap visitors."""

from __future__ import annotations

import copy
import random
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Final

import onnx
from onnx import TensorProto, helper

from models import MutationRecord

_DEFAULT_TRAP_KEYS: Final[frozenset[str]] = frozenset({"math_trap", "layout_trap"})
_FLOAT_ELEM_TYPES: Final[frozenset[int]] = frozenset(
    {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
        TensorProto.DOUBLE,
    }
)


def _rewire_consumers(
    graph: onnx.GraphProto,
    orig: str,
    replacement: str,
    trap_node_names: frozenset[str],
) -> None:
    """Point every consumer of ``orig`` to ``replacement``, except trap subgraph nodes."""
    for node in graph.node:
        if node.name in trap_node_names:
            continue
        for i in range(len(node.input)):
            if node.input[i] == orig:
                node.input[i] = replacement
    for out in graph.output:
        if out.name == orig:
            out.name = replacement


def _collect_declared_tensor_types(graph: onnx.GraphProto) -> dict[str, int]:
    """Map tensor names to declared elem types from value_info/input/output."""
    type_map: dict[str, int] = {}
    declared_infos = list(graph.value_info) + list(graph.input) + list(graph.output)
    for info in declared_infos:
        value_kind = info.type.WhichOneof("value")
        if value_kind != "tensor_type":
            continue
        elem_type = int(info.type.tensor_type.elem_type)
        if elem_type <= 0:
            continue
        type_map[info.name] = elem_type
    return type_map


def _is_declared_float_tensor(graph: onnx.GraphProto, tensor_name: str) -> bool:
    """Return True only when ``tensor_name`` is explicitly declared as float."""
    if not tensor_name:
        return False
    type_map = _collect_declared_tensor_types(graph)
    elem_type = type_map.get(tensor_name)
    if elem_type is None:
        return False
    return elem_type in _FLOAT_ELEM_TYPES


class HeuristicEngine:
    """Maps ONNX ``op_type`` strings to weighted trap labels (probabilities)."""

    __slots__ = ("weights",)

    def __init__(self, weights: Mapping[str, Mapping[str, float]]) -> None:
        self.weights: dict[str, dict[str, float]] = {
            op: dict(trap_probs) for op, trap_probs in weights.items()
        }

    def _uniform_fallback(self) -> dict[str, float]:
        keys: set[str] = set()
        for table in self.weights.values():
            keys.update(table.keys())
        if not keys:
            keys = set(_DEFAULT_TRAP_KEYS)
        u = 1.0 / len(keys)
        return {k: u for k in keys}

    def pick_trap(self, op_type: str, rng: random.Random) -> str:
        """Sample a trap label for ``op_type`` using normalized non-negative weights."""
        table = self.weights.get(op_type) or self._uniform_fallback()
        labels = list(table.keys())
        raw = [max(0.0, float(table[label])) for label in labels]
        total = sum(raw)
        if total <= 0:
            return rng.choice(labels)
        norm = [w / total for w in raw]
        return rng.choices(labels, weights=norm, k=1)[0]


class TrapVisitor(ABC):
    """Visitor that mutates ``model`` in-place around a single ``node``."""

    __slots__ = ()

    @abstractmethod
    def apply(self, model: onnx.ModelProto, node: onnx.NodeProto) -> None:
        """Inject a metamorphic trap anchored on ``node``."""


class TrigonometricSaboteur(TrapVisitor):
    r"""Injects $\sin^2(x)+\cos^2(x)-1$ (element-wise, algebraically zero) then adds it to the tape."""

    __slots__ = ()

    def apply(self, model: onnx.ModelProto, node: onnx.NodeProto) -> None:
        if not node.output:
            raise ValueError("TrigonometricSaboteur requires at least one output.")
        orig = node.output[0]
        if not orig:
            raise ValueError("Primary output name is empty.")
        if not _is_declared_float_tensor(model.graph, orig):
            raise ValueError(
                "TrigonometricSaboteur requires a declared float tensor output."
            )

        prefix = f"fuzz_trig_{uuid.uuid4().hex[:8]}"
        two_out = f"{prefix}_two"
        one_out = f"{prefix}_one"
        sin_o = f"{prefix}_sin"
        cos_o = f"{prefix}_cos"
        sin2_o = f"{prefix}_sin2"
        cos2_o = f"{prefix}_cos2"
        sum_o = f"{prefix}_sum_sq"
        trap_o = f"{prefix}_trap"
        wrapped = f"{prefix}_wrapped"

        new_nodes: list[onnx.NodeProto] = [
            helper.make_node(
                "Constant",
                [],
                [two_out],
                name=f"{prefix}_n_const2",
                value=helper.make_tensor(
                    f"{prefix}_init2", TensorProto.FLOAT, [1], [2.0]
                ),
            ),
            helper.make_node(
                "Constant",
                [],
                [one_out],
                name=f"{prefix}_n_const1",
                value=helper.make_tensor(
                    f"{prefix}_init1", TensorProto.FLOAT, [1], [1.0]
                ),
            ),
            helper.make_node("Sin", [orig], [sin_o], name=f"{prefix}_n_sin"),
            helper.make_node("Cos", [orig], [cos_o], name=f"{prefix}_n_cos"),
            helper.make_node(
                "Pow", [sin_o, two_out], [sin2_o], name=f"{prefix}_n_pow_sin"
            ),
            helper.make_node(
                "Pow", [cos_o, two_out], [cos2_o], name=f"{prefix}_n_pow_cos"
            ),
            helper.make_node(
                "Add", [sin2_o, cos2_o], [sum_o], name=f"{prefix}_n_add_sq"
            ),
            helper.make_node(
                "Sub", [sum_o, one_out], [trap_o], name=f"{prefix}_n_sub_one"
            ),
            helper.make_node(
                "Add", [orig, trap_o], [wrapped], name=f"{prefix}_n_wrap_add"
            ),
        ]
        trap_names = frozenset(n.name for n in new_nodes)
        graph = model.graph
        graph.node.extend(new_nodes)
        _rewire_consumers(graph, orig, wrapped, trap_names)


class DimensionalityMirage(TrapVisitor):
    """Flatten with ``Reshape(..., [-1])``, ``Identity``, then restore via ``Shape`` + ``Reshape``."""

    __slots__ = ()

    def apply(self, model: onnx.ModelProto, node: onnx.NodeProto) -> None:
        if not node.output:
            raise ValueError("DimensionalityMirage requires at least one output.")
        orig = node.output[0]
        if not orig:
            raise ValueError("Primary output name is empty.")

        prefix = f"fuzz_layout_{uuid.uuid4().hex[:8]}"
        neg1 = f"{prefix}_neg1"
        shape_o = f"{prefix}_shape"
        flat_o = f"{prefix}_flat"
        id_o = f"{prefix}_id"
        restored = f"{prefix}_restored"

        new_nodes: list[onnx.NodeProto] = [
            helper.make_node(
                "Constant",
                [],
                [neg1],
                name=f"{prefix}_n_const_neg1",
                value=helper.make_tensor(
                    f"{prefix}_init_neg1", TensorProto.INT64, [1], [-1]
                ),
            ),
            helper.make_node("Shape", [orig], [shape_o], name=f"{prefix}_n_shape"),
            helper.make_node(
                "Reshape", [orig, neg1], [flat_o], name=f"{prefix}_n_flatten"
            ),
            helper.make_node(
                "Identity", [flat_o], [id_o], name=f"{prefix}_n_identity"
            ),
            helper.make_node(
                "Reshape",
                [id_o, shape_o],
                [restored],
                name=f"{prefix}_n_restore",
            ),
        ]
        trap_names = frozenset(n.name for n in new_nodes)
        graph = model.graph
        graph.node.extend(new_nodes)
        _rewire_consumers(graph, orig, restored, trap_names)


class TranscendentalSaboteur(TrapVisitor):
    r"""Injects $\log(\exp(x))$ and rewires consumers to the result."""

    __slots__ = ()

    def apply(self, model: onnx.ModelProto, node: onnx.NodeProto) -> None:
        if not node.output:
            raise ValueError("TranscendentalSaboteur requires at least one output.")
        orig = node.output[0]
        if not orig:
            raise ValueError("Primary output name is empty.")
        if not _is_declared_float_tensor(model.graph, orig):
            raise ValueError(
                "TranscendentalSaboteur requires a declared float tensor output."
            )

        prefix = f"fuzz_trans_{uuid.uuid4().hex[:8]}"
        exp_o = f"{prefix}_exp"
        wrapped = f"{prefix}_wrapped"

        new_nodes: list[onnx.NodeProto] = [
            helper.make_node("Exp", [orig], [exp_o], name=f"{prefix}_n_exp"),
            helper.make_node("Log", [exp_o], [wrapped], name=f"{prefix}_n_log"),
        ]
        trap_names = frozenset(n.name for n in new_nodes)
        graph = model.graph
        graph.node.extend(new_nodes)
        _rewire_consumers(graph, orig, wrapped, trap_names)


class NullifiedHeavyweightSaboteur(TrapVisitor):
    r"""Injects $x + (0 \cdot \cos(\sin(\sin(\sin(x)))))$ and rewires consumers."""

    __slots__ = ()

    def apply(self, model: onnx.ModelProto, node: onnx.NodeProto) -> None:
        if not node.output:
            raise ValueError("NullifiedHeavyweightSaboteur requires at least one output.")
        orig = node.output[0]
        if not orig:
            raise ValueError("Primary output name is empty.")
        if not _is_declared_float_tensor(model.graph, orig):
            raise ValueError(
                "NullifiedHeavyweightSaboteur requires a declared float tensor output."
            )

        prefix = f"fuzz_dead_{uuid.uuid4().hex[:8]}"
        sin1_o = f"{prefix}_sin1"
        sin2_o = f"{prefix}_sin2"
        sin3_o = f"{prefix}_sin3"
        cos_o = f"{prefix}_cos"
        zero_o = f"{prefix}_zero"
        zeroed_o = f"{prefix}_zeroed"
        wrapped = f"{prefix}_wrapped"

        new_nodes: list[onnx.NodeProto] = [
            helper.make_node("Sin", [orig], [sin1_o], name=f"{prefix}_n_sin1"),
            helper.make_node("Sin", [sin1_o], [sin2_o], name=f"{prefix}_n_sin2"),
            helper.make_node("Sin", [sin2_o], [sin3_o], name=f"{prefix}_n_sin3"),
            helper.make_node("Cos", [sin3_o], [cos_o], name=f"{prefix}_n_cos"),
            helper.make_node(
                "Constant",
                [],
                [zero_o],
                name=f"{prefix}_n_const0",
                value=helper.make_tensor(
                    f"{prefix}_init0", TensorProto.FLOAT, [1], [0.0]
                ),
            ),
            helper.make_node("Mul", [cos_o, zero_o], [zeroed_o], name=f"{prefix}_n_mul0"),
            helper.make_node(
                "Add", [orig, zeroed_o], [wrapped], name=f"{prefix}_n_wrap_add"
            ),
        ]
        trap_names = frozenset(n.name for n in new_nodes)
        graph = model.graph
        graph.node.extend(new_nodes)
        _rewire_consumers(graph, orig, wrapped, trap_names)


class DynamicDimensionSaboteur(TrapVisitor):
    """Injects a dynamic-shape-derived zero term and rewires consumers."""

    __slots__ = ()

    def apply(self, model: onnx.ModelProto, node: onnx.NodeProto) -> None:
        if not node.output:
            raise ValueError("DynamicDimensionSaboteur requires at least one output.")
        orig = node.output[0]
        if not orig:
            raise ValueError("Primary output name is empty.")
        if not _is_declared_float_tensor(model.graph, orig):
            raise ValueError(
                "DynamicDimensionSaboteur requires a declared float tensor output."
            )

        prefix = f"fuzz_dyn_{uuid.uuid4().hex[:8]}"
        one_i64_o = f"{prefix}_one_i64"
        nz_o = f"{prefix}_nonzero"
        size_o = f"{prefix}_size"
        size_f_o = f"{prefix}_size_f"
        one_f_o = f"{prefix}_one_f"
        dyn_zero_o = f"{prefix}_dyn_zero"
        wrapped = f"{prefix}_wrapped"

        new_nodes: list[onnx.NodeProto] = [
            helper.make_node(
                "Constant",
                [],
                [one_i64_o],
                name=f"{prefix}_n_const_i64_1",
                value=helper.make_tensor(
                    f"{prefix}_init_i64_1", TensorProto.INT64, [1], [1]
                ),
            ),
            helper.make_node("NonZero", [one_i64_o], [nz_o], name=f"{prefix}_n_nonzero"),
            helper.make_node("Size", [nz_o], [size_o], name=f"{prefix}_n_size"),
            helper.make_node(
                "Cast",
                [size_o],
                [size_f_o],
                name=f"{prefix}_n_cast_float",
                to=TensorProto.FLOAT,
            ),
            helper.make_node(
                "Constant",
                [],
                [one_f_o],
                name=f"{prefix}_n_const_f_1",
                value=helper.make_tensor(
                    f"{prefix}_init_f_1", TensorProto.FLOAT, [1], [1.0]
                ),
            ),
            helper.make_node(
                "Sub", [size_f_o, one_f_o], [dyn_zero_o], name=f"{prefix}_n_sub_zero"
            ),
            helper.make_node(
                "Add", [orig, dyn_zero_o], [wrapped], name=f"{prefix}_n_wrap_add"
            ),
        ]
        trap_names = frozenset(n.name for n in new_nodes)
        graph = model.graph
        graph.node.extend(new_nodes)
        _rewire_consumers(graph, orig, wrapped, trap_names)


class GuidedMutator:
    """Runs weighted random trap injections for a fixed number of steps."""

    __slots__ = ("_depth", "_engine", "_rng", "_visitors")

    def __init__(
        self,
        engine: HeuristicEngine,
        depth: int,
        rng: random.Random | None = None,
    ) -> None:
        if depth < 0:
            raise ValueError("depth must be non-negative")
        self._engine = engine
        self._depth = depth
        self._rng = rng if rng is not None else random.Random()
        self._visitors: dict[str, TrapVisitor] = {
            "math_trap": TrigonometricSaboteur(),
            "layout_trap": DimensionalityMirage(),
            "transcendental_trap": TranscendentalSaboteur(),
            "dead_code_trap": NullifiedHeavyweightSaboteur(),
            "dynamic_shape_trap": DynamicDimensionSaboteur(),
        }

    def mutate(
        self, model: onnx.ModelProto
    ) -> tuple[onnx.ModelProto, list[MutationRecord]]:
        """Return a deep-copied, mutated model and the mutation ledger."""
        work = copy.deepcopy(model)
        ledger: list[MutationRecord] = []

        for _ in range(self._depth):
            nodes = list(work.graph.node)
            if not nodes:
                break
            target = self._rng.choice(nodes)
            trap_key = self._engine.pick_trap(target.op_type, self._rng)
            visitor = self._visitors.get(trap_key)
            if visitor is None:
                continue
            try:
                visitor.apply(work, target)
            except ValueError:
                continue

            node_id = target.name if target.name else target.output[0]
            ledger.append(
                MutationRecord(
                    node_name=node_id,
                    target_op_type=target.op_type,
                    trap_applied=trap_key,
                )
            )

        return work, ledger
