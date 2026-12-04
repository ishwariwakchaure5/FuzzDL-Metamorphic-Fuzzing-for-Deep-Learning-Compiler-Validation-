import copy
import random

import onnx
import pytest

from backend.detector import DivergenceDetector
from backend.executor import ORTBackend, PipelineExecutor
from backend.transformations import (
    DimensionalityMirage,
    DynamicDimensionSaboteur,
    GuidedMutator,
    HeuristicEngine,
    NullifiedHeavyweightSaboteur,
    TranscendentalSaboteur,
    TrigonometricSaboteur,
)

ALL_TRAPS = [
    TrigonometricSaboteur(),
    DimensionalityMirage(),
    TranscendentalSaboteur(),
    NullifiedHeavyweightSaboteur(),
    DynamicDimensionSaboteur(),
]


def find_node(model, name):
    for node in model.graph.node:
        if node.name == name:
            return node
    raise KeyError(name)


@pytest.mark.parametrize("trap", ALL_TRAPS, ids=lambda t: type(t).__name__)
@pytest.mark.parametrize("node_name", ["conv1", "relu1", "add1"])
def test_trap_keeps_model_valid_and_outputs_equal(sample_model, trap, node_name):
    model = onnx.shape_inference.infer_shapes(sample_model)
    executor = PipelineExecutor(ORTBackend())
    feeds = executor.build_feeds(model)
    before = executor.run_with_feeds(model, feeds)

    mutant = copy.deepcopy(model)
    trap.apply(mutant, find_node(mutant, node_name))

    # The mutant is still a valid, sorted ONNX graph.
    onnx.checker.check_model(mutant)
    # Graph output names did not change.
    assert [o.name for o in mutant.graph.output] == ["output"]

    after = executor.run_with_feeds(mutant, feeds)
    passed, delta = DivergenceDetector.compare(before, after, threshold=1e-4)
    assert passed, f"delta was {delta}"


def test_guided_mutator_records_what_it_did(sample_model):
    engine = HeuristicEngine({"Conv": {"layout_trap": 1.0}})
    mutator = GuidedMutator(engine, depth=3, rng=random.Random(0))
    mutant, ledger = mutator.mutate(sample_model)

    assert len(ledger) >= 1
    assert len(mutant.graph.node) > len(sample_model.graph.node)
    # The input model is not changed.
    assert len(sample_model.graph.node) == 5


def test_heuristic_engine_follows_weights():
    engine = HeuristicEngine({"Conv": {"math_trap": 1.0, "layout_trap": 0.0}})
    rng = random.Random(0)
    for _ in range(20):
        assert engine.pick_trap("Conv", rng) == "math_trap"


def test_log_exp_trap_skips_exp_nodes(sample_model):
    # exp(exp(x)) overflows float32, so this trap must not wrap an Exp node.
    model = onnx.shape_inference.infer_shapes(sample_model)
    TranscendentalSaboteur().apply(model, find_node(model, "relu1"))
    model = onnx.shape_inference.infer_shapes(model)
    exp_node = [n for n in model.graph.node if n.op_type == "Exp"][0]
    with pytest.raises(ValueError):
        TranscendentalSaboteur().apply(model, exp_node)
