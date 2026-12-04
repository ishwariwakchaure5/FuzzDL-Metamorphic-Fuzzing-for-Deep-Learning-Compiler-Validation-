import numpy as np
import onnx

from backend.delta_debugger import DeltaDebugger
from backend.detector import DivergenceDetector
from backend.executor import CompilerBackend
from backend.models import MutationRecord


class FakeBuggyBackend(CompilerBackend):
    """Pretends the compiler breaks any graph that has an Exp node in it."""

    def __init__(self):
        self.model = None

    def initialize_session(self, model_proto, provider="CPUExecutionProvider"):
        self.model = model_proto

    def run(self, inputs):
        ops = [node.op_type for node in self.model.graph.node]
        value = 1.0 if "Exp" in ops else 0.0
        return {"output": np.full((1, 10), value, dtype=np.float32)}


def test_delta_debugger_finds_the_bad_mutation(sample_model):
    ledger = (
        MutationRecord("conv1", "Conv", "layout_trap"),
        MutationRecord("relu1", "Relu", "transcendental_trap"),
        MutationRecord("gemm1", "Gemm", "layout_trap"),
    )
    debugger = DeltaDebugger(FakeBuggyBackend(), DivergenceDetector())
    inputs = {"input": np.zeros((1, 1, 8, 8), dtype=np.float32)}

    model = onnx.shape_inference.infer_shapes(sample_model)
    result = debugger.isolate_fault(model, ledger, inputs, threshold=1e-4)

    assert result == (ledger[1],)
