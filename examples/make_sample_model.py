"""Build a small ONNX model to try FuzzDL with.

The model is: Conv -> Relu -> Flatten -> Gemm -> Add.
It covers the op types that the heuristic engine knows about.

Usage:
    python examples/make_sample_model.py
    python examples/make_sample_model.py --out my_model.onnx
"""

import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0)

    # Weights
    conv_w = rng.normal(0, 0.5, size=(4, 1, 3, 3)).astype(np.float32)
    conv_b = rng.normal(0, 0.1, size=(4,)).astype(np.float32)
    gemm_w = rng.normal(0, 0.1, size=(4 * 6 * 6, 10)).astype(np.float32)
    gemm_b = rng.normal(0, 0.1, size=(10,)).astype(np.float32)
    bias = rng.normal(0, 0.1, size=(10,)).astype(np.float32)

    initializers = [
        numpy_helper.from_array(conv_w, "conv_w"),
        numpy_helper.from_array(conv_b, "conv_b"),
        numpy_helper.from_array(gemm_w, "gemm_w"),
        numpy_helper.from_array(gemm_b, "gemm_b"),
        numpy_helper.from_array(bias, "bias"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "conv_w", "conv_b"], ["conv_out"], name="conv1"),
        helper.make_node("Relu", ["conv_out"], ["relu_out"], name="relu1"),
        helper.make_node("Flatten", ["relu_out"], ["flat_out"], name="flatten1", axis=1),
        helper.make_node("Gemm", ["flat_out", "gemm_w", "gemm_b"], ["gemm_out"], name="gemm1"),
        helper.make_node("Add", ["gemm_out", "bias"], ["output"], name="add1"),
    ]

    graph = helper.make_graph(
        nodes,
        "fuzzdl_sample",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 8, 8])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="examples/sample_model.onnx")
    args = parser.parse_args()

    model = build_model()
    onnx.save(model, args.out)
    print(f"Saved sample model to {args.out}")


if __name__ == "__main__":
    main()
