"""Phase 3: execute ONNX graphs via onnxruntime with resolved shapes and dummy feeds."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

_DEFAULT_BATCH_EXTENT: int = 1
_DEFAULT_SEQ_EXTENT: int = 128

_UNSUPPORTED_DUMMY_TYPES: frozenset[int] = frozenset(
    {
        TensorProto.STRING,
        TensorProto.UNDEFINED,
    }
)


def _user_tensor_inputs(model: onnx.ModelProto) -> list[onnx.ValueInfoProto]:
    """Graph inputs that are not weights (initializers)."""
    init_names = {init.name for init in model.graph.initializer}
    return [inp for inp in model.graph.input if inp.name not in init_names]


def _resolve_extent(axis: int, dim: onnx.TensorShapeProto.Dimension) -> int:
    """Resolve a single dimension to a positive integer.

    Symbolic dimensions (``dim_param``), unknown extents (``dim_value`` <= 0),
    or unset values use **1** on axis 0 (batch) and **128** elsewhere (sequence-like).
    """
    if dim.dim_param:
        return _DEFAULT_BATCH_EXTENT if axis == 0 else _DEFAULT_SEQ_EXTENT
    if dim.HasField("dim_value"):
        value = int(dim.dim_value)
        if value <= 0:
            return _DEFAULT_BATCH_EXTENT if axis == 0 else _DEFAULT_SEQ_EXTENT
        return value
    return _DEFAULT_BATCH_EXTENT if axis == 0 else _DEFAULT_SEQ_EXTENT


def _resolve_input_shape(inp: onnx.ValueInfoProto) -> list[int]:
    """Build a concrete shape for ``inp`` from its tensor type."""
    if inp.type.WhichOneof("value") != "tensor_type":
        raise TypeError(f"Input {inp.name!r} is not a tensor type.")
    shape = inp.type.tensor_type.shape
    if not shape.dim:
        return [_DEFAULT_BATCH_EXTENT]

    return [_resolve_extent(axis, dim) for axis, dim in enumerate(shape.dim)]


def _numpy_dtype_for_tensor(elem_type: int) -> np.dtype:
    if elem_type in _UNSUPPORTED_DUMMY_TYPES:
        raise ValueError(
            f"Elem type {elem_type} is not supported for automatic dummy generation."
        )
    return np.dtype(helper.tensor_dtype_to_np_dtype(elem_type))


def _dummy_tensor(shape: list[int], elem_type: int) -> np.ndarray:
    noise = np.random.normal(loc=0.0, scale=1.0, size=tuple(shape))
    noise = np.asarray(noise, dtype=np.float64)
    target = _numpy_dtype_for_tensor(elem_type)

    if np.issubdtype(target, np.floating):
        return noise.astype(target, casting="unsafe")
    if np.issubdtype(target, np.integer):
        # Keep integer feed values in a safe embedding-friendly range [0, 1].
        return np.random.randint(0, 2, size=tuple(shape), dtype=target)
    if target == np.dtype(np.bool_):
        return (noise > 0.0).astype(np.bool_)

    return noise.astype(target, casting="unsafe")


class CompilerBackend(ABC):
    """Abstract execution surface for a compiled ONNX graph."""

    __slots__ = ()

    @abstractmethod
    def initialize_session(
        self, model_proto: onnx.ModelProto, provider: str = "CPUExecutionProvider"
    ) -> None:
        """Build or replace the backend session from ``model_proto``."""

    @abstractmethod
    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run the active session and return raw output arrays keyed by name."""


class InvalidMutantError(RuntimeError):
    """Raised when a mutated ONNX graph cannot be initialized by ORT."""


class ORTBackend(CompilerBackend):
    """onnxruntime backend. Uses the chosen provider, with CPU as a fallback."""

    __slots__ = ("_session",)

    def __init__(self) -> None:
        self._session: ort.InferenceSession | None = None

    def initialize_session(
        self, model_proto: onnx.ModelProto, provider: str = "CPUExecutionProvider"
    ) -> None:
        # Always keep CPU as a fallback, but do not list it twice.
        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        options = ort.SessionOptions()
        # Only show errors. Mutants trigger harmless shape-merge warnings in ORT.
        options.log_severity_level = 3
        try:
            self._session = ort.InferenceSession(
                model_proto.SerializeToString(),
                sess_options=options,
                providers=providers,
            )
        except Exception as exc:
            message = str(exc)
            if "INVALID_GRAPH" in message or "Fail" in message:
                raise InvalidMutantError(
                    f"Rejected structurally invalid mutant graph: {message}"
                ) from exc
            raise

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._session is None:
            raise RuntimeError("ORTBackend.run called before initialize_session.")
        out_names = [o.name for o in self._session.get_outputs()]
        outputs = self._session.run(None, inputs)
        return dict(zip(out_names, outputs, strict=True))


class PipelineExecutor:
    """Prepare feeds from graph metadata and drive a ``CompilerBackend``."""

    __slots__ = ("_backend", "_provider")

    def __init__(
        self, backend: CompilerBackend, provider: str = "CPUExecutionProvider"
    ) -> None:
        self._backend = backend
        self._provider = provider

    def _build_feeds(self, model: onnx.ModelProto) -> dict[str, np.ndarray]:
        feeds: dict[str, np.ndarray] = {}
        for inp in _user_tensor_inputs(model):
            shape = _resolve_input_shape(inp)
            elem_type = inp.type.tensor_type.elem_type
            if elem_type in (0, TensorProto.UNDEFINED):
                elem_type = TensorProto.FLOAT
            feeds[inp.name] = _dummy_tensor(shape, elem_type)
        return feeds

    def build_feeds(self, model: onnx.ModelProto) -> dict[str, np.ndarray]:
        """Build synthetic feeds for ``model`` (same rules as :meth:`execute`)."""
        return self._build_feeds(model)

    def run_with_feeds(
        self, model: onnx.ModelProto, feeds: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Run ``model`` using a caller-supplied feed dictionary."""
        self._backend.initialize_session(model, provider=self._provider)
        return self._backend.run(feeds)

    def execute(self, model: onnx.ModelProto) -> dict[str, np.ndarray]:
        """Initialize the backend, synthesize inputs, run, and return raw outputs."""
        self._backend.initialize_session(model, provider=self._provider)
        return self._backend.run(self._build_feeds(model))
