"""Phase: load ONNX graphs from disk with schema validation."""

from __future__ import annotations

import onnx
from google.protobuf.message import DecodeError
from onnx import checker


class ONNXIngestor:
    """Stateless ONNX loader; all work happens inside ``load_and_freeze``."""

    __slots__ = ()

    def load_and_freeze(self, filepath: str) -> onnx.ModelProto:
        """Load an ONNX model from ``filepath``, validate it, and return the graph.

        Does not retain any loaded or path-related state on the instance.

        Raises:
            FileNotFoundError: If ``filepath`` does not exist.
            OSError: If the file cannot be read.
            ValueError: If the file is not valid protobuf for a ``ModelProto``, or
                if ``check_model`` reports an invalid ONNX schema/graph.
        """
        try:
            model = onnx.load(filepath)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise OSError(f"Failed to read ONNX file: {filepath!r}") from exc
        except DecodeError as exc:
            raise ValueError(
                f"Invalid or truncated ONNX/protobuf: {filepath!r}"
            ) from exc

        try:
            checker.check_model(model)
        except Exception as exc:
            # ONNX exposes checker failures differently across versions; normalize to ValueError.
            raise ValueError(
                f"ONNX schema validation failed for {filepath!r}: {exc}"
            ) from exc

        return model
