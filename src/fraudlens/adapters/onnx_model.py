"""The ONNX Runtime adapter for the distilled student (FL-16).

:class:`OnnxModel` implements :class:`~fraudlens.core.ports.TensorModel`: it loads an ONNX
graph on the CPU execution provider and returns float64 fraud probabilities. Inputs are
cast to the dtypes the graph declares, so callers can pass NumPy arrays as they come.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from fraudlens.core.ports import TensorInputs
from fraudlens.core.ports.models import FloatArray

_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}


class OnnxModel:
    """An ONNX graph with one probability output ``(batch,)``."""

    def __init__(self, model: Path | bytes, *, threads: int = 1) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        source = str(model) if isinstance(model, Path) else model
        self._session = ort.InferenceSession(
            source, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name: _DTYPES[i.type] for i in self._session.get_inputs()}
        self._output = self._session.get_outputs()[0].name

    @property
    def input_names(self) -> Sequence[str]:
        return tuple(self._inputs)

    def input_shapes(self) -> dict[str, list[Any]]:
        """Declared shapes; the batch axis is a name, fixed axes are numbers."""
        return {i.name: list(i.shape) for i in self._session.get_inputs()}

    def predict_tensors(self, inputs: TensorInputs) -> FloatArray:
        missing = [name for name in self._inputs if name not in inputs]
        if missing:
            msg = f"missing model inputs: {missing}"
            raise KeyError(msg)
        feed: dict[str, np.ndarray[Any, Any]] = {
            name: np.ascontiguousarray(inputs[name], dtype=dtype)
            for name, dtype in self._inputs.items()
        }
        (out,) = self._session.run([self._output], feed)
        return np.asarray(out, dtype=np.float64).reshape(-1)
