"""A TFLite interpreter as far as the yard detectors use one.

Like the real one it reads an output by the tensor's ``index``, which is not the output's place
in ``get_output_details()``, and reports shapes as numpy arrays.
"""

from __future__ import annotations

import numpy as np

SIZE = 640
STRIDES = (8, 16, 32)
FIRST_OUTPUT = 200


def heads(classes: int, class_id: int = 7, logit: float = 4.0) -> list[np.ndarray]:
    """Six head tensors: one box of half a cell round cell (40, 40) of the stride-8 grid."""
    boxes, scores = [], []
    for stride in STRIDES:
        grid = SIZE // stride
        boxes.append(np.zeros((1, grid, grid, 4), dtype=np.float32))
        scores.append(np.full((1, grid, grid, classes), -12.0, dtype=np.float32))
    boxes[0][0, 40, 40] = (0.5, 0.5, 0.5, 0.5)
    scores[0][0, 40, 40, class_id] = logit
    return boxes + scores


def interpreter(outputs: list[np.ndarray]) -> type:
    """The interpreter class of a model with a ``[1, 640, 640, 3]`` float input and ``outputs``."""

    class Interpreter:
        def __init__(self, model_path, experimental_delegates=None, num_threads=None):
            self.input = None

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return [{"index": 0, "shape": np.array([1, SIZE, SIZE, 3]), "dtype": np.float32}]

        def get_output_details(self):
            return [
                {
                    "index": FIRST_OUTPUT + place,
                    "name": f"PartitionedCall:{place}",
                    "shape": np.array(tensor.shape),
                }
                for place, tensor in enumerate(outputs)
            ]

        def set_tensor(self, index, value):
            assert index == 0
            self.input = value

        def invoke(self):
            pass

        def get_tensor(self, index):
            if index == 0:
                return self.input
            return outputs[index - FIRST_OUTPUT]

    return Interpreter
