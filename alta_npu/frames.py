"""One decoded frame for every model the Alta runs on it.

The Pi serves the frame already stretched to the models' input (``/npu-frame?size=320``), so a
model whose input is that size takes the pixels as they are; any other size is stretched again
here with the Pi's own resampling (bilinear), which keeps a fraction of the input a fraction of
the camera frame.

``numpy`` and ``PIL`` exist only in the NPU root on the Alta, so they are imported in the
functions.
"""

from __future__ import annotations

import io


def decode(jpeg: bytes):
    """The JPEG as an RGB ``PIL.Image``; an undecodable frame raises OSError or ValueError."""
    from PIL import Image  # noqa: PLC0415 - only in the NPU root

    with Image.open(io.BytesIO(jpeg)) as image:
        return image.convert("RGB")


def pixels(image, width: int, height: int):
    """``height x width x 3`` uint8 pixels of the image, stretched to that size if it is not."""
    import numpy as np  # noqa: PLC0415 - only in the NPU root
    from PIL import Image  # noqa: PLC0415

    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)
