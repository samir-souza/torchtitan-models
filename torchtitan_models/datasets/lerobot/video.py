"""Video decoding with PyAV (FFmpeg bindings; LeRobot LIBERO videos are AV1)."""

from __future__ import annotations

import av
import numpy as np


def decode_video(path: str) -> np.ndarray:
    """Decode all frames of ``path`` -> uint8 [T, H, W, 3] (RGB)."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(stream)])
