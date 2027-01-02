"""Text-line readers for the scanned-table re-read.

Runs a PP-OCR recognition model (Apache-2.0) on onnxruntime with numpy
only: no detection stage, because the caller already cut out one cell. The
character list ships inside the model file, so a reader needs nothing but
the ``.onnx`` path.

The resize is plain bilinear without antialiasing, aligned on pixel
centres. That is what the models were measured with; a smoother resize
changes about one reading in fifteen.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: Input height the recognition models expect.
HEIGHT = 48
#: Narrowest input, as a width-to-height ratio; shorter lines are padded.
MIN_RATIO = 320 / 48
#: A picture with a side under this is enlarged first.
MIN_SIDE = 30
_STRIDE = 32


def _axis(n_out: int, n_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
    lo = np.floor(x).astype(int)
    frac = (x - lo).astype("float32")
    return np.clip(lo, 0, n_in - 1), np.clip(lo + 1, 0, n_in - 1), frac


def resize_bilinear(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize of an HxWx3 array; returns float32 in 0..255."""
    a = image.astype("float32")
    y0, y1, fy = _axis(height, a.shape[0])
    x0, x1, fx = _axis(width, a.shape[1])
    wx = fx[None, :, None]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bottom = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    wy = fy[:, None, None]
    out: np.ndarray = np.clip(np.rint(top * (1 - wy) + bottom * wy), 0, 255)
    return out


def _enlarge_small(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if min(h, w) >= MIN_SIDE:
        return image
    ratio = MIN_SIDE / min(h, w)
    h2 = int(round(int(h * ratio) / _STRIDE) * _STRIDE)
    w2 = int(round(int(w * ratio) / _STRIDE) * _STRIDE)
    return resize_bilinear(image, w2, h2).astype("uint8")


def prepare(image: np.ndarray) -> np.ndarray:
    """An RGB HxWx3 uint8 picture as the model's 1x3x48xW input."""
    image = _enlarge_small(image)
    h, w = image.shape[:2]
    full = int(HEIGHT * max(MIN_RATIO, w / h))
    used = min(full, int(math.ceil(HEIGHT * w / h)))
    scaled = resize_bilinear(image, used, HEIGHT)
    chw = scaled[:, :, ::-1].transpose(2, 0, 1) / 255  # the models take BGR
    out = np.zeros((1, 3, HEIGHT, full), "float32")
    out[0, :, :, :used] = (chw - 0.5) / 0.5
    return out


def decode(probs: np.ndarray, chars: list[str]) -> tuple[str | None, float | None]:
    """Greedy CTC decode of a TxC array: the text and its weakest character."""
    best = probs.argmax(1)
    text: list[str] = []
    conf: list[float] = []
    prev = 0
    for step, k in enumerate(best):
        if k != prev and k != 0:
            text.append(chars[k])
            conf.append(float(probs[step, k]))
        prev = k
    joined = "".join(text).strip()
    if not joined:
        return None, None
    return joined, min(conf)


def charset(metadata: dict[str, str]) -> list[str]:
    """Index 0 is the CTC blank; the models add a trailing space class."""
    return [""] + metadata["character"].splitlines() + [" "]


class Reader:
    """One recognition model, loaded once per process."""

    def __init__(self, model_path: str, threads: int = 1) -> None:
        import onnxruntime as ort  # type: ignore[import-untyped]

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self._session: Any = ort.InferenceSession(
            str(model_path), opt, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._chars = charset(self._session.get_modelmeta().custom_metadata_map)

    def read(self, image: Any) -> tuple[str | None, float | None]:
        """Read one cell picture (a PIL image or an RGB array)."""
        rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
        if rgb.ndim != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
            return None, None
        probs = self._session.run(None, {self._input: prepare(rgb)})[0][0]
        return decode(probs, self._chars)
