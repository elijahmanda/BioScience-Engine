"""Images as the browser wants them: a 16-byte header, then little-endian pixels.

The header is four uint32: magic, height, width, bytes per pixel. Sending raw values
rather than PNG keeps contrast changes and label colouring in the browser, without
another request.
"""

from __future__ import annotations

import colorsys
import io
from collections import OrderedDict
from threading import Lock

import numpy as np

from ..config import PreprocessConfig
from ..io import Movie
from ..preprocess import project as flatten

MAGIC = 0x424D4946


def pack(frame: np.ndarray) -> bytes:
    h, w = frame.shape
    head = np.array([MAGIC, h, w, frame.dtype.itemsize], "<u4").tobytes()
    return head + np.ascontiguousarray(frame).astype(frame.dtype.newbyteorder("<")).tobytes()


def pack_labels(frame: np.ndarray) -> bytes:
    small = not frame.size or frame.max() < 65536
    return pack(frame.astype(np.uint16 if small else np.uint32))


class Display:
    """How a movie's values map to what is sent, fixed for the movie so it never flickers."""

    def __init__(self, movie: Movie, how: PreprocessConfig):
        self.movie, self.how = movie, how
        self.channels = [self._levels(c) for c in range(movie.n_channels)]

    def _raw(self, t: int, c: int) -> np.ndarray:
        stack = self.movie.stack(t, c)
        return stack[0] if len(stack) == 1 else flatten(stack, self.how)

    def _levels(self, c: int) -> dict:
        n = self.movie.n_frames
        some = np.concatenate([self._raw(t, c)[::3, ::3].ravel() for t in {0, n // 2, n - 1}])
        some = some[np.isfinite(some)] if some.size else np.zeros(1)
        low, high = (float(v) for v in np.percentile(some, [1, 99.8]))
        if high <= low:
            high = low + 1
        offset, gain = 0.0, 1.0
        if self.movie.dtype not in (np.uint8, np.uint16):
            top, bottom = float(some.max()), float(some.min())
            offset, gain = bottom, max(top - bottom, 1e-12) * 1.25 / 65535
        return {
            "name": self.movie.channel_names[c], "low": low, "high": high,
            "offset": offset, "gain": gain,
        }  # fmt: skip

    def frame(self, t: int, c: int) -> bytes:
        raw = self._raw(t, c)
        if self.movie.dtype in (np.uint8, np.uint16):
            return pack(np.rint(raw).astype(self.movie.dtype))
        scale = self.channels[c]
        out = (np.nan_to_num(raw.astype(np.float64)) - scale["offset"]) / scale["gain"]
        return pack(np.clip(out, 0, 65535).astype(np.uint16))


def thumbnail(display: Display, labels: np.ndarray, t: int, c: int, size: int = 420) -> bytes:
    """A small PNG of one frame with its cells outlined in colour."""
    from PIL import Image

    level = display.channels[c]
    step = max(1, max(labels.shape) // size)
    image = display._raw(t, c)[::step, ::step].astype(np.float32)
    grey = np.clip((image - level["low"]) / (level["high"] - level["low"]), 0, 1) ** 0.8
    rgb = np.repeat((grey * 215)[..., None], 3, axis=2)
    small = labels[::step, ::step].astype(np.int64)
    edge = np.zeros(small.shape, bool)
    edge[1:] |= small[1:] != small[:-1]
    edge[:, 1:] |= small[:, 1:] != small[:, :-1]
    edge &= small > 0
    for i in np.unique(small[edge]):
        # The same hue the browser gives this cell.
        colour = colorsys.hls_to_rgb((i * 137.508 % 360) / 360, 0.62, 0.85)
        rgb[edge & (small == i)] = np.array(colour) * 255
    out = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


class Recent:
    """A small cache of things that are slow to open."""

    def __init__(self, size: int):
        self.size, self._lock = size, Lock()
        self._items: OrderedDict = OrderedDict()

    def get(self, key, make):
        with self._lock:
            if key not in self._items:
                self._items[key] = make()
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)
            return self._items[key]

    def drop(self, key) -> None:
        with self._lock:
            self._items.pop(key, None)
