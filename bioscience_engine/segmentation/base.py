"""The registry every segmentation method joins."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..config import SegmentationConfig


class ModelUnavailable(RuntimeError):
    """A model is not installed, or its licence has not been accepted."""


# Whole-cell methods may also return a boolean mask of the nuclei.
Output = np.ndarray | tuple[np.ndarray, np.ndarray]
SegmentFn = Callable[[np.ndarray, np.ndarray | None, SegmentationConfig], Output]


@dataclass(frozen=True)
class Method:
    """``run(image, seed_image, config)`` returns integer labels, 0 for background."""

    name: str
    title: str
    description: str
    code_licence: str
    weights_licence: str
    run: SegmentFn
    is_ready: Callable[[], bool] = lambda: True
    noncommercial: bool = False
    deep_learning: bool = False


METHODS: dict[str, Method] = {}


def register(method: Method) -> Method:
    """Add a method. Third-party packages can call this to plug in their own."""
    METHODS[method.name] = method
    return method


def get_method(name: str) -> Method:
    from . import cellpose_plugin, classical, stardist  # noqa: F401  (they register themselves)

    if name not in METHODS:
        raise ValueError(f"unknown segmentation method '{name}'; choose from {sorted(METHODS)}")
    return METHODS[name]


def segment_frame(
    image: np.ndarray, cfg: SegmentationConfig, seed_image: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Segment one prepared 2D image: ``(labels, nucleus mask or None)``."""
    method = get_method(cfg.method)
    if method.noncommercial and not cfg.accept_noncommercial_weights:
        raise ModelUnavailable(
            f"{method.title} uses weights licensed {method.weights_licence}. Set "
            "accept_noncommercial_weights to true if your use is allowed."
        )
    found = method.run(image, seed_image, cfg)
    labels, nuclei = found if isinstance(found, tuple) else (found, None)
    return _tidy(labels.astype(np.int32), cfg), nuclei


def _tidy(labels: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    counts = np.bincount(labels.ravel())
    keep = counts > 0
    keep[0] = False
    if cfg.min_area_px:
        keep &= counts >= cfg.min_area_px
    if cfg.max_area_px:
        keep &= counts <= cfg.max_area_px
    if cfg.exclude_border:
        edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        keep[np.unique(edge)] = False
    lut = np.zeros(len(counts), np.int32)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[labels]
