"""Optional Cellpose plug-in. Neither the package nor its weights are bundled.

Cellpose code is BSD-3-Clause, but its authors state that all its models are
trained on CC-BY-NC data, so the user must accept that before it runs.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.util import find_spec

import numpy as np

from ..config import SegmentationConfig
from .base import Method, ModelUnavailable, register


@lru_cache(maxsize=1)
def _model():
    try:
        from cellpose import models
    except ImportError as err:
        raise ModelUnavailable("install Cellpose 4 first: pip install cellpose") from err
    return models.CellposeModel(gpu=True)  # falls back to CPU by itself


def _run(image: np.ndarray, seed: np.ndarray | None, cfg: SegmentationConfig) -> np.ndarray:
    channels = image if seed is None else np.stack([image, seed], axis=-1)
    masks, *_ = _model().eval(
        channels,
        diameter=cfg.diameter_px,
        cellprob_threshold=(0.5 - cfg.sensitivity) * 6,
        flow_threshold=0.4,
    )
    return np.asarray(masks)


register(
    Method(
        name="cellpose",
        title="Cellpose",
        description="General deep-learning model for whole cells. Install it separately.",
        code_licence="BSD-3-Clause",
        weights_licence="CC-BY-NC-4.0 training data",
        run=_run,
        is_ready=lambda: find_spec("cellpose") is not None,
        noncommercial=True,
        deep_learning=True,
    )
)
