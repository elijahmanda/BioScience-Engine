"""Image clean-up. Results feed segmentation only: measurements use raw pixels."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from skimage.transform import resize

from .config import PreprocessConfig
from .io import Movie


def project(stack: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """One 2D float image from a ``(z, y, x)`` stack."""
    if len(stack) == 1:
        plane = stack[0]
    elif cfg.projection == "slice":
        if cfg.z_slice >= len(stack):
            raise ValueError(f"z_slice {cfg.z_slice} is outside the {len(stack)} slices")
        plane = stack[cfg.z_slice]
    elif cfg.projection == "mean":
        plane = stack.mean(axis=0)
    else:
        plane = stack.max(axis=0)
    return np.nan_to_num(np.asarray(plane, dtype=np.float32))


def subtract_background(image: np.ndarray, radius: float) -> np.ndarray:
    """Remove smooth background with a grey opening on a reduced image."""
    step = max(1, int(radius // 8))
    small = ndi.gaussian_filter(image, step / 2)[::step, ::step] if step > 1 else image
    size = max(3, int(2 * radius / step) | 1)
    low = ndi.gaussian_filter(ndi.grey_opening(small, size=(size, size)), size / 4)
    background = low if step == 1 else resize(low, image.shape, order=1, preserve_range=True)
    return np.clip(image - background, 0, None).astype(np.float32)


def bleach_factor(image: np.ndarray) -> float:
    """Foreground signal above background, used to compare frames."""
    base = float(np.median(image))
    high = float(np.percentile(image, 99))
    above = image[image > base + 0.2 * (high - base)]
    return float(above.mean() - base) if above.size and high > base else 1.0


def prepare(image: np.ndarray, cfg: PreprocessConfig, gain: float = 1.0) -> np.ndarray:
    out = image
    if gain != 1.0:
        base = float(np.median(out))
        out = (out - base) * gain + base
    if cfg.background_radius_px > 0:
        out = subtract_background(out, cfg.background_radius_px)
    if cfg.denoise == "gaussian" and cfg.denoise_sigma_px > 0:
        out = ndi.gaussian_filter(out, cfg.denoise_sigma_px)
    elif cfg.denoise == "median":
        out = ndi.median_filter(out, size=2 * max(1, round(cfg.denoise_sigma_px)) + 1)
    return out.astype(np.float32)


def estimate_drift(movie: Movie, channel: int, cfg: PreprocessConfig) -> np.ndarray:
    """Cumulative ``(dy, dx)`` of the scene relative to frame 0, one row per frame."""
    drift = np.zeros((movie.n_frames, 2))
    previous = None
    for t in range(movie.n_frames):
        image = ndi.gaussian_filter(
            np.sqrt(np.clip(project(movie.stack(t, channel), cfg), 0, None)), 2
        )
        image -= image.mean()
        if previous is not None:
            shift, _, _ = phase_cross_correlation(
                previous, image, upsample_factor=10, normalization=None
            )
            drift[t] = drift[t - 1] - shift
        previous = image
    return drift
