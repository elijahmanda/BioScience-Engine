"""Classical segmentation: blob seeds, watershed, and a threshold per object.

One global threshold loses dim cells next to bright ones. Here each object is
found at the scale of a nucleus, given its own territory, and cut at a fraction
of its own brightness.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops_table
from skimage.morphology import remove_small_holes
from skimage.segmentation import watershed
from skimage.transform import resize

from ..config import SegmentationConfig
from .base import Method, register


def background_stats(image: np.ndarray) -> tuple[float, float]:
    """Background level and its spread, from the dark side of the histogram."""
    sample = image[::3, ::3].ravel()
    level = float(np.median(sample))
    for _ in range(8):  # move towards the background mode when cells fill the frame
        below = sample[sample <= level]
        spread = 1.4826 * float(np.median(level - below)) if below.size else 0.0
        new = float(np.median(sample[sample <= level + 2.5 * spread]))
        if abs(new - level) < 1e-3 * (abs(level) + 1):
            break
        level = new
    top = float(np.percentile(sample, 99.5))
    return level, max(spread, 0.002 * (top - level), 1e-6)


def _log_image(image: np.ndarray) -> np.ndarray:
    """Compress brightness so dim and bright cells give similar contrast."""
    level, spread = background_stats(image)
    signal = np.clip(image - level, 0, None)
    knee = max(3 * spread, 0.02 * float(np.percentile(signal, 99.5)))
    return np.log1p(signal / knee).astype(np.float32)


CORE_SHARE = 0.2  # nucleus edge, as a share of the peak brightness of its cell


def estimate_diameter(image: np.ndarray, bright_core: bool = False) -> float:
    """Typical nucleus diameter in pixels, from the widest circle inside each blob.

    With ``bright_core`` each blob is first cut at a share of its own brightness, leaving the
    nucleus of a cell whose body is also stained.
    """
    step = max(1, max(image.shape) // 1024)
    log = ndi.gaussian_filter(_log_image(image[::step, ::step]), 1.5)
    if float(log.max()) <= 0:
        return 20.0
    mask = ndi.binary_opening(log > threshold_otsu(log), iterations=2)
    regions = label(mask)
    if not regions.max():
        return 20.0
    if bright_core:
        whole = ndi.maximum(
            ndi.distance_transform_edt(mask), regions, np.arange(1, regions.max() + 1)
        )
        small = ndi.gaussian_filter(image[::step, ::step], max(1.5, float(np.median(whole)) / 6))
        level, _ = background_stats(image)
        top = ndi.maximum(small, regions, np.arange(1, regions.max() + 1))
        cut = np.concatenate([[np.inf], level + CORE_SHARE * (np.asarray(top) - level)])
        regions = label(ndi.binary_opening(small > cut[regions], iterations=2))
        if not regions.max():
            return 20.0
    depth = ndi.distance_transform_edt(regions > 0)
    widest = ndi.maximum(depth, regions, np.arange(1, regions.max() + 1))
    widest = widest[widest >= 3]
    if not len(widest):
        return 20.0
    return float(np.clip(2 * np.median(widest) * step, 6, max(image.shape) / 4))


def find_seeds(image: np.ndarray, diameter: float, sensitivity: float, split: float) -> np.ndarray:
    """Label image with one small marker per nucleus."""
    log = _log_image(image)
    # A disc of diameter d answers most strongly to a LoG with sigma d / (2 sqrt 2).
    sigma = diameter / (2 * np.sqrt(2)) * (1.25 - 0.5 * split)
    # Filter on a reduced grid: the blur makes the extra pixels redundant.
    step = max(1, int(sigma // 3))
    small = ndi.uniform_filter(log, step)[::step, ::step] if step > 1 else log
    s = sigma / step
    response = -ndi.gaussian_laplace(small, s) * s**2
    radius = max(1, round(diameter * (0.42 - 0.2 * split) / step))
    span = np.arange(-radius, radius + 1)
    disc = span[:, None] ** 2 + span[None, :] ** 2 <= radius**2
    strong = response[response > 0.05]
    typical = float(np.percentile(strong, 98)) if strong.size else 0.0
    floor = max(0.04, typical * (0.42 - 0.6 * (sensitivity - 0.5)) * 0.5)
    peaks = (response == ndi.maximum_filter(response, footprint=disc)) & (response > floor)
    spots = label(peaks)
    markers = np.zeros(image.shape, np.int32)
    centres = ndi.center_of_mass(peaks, spots, np.arange(1, spots.max() + 1))
    for i, (y, x) in enumerate(centres, start=1):
        y = min(image.shape[0] - 1, round(y * step))
        x = min(image.shape[1] - 1, round(x * step))
        markers[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = i
    return markers


def _tidy_objects(labels: np.ndarray, min_area: float, markers: np.ndarray | None) -> np.ndarray:
    """Per object: keep the piece with the marker (or the largest), fill holes, drop specks."""
    out = np.zeros_like(labels)
    for i, box in enumerate(ndi.find_objects(labels), start=1):
        if box is None:
            continue
        mask = labels[box] == i
        pieces, n = ndi.label(mask)
        if n > 1:
            sizes = np.bincount(pieces.ravel())
            sizes[0] = 0
            if markers is not None:
                inside = pieces[(markers[box] == i) & mask]
                best = np.bincount(inside).argmax() if inside.size else sizes.argmax()
            else:
                best = sizes.argmax()
            mask = pieces == best
        mask = ndi.binary_fill_holes(mask)
        if mask.sum() >= min_area:
            region = out[box]
            region[mask & (region == 0)] = i
    return out


def nuclei(image: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    diameter = cfg.diameter_px or estimate_diameter(image)
    markers = find_seeds(image, diameter, cfg.sensitivity, cfg.split)
    if not markers.max():
        return markers
    level, spread = background_stats(image)
    smooth = ndi.gaussian_filter(image, max(0.7, diameter / 25))
    visible = smooth > level + (6 - 5 * cfg.sensitivity) * spread
    territory = watershed(-ndi.gaussian_filter(image, diameter / 10), markers, mask=visible)
    ids = np.arange(1, territory.max() + 1)
    core = ndi.gaussian_filter(image, diameter / 8)
    boxes = ndi.find_objects(territory, len(ids))
    peak = np.array(
        [
            np.percentile(core[box][territory[box] == i], 90) if box else 0.0
            for i, box in enumerate(boxes, start=1)
        ]
    )
    cut = np.concatenate([[np.inf], level + (peak - level) * (0.62 - 0.3 * cfg.sensitivity)])
    labels = np.where(smooth > cut[territory], territory, 0)
    labels = _tidy_objects(labels, 0.12 * np.pi / 4 * diameter**2, markers)
    return _drop_faint(labels, smooth, level, spread, cfg.sensitivity)


def _drop_faint(labels, image, level, spread, sensitivity):
    """Remove objects whose contrast is within the noise."""
    if not labels.max():
        return labels
    props = regionprops_table(labels, image, properties=("label", "intensity_mean"))
    weak = props["intensity_mean"] < level + (9 - 6 * sensitivity) * spread
    labels[np.isin(labels, props["label"][weak])] = 0
    return labels


MERGE_DIP = 0.12  # nuclei with a shallower dip between them are one nucleus


def merge_undivided(seeds: np.ndarray, image: np.ndarray, diameter: float) -> np.ndarray:
    """Join seeds with no real dark line between them: textured nuclei split into lobes."""
    level, _ = background_stats(image)
    step = max(1, int(diameter // 25))
    smooth = ndi.gaussian_filter(image, max(1.0, diameter / 12))[::step, ::step] - level
    small = seeds[::step, ::step]
    zones = watershed(
        -smooth, small, mask=ndi.distance_transform_edt(small == 0) < 0.2 * diameter / step
    )
    n = int(seeds.max())
    peak = np.nan_to_num(ndi.maximum(smooth, small, np.arange(n + 1)))
    saddle: dict[tuple[int, int], float] = {}
    for a, b, low in (
        (zones[1:], zones[:-1], np.minimum(smooth[1:], smooth[:-1])),
        (zones[:, 1:], zones[:, :-1], np.minimum(smooth[:, 1:], smooth[:, :-1])),
    ):
        touch = (a != b) & (a > 0) & (b > 0)
        for i, j, v in zip(a[touch], b[touch], low[touch], strict=True):
            pair = (int(min(i, j)), int(max(i, j)))
            saddle[pair] = max(saddle.get(pair, -np.inf), float(v))
    sizes = np.bincount(seeds.ravel(), minlength=n + 1).astype(float)
    full = np.pi / 4 * diameter**2
    parent = list(range(n + 1))
    for (i, j), v in sorted(saddle.items(), key=lambda kv: -kv[1]):
        while parent[i] != i:
            i = parent[i]
        while parent[j] != j:
            j = parent[j]
        if i == j or v < (1 - MERGE_DIP) * min(peak[i], peak[j]):
            continue
        if sizes[i] + sizes[j] > 1.6 * full:  # together too large for one nucleus
            continue
        parent[j] = i
        sizes[i] += sizes[j]
        peak[i] = max(peak[i], peak[j])
    root = np.arange(n + 1)
    for i in range(n + 1):
        r = i
        while parent[r] != r:
            r = parent[r]
        root[i] = r
    return np.unique(root[seeds], return_inverse=True)[1].reshape(seeds.shape).astype(np.int32)


STARDIST_ZOOM = 1.5  # whole-cell stains blur nuclei; a coarser view splits them less
SEED_ZOOM = 1.15
BODY_NOISE = 3.0  # cell body: noise levels above the local background
BODY_FRACTION = 0.01  # cell body: share of the nucleus signal
BG_WIDTH = 5.0  # window of the local background, in nucleus diameters
BG_PERCENTILE = 10


def _local_background(image: np.ndarray, diameter: float) -> np.ndarray:
    """Background level near each pixel, from a low percentile of a wide window."""
    step = max(1, int(diameter // 6))
    small = ndi.uniform_filter(image, step)[::step, ::step]
    width = max(5, int(BG_WIDTH * diameter / step) | 1)
    low = ndi.percentile_filter(small, BG_PERCENTILE, size=width, mode="nearest")
    low = ndi.gaussian_filter(low, width / 6)
    return resize(low, image.shape, order=1, preserve_range=True)


def cells(
    image: np.ndarray, seed_image: np.ndarray | None, cfg: SegmentationConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Whole cells and their nuclei: nuclei are seeds, grown over the dimmer cell body."""
    source = image if seed_image is None else seed_image
    diameter = cfg.diameter_px or estimate_diameter(source, bright_core=True)
    if cfg.seeds == "stardist":
        from .stardist import nuclei as stardist_nuclei

        seeds = stardist_nuclei(
            source, cfg.model_copy(update={"diameter_px": diameter * STARDIST_ZOOM})
        )
    else:
        seeds = nuclei(source, cfg.model_copy(update={"diameter_px": diameter * SEED_ZOOM}))
    if not seeds.max():
        return seeds, seeds > 0
    seeds = merge_undivided(seeds, source, diameter)
    _, spread = background_stats(image)
    # Work at a resolution where a nucleus is ~20 px: enough for a cell outline.
    step = max(1, int(diameter // 20))
    smooth = ndi.gaussian_filter(image, max(1.0, diameter / 25))
    log = _log_image(ndi.gaussian_filter(image, max(1.0, diameter / 30)))[::step, ::step]
    signal = smooth - _local_background(smooth, diameter)
    body = signal > (BODY_NOISE - 4 * (cfg.sensitivity - 0.5)) * spread
    small_seeds = seeds[::step, ::step]
    mask = (body | (seeds > 0))[::step, ::step]
    mask = remove_small_holes(mask, max_size=int((diameter / step) ** 2 / 4))
    # Flood from dark to bright outwards, with a cost for distance so that a dim
    # neighbour is not swallowed by a bright one.
    reach = ndi.distance_transform_edt(small_seeds == 0) * step / diameter
    grown = watershed(-log + 1.5 * reach, small_seeds, mask=mask & (reach < 1.8))
    # Glow around a cell scales with its brightness, so the outline is also cut at a
    # small fraction of the nucleus signal.
    n = int(small_seeds.max())
    bright = ndi.median(signal[::step, ::step], small_seeds, np.arange(1, n + 1))
    cut = np.concatenate([[0.0], np.nan_to_num(bright) * BODY_FRACTION * (1.5 - cfg.sensitivity)])
    grown = np.where((signal[::step, ::step] > cut[grown]) | (small_seeds > 0), grown, 0)
    if step > 1:
        grown = resize(
            grown, image.shape, order=0, preserve_range=True, anti_aliasing=False
        ).astype(np.int32)
    return _tidy_objects(grown, 0.2 * np.pi / 4 * diameter**2, seeds), seeds > 0


register(
    Method(
        name="nuclei",
        title="Adaptive nuclei",
        description="Blob seeds, watershed and a threshold per object. No download.",
        code_licence="proprietary",
        weights_licence="none",
        run=lambda image, seed, cfg: nuclei(image, cfg),
    )
)
register(
    Method(
        name="cells",
        title="Whole cells",
        description="Finds nuclei, then grows each over its cell body. No download.",
        code_licence="proprietary",
        weights_licence="none",
        run=cells,
    )
)
