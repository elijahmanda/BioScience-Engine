"""Undo merges: split an object that was two cells just before and just after."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

LOOK = 3  # frames to search on each side


def _inside(other: np.ndarray, labels: np.ndarray) -> dict[int, list[int]]:
    """``{object: [objects of the other frame lying mostly within it]}``."""
    n = int(labels.max()) + 1
    table = np.bincount(other.ravel().astype(np.int64) * n + labels.ravel(),
                        minlength=(int(other.max()) + 1) * n).reshape(-1, n)  # fmt: skip
    area = table.sum(1)
    out: dict[int, list[int]] = {}
    for i, j in zip(*np.nonzero(table[1:, 1:] > 0.6 * area[1:, None]), strict=True):
        out.setdefault(int(j) + 1, []).append(int(i) + 1)
    return out


def split_merges(
    labels: np.ndarray, images: list[np.ndarray] | np.ndarray
) -> tuple[np.ndarray, int]:
    """Return repaired labels and how many objects were split.

    Evidence on both sides is required, so a real division (one cell before, two
    after) is never touched.
    """
    out = labels.copy()
    n_split = 0
    for t in range(1, len(labels) - 1):
        nearby = {
            u: _inside(out[u] if u < t else labels[u], labels[t])
            for u in range(max(0, t - LOOK), min(len(labels), t + LOOK + 1))
            if u != t
        }
        for obj in range(1, int(labels[t].max()) + 1):
            before = next((u for u in range(t - 1, max(-1, t - LOOK - 1), -1)
                           if len(nearby[u].get(obj, [])) > 1), None)  # fmt: skip
            after = next((u for u in range(t + 1, min(len(labels), t + LOOK + 1))
                          if len(nearby[u].get(obj, [])) > 1), None)  # fmt: skip
            if before is None or after is None:
                continue
            if len(nearby[before][obj]) != len(nearby[after][obj]):
                continue
            box = ndi.find_objects((labels[t] == obj).astype(np.uint8))[0]
            mask = labels[t][box] == obj
            source = out[before][box] if t - before <= after - t else labels[after][box]
            members = nearby[before if t - before <= after - t else after][obj]
            total = mask.sum()
            markers = np.zeros(mask.shape, np.int32)
            for k, m in enumerate(members, start=1):
                part = (source == m) & mask
                if part.sum() < 0.1 * total:
                    break
                depth = ndi.distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
                markers[depth > 0.6 * depth.max()] = k
            else:
                depth = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
                image = images[t][box].astype(np.float32)
                span = float(np.ptp(image[mask])) or 1.0
                parts = watershed(-depth / depth.max() - image / span, markers, mask=mask)
                fresh = int(out[t].max())
                for k in range(2, len(members) + 1):
                    out[t][box][parts == k] = fresh + k - 1
                n_split += 1
    return out, n_split
