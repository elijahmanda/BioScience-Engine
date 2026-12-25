"""Per-cell measurements, always taken from raw pixels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

SHAPE = (
    "label", "centroid", "area", "perimeter", "eccentricity", "solidity",
    "axis_major_length", "axis_minor_length", "orientation", "bbox",
)  # fmt: skip


def measure_frame(
    labels: np.ndarray, channels: list[np.ndarray], frame: int, nuclei: np.ndarray | None = None
) -> pd.DataFrame:
    """One row per object. Lengths are in pixels; `analysis` converts to microns."""
    props = regionprops_table(labels, properties=SHAPE)
    table = pd.DataFrame(props).rename(
        columns={
            "centroid-0": "y", "centroid-1": "x", "area": "area_px",
            "perimeter": "perimeter_px", "axis_major_length": "major_px",
            "axis_minor_length": "minor_px",
        }
    )  # fmt: skip
    table.insert(0, "frame", frame)
    table["area_px"] = table["area_px"].astype(float)
    circle = 4 * np.pi * table["area_px"] / table["perimeter_px"].clip(lower=1) ** 2
    table["circularity"] = circle.clip(upper=1.0)
    h, w = labels.shape
    table["touches_border"] = (
        (table["bbox-0"] == 0) | (table["bbox-1"] == 0) | (table["bbox-2"] == h)
        | (table["bbox-3"] == w)
    )  # fmt: skip
    ids = table["label"].to_numpy()
    table = table.drop(columns=[c for c in table if str(c).startswith("bbox")])
    flat = labels.ravel()
    outside = flat == 0
    count = np.bincount(flat).clip(1)

    def mean_of(values: np.ndarray) -> np.ndarray:
        return (np.bincount(flat, values, minlength=len(count)) / count)[ids]

    inner = nuclei.ravel().astype(np.float64) if nuclei is not None else None
    signals = [image.ravel().astype(np.float64) for image in channels]
    for c, signal in enumerate(signals, start=1):
        level = float(np.median(signal[outside])) if outside.any() else 0.0
        mean = mean_of(signal)
        table[f"mean_c{c}"] = mean
        table[f"std_c{c}"] = np.sqrt(np.clip(mean_of(signal**2) - mean**2, 0, None))
        table[f"net_c{c}"] = mean - level  # above background
        table[f"total_c{c}"] = table[f"net_c{c}"] * table["area_px"]
        if inner is not None:
            sum_in = np.bincount(flat, signal * inner, minlength=len(count))[ids]
            sum_all = np.bincount(flat, signal, minlength=len(count))[ids]
            n_in = np.bincount(flat, inner, minlength=len(count))[ids]
            n_out = count[ids] - n_in
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (sum_in / n_in - level) / ((sum_all - sum_in) / n_out - level)
            table[f"nuc_cyto_c{c}"] = np.where((n_in > 0) & (n_out > 0), ratio, np.nan)
    if len(signals) >= 2:
        a, b = signals[:2]
        shared = mean_of(a * b) - mean_of(a) * mean_of(b)
        spread = (table["std_c1"] * table["std_c2"]).to_numpy()
        table["pearson_c1_c2"] = np.where(spread > 0, shared / spread.clip(1e-9), np.nan)
    return table


def measure_movie(
    labels: np.ndarray, get_channels, frames=None, nuclei: np.ndarray | None = None
) -> pd.DataFrame:
    """Measure frames. ``get_channels(t)`` returns the raw 2D image of every channel."""
    frames = range(len(labels)) if frames is None else frames
    tables = [
        measure_frame(labels[t], get_channels(t), t, None if nuclei is None else nuclei[t])
        for t in frames
    ]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
