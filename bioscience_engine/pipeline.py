"""The one pipeline behind every mode of the app, the API and the command line."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import events as ev
from . import measure, preprocess, repair, tracking
from .config import Config
from .io import Movie
from .segmentation import segment_frame
from .tracks import Tracks

log = logging.getLogger(__name__)
Progress = Callable[[str, float], None]  # stage name, share done overall


class Cancelled(RuntimeError):
    """Raised by a progress callback to stop a run."""


@dataclass
class Result:
    """Label images whose values are track ids, with tracks, events and measurements."""

    labels: np.ndarray
    tracks: Tracks
    events: list[ev.Event]
    table: pd.DataFrame
    drift: np.ndarray
    nuclei: np.ndarray | None  # boolean masks, from whole-cell methods only
    config: Config
    info: dict = field(default_factory=dict)


def raw_channels(movie: Movie, config: Config) -> Callable[[int], list[np.ndarray]]:
    """Function giving every channel of a frame as raw 2D images."""

    def get(t: int) -> list[np.ndarray]:
        return [
            preprocess.project(movie.stack(t, c), config.preprocess)
            for c in range(movie.n_channels)
        ]

    return get


def check_channels(movie: Movie, config: Config) -> None:
    for name in ("channel", "seed_channel"):
        value = getattr(config.segmentation, name)
        if value is not None and value >= movie.n_channels:
            raise ValueError(
                f"segmentation.{name} is {value}, but {movie.name} has channels 0 to "
                f"{movie.n_channels - 1}"
            )


def segment_one(
    movie: Movie, config: Config, t: int, gain: float = 1.0
) -> tuple[np.ndarray, np.ndarray | None]:
    """Segment a single frame, e.g. for a live preview: ``(labels, nucleus mask or None)``."""
    check_channels(movie, config)
    seg = config.segmentation

    def ready(c: int) -> np.ndarray:
        return preprocess.prepare(
            preprocess.project(movie.stack(t, c), config.preprocess), config.preprocess, gain
        )

    seed = ready(seg.seed_channel) if seg.seed_channel not in (None, seg.channel) else None
    return segment_frame(ready(seg.channel), seg, seed)


def run(movie: Movie, config: Config | None = None, progress: Progress | None = None) -> Result:
    """Segment, track and measure a movie."""
    config = config or Config()
    tell = progress or (lambda stage, share: None)
    check_channels(movie, config)
    channels = raw_channels(movie, config)
    seg = config.segmentation
    n = movie.n_frames

    gains = np.ones(n)
    if config.preprocess.bleach_correction:
        level = np.array([preprocess.bleach_factor(channels(t)[seg.channel]) for t in range(n)])
        gains = level[0] / np.maximum(level, 1e-6)
    tell("Segmenting", 0.02)
    masks = []
    workers = min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(segment_one, movie, config, t, gains[t]) for t in range(n)]
        try:
            for t, job in enumerate(jobs):
                masks.append(job.result())
                tell("Segmenting", 0.02 + 0.68 * (t + 1) / n)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    raw = np.stack([m for m, _ in masks])
    nuclei = np.stack([k for _, k in masks if k is not None]) if masks[0][1] is not None else None
    n_split = 0
    if config.tracking.repair_merges and n > 2:
        raw, n_split = repair.split_merges(raw, [channels(t)[seg.channel] for t in range(n)])

    tell("Measuring", 0.72)
    table = linking_table(raw, nuclei, channels, seg.channel)
    drift = np.zeros((n, 2))
    if config.preprocess.drift_correction and n > 1:
        tell("Estimating drift", 0.78)
        drift = preprocess.estimate_drift(movie, seg.channel, config.preprocess)
    tell("Tracking", 0.82)
    labels, tracks, info = tracking.track(raw, table, config.tracking, drift)
    evidence = linking_table(labels, nuclei, channels, seg.channel)
    tell("Finding events", 0.94)
    rejected = 0
    events: list[ev.Event] = []
    if len(evidence):
        limit = config.events.min_confidence
        if config.tracking.divisions:
            rejected = ev.reject_weak_divisions(labels, evidence, tracks, limit)
        events = ev.find_events(evidence, tracks, n, config.events.detect_death, limit)
    table = measure.measure_movie(labels, channels, nuclei=nuclei)
    info |= {"merges_split": n_split, "divisions_rejected": rejected}
    log.info("%s: %d tracks, %d events, %s", movie.name, len(tracks), len(events), info)
    tell("Done", 1.0)
    return Result(labels, tracks, events, table, drift, nuclei, config, info)


def linking_table(labels, nuclei, channels, reference: int) -> pd.DataFrame:
    """Measurements used for linking and events.

    Nuclei are used where a method found them: they are steadier than cell outlines.
    ``net_ref`` is brightness in the segmented channel.
    """

    def one(t: int) -> list[np.ndarray]:
        return [channels(t)[reference]]

    if nuclei is None:
        table = measure.measure_movie(labels, one)
    else:
        core = np.where(nuclei, labels, 0)
        table = measure.measure_movie(core, one)
        bare = labels.copy()
        for t in range(len(labels)):
            bare[t][np.isin(labels[t], np.unique(core[t]))] = 0
        if bare.any():
            table = pd.concat([table, measure.measure_movie(bare, one)], ignore_index=True)
    return table.rename(columns={"net_c1": "net_ref"})
