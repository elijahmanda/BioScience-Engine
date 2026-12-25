"""Accuracy benchmark. The numbers in the README come from here."""

from __future__ import annotations

import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import metrics
from .config import PRESETS, Config
from .io import Movie, open_movie
from .pipeline import run
from .synthetic import simulate
from .tracks import Tracks, read_ctc

HUH7_MARGIN = 50  # px; CTC does not annotate this dataset nearer to the edge


def score(
    movie: Movie, config: Config, truth: np.ndarray, tracks: Tracks,
    seg: dict[int, np.ndarray] | None = None, deaths: dict[int, int] | None = None,
    margin: int = 0, match_px: float = 30.0,
) -> dict:  # fmt: skip
    """Run the pipeline and compare it with truth."""
    began = time.perf_counter()
    result = run(movie, config)
    seconds = time.perf_counter() - began
    out = score_labels(result.labels, result.tracks, truth, tracks, seg, margin, match_px)
    if deaths is not None:
        spots = {t: metrics.centroids(truth[t]) for t in set(deaths.values())}
        real = [(t, *spots[t][i]) for i, t in deaths.items()]
        found = [(e.frame, e.y, e.x) for e in result.events if e.kind == "death"]
        out["death"] = asdict(metrics.match_events(real, found, match_px, 3))
    out["seconds"] = round(seconds, 1)
    return out


def score_labels(labels, tracks, truth, truth_tracks, seg=None, margin=0, match_px=30.0) -> dict:
    # An object outside the annotated field is neither right nor wrong.
    seg_pairs = (
        [(seg[t], labels[t]) for t in seg]
        if seg is not None
        else list(zip(truth, labels, strict=True))
    )
    seg_value = metrics.seg_score(seg_pairs)
    truth = metrics.crop_to_field(truth, margin)
    labels = metrics.crop_to_field(labels, margin)
    tracking = metrics.tracking_score(truth, truth_tracks, labels, tracks)
    return {
        "SEG": seg_value,
        **asdict(tracking),
        "centre": asdict(metrics.centre_match_score(truth, labels, match_px)),
        "division": asdict(
            metrics.division_score(truth, truth_tracks, labels, tracks, max_distance=match_px)
        ),
    }


def extract_huh7(archive: str | Path, target: str | Path) -> Path:
    """Unpack the CTC archive once; returns the dataset folder."""
    target = Path(target)
    root = target / "Fluo-C2DL-Huh7"
    if not (root / "02_GT" / "TRA" / "man_track.txt").exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    return root


def huh7(root: str | Path, sequence: str, config: Config | None = None) -> dict:
    root = Path(root)
    truth, tracks = read_ctc(root / f"{sequence}_GT")
    return score(
        open_movie(root / sequence), config or PRESETS["cells"]["config"], truth, tracks,
        seg=metrics.read_seg_truth(root / f"{sequence}_GT"), margin=HUH7_MARGIN,
    )  # fmt: skip


def synthetic(seed: int, config: Config | None = None, **settings) -> dict:
    s = simulate(seed=seed, **settings)
    return score(s.movie, config or Config(), s.labels, s.tracks, deaths=s.deaths, match_px=15.0)


def pooled(results: list[dict], event: str) -> metrics.EventScore:
    """Event score over several movies, counted together."""
    totals = [sum(r[event][k] for r in results) for k in ("truth", "found", "correct")]
    return metrics._event_score(*totals)
