"""Scores used by the Cell Tracking Challenge (CTC), plus event scores.

SEG  mean overlap (Jaccard) of truth cells with the result; a miss counts as 0.
DET  how much correction the detections need, 1 is perfect.
TRA  the same for detections and links together.
LNK  the same for links alone.

Definitions: Maska et al. 2014 (SEG), Matula et al. 2015 (AOGM behind DET and TRA).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment

from .tracks import Tracks

# AOGM costs: split, miss, false detection, delete edge, add edge, change edge kind.
W_NS, W_FN, W_FP, W_ED, W_EA, W_EC = 5.0, 10.0, 1.0, 1.0, 1.5, 1.0


def _overlaps(truth: np.ndarray, result: np.ndarray):
    """Areas and pairwise overlap of two label images: ``(ids_t, area_t, ids_r, area_r, inter)``."""
    ids_t, inv_t = np.unique(truth, return_inverse=True)
    ids_r, inv_r = np.unique(result, return_inverse=True)
    n = len(ids_r)
    counts = np.bincount(inv_t.ravel() * n + inv_r.ravel(), minlength=len(ids_t) * n)
    table = counts.reshape(len(ids_t), n)
    area_t, area_r = table.sum(1), table.sum(0)
    kt, kr = ids_t != 0, ids_r != 0
    return ids_t[kt], area_t[kt], ids_r[kr], area_r[kr], table[np.ix_(kt, kr)]


def crop_to_field(labels: np.ndarray, margin: int) -> np.ndarray:
    """Drop objects lying wholly within ``margin`` px of the edge, as CTC does."""
    if margin <= 0:
        return labels
    inner = np.zeros(labels.shape, bool)
    inner[..., margin:-margin, margin:-margin] = True
    out = labels.copy()
    frames = out if out.ndim == 3 else out[None]
    masks = inner if inner.ndim == 3 else inner[None]
    for frame, mask in zip(frames, masks, strict=True):
        frame[~np.isin(frame, np.unique(frame[mask]))] = 0
    return out


def seg_score(pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Mean Jaccard index over ``(truth, result)`` frames."""
    scores: list[float] = []
    for truth, result in pairs:
        _, area_t, _, area_r, inter = _overlaps(truth, result)
        for i in range(len(area_t)):
            j = int(inter[i].argmax()) if inter.shape[1] else -1
            if j >= 0 and inter[i, j] > 0.5 * area_t[i]:
                scores.append(inter[i, j] / (area_t[i] + area_r[j] - inter[i, j]))
            else:
                scores.append(0.0)
    return float(np.mean(scores)) if scores else float("nan")


@dataclass
class TrackingScore:
    DET: float
    TRA: float
    LNK: float
    truth_cells: int
    missed: int
    false: int
    merged: int  # truth cells sharing one result object
    truth_links: int
    links_missing: int
    links_wrong: int
    links_wrong_kind: int


def _edges(labels: np.ndarray, tracks: Tracks) -> dict[tuple, str]:
    frames: dict[int, list[int]] = defaultdict(list)
    for t, frame in enumerate(labels):
        for i in np.unique(frame):
            if i:
                frames[int(i)].append(t)
    out: dict[tuple, str] = {}
    for i, ts in frames.items():
        for a, b in pairwise(ts):
            out[(a, i), (b, i)] = "track"
        parent = tracks[i].parent if i in tracks else 0
        if parent in frames:
            before = [t for t in frames[parent] if t < ts[0]]
            if before:
                out[(before[-1], parent), (ts[0], i)] = "parent"
    return out


def tracking_score(
    truth: np.ndarray, truth_tracks: Tracks, result: np.ndarray, result_tracks: Tracks
) -> TrackingScore:
    if truth.shape != result.shape:
        raise ValueError(f"truth {truth.shape} and result {result.shape} differ in shape")
    match: dict[tuple[int, int], tuple[int, int]] = {}  # truth node -> result node
    holds: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    n_truth = n_result = 0
    for t in range(len(truth)):
        ids_t, area_t, ids_r, _, inter = _overlaps(truth[t], result[t])
        n_truth += len(ids_t)
        n_result += len(ids_r)
        for i, j in zip(*np.nonzero(inter > 0.5 * area_t[:, None]), strict=True):
            g, r = (t, int(ids_t[i])), (t, int(ids_r[j]))
            match[g] = r
            holds[r].append(g)
    missed = n_truth - len(match)
    false = n_result - len(holds)
    merged = sum(len(v) - 1 for v in holds.values())

    edges_t = _edges(truth, truth_tracks)
    edges_r = _edges(result, result_tracks)
    single = {r: v[0] for r, v in holds.items() if len(v) == 1}
    found: dict[tuple, str] = {}
    wrong = 0
    for (a, b), kind in edges_r.items():
        if a in single and b in single:
            edge = (single[a], single[b])
            if edge in edges_t:
                found[edge] = kind
            else:
                wrong += 1
    missing = len(edges_t) - len(found)
    wrong_kind = sum(edges_t[e] != k for e, k in found.items())

    nodes = W_NS * merged + W_FN * missed + W_FP * false
    links = W_ED * wrong + W_EA * missing + W_EC * wrong_kind
    empty_n, empty_l = W_FN * n_truth, W_EA * len(edges_t)

    def score(cost: float, worst: float) -> float:
        return 1 - min(cost, worst) / worst if worst else float("nan")

    return TrackingScore(
        DET=score(nodes, empty_n), TRA=score(nodes + links, empty_n + empty_l),
        LNK=score(links, empty_l), truth_cells=n_truth, missed=missed, false=false,
        merged=merged, truth_links=len(edges_t), links_missing=missing, links_wrong=wrong,
        links_wrong_kind=wrong_kind,
    )  # fmt: skip


@dataclass
class EventScore:
    precision: float
    recall: float
    f1: float
    truth: int
    found: int
    correct: int


def _event_score(n_truth: int, n_found: int, correct: int) -> EventScore:
    nan = float("nan")
    precision = correct / n_found if n_found else nan
    recall = correct / n_truth if n_truth else nan
    total = n_truth + n_found
    return EventScore(
        precision, recall, 2 * correct / total if total else nan, n_truth, n_found, correct
    )


def centroids(labels: np.ndarray) -> dict[int, tuple[float, float]]:
    """``{label: (y, x)}`` for one frame."""
    ys, xs = np.nonzero(labels)
    ids, inv = np.unique(labels[ys, xs], return_inverse=True)
    n = np.bincount(inv, minlength=len(ids)).clip(1)
    cy = np.bincount(inv, ys, len(ids)) / n
    cx = np.bincount(inv, xs, len(ids)) / n
    return {int(i): (float(y), float(x)) for i, y, x in zip(ids, cy, cx, strict=True)}


def match_points(a: np.ndarray, b: np.ndarray, max_distance: float) -> list[tuple[int, int]]:
    """One-to-one pairs within a distance: as many as possible, then the closest."""
    if not len(a) or not len(b):
        return []
    dist = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    cost = np.where(dist <= max_distance, dist, 1e6)
    return [
        (int(i), int(j))
        for i, j in zip(*linear_sum_assignment(cost), strict=True)
        if dist[i, j] <= max_distance
    ]


def centre_match_score(truth: np.ndarray, result: np.ndarray, max_distance: float) -> EventScore:
    """Detection score that compares only cell centres, one to one."""
    n_truth = n_found = correct = 0
    for a, b in zip(truth, result, strict=True):
        pa, pb = (np.array(list(centroids(x).values())).reshape(-1, 2) for x in (a, b))
        n_truth, n_found = n_truth + len(pa), n_found + len(pb)
        correct += len(match_points(pa, pb, max_distance))
    return _event_score(n_truth, n_found, correct)


def division_score(
    truth: np.ndarray, truth_tracks: Tracks, result: np.ndarray, result_tracks: Tracks,
    max_distance: float, tolerance: int = 1,
) -> EventScore:  # fmt: skip
    """A division is correct if one found within ``tolerance`` frames is close by."""

    def where(labels, tracks):
        out = []
        for d in tracks.divisions():
            t = max(0, d.frame - 1)
            pos = centroids(labels[t]).get(d.parent)
            if pos is None:
                spots = centroids(labels[d.frame])
                kids = [spots[k] for k in d.daughters if k in spots]
                if not kids:
                    continue
                pos = tuple(np.mean(kids, axis=0))
            out.append((d.frame, *pos))
        return out

    return match_events(
        where(truth, truth_tracks), where(result, result_tracks), max_distance, tolerance
    )


def match_events(
    truth: list[tuple], found: list[tuple], max_distance: float, tolerance: int
) -> EventScore:
    """Match ``(frame, y, x)`` events one to one."""
    correct = 0
    if truth and found:
        a, b = np.array(truth, float), np.array(found, float)
        dt = np.abs(a[:, None, 0] - b[None, :, 0])
        dist = np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2])
        ok = (dt <= tolerance) & (dist <= max_distance)
        rows, cols = linear_sum_assignment(np.where(ok, dist, 1e6))
        correct = int(ok[rows, cols].sum())
    return _event_score(len(truth), len(found), correct)


def read_seg_truth(folder: str | Path) -> dict[int, np.ndarray]:
    """``{frame: labels}`` from a CTC ``SEG`` folder."""
    folder = Path(folder)
    if (folder / "SEG").is_dir():
        folder = folder / "SEG"
    return {
        int(p.stem.removeprefix("man_seg")): tifffile.imread(p).astype(np.int32)
        for p in sorted(folder.glob("man_seg*.tif"))
    }
