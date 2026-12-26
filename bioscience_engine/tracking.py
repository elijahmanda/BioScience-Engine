"""Linking detections into tracks with gaps and divisions.

``global``  Every link, gap, appearance, disappearance, division and false
            detection has a cost. An integer programme picks the cheapest
            consistent story for a whole window of frames at once (the
            formulation follows Padfield et al. 2011 and Turetken et al. 2017).
``lap``     Frame-to-frame assignment with a constant-velocity prediction, after
            Jaqaman et al. 2008. Faster, and useful as a cross-check.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .config import TrackingConfig
from .tracks import Track, Tracks

APPEAR = 1.5  # a track starts or ends away from the image edge
APPEAR_EDGE = 0.7  # the same at the image edge
DROP = 2.0  # call a detection false
GAP = 0.6  # each skipped frame
DIVIDE = 0.75
NEIGHBOURS = 6


@dataclass
class Links:
    """Decisions between detections, given as row numbers of the detection table."""

    links: list[tuple[int, int]]
    divisions: list[tuple[int, int, int]]
    dropped: set[int]


class _Detections:
    def __init__(self, table: pd.DataFrame, shape: tuple[int, int], drift: np.ndarray | None):
        self.frame = table["frame"].to_numpy(int)
        self.pos = table[["y", "x"]].to_numpy(float)
        self.raw = self.pos.copy()
        if drift is not None:
            self.pos = self.pos - drift[self.frame]
        self.area = table["area_px"].to_numpy(float).clip(1)
        light = table["net_ref"].to_numpy(float) if "net_ref" in table else np.ones(len(table))
        self.light = np.clip(light, max(1e-6, 0.02 * float(np.median(np.abs(light)) or 1)), None)
        self.n_frames = int(self.frame.max()) + 1 if len(table) else 0
        order = np.arange(len(table))
        self.at = {t: order[self.frame == t] for t in range(self.n_frames)}
        self.typical_area = float(np.median(self.area)) if len(table) else 1.0
        self.diameter = 2 * np.sqrt(self.typical_area / np.pi)
        h, w = shape
        to_edge = np.minimum.reduce(
            [self.raw[:, 0], self.raw[:, 1], h - self.raw[:, 0], w - self.raw[:, 1]]
        )
        self.near_edge = to_edge < 0.8 * self.diameter


def estimate_max_distance(det: _Detections) -> float:
    """Reach that covers nearly all mutual nearest-neighbour steps."""
    steps = []
    for t in range(det.n_frames - 1):
        a, b = det.at[t], det.at[t + 1]
        if len(a) and len(b):
            d_ab, to_b = cKDTree(det.pos[b]).query(det.pos[a])
            _, to_a = cKDTree(det.pos[a]).query(det.pos[b])
            mutual = to_a[to_b] == np.arange(len(a))
            steps.append(d_ab[mutual])
    if not steps or not (joined := np.concatenate(steps)).size:
        return 1.5 * det.diameter
    middle = np.median(joined)
    reach = middle + 6 * 1.4826 * np.median(np.abs(joined - middle))
    return float(np.clip(reach, 0.8 * det.diameter, 2.0 * det.diameter))


def _link_cost(det: _Detections, i, j, reach: float, predicted=None) -> np.ndarray:
    origin = det.pos[i] if predicted is None else predicted
    dist = np.hypot(*(det.pos[j] - origin).T)
    size = np.abs(np.log(det.area[j] / det.area[i]))
    light = np.abs(np.log(det.light[j] / det.light[i]))
    return dist / reach + 0.4 * np.minimum(size, 2) + 0.25 * np.minimum(light, 2)


def _division_cost(det: _Detections, p: int, a: int, b: int, reach: float, cfg) -> float:
    """Low when two similar, small daughters sit either side of the parent."""
    va, vb = det.pos[a] - det.pos[p], det.pos[b] - det.pos[p]
    da, db = np.hypot(*va), np.hypot(*vb)
    if max(da, db) > 1.4 * reach:
        return np.inf
    middle = np.hypot(*(va + vb)) / 2
    alike = abs(np.log(det.area[a] / det.area[b])) + 0.5 * abs(np.log(det.light[a] / det.light[b]))
    same_side = (1 + (va @ vb) / (da * db + 1e-6)) / 2
    # Two cells segmented as one also "divide", but then the parent is oversized
    # and its halves are of ordinary size.
    big_parent = max(0.0, np.log(det.area[p] / det.typical_area))
    big_daughters = max(0.0, np.log(max(det.area[a], det.area[b]) / det.typical_area))
    grown = max(0.0, np.log((det.area[a] + det.area[b]) / det.area[p]) - np.log(1.3))
    return (
        DIVIDE * cfg.division_cost + middle / reach + 0.6 * alike + 0.5 * same_side
        + 0.8 * big_parent + 0.8 * big_daughters + 0.5 * grown
    )  # fmt: skip


def _candidates(det: _Detections, reach: float, cfg: TrackingConfig):
    """All links and divisions worth considering."""
    trees = {t: cKDTree(det.pos[idx]) for t, idx in det.at.items() if len(idx)}
    src, dst, cost = [], [], []
    near: dict[int, list[int]] = defaultdict(list)
    for t, idx in det.at.items():
        if not len(idx):
            continue
        for skip in range(cfg.max_gap + 1):
            u = t + 1 + skip
            if u not in trees:
                continue
            radius = reach * np.sqrt(skip + 1)
            k = min(NEIGHBOURS, len(det.at[u]))
            dist, hit = trees[u].query(det.pos[idx], k=k)
            dist, hit = dist.reshape(len(idx), k), hit.reshape(len(idx), k)
            rows, cols = np.nonzero(dist <= 1.4 * radius)
            i, j = idx[rows], det.at[u][hit[rows, cols]]
            if skip == 0:
                for a, b in zip(i, j, strict=True):
                    near[int(a)].append(int(b))
            close = dist[rows, cols] <= radius
            i, j = i[close], j[close]
            src.append(i)
            dst.append(j)
            cost.append(_link_cost(det, i, j, radius) + GAP * skip)
    empty = np.empty(0, int)
    links = (
        np.concatenate(src or [empty]), np.concatenate(dst or [empty]),
        np.concatenate(cost or [np.empty(0)]),
    )  # fmt: skip
    divisions = []
    if cfg.divisions:
        for p, options in near.items():
            for m, a in enumerate(options):
                for b in options[m + 1 :]:
                    c = _division_cost(det, p, a, b, reach, cfg)
                    if c < 2.6:
                        divisions.append((p, a, b, c))
    return links, divisions


def _solve_window(det, links, divisions, nodes, has_parent, first_frame, last_frame):
    """Solve one window. Variables: links, divisions, appear, end, dropped."""
    n = len(nodes)
    row_of = {int(v): k for k, v in enumerate(nodes)}
    src, dst, cost = links
    n_l, n_d = len(src), len(divisions)
    frames = det.frame[nodes]
    edge = np.where(det.near_edge[nodes], APPEAR_EDGE, APPEAR)
    appear = np.where(frames == first_frame, 0.0, edge)
    leave = np.where(frames == last_frame, 0.0, edge)
    c = np.concatenate([cost, [d[3] for d in divisions], appear, leave, np.full(n, DROP)])
    at = n_l + n_d
    rows, cols = [], []

    def put(r, k):
        rows.append(r)
        cols.append(k)

    # Rows 0..n: what comes in + dropped = 1.  Rows n..2n: what goes out + dropped = 1.
    for k in range(n_l):
        put(row_of[int(dst[k])], k)
        put(n + row_of[int(src[k])], k)
    for k, (p, a, b, _) in enumerate(divisions, start=n_l):
        put(row_of[a], k)
        put(row_of[b], k)
        put(n + row_of[p], k)
    for v in range(n):
        put(v, at + v)
        put(n + v, at + n + v)
        put(v, at + 2 * n + v)
        put(n + v, at + 2 * n + v)
    size = at + 3 * n
    upper = np.ones(size)
    known = np.array([int(v) in has_parent for v in nodes])
    # A node already linked to by the previous window: its entry is free and forced.
    c[at : at + n][known] = 0
    lower = np.zeros(size)
    lower[at : at + n][known] = 1
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * n, size)).tocsr()
    result = milp(
        c, constraints=LinearConstraint(matrix, 1, 1), bounds=Bounds(lower, upper),
        integrality=np.ones(size), options={"mip_rel_gap": 1e-4, "time_limit": 60},
    )  # fmt: skip
    if result.x is None:
        raise RuntimeError(f"tracking could not be solved: {result.message}")
    on = result.x > 0.5
    return (
        [(int(src[k]), int(dst[k])) for k in np.nonzero(on[:n_l])[0]],
        [divisions[k][:3] for k in np.nonzero(on[n_l:at])[0]],
        [int(nodes[v]) for v in np.nonzero(on[at + 2 * n :])[0]],
    )


def link_global(det: _Detections, reach: float, cfg: TrackingConfig) -> Links:
    (src, dst, cost), divisions = _candidates(det, reach, cfg)
    out = Links([], [], set())
    has_parent: set[int] = set()
    overlap = max(5, cfg.max_gap + 2)
    start = 0
    last = det.n_frames - 1
    while start <= last:
        stop = start + cfg.window  # decisions before this frame become final
        end = stop + overlap
        if end > last:
            stop = end = last + 1
        nodes = np.nonzero((det.frame >= start) & (det.frame < end))[0]
        keep = (det.frame[src] >= start) & (det.frame[dst] < end)
        keep &= ~np.isin(dst, list(has_parent))
        here = [
            d for d in divisions
            if det.frame[d[0]] >= start and det.frame[d[1]] < end
            and d[1] not in has_parent and d[2] not in has_parent
        ]  # fmt: skip
        if len(nodes):
            # The movie's true ends are free; a window's far end is free too.
            links, splits, dropped = _solve_window(
                det, (src[keep], dst[keep], cost[keep]), here, nodes, has_parent, 0, end - 1
            )
            for a, b in links:
                if det.frame[a] < stop:
                    out.links.append((a, b))
                    has_parent.add(b)
            for p, a, b in splits:
                if det.frame[p] < stop:
                    out.divisions.append((p, a, b))
                    has_parent.update((a, b))
            out.dropped.update(v for v in dropped if det.frame[v] < stop)
        start = stop
    return out


def link_lap(det: _Detections, reach: float, cfg: TrackingConfig) -> Links:
    out = Links([], [], set())
    velocity: dict[int, np.ndarray] = {}
    waiting: dict[int, int] = {}  # last detection of each open track -> frame
    for t in range(det.n_frames):
        now = det.at[t]
        waiting = {i: f for i, f in waiting.items() if t - f <= cfg.max_gap + 1}
        olds = np.array(list(waiting), int)
        matched: dict[int, int] = {}
        if len(olds) and len(now):
            cost = np.full((len(olds), len(now)), 1e6)
            for r, i in enumerate(olds):
                skip = t - waiting[i] - 1
                radius = reach * np.sqrt(skip + 1)
                guess = det.pos[i] + velocity.get(i, 0) * (skip + 1)
                row = _link_cost(det, np.full(len(now), i), now, radius, guess) + GAP * skip
                close = np.hypot(*(det.pos[now] - det.pos[i]).T) <= radius
                cost[r, close & (row < 2 * APPEAR)] = row[close & (row < 2 * APPEAR)]
            for r, k in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, k] < 1e6:
                    matched[int(olds[r])] = int(now[k])
        if cfg.divisions:
            free = set(map(int, now)) - set(matched.values())
            offers = []
            for i, a in matched.items():
                if waiting[i] == t - 1:
                    link = float(_link_cost(det, np.array([i]), np.array([a]), reach)[0])
                    for b in free:
                        gain = link + APPEAR - _division_cost(det, i, a, b, reach, cfg)
                        if gain > 0:
                            offers.append((gain, i, a, b))
            for _, i, a, b in sorted(offers, reverse=True):
                if b in free and i in matched:
                    free.discard(b)
                    del matched[i]
                    waiting.pop(i)
                    out.divisions.append((i, a, b))
        for i, j in matched.items():
            step = (det.pos[j] - det.pos[i]) / (t - waiting[i])
            velocity[j] = 0.5 * velocity.get(i, step) + 0.25 * step
            waiting.pop(i)
            out.links.append((i, j))
        waiting.update({int(j): t for j in now})
    return out


def _assemble(det: _Detections, found: Links, cfg: TrackingConfig) -> tuple[np.ndarray, Tracks]:
    """Track id of each detection (0 = dropped), and the track table."""
    following = dict(found.links)
    entered = set(following.values())
    ids = np.zeros(len(det.frame), int)
    tracks = Tracks()
    next_id = 1
    for i in np.argsort(det.frame, kind="stable"):
        i = int(i)
        if i in entered or i in found.dropped:
            continue
        chain = [i]
        while chain[-1] in following:
            chain.append(following[chain[-1]])
        ids[chain] = next_id
        tracks.add(Track(next_id, int(det.frame[i]), int(det.frame[chain[-1]])))
        next_id += 1
    for p, a, b in found.divisions:
        if ids[p] and ids[a] and ids[b]:
            tracks[ids[a]].parent = tracks[ids[b]].parent = int(ids[p])
    if cfg.min_track_length > 1:
        family = {t.parent for t in tracks} | {t.id for t in tracks if t.parent}
        for track in list(tracks):
            if track.id not in family and (ids == track.id).sum() < cfg.min_track_length:
                ids[ids == track.id] = 0
                tracks.remove(track.id)
    return ids, tracks


def track(
    labels: np.ndarray, table: pd.DataFrame, cfg: TrackingConfig | None = None,
    drift: np.ndarray | None = None,
) -> tuple[np.ndarray, Tracks, dict]:  # fmt: skip
    """Link segmented frames.

    ``table`` comes from :func:`measure.measure_movie`. Returns label images whose
    values are track ids, the tracks, and the settings that were estimated.
    """
    cfg = cfg or TrackingConfig()
    if not len(table):
        return np.zeros_like(labels), Tracks(), {"max_distance_px": cfg.max_distance_px}
    det = _Detections(table, labels.shape[1:], drift)
    reach = cfg.max_distance_px or estimate_max_distance(det)
    linker = link_global if cfg.method == "global" else link_lap
    ids, tracks = _assemble(det, linker(det, reach, cfg), cfg)
    out = np.zeros_like(labels)
    names = table["label"].to_numpy(int)
    for t in range(len(labels)):
        rows = det.at.get(t, [])
        lut = np.zeros(int(labels[t].max()) + 1, labels.dtype)
        lut[names[rows]] = ids[rows]
        out[t] = lut[labels[t]]
    return out, tracks, {"max_distance_px": round(reach, 2)}
