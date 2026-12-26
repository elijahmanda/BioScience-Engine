"""Division and death events, each with a confidence.

The confidence is a logistic model over a few readable features. It was fitted on
synthetic movies (``tools/fit_events.py``), so treat it as a ranking for review:
on real data it is not a calibrated probability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .tracks import Tracks

MODEL_FILE = Path(__file__).with_name("event_models.json")
HISTORY = 6  # frames a track needs before its end can be judged

DIVISION_FEATURES = (
    "daughters_differ", "area_gain", "daughter_size", "off_centre", "parent_brightens",
    "daughters_bright", "daughters_last", "same_side",
)  # fmt: skip
DEATH_FEATURES = ("shrinks", "brightens", "stops", "breaks_up")


@dataclass
class Event:
    kind: str  # "division" or "death"
    frame: int
    track_id: int
    y: float
    x: float
    confidence: float
    daughters: list[int] = field(default_factory=list)
    evidence: dict[str, float] = field(default_factory=dict)
    source: str = "model"  # or "user"


class _Lookup:
    """Fast access to the measurements of one track, in time order."""

    def __init__(self, table: pd.DataFrame):
        columns = ["frame", "y", "x", "area_px", "net_ref", "solidity", "touches_border"]
        rows = table[["label", *columns]].sort_values(["label", "frame"]).to_numpy(float)
        cuts = np.nonzero(np.diff(rows[:, 0]))[0] + 1
        self.rows = {int(p[0, 0]): p[:, 1:] for p in np.split(rows, cuts) if len(p)}


def _log_ratio(a: float, b: float) -> float:
    return float(np.clip(np.log(max(a, 1e-3) / max(b, 1e-3)), -3, 3))


def division_features(look: _Lookup, parent: int, kids: list[int], last: int) -> np.ndarray:
    p = look.rows[parent]
    a, b = look.rows[kids[0]], look.rows[kids[1]]
    old = p[-9:-3] if len(p) > 4 else p[:1]
    area, light = np.median(old[:, 3]), np.median(old[:, 4])
    area_a, area_b = np.median(a[:3, 3]), np.median(b[:3, 3])
    size = np.sqrt(area / np.pi)
    va, vb = a[0, 1:3] - p[-1, 1:3], b[0, 1:3] - p[-1, 1:3]
    lasts = min(min(len(k), 5) if k[-1, 0] < last else 5 for k in (a, b)) / 5
    return np.array(
        [
            abs(_log_ratio(area_a, area_b)),
            abs(_log_ratio(area_a + area_b, area)),
            _log_ratio(max(area_a, area_b), area),
            min(3.0, float(np.hypot(*(va + vb))) / 2 / size),
            _log_ratio(p[-3:, 4].max(), light),
            _log_ratio((a[0, 4] + b[0, 4]) / 2, light),
            lasts,
            (1 + float(va @ vb) / (np.hypot(*va) * np.hypot(*vb) + 1e-6)) / 2,
        ]
    )


def death_features(look: _Lookup, track: int) -> np.ndarray | None:
    r = look.rows[track]
    if len(r) < HISTORY:
        return None
    n_end = min(7, len(r) // 2)
    old, end = r[:-n_end][-12:], r[-n_end:]
    speed = np.hypot(*np.diff(r[:, 1:3], axis=0).T) / np.diff(r[:, 0])
    before, during = np.median(speed[: -n_end + 1] if n_end > 1 else speed), np.median(speed[-3:])
    return np.array(
        [
            -_log_ratio(end[:, 3].min(), np.median(old[:, 3])),
            _log_ratio(end[:, 4].max(), np.median(old[:, 4])),
            -_log_ratio(during + 0.3, before + 0.3),
            float(np.clip(np.median(old[:, 5]) - end[-3:, 5].min(), 0, 0.5)) * 4,
        ]
    )


@lru_cache(maxsize=1)
def _models() -> dict:
    return json.loads(MODEL_FILE.read_text())


def _score(kind: str, features: np.ndarray) -> float:
    m = _models()[kind]
    z = (features - np.array(m["mean"])) / np.array(m["scale"])
    return float(1 / (1 + np.exp(-(np.clip(z, -4, 4) @ np.array(m["weights"]) + m["bias"]))))


def division_candidates(table: pd.DataFrame, tracks: Tracks, last: int):
    look = _Lookup(table)
    for d in tracks.divisions():
        if d.parent in look.rows and all(k in look.rows for k in d.daughters):
            yield d, division_features(look, d.parent, list(d.daughters), last)


def death_candidates(table: pd.DataFrame, tracks: Tracks, last: int):
    """Tracks that end early, inside the image, without daughters."""
    look = _Lookup(table)
    parents = set(tracks.children())
    for t in tracks:
        if t.end >= last - 1 or t.id in parents or t.id not in look.rows:
            continue
        rows = look.rows[t.id]
        if rows[-1, 6]:  # left through the edge
            continue
        if (features := death_features(look, t.id)) is not None:
            yield t, features, rows[-1]


def _evidence(names, values) -> dict[str, float]:
    return {n: round(float(v), 3) for n, v in zip(names, values, strict=True)}


def reject_weak_divisions(
    labels: np.ndarray, table: pd.DataFrame, tracks: Tracks, min_confidence: float
) -> int:
    """Undo unlikely divisions in place: the likelier daughter continues the parent."""
    last = len(labels) - 1
    weak = [
        d for d, f in division_candidates(table, tracks, last)
        if _score("division", f) < min_confidence
    ]  # fmt: skip
    for d in sorted(weak, key=lambda d: -d.frame):
        size = {k: table.loc[table["label"] == k, "area_px"].head(3).median() for k in d.daughters}
        heir = max(size, key=lambda k: size[k])
        for k in d.daughters:
            tracks[k].parent = 0
        for t in range(tracks[heir].start, tracks[heir].end + 1):
            labels[t][labels[t] == heir] = d.parent
        table.loc[table["label"] == heir, "label"] = d.parent
        tracks[d.parent].end = tracks[heir].end
        for track in tracks:
            if track.parent == heir:
                track.parent = d.parent
        tracks.remove(heir)
    return len(weak)


def find_events(
    table: pd.DataFrame, tracks: Tracks, n_frames: int, deaths: bool = True,
    min_confidence: float = 0.5,
) -> list[Event]:  # fmt: skip
    last = n_frames - 1
    out = []
    for d, f in division_candidates(table, tracks, last):
        row = table[(table["label"] == d.parent)].sort_values("frame").iloc[-1]
        out.append(
            Event("division", d.frame, d.parent, float(row["y"]), float(row["x"]),
                  round(_score("division", f), 3), list(d.daughters),
                  _evidence(DIVISION_FEATURES, f))
        )  # fmt: skip
    if deaths:
        for t, f, row in death_candidates(table, tracks, last):
            p = _score("death", f)
            if p >= min_confidence:
                out.append(Event("death", t.end, t.id, float(row[1]), float(row[2]), round(p, 3),
                                 evidence=_evidence(DEATH_FEATURES, f)))  # fmt: skip
    return sorted(out, key=lambda e: (e.frame, e.track_id))
