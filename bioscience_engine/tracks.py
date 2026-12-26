"""Track table. A track id is also the pixel value of that cell in the label images."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


@dataclass
class Track:
    id: int
    start: int
    end: int
    parent: int = 0
    cell_class: str = ""


@dataclass(frozen=True)
class Division:
    frame: int  # first frame in which the daughters are separate
    parent: int
    daughters: tuple[int, ...]


class Tracks:
    """Tracks by id, with lineage."""

    def __init__(self, tracks: Iterable[Track] = ()):
        self._by_id = {t.id: t for t in tracks}

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[Track]:
        return iter(sorted(self._by_id.values(), key=lambda t: t.id))

    def __contains__(self, track_id: int) -> bool:
        return track_id in self._by_id

    def __getitem__(self, track_id: int) -> Track:
        return self._by_id[track_id]

    def add(self, track: Track) -> None:
        self._by_id[track.id] = track

    def remove(self, track_id: int) -> None:
        self._by_id.pop(track_id, None)
        for t in self._by_id.values():
            if t.parent == track_id:
                t.parent = 0

    @property
    def next_id(self) -> int:
        return max(self._by_id, default=0) + 1

    def children(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for t in self:
            if t.parent:
                out[t.parent].append(t.id)
        return dict(out)

    def divisions(self) -> list[Division]:
        out = [
            Division(min(self[c].start for c in kids), parent, tuple(kids))
            for parent, kids in self.children().items()
            if len(kids) >= 2
        ]
        return sorted(out, key=lambda d: (d.frame, d.parent))

    def root(self, track_id: int) -> int:
        seen = set()
        while (parent := self[track_id].parent) and parent in self and track_id not in seen:
            seen.add(track_id)
            track_id = parent
        return track_id

    def generation(self, track_id: int) -> int:
        n = 0
        while (parent := self[track_id].parent) and parent in self and n < len(self):
            n, track_id = n + 1, parent
        return n

    def to_frame(self) -> pd.DataFrame:
        rows = [
            (t.id, t.start, t.end, t.parent, self.root(t.id), self.generation(t.id), t.cell_class)
            for t in self
        ]
        cols = ["track_id", "start", "end", "parent", "root", "generation", "cell_class"]
        return pd.DataFrame(rows, columns=cols)

    @classmethod
    def from_labels(cls, labels: np.ndarray, parents: dict[int, int] | None = None) -> Tracks:
        """Build the table from label images, so it always matches the pixels."""
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for t, frame in enumerate(labels):
            for i in np.unique(frame):
                if i:
                    first.setdefault(int(i), t)
                    last[int(i)] = t
        parents = parents or {}
        return cls(
            Track(i, first[i], last[i], parents.get(i, 0) if parents.get(i, 0) in first else 0)
            for i in first
        )


def read_ctc(folder: str | Path, n_frames: int | None = None) -> tuple[np.ndarray, Tracks]:
    """Read a CTC result (``01_RES``) or truth (``01_GT/TRA``) folder."""
    folder = Path(folder)
    if (folder / "TRA").is_dir():
        folder = folder / "TRA"
    files = sorted([*folder.glob("man_track*.tif"), *folder.glob("mask*.tif")])
    table = next(iter([*folder.glob("man_track.txt"), *folder.glob("res_track.txt")]), None)
    if not files or table is None:
        raise ValueError(f"{folder} is not a Cell Tracking Challenge folder")
    labels = np.stack([tifffile.imread(f) for f in files[:n_frames]]).astype(np.int32)
    rows = [list(map(int, ln.split())) for ln in table.read_text().splitlines() if ln.strip()]
    return labels, Tracks(Track(i, s, e, p) for i, s, e, p in rows)


def write_ctc(folder: str | Path, labels: np.ndarray, tracks: Tracks, truth: bool = False) -> None:
    """Write CTC format. A gap ends a track; the rest continues as its child."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    present: dict[int, list[int]] = defaultdict(list)
    for t, frame in enumerate(labels):
        for i in np.unique(frame):
            if i:
                present[int(i)].append(t)
    remap: dict[tuple[int, int], int] = {}
    rows: list[tuple[int, int, int, int]] = []
    last_piece: dict[int, int] = {}
    next_id = max([tracks.next_id, *(i + 1 for i in present)])
    parent_of = {i: tracks[i].parent if i in tracks else 0 for i in present}
    for i in sorted(present, key=lambda k: present[k][0]):
        frames = present[i]
        breaks = [0, *(k for k in range(1, len(frames)) if frames[k] != frames[k - 1] + 1)]
        parent = last_piece.get(parent_of[i], 0)
        for n, b in enumerate(breaks):
            stop = breaks[n + 1] if n + 1 < len(breaks) else len(frames)
            piece = i if n == 0 else next_id
            next_id += n > 0
            rows.append((piece, frames[b], frames[stop - 1], parent))
            remap.update({(t, i): piece for t in frames[b:stop] if piece != i})
            parent = piece
        last_piece[i] = parent
    if next_id > 65536:
        raise ValueError("CTC files hold at most 65,535 tracks")
    digits = max(3, len(str(len(labels) - 1)))
    for t, frame in enumerate(labels):
        out = frame.astype(np.uint16)
        for (when, i), piece in remap.items():
            if when == t:
                out[frame == i] = piece
        name = f"man_track{t:0{digits}d}.tif" if truth else f"mask{t:0{digits}d}.tif"
        tifffile.imwrite(folder / name, out, compression="zlib")
    text = "".join("{} {} {} {}\n".format(*r) for r in sorted(rows))
    (folder / ("man_track.txt" if truth else "res_track.txt")).write_text(text)
