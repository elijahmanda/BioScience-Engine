"""Manual corrections with unlimited undo.

Every change goes through one commit step that works out what differs, stores it
for undo, keeps tracks and events consistent with the pixels, and logs the edit.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from dataclasses import asdict

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import disk, line, polygon

from .events import Event
from .project import Project, now
from .tracks import Track, Tracks

Frames = dict[int, np.ndarray]


class EditError(ValueError):
    """The edit makes no sense; the message explains why. Nothing was changed."""


class Editor:
    def __init__(self, project: Project):
        self.p = project
        self.history = project.folder / "history"

    # State

    @property
    def index(self) -> int:
        return self.p.meta["edit_index"]

    @property
    def can_undo(self) -> bool:
        return self.index > 0

    @property
    def can_redo(self) -> bool:
        return (self.history / f"{self.index + 1:06d}.json").exists()

    def _frame(self, t: int) -> np.ndarray:
        if not 0 <= t < self.p.n_frames:
            raise EditError(f"there is no frame {t}")
        return self.p.labels[t].astype(np.int32)

    def _need(self, track_id: int, t: int | None = None) -> None:
        if track_id not in self.p.tracks:
            raise EditError(f"there is no track {track_id}")
        if t is not None and track_id not in self.p.present(t):
            raise EditError(f"track {track_id} is not in frame {t}")

    # Pixels

    def paint(
        self, t: int, points: list[tuple[float, float]], radius: float, track_id: int = 0,
        overwrite: bool = False,
    ) -> int:  # fmt: skip
        """Brush along ``(x, y)`` points. ``track_id`` 0 starts a new cell. Returns the id."""
        frame = self._frame(t)
        brush = _brush(points, radius, frame.shape)
        if track_id and track_id not in self.p.tracks:
            raise EditError(f"there is no track {track_id}")
        target = track_id or self.p.tracks.next_id
        if not overwrite:
            brush &= (frame == 0) | (frame == target)
        if not brush.any():
            raise EditError("nothing to paint: another cell is there")
        frame[brush] = target
        self._commit("paint", {"frame": t, "track": target}, {t: frame})
        return target

    def outline(self, t: int, points: list[tuple[float, float]], track_id: int = 0) -> int:
        """Fill a polygon of ``(x, y)`` points. A given track's shape is replaced."""
        frame = self._frame(t)
        if len(points) < 3:
            raise EditError("an outline needs at least three points")
        if track_id and track_id not in self.p.tracks:
            raise EditError(f"there is no track {track_id}")
        xy = np.array(points, float)
        rr, cc = polygon(xy[:, 1], xy[:, 0], frame.shape)
        target = track_id or self.p.tracks.next_id
        frame[frame == target] = 0
        inside = frame[rr, cc] == 0
        if not inside.any():
            raise EditError("nothing to draw: another cell is there")
        frame[rr[inside], cc[inside]] = target
        self._commit("outline", {"frame": t, "track": target}, {t: frame})
        return target

    def erase(
        self, t: int, points: list[tuple[float, float]], radius: float, track_id: int = 0
    ) -> None:
        """Erase one track along a brush, or any cell when ``track_id`` is 0."""
        frame = self._frame(t)
        brush = _brush(points, radius, frame.shape)
        brush &= (frame == track_id) if track_id else (frame > 0)
        if not brush.any():
            raise EditError("nothing to erase there")
        frame[brush] = 0
        self._commit("erase", {"frame": t, "track": track_id}, {t: frame})

    def cut(
        self, t: int, track_id: int, start: tuple[float, float], end: tuple[float, float]
    ) -> int:
        """Split a cell along a line. The larger part keeps its id. Returns the new id."""
        self._need(track_id, t)
        frame = self._frame(t)
        mask = frame == track_id
        a, b = np.array(start, float), np.array(end, float)
        if np.hypot(*(b - a)) < 1:
            raise EditError("draw a line across the cell")
        yy, xx = np.nonzero(mask)
        side = (b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0]) > 0
        if side.all() or not side.any():
            raise EditError("the line does not cross the cell")
        if side.sum() > len(side) / 2:
            side = ~side
        new = self.p.tracks.next_id
        frame[yy[side], xx[side]] = new
        self._commit("cut", {"frame": t, "track": track_id, "new": new}, {t: frame})
        return new

    def delete(self, track_id: int, t: int | None = None) -> None:
        """Delete a cell in one frame, or the whole track when ``t`` is None."""
        self._need(track_id, t)
        frames = {}
        for f in [t] if t is not None else self.p.frames_of(track_id):
            frame = self._frame(f)
            frame[frame == track_id] = 0
            frames[f] = frame
        self._commit("delete", {"track": track_id, "frame": t}, frames)

    def fill_gaps(self, track_id: int) -> int:
        """Copy the cell into frames it is missing from, moving it in a straight line."""
        self._need(track_id)
        there = self.p.frames_of(track_id)
        frames = {}
        for a, b in itertools.pairwise(there):
            if b - a < 2:
                continue
            first, last = self._frame(a) == track_id, self._frame(b) == track_id
            pa, pb = (np.array(ndi.center_of_mass(m)) for m in (first, last))
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                shape, origin = (first, pa) if w <= 0.5 else (last, pb)
                dy, dx = np.round(pa + w * (pb - pa) - origin).astype(int)
                yy, xx = np.nonzero(shape)
                yy, xx = yy + dy, xx + dx
                frame = self._frame(t)
                ok = (yy >= 0) & (xx >= 0) & (yy < frame.shape[0]) & (xx < frame.shape[1])
                yy, xx = yy[ok], xx[ok]
                free = frame[yy, xx] == 0
                frame[yy[free], xx[free]] = track_id
                if free.any():
                    frames[t] = frame
        if not frames:
            raise EditError(f"track {track_id} has no gap that can be filled")
        self._commit("fill_gaps", {"track": track_id}, frames)
        return len(frames)

    # Identity and lineage

    def merge(self, keep: int, other: int, t: int | None = None) -> None:
        """Give ``other`` the id ``keep``: in one frame, or everywhere when ``t`` is None.

        Everywhere also joins two pieces of a broken track.
        """
        if keep == other:
            raise EditError("choose two different cells")
        self._need(keep, t)
        self._need(other, t)
        frames = {}
        for f in [t] if t is not None else self.p.frames_of(other):
            frame = self._frame(f)
            frame[frame == other] = keep
            frames[f] = frame

        def inherit(tracks: Tracks) -> None:
            if t is None:
                for x in tracks:
                    if x.parent == other:
                        x.parent = keep
                    if x.id == keep and not x.parent:
                        mother = self.p.tracks[other].parent
                        x.parent = mother if mother != keep else 0

        self._commit("merge", {"keep": keep, "other": other, "frame": t}, frames, inherit)

    def split_track(self, track_id: int, t: int) -> int:
        """Break a track: from frame ``t`` it becomes a new track. Returns the new id."""
        self._need(track_id)
        later = [f for f in self.p.frames_of(track_id) if f >= t]
        if not later or len(later) == len(self.p.frames_of(track_id)):
            raise EditError(f"track {track_id} has nothing on both sides of frame {t}")
        new = self.p.tracks.next_id
        self._commit(
            "split_track", {"track": track_id, "frame": t, "new": new},
            self._relabel(later, {track_id: new}), self._hand_over(track_id, new),
        )  # fmt: skip
        return new

    def swap(self, a: int, b: int, t: int) -> None:
        """Exchange two identities from frame ``t`` on, after a wrong crossing."""
        self._need(a)
        self._need(b)
        if a == b:
            raise EditError("choose two different cells")
        later = sorted({f for i in (a, b) for f in self.p.frames_of(i) if f >= t})
        if not later:
            raise EditError(f"neither track exists from frame {t} on")

        def exchange(tracks: Tracks) -> None:
            for x in tracks:
                if x.start >= t:
                    x.parent = {a: b, b: a}.get(x.parent, x.parent)

        self._commit(
            "swap", {"a": a, "b": b, "frame": t}, self._relabel(later, {a: b, b: a}), exchange
        )

    def set_parent(self, child: int, parent: int) -> None:
        """Set or, with 0, clear the mother of a track."""
        self._need(child)
        if parent:
            self._need(parent)
            if self.p.tracks[parent].end >= self.p.tracks[child].start:
                raise EditError(f"track {parent} must end before track {child} starts")

        def change(tracks: Tracks) -> None:
            tracks[child].parent = parent

        self._commit("set_parent", {"child": child, "parent": parent}, {}, change)

    def mark_division(self, parent: int, a: int, b: int, t: int) -> tuple[int, int]:
        """``parent`` divides; ``a`` and ``b`` are its daughters from frame ``t`` on.

        One daughter may still carry the parent's id: its track is then split at ``t``.
        """
        if a == b:
            raise EditError("choose two different daughters")
        for i in {parent, a, b}:
            self._need(i)
        frames: Frames = {}
        new, renamed = self.p.tracks.next_id, {}
        for i in {parent, a, b}:
            there = self.p.frames_of(i)
            before = [f for f in there if f < t]
            if i == parent:
                if not before:
                    raise EditError(f"track {parent} does not exist before frame {t}")
                if before != there and i not in (a, b):
                    raise EditError(f"track {parent} is still there after frame {t}")
            elif before == there:
                raise EditError(f"track {i} does not exist from frame {t} on")
            if before and i in (a, b):
                renamed[i] = new
                new += 1
        for f in range(t, self.p.n_frames):
            here = {i: n for i, n in renamed.items() if i in self.p.present(f)}
            if here:
                frame = self._frame(f)
                for i, n in here.items():
                    frame[frame == i] = n
                frames[f] = frame
        kids = (renamed.get(a, a), renamed.get(b, b))

        def adopt(tracks: Tracks) -> None:
            for x in tracks:  # the later part of a renamed track keeps its own daughters
                if x.parent in renamed and x.start > t:
                    x.parent = renamed[x.parent]
            for k in kids:
                tracks[k].parent = parent

        self._commit(
            "mark_division", {"parent": parent, "daughters": list(kids), "frame": t}, frames, adopt
        )
        return kids

    def set_class(self, track_ids: list[int], name: str) -> None:
        for i in track_ids:
            self._need(i)

        def change(tracks: Tracks) -> None:
            for i in track_ids:
                tracks[i].cell_class = name.strip()

        self._commit("set_class", {"tracks": track_ids, "class": name.strip()}, {}, change)

    # Events

    def add_death(self, track_id: int, t: int) -> None:
        self._need(track_id, t)
        y, x = np.array(ndi.center_of_mass(self.p.labels[t] == track_id))
        event = Event("death", t, track_id, float(y), float(x), 1.0, source="user")
        rest = [e for e in self.p.events if not (e.kind == "death" and e.track_id == track_id)]
        self._commit("add_death", {"track": track_id, "frame": t}, {}, events=[*rest, event])

    def review_event(self, kind: str, track_id: int, accept: bool) -> None:
        """Confirm or reject a detected event. Rejecting a division unlinks its daughters."""
        found = [e for e in self.p.events if e.kind == kind and e.track_id == track_id]
        if not found:
            raise EditError(f"track {track_id} has no {kind} event")
        rest = [e for e in self.p.events if e not in found]
        change = None
        if accept:
            rest += [Event(**{**asdict(e), "source": "user", "confidence": 1.0}) for e in found]
        elif kind == "division":

            def change(tracks: Tracks) -> None:
                for x in tracks:
                    if x.parent == track_id:
                        x.parent = 0

        self._commit(
            "review_event", {"kind": kind, "track": track_id, "accept": accept}, {}, change, rest
        )

    # Undo

    def undo(self) -> dict:
        if not self.can_undo:
            raise EditError("there is nothing to undo")
        return self._replay(self.index, "before", self.index - 1)

    def redo(self) -> dict:
        if not self.can_redo:
            raise EditError("there is nothing to redo")
        return self._replay(self.index + 1, "after", self.index + 1)

    def _replay(self, number: int, side: str, new_index: int) -> dict:
        with self.p.lock:
            step = json.loads((self.history / f"{number:06d}.json").read_text(encoding="utf-8"))
            frames = [f["t"] for f in step["frames"]]
            if frames:
                with np.load(self.history / f"{number:06d}.npz") as pixels:
                    for f in step["frames"]:
                        frame = self._frame(f["t"])
                        y0, y1, x0, x1 = f["box"]
                        frame[y0:y1, x0:x1] = pixels[f"{side}_{f['t']}"]
                        self.p.labels[f["t"]] = frame
            self.p.frames_changed(frames)
            self.p.tracks = Tracks(Track(**t) for t in step[side]["tracks"])
            self.p.events = [Event(**e) for e in step[side]["events"]]
            self.p.meta["edit_index"] = new_index
            self.p.save()
            self._log("undo" if side == "before" else "redo", {"step": number, "edit": step["op"]})
            return {"op": step["op"], "frames": frames}

    # The one place that writes

    def _relabel(self, frames: list[int], names: dict[int, int]) -> Frames:
        out = {}
        for t in frames:
            old = self._frame(t)
            new = old.copy()
            for a, b in names.items():
                new[old == a] = b
            out[t] = new
        return out

    def _hand_over(self, old: int, new: int) -> Callable[[Tracks], None]:
        """Daughters and class follow the later part of a broken track."""

        def change(tracks: Tracks) -> None:
            tracks[new].cell_class = self.p.tracks[old].cell_class
            for x in tracks:
                if x.parent == old and x.start > tracks[new].start:
                    x.parent = new

        return change

    def _commit(
        self, op: str, details: dict, frames: Frames,
        change: Callable[[Tracks], None] | None = None, events: list[Event] | None = None,
    ) -> None:  # fmt: skip
        with self.p.lock:
            before = self._state()
            patches, boxes = {}, []
            for t, frame in sorted(frames.items()):
                old = self.p.labels[t]
                differs = old != frame
                if not differs.any():
                    continue
                ys, xs = np.nonzero(differs.any(1))[0], np.nonzero(differs.any(0))[0]
                y0, y1, x0, x1 = (int(v) for v in (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1))
                patches[f"before_{t}"] = old[y0:y1, x0:x1].astype(np.int32)
                patches[f"after_{t}"] = frame[y0:y1, x0:x1].astype(np.int32)
                boxes.append({"t": t, "box": [y0, y1, x0, x1]})
            changed = [t for t in frames if f"after_{t}" in patches]
            for t in changed:
                self.p.labels[t] = frames[t]
            self.p.frames_changed(changed)
            self.p.tracks = self._rebuild_tracks(change)
            self.p.events = self._sync_events(self.p.events if events is None else events)

            number = self.index + 1
            self.history.mkdir(exist_ok=True)
            for stale in self.history.glob("*"):  # a new edit ends the redo branch
                if int(stale.stem) >= number:
                    stale.unlink()
            if patches:
                np.savez_compressed(self.history / f"{number:06d}.npz", **patches)  # type: ignore[arg-type]
            step = {"op": op, "frames": boxes, "before": before, "after": self._state()}
            (self.history / f"{number:06d}.json").write_text(json.dumps(step), encoding="utf-8")
            self.p.meta["edit_index"] = number
            self.p.save()
            self._log(op, details)

    def _state(self) -> dict:
        return {
            "tracks": [asdict(t) for t in self.p.tracks],
            "events": [asdict(e) for e in self.p.events],
        }

    def _rebuild_tracks(self, change) -> Tracks:
        """Tracks as the pixels now show them, keeping parents and classes that still fit."""
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for t in range(self.p.n_frames):
            for i in map(int, self.p.present(t)):
                first.setdefault(i, t)
                last[i] = t
        old = self.p.tracks
        tracks = Tracks(
            Track(i, first[i], last[i], old[i].parent if i in old else 0,
                  old[i].cell_class if i in old else "")
            for i in first
        )  # fmt: skip
        if change:
            change(tracks)
        for track in tracks:
            mother = track.parent
            if mother and (mother not in tracks or tracks[mother].end >= track.start):
                track.parent = 0
        return tracks

    def _sync_events(self, events: list[Event]) -> list[Event]:
        out = [
            e for e in events
            if e.kind != "division" and e.track_id in self.p.tracks
            and e.frame <= self.p.tracks[e.track_id].end
        ]  # fmt: skip
        known = {
            (e.track_id, tuple(sorted(e.daughters))): e for e in events if e.kind == "division"
        }
        for d in self.p.tracks.divisions():
            event = known.get((d.parent, tuple(sorted(d.daughters))))
            if event is None:
                mask = self.p.labels[self.p.tracks[d.parent].end] == d.parent
                y, x = ndi.center_of_mass(mask)
                event = Event("division", d.frame, d.parent, float(y), float(x), 1.0,
                              list(d.daughters), source="user")  # fmt: skip
            out.append(event)
        return sorted(out, key=lambda e: (e.frame, e.track_id, e.kind))

    def _log(self, op: str, details: dict) -> None:
        entry = {"time": now(), "op": op, **details}
        with open(self.p.folder / "edits.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")


def _brush(points: list[tuple[float, float]], radius: float, shape: tuple[int, int]) -> np.ndarray:
    if not points:
        raise EditError("the stroke is empty")
    if not 0.5 <= radius <= 500:
        raise EditError("the brush radius must be between 0.5 and 500 px")
    path = np.zeros(shape, bool)
    xy = np.round(np.array(points, float)).astype(int)
    stamps = {tuple(xy[0])}
    for (x0, y0), (x1, y1) in itertools.pairwise(xy):
        yy, xx = line(y0, x0, y1, x1)
        gap = max(1, int(radius / 3))
        stamps.update(zip(xx[::gap].tolist(), yy[::gap].tolist(), strict=True))
        stamps.add((int(x1), int(y1)))
    for x, y in stamps:
        path[disk((y, x), radius + 0.5, shape=shape)] = True
    return path
