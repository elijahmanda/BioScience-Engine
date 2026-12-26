"""A project folder: one movie, the run that analysed it, and every later edit.

experiment.bio/
    project.json        settings, versions, input checksum, tracks, events
    labels/t0000.tif    pixel value = track id; opens in Fiji or napari
    nuclei/t0000.tif    nucleus masks, from whole-cell methods only
    measurements-r0.csv raw measurements of every cell, redone after edits
    edits.jsonl         one line per manual change
    history/            what undo needs
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import threading
from collections import OrderedDict
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .config import Config
from .events import Event
from .io import Movie, open_movie
from .measure import measure_frame
from .pipeline import Progress, Result, raw_channels, run
from .tracks import Track, Tracks

FORMAT = 1
SUFFIX = ".bio"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def software_versions() -> dict[str, str]:
    from . import __version__

    out = {"bioscience-engine": __version__, "python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-image", "pandas", "tifffile", "onnxruntime"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def write_atomically(path: Path, text: str) -> None:
    """Replace a file in one step, so a crash cannot leave half of it."""
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


class FrameStore:
    """Label images in a folder, read when needed."""

    def __init__(self, folder: Path, n_frames: int, keep: int = 64):
        self.folder, self.n, self.keep = folder, n_frames, keep
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def path(self, t: int) -> Path:
        return self.folder / f"t{t:04d}.tif"

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, t: int) -> np.ndarray:
        if not 0 <= t < self.n:
            raise IndexError(f"frame {t} is outside 0 to {self.n - 1}")
        with self._lock:
            if t not in self._cache:
                self._remember(t, tifffile.imread(self.path(t)))
            self._cache.move_to_end(t)
            return self._cache[t]

    def __setitem__(self, t: int, frame: np.ndarray) -> None:
        top = int(frame.max()) if frame.size else 0
        kind = np.uint8 if frame.dtype == bool else np.uint16 if top < 65536 else np.uint32
        frame = frame.astype(kind)
        partial = self.path(t).with_suffix(".part")
        tifffile.imwrite(partial, frame, compression="zlib", photometric="minisblack")
        os.replace(partial, self.path(t))
        with self._lock:
            self._remember(t, frame)

    def _remember(self, t: int, frame: np.ndarray) -> None:
        frame.setflags(write=False)
        self._cache[t] = frame
        while len(self._cache) > self.keep:
            self._cache.popitem(last=False)

    def stack(self) -> np.ndarray:
        return np.stack([self[t] for t in range(self.n)])


class Project:
    """Open one with ``Project.open(folder)`` or make one with :func:`analyze`."""

    def __init__(self, folder: Path, meta: dict):
        self.folder, self.meta = folder, meta
        n = meta["movie"]["shape"][0]
        self.labels = FrameStore(folder / "labels", n)
        self.nuclei = FrameStore(folder / "nuclei", n) if meta["has_nuclei"] else None
        self.tracks = Tracks(Track(**t) for t in meta["tracks"])
        self.events = [Event(**e) for e in meta["events"]]
        self.config = Config.model_validate(meta["config"])
        self.drift = np.array(meta["drift"], float).reshape(n, 2)
        self.lock = threading.RLock()
        self._movie: Movie | None = None
        self._tables: dict[int, pd.DataFrame] = {}
        self._present: list[np.ndarray] | None = None

    # Opening and creating

    @classmethod
    def open(cls, folder: str | Path) -> Project:
        folder = Path(folder)
        file = folder / "project.json"
        if not file.exists():
            raise FileNotFoundError(f"{folder} is not a project: it has no project.json")
        meta = json.loads(file.read_text(encoding="utf-8"))
        if meta.get("format", 0) > FORMAT:
            raise ValueError(f"{folder.name} was made by a newer version of BioScience Engine")
        return cls(folder, meta)

    @classmethod
    def create(
        cls, folder: str | Path, movie: Movie, result: Result, *, condition: str = "",
        overwrite: bool = False,
    ) -> Project:  # fmt: skip
        folder = Path(folder)
        if _in_use(folder):
            if not overwrite:
                raise FileExistsError(f"{folder} already exists")
            if not (folder / "project.json").exists():
                raise FileExistsError(f"{folder} is not a project, so it will not be overwritten")
            for old in ("labels", "nuclei", "history"):
                shutil.rmtree(folder / old, ignore_errors=True)
            (folder / "edits.jsonl").unlink(missing_ok=True)
            for old_table in folder.glob("measurements-r*.csv"):
                old_table.unlink()
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        source = Path(movie.source) if movie.source else None
        if source is None:
            raise ValueError("save the movie to a file first, so the project can find it again")
        inside = source.resolve().is_relative_to(folder.resolve())
        meta = {
            "format": FORMAT,
            "name": folder.name.removesuffix(SUFFIX),
            "condition": condition,
            "created": now(),
            "movie": {
                "path": str(source.resolve().relative_to(folder.resolve()) if inside
                            else source.resolve()),
                "sha256": movie.checksum(),
                "axes": movie.axes,
                "shape": list(movie.shape),
                "dtype": str(movie.dtype),
                "pixel_size_um": movie.pixel_size_um,
                "z_step_um": movie.z_step_um,
                "frame_interval_s": movie.frame_interval_s,
                "channel_names": movie.channel_names,
            },
            "config": result.config.model_dump(),
            "config_digest": result.config.digest(),
            "software": software_versions(),
            "run": result.info,
            "drift": result.drift.round(4).tolist(),
            "has_nuclei": result.nuclei is not None,
            "edit_index": 0,
            "tracks": [asdict(t) for t in result.tracks],
            "events": [asdict(e) for e in result.events],
        }  # fmt: skip
        project = cls(folder, meta)
        if result.nuclei is not None:
            (folder / "nuclei").mkdir(exist_ok=True)
        for t in range(len(result.labels)):
            project.labels[t] = result.labels[t]
            if project.nuclei is not None and result.nuclei is not None:
                project.nuclei[t] = result.nuclei[t]
        project._set_tables(result.table)
        project._store_tables(result.table)
        project.save()
        return project

    def save(self) -> None:
        self.meta["tracks"] = [asdict(t) for t in self.tracks]
        self.meta["events"] = [asdict(e) for e in self.events]
        self.meta["modified"] = now()
        write_atomically(self.folder / "project.json", json.dumps(self.meta, indent=1) + "\n")

    # What is in it

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def condition(self) -> str:
        return self.meta["condition"]

    @property
    def n_frames(self) -> int:
        return self.meta["movie"]["shape"][0]

    @property
    def pixel_size_um(self) -> float | None:
        return self.meta["movie"]["pixel_size_um"]

    @property
    def frame_interval_s(self) -> float | None:
        return self.meta["movie"]["frame_interval_s"]

    @property
    def movie_path(self) -> Path:
        path = Path(self.meta["movie"]["path"])
        return path if path.is_absolute() else self.folder / path

    @property
    def movie(self) -> Movie:
        if self._movie is None:
            if not self.movie_path.exists():
                raise FileNotFoundError(
                    f"the movie of '{self.name}' has moved: {self.movie_path} is missing"
                )
            movie = open_movie(self.movie_path, axes=self.meta["movie"].get("axes"))
            if list(movie.shape) != self.meta["movie"]["shape"]:
                raise ValueError(f"{self.movie_path} has changed since '{self.name}' was made")
            self._movie = movie.calibrated(self.pixel_size_um, self.frame_interval_s)
        return self._movie

    def verify_input(self) -> bool:
        """Is the movie still byte for byte the one that was analysed?"""
        return self.movie.checksum() == self.meta["movie"]["sha256"]

    def present(self, t: int) -> np.ndarray:
        """Track ids in a frame."""
        if self._present is None:
            self._present = [_ids(self.labels[i]) for i in range(self.n_frames)]
        return self._present[t]

    def frames_of(self, track_id: int) -> list[int]:
        return [t for t in range(self.n_frames) if track_id in self.present(t)]

    def frames_changed(self, frames: list[int]) -> None:
        """Forget what was derived from frames that were edited. Save the project after this."""
        if not frames:
            return
        self._load_tables()
        self.meta["revision"] = self.meta.get("revision", 0) + 1
        for t in frames:
            self._tables.pop(t, None)
            if self._present is not None:
                self._present[t] = _ids(self.labels[t])

    def measurements(self) -> pd.DataFrame:
        """Raw measurements of every cell in every frame; only edited frames are redone."""
        with self.lock:
            self._load_tables()
            missing = [t for t in range(self.n_frames) if t not in self._tables]
            if missing:
                channels = raw_channels(self.movie, self.config)
                for t in missing:
                    core = None if self.nuclei is None else self.nuclei[t] > 0
                    labels = self.labels[t].astype(np.int32)
                    self._tables[t] = measure_frame(labels, channels(t), t, core)
            tables = [self._tables[t] for t in range(self.n_frames) if len(self._tables[t])]
            out = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
            if missing:
                self._store_tables(out)
            return out

    @property
    def _table_file(self) -> Path:
        # The revision is in the name, so a table can never be taken for a newer one.
        return self.folder / f"measurements-r{self.meta.get('revision', 0)}.csv"

    def _load_tables(self) -> None:
        if not self._tables and self._table_file.exists():
            whole = pd.read_csv(self._table_file)
            self._set_tables(whole)

    def _set_tables(self, whole: pd.DataFrame) -> None:
        parts = dict(iter(whole.groupby("frame"))) if len(whole) else {}
        empty = whole.iloc[:0]
        self._tables = {t: parts.get(t, empty) for t in range(self.n_frames)}

    def _store_tables(self, whole: pd.DataFrame) -> None:
        if len(whole):
            for old in self.folder.glob("measurements-r*.csv"):
                old.unlink()
            write_atomically(self._table_file, whole.to_csv(index=False))

    def edits(self) -> list[dict]:
        file = self.folder / "edits.jsonl"
        if not file.exists():
            return []
        return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]

    def set_details(self, **changes) -> None:
        """Rename, set the condition, or correct the calibration."""
        with self.lock:
            for key, value in changes.items():
                if key in ("name", "condition"):
                    self.meta[key] = str(value).strip()
                elif key in ("pixel_size_um", "frame_interval_s"):
                    if value is not None and not value > 0:
                        raise ValueError(f"{key} must be positive")
                    self.meta["movie"][key] = value
                    self._movie = None
                else:
                    raise ValueError(f"cannot change '{key}'")
            self.save()


def _ids(frame: np.ndarray) -> np.ndarray:
    counts = np.bincount(frame.ravel())
    counts[0] = 0
    return np.nonzero(counts)[0]


def analyze(
    source: str | Path | Movie, out: str | Path, config: Config | None = None, *,
    condition: str = "", overwrite: bool = False, progress: Progress | None = None,
) -> Project:  # fmt: skip
    """Run the pipeline on a movie file or folder and save the result as a project."""
    config = config or Config()
    movie = source if isinstance(source, Movie) else open_movie(source)
    movie = movie.calibrated(config.pixel_size_um, config.frame_interval_s)
    out = Path(out)
    if _in_use(out) and not overwrite:
        raise FileExistsError(f"{out} already exists")  # before the long part, not after
    result = run(movie, config, progress)
    return Project.create(out, movie, result, condition=condition, overwrite=overwrite)


def _in_use(folder: Path) -> bool:
    """Does the folder hold anything but an uploaded movie?"""
    return folder.exists() and any(p.name != "source" for p in folder.iterdir())
