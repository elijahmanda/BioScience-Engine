"""Many movies, one set of settings."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .io import IMAGE_SUFFIXES
from .project import SUFFIX, Project, analyze


@dataclass
class Item:
    movie: Path
    condition: str = ""
    name: str = ""


def find_movies(path: str | Path) -> list[Item]:
    """Movies from a CSV with ``movie,condition,name`` columns, or from a folder.

    In a folder, each stack file is a movie, as is each subfolder of images. A subfolder
    holding stacks is a condition, named after it.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or "movie" not in rows[0]:
            raise ValueError(f"{path.name} needs a 'movie' column")
        return [
            Item((path.parent / r["movie"]).resolve(), (r.get("condition") or "").strip(),
                 (r.get("name") or "").strip())
            for r in rows if (r["movie"] or "").strip()
        ]  # fmt: skip
    if not path.is_dir():
        raise FileNotFoundError(f"no such folder or CSV: {path}")

    def is_stack(p: Path) -> bool:
        from .io import MovieError, open_movie

        if p.suffix.lower() not in IMAGE_SUFFIXES:
            return False
        try:
            return open_movie(p).n_frames > 1
        except MovieError:
            return False

    items = [Item(p) for p in sorted(path.iterdir()) if p.is_file() and is_stack(p)]
    for sub in sorted(p for p in path.iterdir() if p.is_dir() and p.suffix != SUFFIX):
        images = sorted(p for p in sub.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            continue
        if is_stack(images[0]):
            items += [Item(p, sub.name) for p in images if is_stack(p)]
        else:
            items.append(Item(sub))
    return items


def free_folder(workspace: Path, name: str) -> Path:
    """A project folder name that is not taken."""
    clean = "".join(c if c.isalnum() or c in "-_. " else "_" for c in name).strip(" .") or "project"
    folder, n = workspace / f"{clean}{SUFFIX}", 2
    while folder.exists():
        folder, n = workspace / f"{clean}-{n}{SUFFIX}", n + 1
    return folder


def run_batch(
    items: list[Item], workspace: str | Path, config: Config,
    progress: Callable[[int, str, float], None] | None = None,
) -> tuple[list[Project], list[tuple[Item, str]]]:  # fmt: skip
    """Analyse each movie. One bad movie is reported and does not stop the others."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    done, failed = [], []
    for k, item in enumerate(items):
        stem = item.name or item.movie.name.split(".")[0]

        def tell(stage: str, share: float, k: int = k) -> None:
            if progress:
                progress(k, stage, share)

        try:
            folder = free_folder(workspace, stem)
            done.append(
                analyze(item.movie, folder, config, condition=item.condition, progress=tell)
            )
        except (OSError, ValueError, RuntimeError) as err:
            if type(err).__name__ == "Cancelled":
                raise
            failed.append((item, str(err)))
    return done, failed
