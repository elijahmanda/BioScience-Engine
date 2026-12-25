"""Synthetic fluorescence movies whose masks, lineage, divisions and deaths are known.

Cells follow a persistent random walk and push each other apart. Before dividing
they round up, brighten and form a plate; dying cells stop, shrink, brighten and
break up. Images go through optical blur, uneven illumination, bleaching, photon
noise and camera noise. It is a test bed, not a substitute for real movies.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from .io import Movie, write_ome_tiff
from .tracks import Track, Tracks, write_ctc

ROUND_UP = 4  # frames of mitotic rounding
CONDENSE = 4  # frames of shrinking before a dying cell breaks up
FRAGMENT = 3  # frames the fragments stay visible


@dataclass(frozen=True)
class SyntheticConfig:
    n_frames: int = 40
    size: int = 512
    n_cells: int = 28
    radius_px: float = 12.0
    speed_px: float = 2.2
    persistence: float = 0.8
    division_rate: float = 0.012  # chance per cell and frame
    death_rate: float = 0.004
    brightening: float = 1.0  # how strongly chromatin brightens in mitosis and death
    photons: float = 220.0  # peak photons of an average nucleus
    read_noise: float = 3.0
    illumination: float = 0.25  # relative dimming at the corners
    bleaching: float = 0.006  # signal lost per frame
    drift_px: float = 0.0  # stage drift per frame
    cytoplasm: float = 0.0  # stain of the cell body in channel 1, relative to the nucleus
    reporter: float = 1.0  # mean of the second channel
    pixel_size_um: float = 0.65
    frame_interval_s: float = 600.0
    seed: int = 0


@dataclass
class SyntheticMovie:
    movie: Movie
    labels: np.ndarray
    tracks: Tracks
    deaths: dict[int, int]  # track id -> last visible frame
    drift: np.ndarray  # (dy, dx) per frame
    config: SyntheticConfig


class _Cell:
    def __init__(self, i, pos, cfg, rng, parent=0, birth=0, age=99):
        self.id, self.pos, self.parent, self.birth = i, np.array(pos, float), parent, birth
        self.age = age  # frames since the division that made it
        self.vel = rng.normal(0, cfg.speed_px / 1.5, 2)
        self.radius = cfg.radius_px * rng.lognormal(0, 0.12)
        self.gain = rng.lognormal(0, 0.28)
        self.reporter = cfg.reporter * rng.lognormal(0, 0.35)
        self.harm = rng.normal(0, [[0.16], [0.05], [0.03]], (3, 2))
        self.texture = ndi.gaussian_filter(rng.normal(0, 1, (64, 64)), 3)
        self.texture /= self.texture.std()
        self.mitosis: int | None = None  # frames until division
        self.dying: int | None = None  # frames since onset
        self.axis = rng.uniform(0, np.pi)
        self.frags = [(rng.uniform(0, 2 * np.pi), rng.uniform(0.5, 0.95), rng.uniform(0.32, 0.5))
                      for _ in range(rng.integers(3, 6))]  # fmt: skip


def _appearance(cell: _Cell, brightening: float) -> tuple[float, float, float]:
    """Radius scale, brightness scale and irregularity for the current state."""
    radius, light, irregular = 1.0, 1.0, 1.0
    if cell.age < 8:
        grown = cell.age / 8
        radius, light = 0.68 + 0.32 * grown, 1.7 - 0.7 * grown
        irregular = 0.3 + 0.7 * grown
    if cell.mitosis is not None:
        p = 1 - cell.mitosis / ROUND_UP
        radius, light, irregular = 1 - 0.22 * p, 1 + 0.9 * p, 1 - 0.9 * p
    if cell.dying is not None:
        p = min(1.0, cell.dying / CONDENSE)
        fade = max(0, cell.dying - CONDENSE) / (FRAGMENT + 1)
        radius, light, irregular = 1 - 0.4 * p, (1 + 1.3 * p) * (1 - 0.6 * fade), 1 - 0.8 * p
    return radius, 1 + (light - 1) * (brightening if light > 1 else 1.0), irregular


def _draw(
    cell: _Cell, yy: np.ndarray, xx: np.ndarray, brightening: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised distance from the centre (inside < 1) and nuclear intensity."""
    scale, light, irregular = _appearance(cell, brightening)
    r0 = cell.radius * scale
    dy, dx = yy - cell.pos[0], xx - cell.pos[1]
    if cell.dying is not None and cell.dying > CONDENSE:
        rho = np.full(yy.shape, 9.0)
        for angle, dist, size in cell.frags:
            spread = dist * r0 * (1 + 0.12 * (cell.dying - CONDENSE))
            fy, fx = dy - spread * np.sin(angle), dx - spread * np.cos(angle)
            rho = np.minimum(rho, np.hypot(fy, fx) / (size * r0))
    else:
        theta = np.arctan2(dy, dx)
        edge = np.ones_like(theta)
        for k, (a, b) in enumerate(cell.harm, start=2):
            edge += irregular * (a * np.cos(k * theta) + b * np.sin(k * theta))
        rho = np.hypot(dy, dx) / (r0 * np.clip(edge, 0.4, 1.8))
        if cell.mitosis is not None and cell.mitosis <= 1:
            # Metaphase plate, perpendicular to the coming split.
            u = dx * np.cos(cell.axis) + dy * np.sin(cell.axis)
            v = -dx * np.sin(cell.axis) + dy * np.cos(cell.axis)
            rho = np.hypot(u / (0.6 * r0), v / (1.2 * r0))
    dome = np.sqrt(np.clip(1 - rho**2 * 0.85, 0, None)) * (rho < 1)
    ty = np.clip((dy / cell.radius * 20 + 32).astype(int), 0, 63)
    tx = np.clip((dx / cell.radius * 20 + 32).astype(int), 0, 63)
    grain = np.clip(1 + 0.16 * cell.texture[ty, tx], 0.3, 2)
    return rho, cell.gain * light * dome * grain


def simulate(cfg: SyntheticConfig | None = None, **overrides) -> SyntheticMovie:
    """Generate a two-channel movie (nuclei, reporter) with complete truth."""
    cfg = SyntheticConfig(**{**asdict(cfg or SyntheticConfig()), **overrides})
    rng = np.random.default_rng(cfg.seed)
    size, margin = cfg.size, cfg.radius_px * 1.5
    cells: list[_Cell] = []
    for _ in range(cfg.n_cells * 200):
        if len(cells) == cfg.n_cells:
            break
        pos = rng.uniform(margin, size - margin, 2)
        if all(np.hypot(*(pos - c.pos)) > 2.6 * cfg.radius_px for c in cells):
            cells.append(_Cell(len(cells) + 1, pos, cfg, rng))
    next_id = len(cells) + 1

    axis = np.linspace(-1, 1, size)
    light_field = 1 - cfg.illumination * (axis[:, None] ** 2 + axis[None, :] ** 2) / 2
    angle = rng.uniform(0, 2 * np.pi)
    step = cfg.drift_px * np.array([np.sin(angle), np.cos(angle)])
    drift = np.zeros((cfg.n_frames, 2))
    frames = np.zeros((cfg.n_frames, 2, size, size), np.uint16)
    labels = np.zeros((cfg.n_frames, size, size), np.int32)
    parents: dict[int, int] = {}
    deaths: dict[int, int] = {}

    for t in range(cfg.n_frames):
        if t:
            drift[t] = drift[t - 1] + step + rng.normal(0, 0.15 * cfg.drift_px, 2)
            cells, next_id = _advance(cells, next_id, t, cfg, rng, drift[t] - drift[t - 1], parents)
        nuclei = np.zeros((size, size))
        reporter = np.zeros((size, size))
        body = np.zeros((size, size))
        nearest = np.full((size, size), 1.0)
        for cell in cells:
            half = int(cell.radius * 3.2) + 2
            cy, cx = np.round(cell.pos).astype(int)
            y0, y1 = max(0, cy - half), min(size, cy + half + 1)
            x0, x1 = max(0, cx - half), min(size, cx + half + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            rho, signal = _draw(cell, yy, xx, cfg.brightening)
            box = np.s_[y0:y1, x0:x1]
            nuclei[box] += signal
            fade = 1.0 if cell.dying is None else max(0.0, 1 - cell.dying / (CONDENSE + FRAGMENT))
            reporter[box] += cell.reporter * fade * np.exp(-0.5 * (rho / 1.15) ** 2)
            if cfg.cytoplasm:
                # A thin, flat skirt around the nucleus, about twice its diameter.
                skirt = np.clip(1.15 - rho / 2.0, 0, None) ** 0.7
                body[box] = np.maximum(body[box], cell.gain * fade * skirt)
            closer = rho < nearest[box]
            nearest[box][closer] = rho[closer]
            labels[t][box][closer] = cell.id
        bleach = np.exp(-cfg.bleaching * t)
        for c, signal in enumerate((nuclei + cfg.cytoplasm * body, 0.6 * reporter)):
            blurred = ndi.gaussian_filter(signal, 1.3) + 0.05 * ndi.gaussian_filter(signal, 12)
            photons = cfg.photons * bleach * light_field * blurred + 6.0
            counts = rng.poisson(photons) * 8.0 + rng.normal(100, cfg.read_noise * 8, photons.shape)
            frames[t, c] = np.clip(counts, 0, 65535).astype(np.uint16)
        for cell in cells:
            if cell.dying == CONDENSE + FRAGMENT:
                deaths[cell.id] = t

    # Slivers covered by a neighbour or cut by the edge are not fair truth.
    for t in range(cfg.n_frames):
        counts = np.bincount(labels[t].ravel())
        for i in np.nonzero((counts > 0) & (counts < 12))[0]:
            labels[t][labels[t] == i] = 0
    tracks = Tracks.from_labels(labels, parents)
    deaths = {i: tracks[i].end for i in deaths if i in tracks}
    movie = Movie.from_array(
        frames, "TCYX", f"synthetic-{cfg.seed}", pixel_size_um=cfg.pixel_size_um,
        frame_interval_s=cfg.frame_interval_s, channel_names=["Nuclei", "Reporter"],
    )  # fmt: skip
    return SyntheticMovie(movie, labels, tracks, deaths, drift, cfg)


def _advance(cells, next_id, t, cfg, rng, stage, parents):
    survivors: list[_Cell] = []
    for cell in cells:
        if cell.dying is not None:
            cell.dying += 1
            cell.vel *= 0.4
            if cell.dying > CONDENSE + FRAGMENT:
                continue
        elif cell.mitosis is not None:
            cell.mitosis -= 1
            cell.vel *= 0.6
            if cell.mitosis < 0:
                along = np.array([np.sin(cell.axis), np.cos(cell.axis)])
                for sign in (1, -1):
                    child = _Cell(next_id, cell.pos + sign * along * cell.radius * 0.85, cfg, rng,
                                  parent=cell.id, birth=t, age=0)  # fmt: skip
                    child.radius = cell.radius * rng.normal(1, 0.04)
                    child.gain = cell.gain * rng.normal(1, 0.06)
                    child.reporter = cell.reporter * rng.normal(1, 0.08)
                    child.vel = sign * along * cfg.speed_px * 1.2
                    parents[next_id] = cell.id
                    survivors.append(child)
                    next_id += 1
                continue
        elif cell.age > 12:
            roll = rng.random()
            if roll < cfg.division_rate and t < cfg.n_frames - ROUND_UP - 2:
                cell.mitosis = ROUND_UP
            elif roll > 1 - cfg.death_rate and t < cfg.n_frames - CONDENSE - FRAGMENT - 2:
                cell.dying = 0
        cell.age += 1
        noise = rng.normal(0, cfg.speed_px * np.sqrt(1 - cfg.persistence**2) / 1.4, 2)
        cell.vel = cfg.persistence * cell.vel + noise
        cell.harm = 0.93 * cell.harm + rng.normal(0, [[0.055], [0.018], [0.011]], (3, 2))
        survivors.append(cell)
    for i, a in enumerate(survivors):
        for b in survivors[i + 1 :]:
            gap = a.pos - b.pos
            dist = np.hypot(*gap) + 1e-6
            overlap = 0.95 * (a.radius + b.radius) - dist
            if overlap > 0:
                push = gap / dist * overlap * 0.25
                a.pos += push
                b.pos -= push
    kept = []
    for cell in survivors:
        cell.pos += cell.vel + stage
        if np.all(cell.pos > -cell.radius) and np.all(cell.pos < cfg.size + cell.radius):
            kept.append(cell)
    return kept, next_id


def write_sample(folder: str | Path, sample: SyntheticMovie) -> Path:
    """Save the movie as OME-TIFF next to its truth in CTC layout."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    movie = sample.movie
    path = folder / "movie.ome.tif"
    data = np.stack(
        [[movie.stack(t, c)[0] for c in range(movie.n_channels)] for t in range(movie.n_frames)]
    )
    write_ome_tiff(
        path, data, "TCYX", movie.pixel_size_um, movie.frame_interval_s, movie.channel_names
    )
    write_ctc(folder / "01_GT" / "TRA", sample.labels, sample.tracks, truth=True)
    seg = folder / "01_GT" / "SEG"
    seg.mkdir(parents=True, exist_ok=True)
    for t, frame in enumerate(sample.labels):
        tifffile.imwrite(seg / f"man_seg{t:03d}.tif", frame.astype(np.uint16), compression="zlib")
    truth = {
        "deaths": [{"track_id": i, "frame": f} for i, f in sorted(sample.deaths.items())],
        "divisions": [
            {"frame": d.frame, "parent": d.parent, "daughters": list(d.daughters)}
            for d in sample.tracks.divisions()
        ],
        "drift_yx": sample.drift.round(3).tolist(),
        "config": asdict(sample.config),
    }
    (folder / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    return path


__all__ = ["SyntheticConfig", "SyntheticMovie", "Track", "simulate", "write_sample"]
