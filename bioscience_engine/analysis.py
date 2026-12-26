"""From pixels to biology: motility, growth, lineage and condition statistics.

Lengths are in microns and times in minutes when the movie is calibrated, and in
pixels and frames when it is not. ``Units`` says which.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from .project import Project

MIN_MSD_POINTS = 8


@dataclass(frozen=True)
class Units:
    length: str
    time: str
    per_px: float
    per_frame: float

    @classmethod
    def of(cls, project: Project) -> Units:
        size, step = project.pixel_size_um, project.frame_interval_s
        return cls(
            "µm" if size else "px", "min" if step else "frame", size or 1.0,
            step / 60 if step else 1.0,
        )  # fmt: skip

    def label(self, column: str) -> str:
        """The unit of a table column, or an empty string."""
        length, time = self.length, self.time
        units = {
            "x": length, "y": length, "perimeter": length, "major_axis": length,
            "minor_axis": length, "path_length": length, "net_displacement": length,
            "area": f"{length}²", "mean_area": f"{length}²", "time": time, "duration": time,
            "cycle_time": time, "mean_speed": f"{length}/{time}", "speed": f"{length}/{time}",
            "max_speed": f"{length}/{time}", "diffusion": f"{length}²/{time}",
        }  # fmt: skip
        return units.get(column, "")


def cell_table(project: Project) -> pd.DataFrame:
    """One row per cell per frame, in physical units, with positions corrected for drift."""
    raw = project.measurements()
    if raw.empty:
        return pd.DataFrame(columns=["track_id", "frame", "time", "x", "y", "area"])
    u = Units.of(project)
    drift = project.drift[raw["frame"].to_numpy(int)]
    tracks = project.tracks.to_frame().set_index("track_id")
    ids = raw["label"].to_numpy(int)
    out = pd.DataFrame(
        {
            "track_id": ids,
            "frame": raw["frame"].to_numpy(int),
            "time": raw["frame"] * u.per_frame,
            "x": (raw["x"] - drift[:, 1]) * u.per_px,
            "y": (raw["y"] - drift[:, 0]) * u.per_px,
            "area": raw["area_px"] * u.per_px**2,
            "perimeter": raw["perimeter_px"] * u.per_px,
            "major_axis": raw["major_px"] * u.per_px,
            "minor_axis": raw["minor_px"] * u.per_px,
        }
    )
    for column in ("eccentricity", "solidity", "circularity", "orientation", "touches_border"):
        out[column] = raw[column]
    for column in map(str, raw):
        if column.split("_c")[-1].isdigit() or column.startswith("pearson"):
            out[column] = raw[column]
    for column in ("parent", "root", "generation", "cell_class"):
        out[column] = tracks[column].reindex(ids).to_numpy()
    out = out.sort_values(["track_id", "frame"], ignore_index=True)
    step = out.groupby("track_id")[["x", "y", "time"]].diff()
    out["speed"] = np.hypot(step["x"], step["y"]) / step["time"]
    return out


def msd(xy: np.ndarray, frames: np.ndarray, max_lag: int) -> np.ndarray:
    """Mean squared displacement for lags 1 to ``max_lag`` frames; gaps are respected."""
    span = np.full((int(frames[-1] - frames[0]) + 1, 2), np.nan)
    span[frames - frames[0]] = xy
    out = np.full(max_lag, np.nan)
    for lag in range(1, min(max_lag, len(span) - 1) + 1):
        moved = ((span[lag:] - span[:-lag]) ** 2).sum(1)
        if np.isfinite(moved).any():
            out[lag - 1] = np.nanmean(moved)
    return out


def track_table(project: Project, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per track.

    ``directionality`` is net displacement over path length. ``persistence`` is the mean
    cosine of the angle between successive steps. ``diffusion`` and ``msd_exponent`` come
    from fitting MSD = 4 D t^a over the first quarter of lags (exponent 1: random walk,
    2: straight line), for tracks of at least eight points.
    """
    cells = cell_table(project) if cells is None else cells
    u = Units.of(project)
    kids = project.tracks.children()
    divided = {d.parent for d in project.tracks.divisions()}
    died = {e.track_id for e in project.events if e.kind == "death"}
    intensity = [c for c in map(str, cells) if c.startswith(("net_c", "nuc_cyto_c"))]
    rows = []
    for key, g in cells.groupby("track_id"):
        track_id = int(str(key))
        t = project.tracks[track_id]
        xy, frames = g[["x", "y"]].to_numpy(), g["frame"].to_numpy(int)
        steps = np.diff(xy, axis=0)
        length = np.hypot(*steps.T) if len(steps) else np.zeros(0)
        path, net = float(length.sum()), float(np.hypot(*(xy[-1] - xy[0])))
        both = (length[1:] > 0) & (length[:-1] > 0)
        cosines = (steps[1:] * steps[:-1]).sum(1)[both] / (length[1:] * length[:-1])[both]
        diffusion = exponent = np.nan
        if len(g) >= MIN_MSD_POINTS:
            curve = msd(xy, frames, max(3, len(g) // 4))
            lags = np.arange(1, len(curve) + 1) * u.per_frame
            ok = np.isfinite(curve) & (curve > 0)
            if ok.sum() >= 3:
                exponent, offset = np.polyfit(np.log(lags[ok]), np.log(curve[ok]), 1)
                diffusion = float(np.exp(offset) / 4)
        elapsed = (frames[-1] - frames[0]) * u.per_frame
        rows.append(
            {
                "track_id": track_id, "start": t.start, "end": t.end, "n_cells": len(g),
                "gaps": int(frames[-1] - frames[0] + 1 - len(g)), "duration": elapsed,
                "parent": t.parent, "generation": project.tracks.generation(t.id),
                "n_daughters": len(kids.get(t.id, [])), "cell_class": t.cell_class,
                "fate": "divided" if t.id in divided else "died" if t.id in died else
                        "end of movie" if t.end == project.n_frames - 1 else "lost",
                # A whole cycle is only seen if both divisions are.
                "cycle_time": (t.end - t.start + 1) * u.per_frame
                              if t.parent and t.id in divided else np.nan,
                "path_length": path, "net_displacement": net,
                "mean_speed": path / elapsed if elapsed else np.nan,
                "max_speed": float(np.nanmax(g["speed"])) if len(length) else np.nan,
                "directionality": net / path if path else np.nan,
                "persistence": float(cosines.mean()) if len(cosines) else np.nan,
                "diffusion": diffusion, "msd_exponent": exponent,
                "mean_area": g["area"].mean(), "mean_circularity": g["circularity"].mean(),
                "mean_eccentricity": g["eccentricity"].mean(),
                **{f"mean_{c}": g[c].mean() for c in intensity},
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def frame_table(project: Project, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """Population over time: counts, coverage and events."""
    cells = cell_table(project) if cells is None else cells
    u = Units.of(project)
    h, w = project.meta["movie"]["shape"][3:]
    g = cells.groupby("frame")
    frames = pd.RangeIndex(project.n_frames)
    out = pd.DataFrame({"frame": frames, "time": frames * u.per_frame})
    out["cells"] = g.size().reindex(frames, fill_value=0).to_numpy(int)
    covered = g["area"].sum().reindex(frames, fill_value=0).to_numpy(float)
    out["coverage"] = covered / (h * w * u.per_px**2)
    out["mean_speed"] = g["speed"].mean().reindex(frames).to_numpy(float) if len(cells) else np.nan
    for kind in ("division", "death"):
        hits = [e.frame for e in project.events if e.kind == kind]
        out[f"{kind}s"] = np.bincount(hits, minlength=len(frames)) if hits else 0
    return out


def event_table(project: Project) -> pd.DataFrame:
    u = Units.of(project)
    rows = [
        {
            "kind": e.kind, "frame": e.frame, "time": e.frame * u.per_frame,
            "track_id": e.track_id, "daughters": " ".join(map(str, e.daughters)),
            "x_px": round(e.x, 2), "y_px": round(e.y, 2), "confidence": e.confidence,
            "source": e.source,
        }
        for e in project.events
    ]  # fmt: skip
    return pd.DataFrame(
        rows, columns=["kind", "frame", "time", "track_id", "daughters", "x_px", "y_px",
                       "confidence", "source"],
    )  # fmt: skip


def ensemble_msd(cells: pd.DataFrame, per_frame: float, max_lag: int | None = None) -> pd.DataFrame:
    """MSD averaged over tracks, with its standard error."""
    curves = []
    tracks = [g for _, g in cells.groupby("track_id") if len(g) >= MIN_MSD_POINTS]
    if not tracks:
        return pd.DataFrame(columns=["lag", "msd", "sem", "tracks"])
    max_lag = max_lag or max(3, int(np.median([len(g) for g in tracks])) // 2)
    for g in tracks:
        curves.append(msd(g[["x", "y"]].to_numpy(), g["frame"].to_numpy(int), max_lag))
    data = np.array(curves)
    n = np.isfinite(data).sum(0)
    keep = n >= 2
    data, n = data[:, keep], n[keep]
    lags = np.arange(1, max_lag + 1)[keep] * per_frame
    return pd.DataFrame(
        {"lag": lags, "msd": np.nanmean(data, 0), "sem": np.nanstd(data, 0, ddof=1) / np.sqrt(n),
         "tracks": n}
    )  # fmt: skip


def summary(project: Project, tracks: pd.DataFrame, frames: pd.DataFrame) -> dict:
    """Headline numbers of one movie."""
    u = Units.of(project)
    cell_time = float(frames["cells"].sum() * u.per_frame)
    hours = cell_time / 60 if u.time == "min" else np.nan
    divisions, deaths = int(frames["divisions"].sum()), int(frames["deaths"].sum())

    def middle(column: str) -> float | None:
        values = tracks[column].dropna() if column in tracks else pd.Series(dtype=float)
        return float(values.median()) if len(values) else None

    return {
        "tracks": len(tracks), "cells_first": int(frames["cells"].iloc[0]),
        "cells_last": int(frames["cells"].iloc[-1]), "divisions": divisions, "deaths": deaths,
        "median_speed": middle("mean_speed"), "median_directionality": middle("directionality"),
        "median_area": middle("mean_area"), "median_cycle_time": middle("cycle_time"),
        "median_track_length": middle("n_cells"),
        "divisions_per_100_cell_hours": 100 * divisions / hours if hours else None,
        "deaths_per_100_cell_hours": 100 * deaths / hours if hours else None,
        "manual_edits": project.meta["edit_index"],
        "units": {"length": u.length, "time": u.time},
    }  # fmt: skip


# Comparing conditions


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference (b minus a), corrected for small samples."""
    na, nb = len(a), len(b)
    spread = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if not spread:
        return float("nan")
    return float((b.mean() - a.mean()) / spread * (1 - 3 / (4 * (na + nb) - 9)))


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values."""
    order = np.argsort(p)
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out.tolist()


def compare(projects: list[Project], metric: str = "mean_speed", level: str = "movie") -> dict:
    """Compare a track metric between the conditions of several projects.

    ``level="movie"`` treats each movie as one replicate, the sound choice, because
    cells in one dish are not independent. ``level="cell"`` pools cells and exaggerates
    significance; the result then carries a warning.
    """
    if level not in ("movie", "cell"):
        raise ValueError("level must be 'movie' or 'cell'")
    units = {(u.length, u.time) for u in map(Units.of, projects)}
    if len(units) > 1:
        raise ValueError("some movies are calibrated and some are not; set their pixel size first")
    groups: dict[str, list[dict]] = {}
    for p in projects:
        table = track_table(p)
        if metric not in table or not pd.api.types.is_numeric_dtype(table[metric]):
            raise ValueError(f"'{metric}' is not a numeric track measurement")
        values = table[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        groups.setdefault(p.condition or "No condition", []).append(
            {"project": p.name, "values": values}
        )
    samples = {
        name: np.array([m["values"].mean() for m in movies if len(m["values"])])
        if level == "movie"
        else np.concatenate([m["values"] for m in movies])
        for name, movies in groups.items()
    }
    warnings = []
    if level == "cell":
        warnings.append(
            "Cells from one movie are not independent, so these p-values are too small. "
            "Use movies as replicates for any claim."
        )
    small = [k for k, v in samples.items() if len(v) < 3]
    if small:
        warnings.append(
            f"Fewer than 3 {level}s in: {', '.join(small)}. No test was made with them."
        )
    usable = {k: v for k, v in samples.items() if len(v) >= 3}
    pairs: list[dict] = []
    overall = None
    if len(usable) >= 2:
        for a, b in combinations(usable, 2):
            x, y = usable[a], usable[b]
            same = np.ptp(np.concatenate([x, y])) == 0
            pairs.append(
                {
                    "a": a, "b": b, "difference": float(y.mean() - x.mean()),
                    "hedges_g": hedges_g(x, y),
                    "p": 1.0 if same else float(stats.ttest_ind(x, y, equal_var=False).pvalue),
                }
            )  # fmt: skip
        for pair, adjusted in zip(pairs, holm([q["p"] for q in pairs]), strict=True):
            pair["p_adjusted"] = adjusted
        if len(usable) > 2:
            overall = {"test": "Kruskal-Wallis", "p": float(stats.kruskal(*usable.values()).pvalue)}
    return {
        "metric": metric, "unit": Units.of(projects[0]).label(metric) if projects else "",
        "level": level, "test": "Welch t-test, Holm-adjusted", "overall": overall, "pairs": pairs,
        "warnings": warnings,
        "groups": [
            {
                "condition": name, "n_movies": len(movies),
                "n_cells": int(sum(len(m["values"]) for m in movies)), "n": len(samples[name]),
                "mean": float(samples[name].mean()) if len(samples[name]) else None,
                "sd": float(samples[name].std(ddof=1)) if len(samples[name]) > 1 else None,
                "movies": [
                    {"project": m["project"],
                     "mean": float(m["values"].mean()) if len(m["values"]) else None,
                     "values": m["values"].round(5).tolist()}
                    for m in movies
                ],
            }
            for name, movies in groups.items()
        ],
    }  # fmt: skip
