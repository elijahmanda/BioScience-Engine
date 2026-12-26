"""Files for other tools."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import analysis
from .preprocess import project as flatten
from .project import Project
from .tracks import write_ctc

KINDS = {
    "csv": "Tables as CSV files",
    "xlsx": "Tables as one Excel workbook",
    "labels": "Label movie as OME-TIFF; pixel value is the track id",
    "ctc": "Cell Tracking Challenge result folder",
    "training": "Image and mask pairs for training a segmentation model",
    "html": "Report to read in a browser",
    "pdf": "Report as PDF",
}


def tables(project: Project) -> dict[str, pd.DataFrame]:
    """Every table, with units in the column names."""
    cells = analysis.cell_table(project)
    u = analysis.Units.of(project)
    named = {
        "tracks": analysis.track_table(project, cells),
        "cells": cells,
        "frames": analysis.frame_table(project, cells),
        "events": analysis.event_table(project),
    }
    return {
        name: table.rename(columns={c: f"{c} ({unit})" for c in table if (unit := u.label(str(c)))})
        for name, table in named.items()
    }


def about(project: Project) -> pd.DataFrame:
    """What is needed to repeat the analysis."""
    meta = project.meta
    rows = {
        "project": project.name, "condition": project.condition, "created": meta["created"],
        "movie": meta["movie"]["path"], "movie sha256": meta["movie"]["sha256"],
        "pixel size (µm)": project.pixel_size_um or "not set",
        "frame interval (s)": project.frame_interval_s or "not set",
        "manual edits": meta["edit_index"], "settings digest": meta["config_digest"],
        **{f"version: {k}": v for k, v in meta["software"].items()},
        "settings": json.dumps(meta["config"]),
    }  # fmt: skip
    return pd.DataFrame({"item": list(rows), "value": [str(v) for v in rows.values()]})


def export(project: Project, kind: str, folder: str | Path) -> Path:
    """Write one kind of export into ``folder`` and return the file or folder made."""
    if kind not in KINDS:
        raise ValueError(f"unknown export '{kind}'; choose from {', '.join(KINDS)}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in project.name) or "project"
    if kind == "csv":
        out = folder / f"{name}-tables"
        out.mkdir(exist_ok=True)
        for title, table in {**tables(project), "about": about(project)}.items():
            # The byte-order mark makes Excel read µ correctly.
            table.to_csv(out / f"{title}.csv", index=False, encoding="utf-8-sig")
        return out
    if kind == "xlsx":
        out = folder / f"{name}.xlsx"
        with pd.ExcelWriter(out, engine="openpyxl") as book:
            for title, table in {**tables(project), "about": about(project)}.items():
                if len(table) > 1_048_575:
                    raise ValueError(f"'{title}' has too many rows for Excel; export CSV instead")
                table.to_excel(book, sheet_name=title, index=False, freeze_panes=(1, 0))
        return out
    if kind == "labels":
        from .io import write_ome_tiff

        out = folder / f"{name}-labels.ome.tif"
        write_ome_tiff(
            out, project.labels.stack(), "TYX", project.pixel_size_um, project.frame_interval_s
        )
        return out
    if kind == "ctc":
        out = folder / f"{name}-ctc"
        shutil.rmtree(out, ignore_errors=True)
        write_ctc(out, project.labels.stack(), project.tracks)
        return out
    if kind == "training":
        out = folder / f"{name}-training"
        for sub in ("images", "masks"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        channel = project.config.segmentation.channel
        for t in range(project.n_frames):
            stack = project.movie.stack(t, channel)
            image = stack[0] if len(stack) == 1 else flatten(stack, project.config.preprocess)
            # Consecutive ids per frame, as training tools expect.
            mask = np.unique(project.labels[t], return_inverse=True)[1].reshape(image.shape)
            if project.labels[t].min() > 0:
                mask = mask + 1
            tifffile.imwrite(out / "images" / f"t{t:04d}.tif", image, compression="zlib")
            tifffile.imwrite(
                out / "masks" / f"t{t:04d}.tif", mask.astype(np.uint16), compression="zlib"
            )
        return out
    from .report import write_report

    return write_report(project, folder / f"{name}-report.{kind}")
