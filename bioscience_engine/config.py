"""Validated settings for a run. The same object drives the app, API and CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Section(BaseModel):
    # Unknown names are errors: a misspelt setting must never be ignored silently.
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class PreprocessConfig(_Section):
    projection: Literal["max", "mean", "slice"] = Field(
        "max", description="How a z-stack becomes one image."
    )
    z_slice: int = Field(0, ge=0, description="Slice to use when projection is 'slice'.")
    bleach_correction: bool = Field(
        False, description="Scale each frame so its foreground matches the first frame."
    )
    background_radius_px: float = Field(
        0.0, ge=0, description="Subtract background wider than this radius. 0 turns it off."
    )
    denoise: Literal["none", "gaussian", "median"] = "gaussian"
    denoise_sigma_px: float = Field(1.0, ge=0, le=20)
    drift_correction: bool = Field(
        False,
        description="Estimate stage drift and remove it from track positions. "
        "Pixels are never resampled.",
    )


class SegmentationConfig(_Section):
    method: str = Field("nuclei", description="A name from `bio models list`.")
    channel: int = Field(0, ge=0, description="Channel to segment.")
    seed_channel: int | None = Field(
        None, ge=0, description="Nucleus channel for whole-cell methods. Empty: same channel."
    )
    diameter_px: float | None = Field(
        None, gt=2, description="Typical nucleus diameter. Empty: estimated from the image."
    )
    sensitivity: float = Field(
        0.5, ge=0, le=1, description="Higher finds dimmer objects and more false ones."
    )
    split: float = Field(
        0.5, ge=0, le=1, description="Higher separates touching objects more readily."
    )
    seeds: Literal["classical", "stardist"] = Field(
        "classical", description="What finds the nuclei for the 'cells' method."
    )
    min_area_px: int | None = Field(None, ge=0, description="Empty: scaled from the diameter.")
    max_area_px: int | None = Field(None, gt=0, description="Empty: no upper limit.")
    exclude_border: bool = Field(False, description="Drop objects that touch the image edge.")
    accept_noncommercial_weights: bool = Field(
        False, description="Required before any model with non-commercial weights will run."
    )

    @model_validator(mode="after")
    def _areas(self) -> SegmentationConfig:
        if self.min_area_px and self.max_area_px and self.min_area_px >= self.max_area_px:
            raise ValueError("min_area_px must be smaller than max_area_px")
        return self


class TrackingConfig(_Section):
    method: Literal["global", "lap"] = "global"
    max_distance_px: float | None = Field(
        None, gt=0, description="Furthest a cell can move in one frame. Empty: estimated."
    )
    max_gap: int = Field(2, ge=0, le=10, description="Frames a cell may go missing.")
    repair_merges: bool = Field(
        True, description="Split an object that was two cells just before and just after."
    )
    divisions: bool = True
    division_cost: float = Field(
        1.0, ge=0, description="Higher demands stronger evidence for a division."
    )
    min_track_length: int = Field(1, ge=1, description="Drop shorter tracks without relatives.")
    window: int = Field(40, ge=5, description="Frames solved together by the global tracker.")


class EventConfig(_Section):
    detect_death: bool = True
    min_confidence: float = Field(0.5, ge=0, le=1)


class Config(_Section):
    """Everything needed to repeat a run."""

    pixel_size_um: float | None = Field(None, gt=0, description="Overrides the file.")
    frame_interval_s: float | None = Field(None, gt=0, description="Overrides the file.")
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    events: EventConfig = Field(default_factory=EventConfig)

    def digest(self) -> str:
        """Short stable hash: equal settings give equal digests."""
        blob = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Config:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def updated(self, **sections: dict[str, Any] | Any) -> Config:
        """A copy with changes, e.g. ``cfg.updated(tracking={"max_gap": 3})``."""
        data = self.model_dump()
        for key, value in sections.items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key].update(value)
            else:
                data[key] = value
        return Config.model_validate(data)


PRESETS: dict[str, dict[str, Any]] = {
    "nuclei": {
        "title": "Fluorescent nuclei",
        "description": "DAPI, Hoechst, H2B-GFP and similar. Works offline.",
        "config": Config(),
    },
    "cells": {
        "title": "Whole cells with bright nuclei",
        "description": "A stain that fills the cell and is brightest in the nucleus.",
        "config": Config().updated(segmentation={"method": "cells"}),
    },
    "cells_dl": {
        "title": "Whole cells (deep learning)",
        "description": "StarDist finds the nuclei, then each grows over its cell body. "
        "Try it when the plain whole-cell preset joins neighbours.",
        "config": Config().updated(segmentation={"method": "cells", "seeds": "stardist"}),
    },
    "stardist": {
        "title": "Crowded nuclei (deep learning)",
        "description": "StarDist, best when nuclei touch. Downloads a 5 MB model once.",
        "config": Config().updated(segmentation={"method": "stardist"}),
    },
}
