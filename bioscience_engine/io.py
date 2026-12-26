"""Reading movies. Frames are read when asked for, so long movies fit in memory."""

from __future__ import annotations

import hashlib
import re
import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import numpy as np
import tifffile

TIFF_SUFFIXES = {".tif", ".tiff"}
IMAGE_SUFFIXES = TIFF_SUFFIXES | {".png", ".jpg", ".jpeg", ".bmp"}

_LENGTH_UM = {
    "m": 1e6, "cm": 1e4, "mm": 1e3, "µm": 1.0, "μm": 1.0, "um": 1.0, "micron": 1.0,
    "microns": 1.0, "\\u00b5m": 1.0, "nm": 1e-3, "å": 1e-4, "pm": 1e-6,
}  # fmt: skip
_TIME_S = {
    "ms": 1e-3, "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
    "min": 60.0, "h": 3600.0, "d": 86400.0,
}  # fmt: skip


class MovieError(ValueError):
    """The input cannot be read as a movie; the message says what to do."""


Shape = tuple[int, int, int, int, int]


@dataclass
class Movie:
    """A calibrated movie with axes time, channel, z, y, x."""

    name: str
    shape: tuple[int, int, int, int, int]
    dtype: np.dtype
    _read: Callable[[int, int], np.ndarray]
    pixel_size_um: float | None = None
    z_step_um: float | None = None
    frame_interval_s: float | None = None
    channel_names: list[str] = field(default_factory=list)
    source: str = ""
    axes: str | None = None  # set when the reader was told the axis order
    files: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.channel_names:
            self.channel_names = [f"Channel {i + 1}" for i in range(self.shape[1])]
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def n_frames(self) -> int:
        return self.shape[0]

    @property
    def n_channels(self) -> int:
        return self.shape[1]

    @property
    def n_z(self) -> int:
        return self.shape[2]

    def stack(self, t: int, c: int = 0) -> np.ndarray:
        """The ``(z, y, x)`` stack of one frame and channel, in the original dtype."""
        if not (0 <= t < self.shape[0] and 0 <= c < self.shape[1]):
            raise IndexError(f"frame {t}, channel {c} is outside {self.shape[:2]}")
        key = (t, c)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            data = self._read(t, c)
            if data.shape != self.shape[2:]:
                raise MovieError(
                    f"{self.name}: frame {t} is {data.shape}, expected {self.shape[2:]}. "
                    "All frames must be the same size."
                )
            self._cache[key] = data
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
            return data

    def calibrated(
        self, pixel_size_um: float | None = None, frame_interval_s: float | None = None
    ) -> Movie:
        """A copy whose calibration is overridden where values are given."""
        return replace(
            self,
            pixel_size_um=pixel_size_um or self.pixel_size_um,
            frame_interval_s=frame_interval_s or self.frame_interval_s,
        )

    def checksum(self) -> str:
        """SHA-256 of the source files, or of the pixels for in-memory movies."""
        digest = hashlib.sha256()
        if self.files:
            for path in self.files:
                with open(path, "rb") as handle:
                    while block := handle.read(1 << 20):
                        digest.update(block)
        else:
            for t in range(self.n_frames):
                for c in range(self.n_channels):
                    digest.update(np.ascontiguousarray(self.stack(t, c)).tobytes())
        return digest.hexdigest()

    @classmethod
    def from_array(cls, data: np.ndarray, axes: str = "TYX", name: str = "array", **meta) -> Movie:
        data = np.asarray(data)
        full = _to_tczyx(data, axes)
        return cls(name, full.shape, full.dtype, lambda t, c: full[t, c], **meta)


def _to_tczyx(data: np.ndarray, axes: str) -> np.ndarray:
    axes = _normalise_axes(axes, data.shape)
    order = [axes.index(a) for a in "TCZYX" if a in axes]
    data = data.transpose(order)
    for i, a in enumerate("TCZYX"):
        if a not in axes:
            data = np.expand_dims(data, i)
    return data


def _normalise_axes(axes: str, shape: tuple[int, ...]) -> str:
    """Map a file's axis letters onto TCZYX, treating an unlabelled stack as time."""
    axes = axes.upper()
    if len(axes) != len(shape):
        raise MovieError(f"axes '{axes}' do not fit an image with shape {shape}")
    if "S" in axes and "C" not in axes:
        axes = axes.replace("S", "C")
    for unknown in "QIR":
        while unknown in axes:
            target = next((a for a in "TZC" if a not in axes), None)
            if target is None:
                raise MovieError(f"cannot interpret axes '{axes}'")
            axes = axes.replace(unknown, target, 1)
    if set(axes) - set("TCZYX") or len(set(axes)) != len(axes) or not {"Y", "X"} <= set(axes):
        raise MovieError(f"unsupported axes '{axes}'; pass axes using the letters TCZYX")
    return axes


def natural_key(path: Path) -> list:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def _ome_calibration(xml: str) -> dict:
    out: dict = {}
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return out
    pixels = next((e for e in root.iter() if e.tag.endswith("}Pixels") or e.tag == "Pixels"), None)
    if pixels is None:
        return out

    def scaled(name: str, units: dict[str, float], default: str) -> float | None:
        value = pixels.get(name)
        factor = units.get(pixels.get(name + "Unit", default).lower())
        try:
            number = float(value) * factor if value and factor else 0.0
        except ValueError:
            return None
        return number if number > 0 else None

    out["pixel_size_um"] = scaled("PhysicalSizeX", _LENGTH_UM, "µm")
    out["z_step_um"] = scaled("PhysicalSizeZ", _LENGTH_UM, "µm")
    out["frame_interval_s"] = scaled("TimeIncrement", _TIME_S, "s")
    names = [e.get("Name") for e in pixels if e.tag.split("}")[-1] == "Channel"]
    if names and all(names):
        out["channel_names"] = names
    return out


def _tiff_calibration(tif: tifffile.TiffFile) -> dict:
    if tif.ome_metadata:
        return _ome_calibration(tif.ome_metadata)
    out: dict = {}
    ij = tif.imagej_metadata or {}
    if ij:
        factor = _LENGTH_UM.get(str(ij.get("unit", "")).lower())
        tag = getattr(tif.pages[0], "tags", {}).get("XResolution")
        if factor and tag and tag.value[0]:
            out["pixel_size_um"] = tag.value[1] / tag.value[0] * factor
        if factor and ij.get("spacing"):
            out["z_step_um"] = float(ij["spacing"]) * factor
        interval = ij.get("finterval")
        if interval:
            out["frame_interval_s"] = float(interval) * _TIME_S.get(
                str(ij.get("tunit", "s")).lower(), 1.0
            )
    return out


def _open_tiff(path: Path, axes: str | None) -> Movie:
    try:
        tif = tifffile.TiffFile(path)
        series = tif.series[0]
        shape, dtype = series.shape, series.dtype
        ax = _normalise_axes(axes or series.axes, shape)
        meta = _tiff_calibration(tif)
        n_pages = len(series.pages)
    except (tifffile.TiffFileError, IndexError, OSError) as err:
        raise MovieError(f"{path.name} is not a readable TIFF: {err}") from err
    sizes = {a: shape[i] for i, a in enumerate(ax)}
    full = tuple(sizes.get(a, 1) for a in "TCZYX")
    outer = [a for a in ax if a not in "YX"]
    paged = ax.endswith("YX") and n_pages == int(np.prod([sizes[a] for a in outer] or [1]))

    if paged:

        def read(t: int, c: int) -> np.ndarray:
            planes = []
            for z in range(full[2]):
                where = {"T": t, "C": c, "Z": z}
                index = 0
                for a in outer:
                    index = index * sizes[a] + where[a]
                page = series.pages[index]
                planes.append(
                    page.asarray() if page is not None else np.zeros(full[3:], dtype=dtype)
                )
            return np.stack(planes)
    else:
        whole = _to_tczyx(series.asarray(), ax)

        def read(t: int, c: int) -> np.ndarray:
            return whole[t, c]

    names = meta.pop("channel_names", [])
    if len(names) != full[1]:
        names = []
    return Movie(
        path.name.split(".")[0], cast(Shape, full), np.dtype(dtype), read,
        channel_names=names, source=str(path), files=[path], **meta,
    )  # fmt: skip


def _read_image(path: Path) -> np.ndarray:
    try:
        if path.suffix.lower() in TIFF_SUFFIXES:
            return tifffile.imread(path)
        from PIL import Image

        with Image.open(path) as img:
            if img.mode in ("1", "P", "RGBA", "LA", "CMYK"):
                return np.asarray(img.convert("RGB" if img.mode != "1" else "L"))
            return np.asarray(img)
    except Exception as err:
        size = path.stat().st_size if path.exists() else 0
        why = "the file is empty" if size == 0 else str(err)
        raise MovieError(f"cannot read {path.name}: {why}") from err


_TOKENS = {
    "T": re.compile(r"(?:^|[_\-. ])(?:t|time|frame)[_\-]?(\d+)", re.I),
    "C": re.compile(r"(?:^|[_\-. ])(?:c|ch|channel|w)[_\-]?(\d+)", re.I),
    "Z": re.compile(r"(?:^|[_\-. ])z[_\-]?(\d+)", re.I),
}


def _open_folder(folder: Path) -> Movie:
    files = sorted(
        (p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()),
        key=natural_key,
    )
    if not files:
        raise MovieError(f"no images found in {folder}")
    first = _read_image(files[0])
    name = folder.name if not folder.name.isdigit() else f"{folder.parent.name}-{folder.name}"
    meta: dict = {"source": str(folder), "files": files}
    if files[0].suffix.lower() in TIFF_SUFFIXES:
        with tifffile.TiffFile(files[0]) as tif:
            meta.update({k: v for k, v in _tiff_calibration(tif).items() if k != "channel_names"})

    if first.ndim == 2:
        # Names such as img_t001_c2_z03.tif put channels and slices in separate files.
        index: dict[tuple[int, int, int], Path] = {}
        axes_found = {
            a: [m.group(1) if (m := rx.search(p.stem)) else None for p in files]
            for a, rx in _TOKENS.items()
        }
        multi = any(None not in axes_found[a] and len(set(axes_found[a])) > 1 for a in ("C", "Z"))
        if multi:
            level = {
                a: {v: i for i, v in enumerate(sorted({v for v in vals if v}, key=int))}
                if None not in vals
                else {}
                for a, vals in axes_found.items()
            }
            for i, p in enumerate(files):
                key = tuple(level[a][axes_found[a][i]] if level[a] else 0 for a in "TCZ")
                index[key] = p  # type: ignore[index]
            nt, nc, nz = (max(k[i] for k in index) + 1 for i in range(3))
            if len(index) != len(files) or len(index) != nt * nc * nz:
                raise MovieError(
                    f"{folder.name}: file names look like time/channel/z tokens but "
                    f"{len(files)} files do not fill {nt}x{nc}x{nz}. Save as one OME-TIFF instead."
                )
        else:
            index = {(t, 0, 0): p for t, p in enumerate(files)}
            nt, nc, nz = len(files), 1, 1

        def read(t: int, c: int) -> np.ndarray:
            planes = [_read_image(index[t, c, z]) for z in range(nz)]
            if any(p.shape != first.shape for p in planes):
                raise MovieError(f"{name}: frame {t} has a different size from the first frame")
            return np.stack(planes)

        return Movie(name, cast(Shape, (nt, nc, nz, *first.shape)), first.dtype, read, **meta)

    if first.ndim == 3:
        # RGB images are three channels; any other 3D file is a z-stack.
        is_rgb = first.shape[-1] in (3, 4)
        frame = np.moveaxis(first, -1, 0) if is_rgb else first
        shape = (len(files), len(frame), 1, *frame.shape[1:]) if is_rgb else (
            len(files), 1, *frame.shape)  # fmt: skip

        def read3(t: int, c: int) -> np.ndarray:
            data = _read_image(files[t])
            return data[None, ..., c] if is_rgb else data

        return Movie(name, shape, first.dtype, read3, **meta)  # type: ignore[arg-type]
    raise MovieError(f"{files[0].name} has {first.ndim} dimensions; save the movie as OME-TIFF")


def open_movie(
    path: str | Path,
    *,
    axes: str | None = None,
    pixel_size_um: float | None = None,
    frame_interval_s: float | None = None,
) -> Movie:
    """Open a TIFF/OME-TIFF file, a single image, or a folder with one image per frame."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"no such file or folder: {path}")
    if path.is_dir():
        movie = _open_folder(path)
    elif path.suffix.lower() in TIFF_SUFFIXES:
        movie = _open_tiff(path, axes)
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        data = _read_image(path)
        movie = Movie.from_array(data, "YX" if data.ndim == 2 else "YXC", path.stem)
        movie.source, movie.files = str(path), [path]
    else:
        raise MovieError(
            f"'{path.suffix}' files are not supported. Export as OME-TIFF from your "
            "microscope software or Fiji (Bio-Formats)."
        )
    if movie.dtype.kind not in "uif":
        raise MovieError(f"unsupported pixel type {movie.dtype}")
    movie.axes = axes
    return movie.calibrated(pixel_size_um, frame_interval_s)


def write_ome_tiff(
    path: str | Path,
    data: np.ndarray,
    axes: str = "TYX",
    pixel_size_um: float | None = None,
    frame_interval_s: float | None = None,
    channel_names: list[str] | None = None,
) -> None:
    """Write calibrated OME-TIFF that Fiji, napari and QuPath can open."""
    meta: dict = {"axes": axes}
    if pixel_size_um:
        meta.update(
            PhysicalSizeX=pixel_size_um, PhysicalSizeY=pixel_size_um,
            PhysicalSizeXUnit="µm", PhysicalSizeYUnit="µm",
        )  # fmt: skip
    if frame_interval_s:
        meta.update(TimeIncrement=frame_interval_s, TimeIncrementUnit="s")
    if channel_names and "C" in axes:
        meta["Channel"] = {"Name": channel_names}
    tifffile.imwrite(
        path, data, ome=True, metadata=meta, photometric="minisblack",
        compression="zlib", bigtiff=data.nbytes > 2**31,
    )  # fmt: skip
