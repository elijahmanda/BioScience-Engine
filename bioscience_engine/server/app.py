"""The local web server behind the browser app."""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from scipy import ndimage as ndi
from starlette.background import BackgroundTask

from .. import __version__, analysis, datasets, segmentation
from ..batch import Item, find_movies, free_folder
from ..config import PRESETS, Config, PreprocessConfig
from ..editing import EditError, Editor
from ..export import KINDS, export
from ..io import IMAGE_SUFFIXES, open_movie
from ..pipeline import segment_one
from ..project import SUFFIX, Project, analyze
from ..report import CAUTIONS, lineage_layout, methods_text
from .frames import Display, Recent, pack_labels, thumbnail
from .jobs import Jobs, Tell
from .security import LOCAL, Guard

Given = Annotated[str, Query(min_length=1)]
STATIC = Path(__file__).parent / "static"
OPS = {
    "paint", "outline", "erase", "cut", "delete", "fill_gaps", "merge", "split_track", "swap",
    "set_parent", "mark_division", "set_class", "add_death", "review_event",
}  # fmt: skip


class AnalyzeRequest(BaseModel):
    path: str
    axes: str | None = None
    name: str = Field("", max_length=120)
    condition: str = Field("", max_length=120)
    config: dict[str, Any] = {}


class BatchRequest(BaseModel):
    items: list[AnalyzeRequest] = Field(min_length=1)
    config: dict[str, Any] = {}


class PreviewRequest(BaseModel):
    path: str
    axes: str | None = None
    frame: int = Field(0, ge=0)
    config: dict[str, Any] = {}


class DetailsRequest(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    condition: str | None = Field(None, max_length=120)
    pixel_size_um: float | None = None
    frame_interval_s: float | None = None


class EditRequest(BaseModel):
    op: str
    args: dict[str, Any] = {}


def clean(value: Any) -> Any:
    """JSON has no NaN; a missing number becomes null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def columns(table: pd.DataFrame) -> dict[str, list]:
    out = {}
    for name in table:
        values = table[name]
        if pd.api.types.is_float_dtype(values):
            values = values.map(lambda v: float(f"{v:.6g}"))
        out[str(name)] = clean(values.tolist())
    return out


def outline_table(project: Project, frames: list[int]) -> dict[str, list]:
    """Centre and size of every cell in some frames, for trails and picking."""
    out: dict[str, list] = {"frame": [], "track": [], "x": [], "y": [], "area": []}
    for t in frames:
        labels, ids = project.labels[t], project.present(t)
        if not len(ids):
            continue
        area = np.bincount(labels.ravel())[ids]
        yx = np.array(ndi.center_of_mass(np.ones(labels.shape, np.uint8), labels, ids))
        out["frame"] += [t] * len(ids)
        out["track"] += ids.tolist()
        out["y"] += yx[:, 0].round(2).tolist()
        out["x"] += yx[:, 1].round(2).tolist()
        out["area"] += area.tolist()
    return out


class Workspace:
    """The folder that holds projects, and what is open in memory."""

    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs = Jobs()
        self._projects = Recent(8)
        self._movies = Recent(4)

    def folder(self, project_id: str) -> Path:
        folder = self.root / project_id
        # Only a direct child of the workspace can be named.
        if (
            folder.parent != self.root
            or folder.suffix != SUFFIX
            or Path(project_id).name != project_id
            or not (folder / "project.json").exists()
        ):
            raise HTTPException(404, f"There is no project '{project_id}'.")
        return folder

    def project(self, project_id: str) -> Project:
        folder = self.folder(project_id)
        return self._projects.get(project_id, lambda: Project.open(folder))

    def drop(self, project_id: str) -> None:
        self._projects.drop(project_id)
        self._projects.drop((project_id, "display"))

    def display(self, project_id: str) -> Display:
        p = self.project(project_id)
        return self._movies.get(
            ("project", project_id), lambda: Display(p.movie, p.config.preprocess)
        )

    def movie(self, path: str, axes: str | None, z: str = "max") -> Display:
        how = (
            PreprocessConfig(projection="slice", z_slice=int(z))
            if z.isdigit()
            else PreprocessConfig(projection="mean" if z == "mean" else "max")
        )
        source = Path(path).expanduser()
        stamp = source.stat().st_mtime_ns if source.exists() else 0
        movie = self._movies.get((str(source), axes, stamp), lambda: open_movie(source, axes=axes))
        return self._movies.get((str(source), axes, stamp, z), lambda: Display(movie, how))

    def listing(self) -> list[dict]:
        out = []
        for folder in self.root.glob(f"*{SUFFIX}"):
            try:
                meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
                out.append(card(folder.name, meta))
            except (OSError, ValueError, KeyError):
                continue  # not a readable project; the others still matter
        return sorted(out, key=lambda c: c["modified"], reverse=True)


def card(project_id: str, meta: dict) -> dict:
    movie, events = meta["movie"], meta["events"]
    return {
        "id": project_id, "name": meta["name"], "condition": meta["condition"],
        "created": meta["created"], "modified": meta.get("modified", meta["created"]),
        "frames": movie["shape"][0], "height": movie["shape"][3], "width": movie["shape"][4],
        "channels": movie["shape"][1], "tracks": len(meta["tracks"]),
        "divisions": sum(e["kind"] == "division" for e in events),
        "deaths": sum(e["kind"] == "death" for e in events), "edits": meta["edit_index"],
        "calibrated": bool(movie["pixel_size_um"] and movie["frame_interval_s"]),
    }  # fmt: skip


def movie_info(path: str, display: Display) -> dict:
    m = display.movie
    return {
        "path": path, "name": m.name, "frames": m.n_frames, "channels": display.channels,
        "z": m.n_z, "height": m.shape[3], "width": m.shape[4], "dtype": str(m.dtype),
        "pixel_size_um": m.pixel_size_um, "z_step_um": m.z_step_um,
        "frame_interval_s": m.frame_interval_s,
    }  # fmt: skip


def state(project_id: str, project: Project) -> dict:
    """Everything about a project that an edit can change."""
    editor = Editor(project)
    return {
        "card": card(project_id, project.meta),
        "tracks": [vars(t) for t in project.tracks],
        "events": [vars(e) for e in project.events],
        "lineage": lineage_layout(project),
        "can_undo": editor.can_undo, "can_redo": editor.can_redo, "edit_index": editor.index,
    }  # fmt: skip


def create_app(workspace: Path, token: str, hosts: set[str] | None = LOCAL) -> FastAPI:
    app = FastAPI(title="BioScience Engine", version=__version__, docs_url=None, redoc_url=None)
    ws = Workspace(workspace)
    app.state.workspace = ws
    app.add_middleware(Guard, token=token, hosts=hosts)

    def problem(status: int):
        async def handler(_: Request, err: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(err)}, status)

        return handler

    for kind, status in (
        (EditError, 422), (FileNotFoundError, 404), (PermissionError, 403), (IndexError, 404),
        (OSError, 400), (ValueError, 400), (RuntimeError, 409),
    ):  # fmt: skip
        app.add_exception_handler(kind, problem(status))

    def answer(value: Any) -> JSONResponse:
        return JSONResponse(clean(value))

    def pixels(data: bytes) -> Response:
        return Response(data, media_type="application/octet-stream")

    def settings(data: dict) -> Config:
        try:
            return Config.model_validate(data)
        except ValidationError as err:
            why = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}" for e in err.errors()
            )
            raise HTTPException(422, why) from err

    # What this installation can do

    @app.get("/api/info")
    def info():
        segmentation.get_method("nuclei")
        return answer(
            {
                "version": __version__, "workspace": str(ws.root), "home": str(Path.home()),
                "presets": [
                    {"id": k, "title": p["title"], "description": p["description"],
                     "config": p["config"].model_dump()}
                    for k, p in PRESETS.items()
                ],
                "schema": Config.model_json_schema(),
                "methods": [
                    {"name": m.name, "title": m.title, "description": m.description,
                     "code_licence": m.code_licence, "weights_licence": m.weights_licence,
                     "ready": m.is_ready(), "noncommercial": m.noncommercial,
                     "deep_learning": m.deep_learning}
                    for m in segmentation.METHODS.values()
                ],
                "exports": KINDS, "cautions": CAUTIONS,
            }
        )  # fmt: skip

    @app.post("/api/models/stardist")
    def get_model():
        def work(tell: Tell) -> dict:
            tell("Downloading StarDist", 0.1)
            segmentation.stardist.download()
            return {}

        return ws.jobs.add("model", "StarDist model", work)

    # Choosing a movie

    @app.get("/api/browse")
    def browse(folder: str = ""):
        here = Path(folder or Path.home()).expanduser().resolve()
        if not here.is_dir():
            raise HTTPException(404, f"There is no folder {here}.")
        folders, files = [], []
        for entry in sorted(here.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    folders.append({"name": entry.name, "path": str(entry)})
                elif entry.suffix.lower() in IMAGE_SUFFIXES:
                    size = entry.stat().st_size
                    files.append({"name": entry.name, "path": str(entry), "bytes": size})
            except OSError:
                continue
        parent = str(here.parent) if here.parent != here else None
        return {"folder": str(here), "parent": parent, "folders": folders, "files": files}

    @app.put("/api/uploads/{upload}/{filename}")
    async def upload_file(upload: str, filename: str, request: Request):
        if not re.fullmatch(r"[a-z0-9]{8,32}", upload):
            raise HTTPException(400, "Bad upload id.")
        name = re.sub(r"[^\w.\- ()]", "_", Path(filename).name).lstrip(".")
        if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
            raise HTTPException(
                415, f"{filename} is not a supported image. Use TIFF, OME-TIFF, PNG or JPEG."
            )
        folder = ws.root / "movies" / upload
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / (name + ".part")
        try:
            with open(partial, "wb") as out:
                async for block in request.stream():
                    out.write(block)
            partial.replace(folder / name)
        finally:
            partial.unlink(missing_ok=True)
        many = sum(1 for p in folder.iterdir() if p.suffix != ".part") > 1
        return {"path": str(folder if many else folder / name)}

    @app.get("/api/movie")
    def movie(path: Given, axes: str | None = None, z: str = "max"):
        return answer(movie_info(path, ws.movie(path, axes, z)))

    @app.get("/api/movie/image")
    def movie_image(path: Given, t: int, c: int = 0, axes: str | None = None, z: str = "max"):
        return pixels(ws.movie(path, axes, z).frame(t, c))

    @app.post("/api/movie/preview")
    def preview(request: PreviewRequest):
        config = settings(request.config)
        source = ws.movie(request.path, request.axes).movie
        labels, _ = segment_one(source, config, request.frame)
        areas = np.bincount(labels.ravel())[1:]
        areas = areas[areas > 0]
        head = {
            "X-Cells": str(len(areas)),
            "X-Median-Area": f"{np.median(areas):.0f}" if len(areas) else "0",
        }
        return Response(pack_labels(labels), media_type="application/octet-stream", headers=head)

    # Work

    def start(item: AnalyzeRequest, config: Config) -> dict:
        source = open_movie(item.path, axes=item.axes)
        name = item.name.strip() or source.name

        def work(tell: Tell) -> dict:
            folder = free_folder(ws.root, name)
            project = analyze(source, folder, config, condition=item.condition, progress=tell)
            if name != project.name:
                project.set_details(name=name)
            return {"project": folder.name}

        return ws.jobs.add("analysis", name, work)

    @app.post("/api/analyze")
    def analyze_movie(request: AnalyzeRequest):
        return start(request, settings(request.config))

    @app.post("/api/batch")
    def analyze_batch(request: BatchRequest):
        config = settings(request.config)
        jobs, problems = [], []
        for item in request.items:
            try:
                jobs.append(start(item, config))
            except (OSError, ValueError) as err:
                problems.append({"path": item.path, "error": str(err)})
        return {"jobs": jobs, "problems": problems}

    @app.get("/api/batch/find")
    def batch_find(path: Given):
        def row(item: Item) -> dict:
            stem = item.name or item.movie.name.split(".")[0]
            return {"path": str(item.movie), "name": stem, "condition": item.condition}

        return [row(i) for i in find_movies(Path(path).expanduser())]

    @app.get("/api/jobs")
    def list_jobs():
        return ws.jobs.list()

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str):
        try:
            return ws.jobs.cancel(job_id)
        except KeyError:
            raise HTTPException(404, "There is no such job.") from None

    # Samples

    @app.get("/api/samples")
    def samples():
        return [
            {"id": d.name, "title": d.title, "description": d.description, "preset": d.preset,
             "credit": d.credit, "terms": d.terms, "real": not d.synthetic,
             "movies": [str(m) for m, _ in datasets.movies_of(d.name)],
             "pixel_size_um": d.pixel_size_um, "frame_interval_s": d.frame_interval_s}
            for d in datasets.DATASETS.values()
        ]  # fmt: skip

    @app.post("/api/samples/{name}")
    def get_sample(name: str):
        if name not in datasets.DATASETS:
            raise HTTPException(404, "There is no such sample.")
        data = datasets.DATASETS[name]

        def work(tell: Tell) -> dict:
            stage = "Generating" if data.synthetic else "Downloading"
            tell(stage, 0.02)
            found = datasets.fetch(name, progress=lambda share: tell(stage, 0.95 * share))
            return {"movies": [str(m) for m, _ in found]}

        return ws.jobs.add("sample", data.title, work)

    # Projects

    @app.get("/api/projects")
    def list_projects():
        return ws.listing()

    @app.get("/api/projects/{pid}")
    def get_project(pid: str):
        p = ws.project(pid)
        meta = p.meta
        try:
            channels, missing = ws.display(pid).channels, ""
        except (OSError, ValueError) as err:  # results stay usable when the movie has moved
            channels, missing = [], str(err)
        return answer(
            {
                **state(pid, p), "movie": meta["movie"], "movie_path": str(p.movie_path),
                "channels": channels, "missing": missing, "config": meta["config"],
                "config_digest": meta["config_digest"], "software": meta["software"],
                "run": meta["run"], "drift": meta["drift"], "folder": str(p.folder),
                "methods_text": methods_text(p), "has_truth": truth_for(p) is not None,
                "geometry": outline_table(p, list(range(p.n_frames))),
            }
        )  # fmt: skip

    @app.patch("/api/projects/{pid}")
    def change_details(pid: str, request: DetailsRequest):
        p = ws.project(pid)
        p.set_details(**request.model_dump(exclude_unset=True))
        ws._movies.drop(("project", pid))
        return get_project(pid)

    @app.delete("/api/projects/{pid}")
    def remove_project(pid: str):
        """Into the workspace's trash folder, never straight off the disk."""
        folder = ws.folder(pid)
        trash = ws.root / ".trash"
        trash.mkdir(exist_ok=True)
        target = trash / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}-{pid}"
        ws.drop(pid)
        ws._movies.drop(("project", pid))
        shutil.move(folder, target)
        return {"moved_to": str(target)}

    @app.get("/api/projects/{pid}/image/{t}/{c}")
    def project_image(pid: str, t: int, c: int):
        return pixels(ws.display(pid).frame(t, c))

    @app.get("/api/projects/{pid}/labels/{t}")
    def project_labels(pid: str, t: int):
        return pixels(pack_labels(ws.project(pid).labels[t]))

    @app.get("/api/projects/{pid}/thumb")
    def thumb(pid: str):
        p, shown = ws.project(pid), ws.display(pid)
        t = p.n_frames // 2
        return Response(
            thumbnail(shown, p.labels[t], t, p.config.segmentation.channel),
            media_type="image/png", headers={"Cache-Control": "private, max-age=86400"},
        )  # fmt: skip

    @app.post("/api/projects/{pid}/edit")
    def edit(pid: str, request: EditRequest):
        if request.op not in OPS:
            raise HTTPException(400, f"There is no edit called '{request.op}'.")
        return changed(pid, lambda e: getattr(e, request.op)(**request.args))

    @app.post("/api/projects/{pid}/undo")
    def undo(pid: str):
        return changed(pid, Editor.undo)

    @app.post("/api/projects/{pid}/redo")
    def redo(pid: str):
        return changed(pid, Editor.redo)

    def changed(pid: str, action: Callable[[Editor], Any]):
        p = ws.project(pid)
        with p.lock:
            editor = Editor(p)
            before = editor.index
            try:
                result = action(editor)
            except TypeError as err:
                raise HTTPException(400, f"Wrong arguments: {err}") from err
            step = max(before, editor.index)
            record = json.loads((editor.history / f"{step:06d}.json").read_text(encoding="utf-8"))
            frames = [f["t"] for f in record["frames"]]
            return answer(
                {**state(pid, p), "result": result, "frames": frames,
                 "geometry": outline_table(p, frames)}
            )  # fmt: skip

    @app.get("/api/projects/{pid}/edits")
    def edits(pid: str):
        return ws.project(pid).edits()

    @app.get("/api/projects/{pid}/analysis")
    def results(pid: str):
        p = ws.project(pid)
        cells = analysis.cell_table(p)
        tracks, frames = analysis.track_table(p, cells), analysis.frame_table(p, cells)
        u = analysis.Units.of(p)
        curve = analysis.ensemble_msd(cells, u.per_frame)
        slim = cells[[c for c in cells if c not in ("parent", "root", "generation", "cell_class")]]
        named = {"tracks": tracks, "frames": frames, "events": analysis.event_table(p)}
        names = {c for table in (*named.values(), cells) for c in table}
        return answer(
            {
                "summary": analysis.summary(p, tracks, frames) if len(tracks) else None,
                "units": {c: u.label(str(c)) for c in names if u.label(str(c))},
                "length": u.length, "time": u.time, "msd": columns(curve),
                **{k: columns(v) for k, v in named.items()}, "cells": columns(slim),
            }
        )  # fmt: skip

    @app.get("/api/projects/{pid}/score")
    def score(pid: str, truth: str = "", margin: int = 0):
        from .. import metrics
        from ..benchmark import HUH7_MARGIN, score_labels
        from ..tracks import read_ctc

        p = ws.project(pid)
        folder = Path(truth).expanduser() if truth else truth_for(p)
        if folder is None:
            raise HTTPException(404, "This movie has no known truth. Give a CTC truth folder.")
        if not truth and "Huh7" in str(folder):
            margin = HUH7_MARGIN
        labels, tracks = read_ctc(folder)
        seg = metrics.read_seg_truth(folder) if (folder / "SEG").is_dir() else None
        out = score_labels(p.labels.stack(), p.tracks, labels, tracks, seg, margin)
        return answer({**out, "truth": str(folder), "margin": margin})

    @app.get("/api/projects/{pid}/verify")
    def verify(pid: str):
        return {"unchanged": ws.project(pid).verify_input()}

    @app.get("/api/projects/{pid}/export/{kind}")
    def download(pid: str, kind: str):
        p = ws.project(pid)
        folder = Path(tempfile.mkdtemp(prefix="bio-export-"))
        try:
            with p.lock:
                made = export(p, kind, folder / "out")
            if made.is_dir():
                made = Path(shutil.make_archive(str(folder / made.name), "zip", made))
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        tidy = BackgroundTask(shutil.rmtree, folder, ignore_errors=True)
        return FileResponse(made, filename=made.name, background=tidy)

    @app.get("/api/compare")
    def compare(
        ids: Annotated[list[str], Query(min_length=1)], metric: str = "mean_speed",
        level: Literal["movie", "cell"] = "movie",
    ):  # fmt: skip
        return answer(analysis.compare([ws.project(i) for i in ids], metric, level))

    @app.get("/api/{rest:path}")
    def nothing(rest: str):
        raise HTTPException(404, f"There is nothing at /api/{rest}.")

    if STATIC.exists():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="app")
    return app


def truth_for(project: Project) -> Path | None:
    """Annotations next to a sample movie, in the Cell Tracking Challenge layout."""
    path = project.movie_path
    for folder in (path.with_name(path.name + "_GT"), path.with_name("01_GT")):
        # The second form is only for the single movie of a synthetic sample.
        single = folder.name != "01_GT" or path.name in ("movie.ome.tif", "01")
        if single and (folder / "TRA" / "man_track.txt").exists():
            return folder
    return None


def serve(workspace: Path, host: str = "127.0.0.1", port: int = 8420, browser: bool = True) -> None:
    import socket

    import uvicorn

    if not (STATIC / "index.html").exists():
        raise RuntimeError(
            "the browser app is not built; run `npm ci && npm run build` in frontend"
        )
    local = host in ("127.0.0.1", "localhost", "::1")
    if local:
        with socket.socket() as probe:
            taken = probe.connect_ex(("127.0.0.1", port)) == 0
        if taken:  # a second copy moves to a free port instead of failing
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
    # A fixed token is for development and tests only.
    token = os.environ.get("BIO_TOKEN") or secrets.token_urlsafe(24)
    shown = "127.0.0.1" if local else host
    url = f"http://{shown}:{port}/?token={token}"
    print(f"BioScience Engine {__version__}")
    print(f"Workspace  {Path(workspace).expanduser()}")
    print(f"Open       {url}", flush=True)
    if not local:
        print("Warning: other computers can reach this server. Anyone with the address above can "
              "read files on this one, and traffic is not encrypted.")  # fmt: skip
    if browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    app = create_app(Path(workspace), token, LOCAL if local else None)
    uvicorn.run(app, host=host, port=port, log_level="warning")
