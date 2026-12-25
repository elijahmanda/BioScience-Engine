"""Build the view-only online demo: the real front end over recorded synthetic projects.

    npm --prefix frontend ci && python tools/build_demo.py

Writes `site/`, a folder any static host can serve. Every movie in it is generated here.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import re
import subprocess
import tempfile
import zlib
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from fastapi.testclient import TestClient

from bioscience_engine import analysis
from bioscience_engine.config import PRESETS
from bioscience_engine.datasets import DATASETS
from bioscience_engine.project import analyze
from bioscience_engine.server.app import create_app
from bioscience_engine.synthetic import SyntheticConfig, simulate, write_sample

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
LEVELS = 40  # grey levels kept between black and white: the noise hides the steps
HEADER = 16
METRICS = re.search(
    r"METRICS = (\[[^\]]+\])", (ROOT / "frontend/src/screens/Compare.tsx").read_text("utf-8")
)


def movies() -> dict[str, tuple[str, SyntheticConfig]]:
    small = {"n_frames": 30, "size": 300, "n_cells": 14}
    main = DATASETS["synthetic-demo"].synthetic
    assert main
    out = {"control-1": ("control", main)}
    for i in (2, 3):
        out[f"control-{i}"] = ("control", SyntheticConfig(seed=70 + i, **small))
    for i in (1, 2, 3):
        changed = SyntheticConfig(
            seed=80 + i, **small, speed_px=3.4, death_rate=0.02, division_rate=0.006
        )
        out[f"treated-{i}"] = ("treated", changed)
    return out


def slug(address: str) -> str:
    """The rule of `recorded` in frontend/src/api.ts."""
    return re.sub(r"[^A-Za-z0-9.-]", "_", address)


class Recorder:
    def __init__(self, client: TestClient, out: Path, hide: Path):
        self.client, self.out, self.hide = client, out, hide

    def _get(self, address: str) -> bytes:
        r = self.client.get(f"/api/{address}")
        r.raise_for_status()
        return r.content

    def json(self, address: str, change=lambda body: body):
        text = self._get(address).decode()
        # The machine that built the demo is nobody's business.
        for private in (str(self.hide), str(Path.home())):
            text = text.replace(json.dumps(private)[1:-1], "/demo")
        body = change(json.loads(text))
        kept = json.dumps(body, separators=(",", ":"))
        (self.out / f"{slug(address)}.json").write_text(kept, "utf-8")
        return body

    def file(self, address: str, kind: str, change=lambda data: data) -> None:
        (self.out / f"{slug(address)}.{kind}").write_bytes(change(self._get(address)))


def coarse(channel: dict):
    """An 8-bit copy of a channel that looks the same, and the display levels that fit it."""
    base = channel["low"] - 0.25 * (channel["high"] - channel["low"])
    step = max((channel["high"] - channel["low"]) / LEVELS, 1e-9)

    def shrink(data: bytes) -> bytes:
        magic, h, w, size = np.frombuffer(data[:HEADER], "<u4")
        pixels = np.frombuffer(data[HEADER:], f"<u{size}").astype(np.float32)
        small = np.clip(np.rint((pixels - base) / step), 0, 255).astype(np.uint8)
        head = np.array([magic, h, w, 1], "<u4").tobytes()
        return zlib.compress(head + small.tobytes(), 9)

    fitted = {
        **channel,
        "low": (channel["low"] - base) / step, "high": (channel["high"] - base) / step,
        "offset": channel["offset"] + base * channel["gain"], "gain": channel["gain"] * step,
    }  # fmt: skip
    return fitted, shrink


def record(site: Path, scratch: Path) -> None:
    out = site / "demo"
    out.mkdir()
    workspace = scratch / "workspace"
    for name, (condition, config) in movies().items():
        movie = write_sample(scratch / "movies" / name, simulate(config))
        analyze(movie, workspace / f"{name}.bio", PRESETS["nuclei"]["config"], condition=condition)

    # Each comparison reads every track table; nothing changes them here.
    full, once = analysis.track_table, functools.cache(analysis.track_table)
    analysis.track_table = lambda p, cells=None: once(p) if cells is None else full(p, cells)
    app = create_app(workspace, "demo")
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        client.headers["Authorization"] = "Bearer demo"
        rec = Recorder(client, out, scratch)
        rec.json("info")
        ids = sorted(card["id"] for card in rec.json("projects"))
        for pid in ids:
            at = f"projects/{pid}"
            fits = [coarse(c) for c in client.get(f"/api/{at}").json()["channels"]]
            body = rec.json(at, lambda b, f=fits: {**b, "channels": [c for c, _ in f]})
            for t in range(body["card"]["frames"]):
                rec.file(f"{at}/labels/{t}", "bin", lambda d: zlib.compress(d, 9))
                for c, (_, shrink) in enumerate(fits):
                    rec.file(f"{at}/image/{t}/{c}", "bin", shrink)
            rec.file(f"{at}/thumb", "png")
            for part in ("analysis", "edits", "score"):
                rec.json(f"{at}/{part}")
        assert METRICS
        for n in range(1, len(ids) + 1):
            for some in itertools.combinations(ids, n):
                for metric in json.loads(METRICS[1]):
                    for level in ("movie", "cell"):
                        query = [*(("ids", i) for i in some), ("metric", metric), ("level", level)]
                        rec.json(f"compare?{urlencode(query)}")


def main() -> None:
    env = {**os.environ, "VITE_DEMO": "1"}
    subprocess.run(["npx", "vite", "build"], cwd=ROOT / "frontend", env=env, check=True)
    with tempfile.TemporaryDirectory() as scratch:
        record(SITE, Path(scratch))
    (SITE / ".nojekyll").touch()
    files = [p for p in SITE.rglob("*") if p.is_file()]
    print(f"{SITE}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
