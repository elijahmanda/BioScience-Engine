"""Take the pictures in docs/images: real screens of the real app, for the README and galleries.

npm --prefix frontend ci && python tools/make_screenshots.py [--huh7 data/Fluo-C2DL-Huh7.zip]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from build_demo import movies

from bioscience_engine.config import PRESETS
from bioscience_engine.datasets import DATASETS, fetch
from bioscience_engine.project import analyze
from bioscience_engine.synthetic import simulate, write_sample

ROOT = Path(__file__).resolve().parent.parent
PORT = 8441


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--huh7", type=Path, default=ROOT / "data/Fluo-C2DL-Huh7.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for name, (condition, config) in movies().items():
            movie = write_sample(root / "movies" / name, simulate(config))
            target = root / "ws" / f"{name}.bio"
            analyze(movie, target, PRESETS["nuclei"]["config"], condition=condition)
            # The batch screen reads conditions from folder names.
            copy = root / "movies-by-condition" / condition / f"dish-{name[-1]}.ome.tif"
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(movie, copy)
        real = fetch("huh7", root / "data", args.huh7)[0][0]
        known = DATASETS["huh7"]
        cells = PRESETS["cells"]["config"].updated(
            pixel_size_um=known.pixel_size_um, frame_interval_s=known.frame_interval_s
        )
        analyze(real, root / "ws/huh7-01.bio", cells)
        command = [sys.executable, "-m", "bioscience_engine.cli", "app", "--no-browser"]
        env = {**os.environ, "BIO_TOKEN": "shots"}
        app = subprocess.Popen(
            [*command, "--port", str(PORT), "--workspace", str(root / "ws")], env=env
        )
        try:
            address = f"http://127.0.0.1:{PORT}/?token=shots"
            for _ in range(60):
                try:
                    urllib.request.urlopen(address).close()
                    break
                except OSError:
                    time.sleep(0.5)
            movie = root / "movies/control-1/movie.ome.tif"
            subprocess.run(
                ["node", "screenshots.mjs", address, str(args.out), str(movie), str(real)],
                cwd=ROOT / "frontend", check=True,
            )  # fmt: skip
        finally:
            app.terminate()
            app.wait()


if __name__ == "__main__":
    main()
