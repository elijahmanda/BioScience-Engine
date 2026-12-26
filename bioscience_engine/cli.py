"""The ``bio`` command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import PRESETS, Config


def _progress(stage: str, share: float) -> None:
    if sys.stderr.isatty():
        end = "\n" if share >= 1 else ""
        print(f"\r{stage:<18} {share:4.0%}", end=end, file=sys.stderr, flush=True)


def _config(args) -> Config:
    config = Config.load(args.config) if args.config else PRESETS[args.preset]["config"]
    for item in args.set or []:
        key, _, text = item.partition("=")
        section, _, name = key.rpartition(".")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        config = config.updated(**({section: {name: value}} if section else {name: value}))
    changes = {
        k: getattr(args, k) for k in ("pixel_size_um", "frame_interval_s") if getattr(args, k)
    }
    return config.updated(**changes) if changes else config


def _settings(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("settings")
    group.add_argument("--preset", choices=PRESETS, default="nuclei")
    group.add_argument("--config", type=Path, help="settings file, instead of a preset")
    group.add_argument("--set", action="append", metavar="SECTION.NAME=VALUE",
                       help="change one setting, e.g. segmentation.sensitivity=0.7")  # fmt: skip
    group.add_argument("--pixel-size", dest="pixel_size_um", type=float, metavar="UM")
    group.add_argument("--interval", dest="frame_interval_s", type=float, metavar="SECONDS")


def cmd_app(args) -> None:
    from .server.app import serve

    serve(args.workspace, args.host, args.port, not args.no_browser)


def cmd_run(args) -> None:
    from .project import SUFFIX, analyze

    out = args.out or Path(args.movie.name.split(".")[0] + SUFFIX)
    project = analyze(args.movie, out, _config(args), condition=args.condition,
                      overwrite=args.overwrite, progress=_progress)  # fmt: skip
    divisions = sum(e.kind == "division" for e in project.events)
    deaths = sum(e.kind == "death" for e in project.events)
    print(f"{out}: {len(project.tracks)} tracks, {divisions} divisions, {deaths} deaths")


def cmd_batch(args) -> int:
    from .batch import find_movies, run_batch

    items = find_movies(args.input)
    if not items:
        raise ValueError(f"no movies found in {args.input}")
    print(f"{len(items)} movies")
    done, failed = run_batch(
        items, args.out, _config(args), lambda k, stage, x: _progress(f"{k + 1}: {stage}", x)
    )
    for p in done:
        print(f"  {p.folder}: {len(p.tracks)} tracks")
    for item, why in failed:
        print(f"  FAILED {item.movie}: {why}", file=sys.stderr)
    return 1 if failed else 0


def cmd_export(args) -> None:
    from .export import export
    from .project import Project

    project = Project.open(args.project)
    for kind in args.kinds:
        print(export(project, kind, args.out or args.project / "exports"))


def cmd_compare(args) -> None:
    from .analysis import compare
    from .project import Project

    r = compare([Project.open(p) for p in args.projects], args.metric, args.level)
    if args.json:
        print(json.dumps(r, indent=2))
        return
    print(f"{r['metric']} ({r['unit'] or 'no unit'}), one value per {r['level']}")
    for g in r["groups"]:
        mean = "–" if g["mean"] is None else f"{g['mean']:.4g}"
        sd = "–" if g["sd"] is None else f"{g['sd']:.3g}"
        print(f"  {g['condition']:<20} mean {mean}, sd {sd}, n = {g['n']} ({g['n_cells']} tracks)")
    for q in r["pairs"]:
        print(f"  {q['b']} vs {q['a']}: difference {q['difference']:+.4g}, Hedges g "
              f"{q['hedges_g']:.2f}, adjusted p = {q['p_adjusted']:.3g}")  # fmt: skip
    for w in r["warnings"]:
        print(f"  Note: {w}")


def cmd_score(args) -> None:
    from . import metrics
    from .benchmark import score_labels
    from .project import Project
    from .tracks import read_ctc

    project = Project.open(args.project)
    truth, tracks = read_ctc(args.truth)
    seg = metrics.read_seg_truth(args.truth) if (args.truth / "SEG").is_dir() else None
    r = score_labels(project.labels.stack(), project.tracks, truth, tracks, seg, args.margin)
    print(json.dumps(r, indent=2))


def cmd_benchmark(args) -> None:
    import numpy as np

    from . import benchmark as b
    from .datasets import fetch

    results: dict = {}
    if args.huh7 is not None:
        archive = Path(args.huh7) if args.huh7 else None
        root = fetch("huh7", archive=archive)[0][0].parent
        for preset in args.presets:
            for sequence in ("01", "02"):
                r = results[f"Huh7 {sequence}, {preset}"] = b.huh7(
                    root, sequence, PRESETS[preset]["config"]
                )
                _show(f"Huh7 {sequence}, {preset}", r)
    if args.movies:
        runs = [b.synthetic(s) for s in range(args.movies)]
        mean = {k: float(np.mean([r[k] for r in runs])) for k in ("SEG", "DET", "TRA", "LNK")}
        events = {k: vars(b.pooled(runs, k)) for k in ("division", "death")}
        results["synthetic"] = {**mean, **events, "movies": args.movies}
        _show(f"Synthetic, mean of {args.movies}", results["synthetic"])
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")


def _show(name: str, r: dict) -> None:
    scores = "  ".join(f"{k} {r[k]:.3f}" for k in ("SEG", "DET", "TRA", "LNK"))
    events = "  ".join(
        f"{k}s {r[k]['correct']} of {r[k]['truth']} ({r[k]['found']} reported)"
        for k in ("division", "death")
        if k in r
    )
    print(f"{name:<24} {scores}  {events}", flush=True)


def cmd_data(args) -> None:
    from .datasets import DATASETS, fetch, movies_of

    if args.action == "list":
        for d in DATASETS.values():
            here = "on disk" if movies_of(d.name) else "download" if d.url else "generate"
            print(f"{d.name:<18} [{here}] {d.title}\n{'':<18} {d.description}")
        return
    if not args.name:
        raise ValueError("name a dataset; see `bio data list`")
    for movie, _ in fetch(
        args.name, archive=args.archive, progress=lambda s: _progress("Downloading", s)
    ):
        print(movie)
    data = DATASETS[args.name]
    print(f"Credit: {data.credit}\nTerms: {data.terms}")


def cmd_models(args) -> None:
    from .segmentation import METHODS, get_method, stardist

    if args.action == "get":
        if args.name != "stardist":
            raise ValueError("only 'stardist' is downloaded here; Cellpose installs with pip")
        print(stardist.download())
        return
    get_method("nuclei")
    for m in METHODS.values():
        state = "ready" if m.is_ready() else "not installed"
        print(f"{m.name:<10} [{state}] {m.description}\n{'':<10} code {m.code_licence}, "
              f"weights {m.weights_licence}")  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bio", description="Cell tracking for microscopy movies.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True, metavar="command")

    def command(name: str, run, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(run=run)
        return p

    p = command("app", cmd_app, "Open the browser app. Data stays on this computer.")
    p.add_argument("--workspace", type=Path, default=Path.home() / "BioScience")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8420)
    p.add_argument("--no-browser", action="store_true")

    p = command("run", cmd_run, "Analyse one movie.")
    p.add_argument("movie", type=Path)
    p.add_argument("--out", type=Path, help="project folder to make")
    p.add_argument("--condition", default="")
    p.add_argument("--overwrite", action="store_true")
    _settings(p)

    p = command("batch", cmd_batch, "Analyse a folder of movies, or a CSV list of them.")
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True, help="folder for the projects")
    _settings(p)

    from .export import KINDS

    p = command("export", cmd_export, "Export a project.")
    p.add_argument("project", type=Path)
    p.add_argument("kinds", nargs="+", choices=KINDS)
    p.add_argument("--out", type=Path)

    p = command("compare", cmd_compare, "Compare conditions across projects.")
    p.add_argument("projects", type=Path, nargs="+")
    p.add_argument("--metric", default="mean_speed")
    p.add_argument("--level", choices=["movie", "cell"], default="movie")
    p.add_argument("--json", action="store_true")

    p = command("score", cmd_score, "Score a project against Cell Tracking Challenge truth.")
    p.add_argument("project", type=Path)
    p.add_argument("truth", type=Path, help="e.g. Fluo-C2DL-Huh7/01_GT")
    p.add_argument("--margin", type=int, default=0, help="px at the edge without truth")

    p = command("benchmark", cmd_benchmark, "Measure accuracy.")
    p.add_argument(
        "--huh7", nargs="?", const="", help="also score Huh7: downloaded, or from this zip"
    )
    p.add_argument("--presets", nargs="+", choices=PRESETS, default=["cells"])
    p.add_argument("--movies", type=int, default=8, help="number of synthetic movies")
    p.add_argument("--json", type=Path)

    p = command("data", cmd_data, "List or get sample data.")
    p.add_argument("action", choices=["list", "get"])
    p.add_argument("name", nargs="?")
    p.add_argument("--archive", type=Path, help="use this zip instead of downloading")

    p = command("models", cmd_models, "List segmentation methods, or get a model.")
    p.add_argument("action", choices=["list", "get"])
    p.add_argument("name", nargs="?", default="stardist")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args) or 0
    except (OSError, ValueError, RuntimeError) as err:
        print(f"\nbio: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
