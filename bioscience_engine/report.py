"""A report someone can read without the app: one HTML file, or a PDF."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from skimage.segmentation import find_boundaries

from . import analysis
from .config import PRESETS
from .pipeline import raw_channels
from .project import Project
from .segmentation import get_method

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _axes(title: str, x: str, y: str, size=(6.4, 3.4)):
    fig = Figure(figsize=size, layout="constrained")
    ax = fig.add_subplot()
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(x, color=MUTED, fontsize=9)
    ax.set_ylabel(y, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def overlay(project: Project, t: int) -> Figure:
    image = raw_channels(project.movie, project.config)(t)[project.config.segmentation.channel]
    low, high = np.percentile(image, [1, 99.7])
    fig = Figure(figsize=(6.4, 6.4 * image.shape[0] / image.shape[1] + 0.3), layout="constrained")
    ax = fig.add_subplot()
    ax.imshow(image, cmap="gray", vmin=low, vmax=max(high, low + 1))
    edges = find_boundaries(project.labels[t], mode="inner")
    layer = np.zeros((*edges.shape, 4))
    layer[edges] = (0, 0.85, 0.75, 1)
    ax.imshow(layer, interpolation="nearest")
    ax.set_title(f"Outlines at frame {t}", loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.axis("off")
    if project.pixel_size_um:
        width = image.shape[1] * project.pixel_size_um
        bar = min((5, 10, 20, 50, 100, 200, 500), key=lambda b: abs(b - width / 6))
        px = bar / project.pixel_size_um
        x, y = image.shape[1] * 0.96 - px, image.shape[0] * 0.95
        ax.plot([x, x + px], [y, y], color="white", linewidth=3, solid_capstyle="butt")
        ax.text(x + px / 2, y - image.shape[0] * 0.015, f"{bar} µm", color="white", ha="center",
                va="bottom", fontsize=9)  # fmt: skip
    return fig


def figures(project: Project, cells, tracks, frames) -> list[tuple[str, Figure]]:
    """Each figure with the sentence that explains it."""
    u = analysis.Units.of(project)
    out = [
        ("Check the outlines before trusting the numbers.", overlay(project, 0)),
    ]
    if project.n_frames > 1:
        out.append(("", overlay(project, project.n_frames - 1)))
    if cells.empty:
        return out
    fig, ax = _axes("Cells in view", f"Time ({u.time})", "Cells")
    ax.plot(frames["time"], frames["cells"], color=BLUE, linewidth=2)
    ax.set_ylim(0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    out.append(("Counts change with division and death, and as cells enter or leave.", fig))

    speed = tracks["mean_speed"].dropna()
    if len(speed) >= 5:
        fig, ax = _axes("Mean speed of each track", f"Speed ({u.length}/{u.time})", "Tracks")
        ax.hist(
            speed, bins=min(24, max(6, int(np.sqrt(len(speed)) * 1.5))), color=BLUE, rwidth=0.92
        )
        ax.axvline(speed.median(), color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
        ax.text(speed.median(), ax.get_ylim()[1], f" median {speed.median():.3g}", color=INK,
                fontsize=8, va="top")  # fmt: skip
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        out.append(("Frame-to-frame outline jitter adds a little to every speed.", fig))

    curve = analysis.ensemble_msd(cells, u.per_frame)
    if len(curve) >= 3:
        fig, ax = _axes("Mean squared displacement", f"Lag ({u.time})", f"MSD ({u.length}²)")
        ax.plot(curve["lag"], curve["msd"], color=BLUE, linewidth=2)
        ax.fill_between(curve["lag"], curve["msd"] - curve["sem"], curve["msd"] + curve["sem"],
                        color=BLUE, alpha=0.12, linewidth=0)  # fmt: skip
        ax.set_ylim(0)
        text = "A straight line means random movement; an upward curve means directed movement. "
        out.append((text + "The band is one standard error over tracks.", fig))

    fig, ax = _axes("Paths from a common start", f"x ({u.length})", f"y ({u.length})", (4.8, 4.8))
    for _, g in cells.groupby("track_id"):
        if len(g) > 2:
            ax.plot(g["x"] - g["x"].iloc[0], g["y"] - g["y"].iloc[0], color=BLUE, linewidth=0.9,
                    alpha=0.45)  # fmt: skip
    ax.set_aspect("equal", "datalim")
    ax.invert_yaxis()
    ax.grid(color=GRID, linewidth=0.8)
    out.append(("A lopsided cloud points to drift or to directed migration.", fig))

    if (tree := lineage_figure(project, u)) is not None:
        out.append(("Families with at least one division, one line per cell.", tree))
    return out


def lineage_layout(project: Project) -> list[dict]:
    """Rows for a lineage tree: daughters sit either side of their mother."""
    tracks, kids = project.tracks, project.tracks.children()
    dead = {e.track_id for e in project.events if e.kind == "death"}
    rows: list[dict] = []
    position = 0.0

    def place(i: int) -> float:
        nonlocal position
        below = [place(k) for k in kids.get(i, [])]
        if below:
            y = float(np.mean(below))
        else:
            y, position = position, position + 1
        t = tracks[i]
        rows.append(
            {"id": i, "y": y, "start": t.start, "end": t.end, "parent": t.parent,
             "root": tracks.root(i), "died": i in dead, "cell_class": t.cell_class}
        )  # fmt: skip
        return y

    roots = [t.id for t in tracks if not t.parent]
    roots.sort(key=lambda i: (i not in kids, tracks[i].start, i))  # families first
    for i in roots:
        place(i)
    return rows


def lineage_figure(project: Project, u: analysis.Units) -> Figure | None:
    families = {t.parent for t in project.tracks if t.parent}
    roots = {project.tracks.root(i) for i in families}
    rows = [r for r in lineage_layout(project) if r["root"] in roots]
    if not rows:
        return None
    fig, ax = _axes("Lineages", f"Time ({u.time})", "", (6.4, min(9, 1 + 0.17 * len(rows))))
    where = {r["id"]: r for r in rows}
    for r in rows:
        begin, end = r["start"] * u.per_frame, (r["end"] + 1) * u.per_frame
        ax.plot([begin, end], [r["y"]] * 2, color=BLUE, linewidth=2, solid_capstyle="butt")
        if r["parent"] in where:
            ax.plot([begin] * 2, [where[r["parent"]]["y"], r["y"]], color=BLUE, linewidth=1)
        if r["died"]:
            ax.plot(end, r["y"], "x", color=ORANGE, markersize=7, markeredgewidth=2)
    if any(r["died"] for r in rows):
        ax.plot([], [], "x", color=ORANGE, markersize=7, markeredgewidth=2, label="death")
        ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    ax.set_yticks([])
    ax.grid(False)
    ax.invert_yaxis()
    return fig


def _number(value, digits=3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.{digits}g}"


def headline(project: Project, tracks, frames) -> list[tuple[str, str]]:
    s = analysis.summary(project, tracks, frames) if len(tracks) else None
    if s is None:
        return [("Tracks", "0")]
    u = s["units"]
    return [
        ("Tracks", _number(s["tracks"])),
        ("Cells, first to last frame", f"{s['cells_first']} → {s['cells_last']}"),
        ("Divisions", _number(s["divisions"])), ("Deaths", _number(s["deaths"])),
        (f"Median speed ({u['length']}/{u['time']})", _number(s["median_speed"])),
        (f"Median area ({u['length']}²)", _number(s["median_area"])),
    ]  # fmt: skip


def methods_text(project: Project) -> str:
    """A methods paragraph to adapt for a paper."""
    m, c = project.meta["movie"], project.config
    method = get_method(c.segmentation.method)
    linker = (
        "a global integer programme" if c.tracking.method == "global"
        else "frame-to-frame linear assignment"
    )  # fmt: skip
    size = f"{project.pixel_size_um:g} µm" if project.pixel_size_um else "not set"
    step = f"{project.frame_interval_s:g} s" if project.frame_interval_s else "not set"
    seeds = (
        " with StarDist nuclei as seeds"
        if method.name == "cells" and c.segmentation.seeds == "stardist"
        else ""
    )
    return (
        f"The movie ({m['shape'][0]} frames, {m['shape'][4]} × {m['shape'][3]} px, pixel size "
        f"{size}, frame interval {step}) was analysed with BioScience Engine "
        f"{project.meta['software'].get('bioscience-engine', '')}. Channel "
        f"“{m['channel_names'][c.segmentation.channel]}” was segmented with the method “"
        f"{method.title}”{seeds} and cells were linked by {linker}, allowing up to "
        f"{c.tracking.max_gap} missing frames and "
        f"{'with' if c.tracking.divisions else 'without'} divisions. "
        f"{project.meta['edit_index']} manual corrections were made. Measurements use raw, "
        "unfiltered pixels."
    )


CAUTIONS = [
    "Division and death confidences come from a model fitted on synthetic movies. They rank "
    "events for review and are not probabilities on real data.",
    "Death detection has been validated on synthetic movies only.",
    "Speeds include outline jitter. Compare movies taken with the same settings.",
]


def write_report(project: Project, path: str | Path) -> Path:
    """Write ``.html`` or ``.pdf``."""
    path = Path(path)
    cells = analysis.cell_table(project)
    tracks = analysis.track_table(project, cells) if len(cells) else pd.DataFrame()
    frames = analysis.frame_table(project, cells)
    figs = figures(project, cells, tracks, frames)
    facts = headline(project, tracks, frames)
    if path.suffix == ".pdf":
        _pdf(project, path, facts, figs)
    elif path.suffix == ".html":
        path.write_text(_html(project, facts, figs), encoding="utf-8")
    else:
        raise ValueError("a report is .html or .pdf")
    return path


def _html(project: Project, facts, figs) -> str:
    e = html.escape

    def picture(fig: Figure, note: str) -> str:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=170)
        data = base64.b64encode(buffer.getvalue()).decode()
        title = fig.axes[0].get_title(loc="left")
        caption = f"<figcaption>{e(note)}</figcaption>" if note else ""
        return (
            f'<figure><img alt="{e(title)}" src="data:image/png;base64,{data}">{caption}</figure>'
        )

    events = analysis.event_table(project)
    event_rows = "".join(
        f"<tr><td>{e(str(r.kind))}</td><td>{r.frame}</td><td>{r.track_id}</td><td>{e(str(r.daughters))}</td>"
        f"<td>{'checked by hand' if r.source == 'user' else f'{r.confidence:.2f}'}</td></tr>"
        for r in events.itertuples()
    )
    settings = "".join(
        f"<tr><td>{e(section)}</td><td>{e(key)}</td><td>{e(str(value))}</td></tr>"
        for section, values in project.config.model_dump().items()
        for key, value in (values.items() if isinstance(values, dict) else [("", values)])
    )
    preset = next(
        (p["title"] for p in PRESETS.values() if p["config"] == project.config), "custom settings"
    )
    condition = f" · {e(project.condition)}" if project.condition else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(project.name)} – tracking report</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;color:{INK};background:#fff;margin:0 auto;max-width:960px;
padding:40px 24px}}
h1{{margin:0;font-size:30px;line-height:1.2}} h2{{font-size:20px;margin:40px 0 12px}}
.sub{{color:{MUTED};margin:6px 0 28px}}
dl{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:18px;margin:0}}
dt{{color:{MUTED};font-size:13px}} dd{{margin:0;font-size:24px;font-weight:600}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:28px}}
figure{{margin:0}} img{{width:100%;height:auto}} figcaption{{color:{MUTED};font-size:14px}}
.wide{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid {GRID}}}
code{{overflow-wrap:anywhere;font-size:13px}}
</style></head><body>
<h1>{e(project.name)}</h1>
<p class="sub">Made with {e(preset)}{condition} · {e(project.meta["modified"][:10])}</p>
<dl>{"".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in facts)}</dl>
<h2>Figures</h2><div class="figs">{"".join(picture(f, n) for n, f in figs)}</div>
<h2>Events</h2>
{
        '<div class="wide"><table><tr><th>Event</th><th>Frame</th><th>Track</th><th>Daughters</th>'
        "<th>Confidence</th></tr>" + event_rows + "</table></div>"
        if event_rows
        else "<p>None found.</p>"
    }
<h2>Read this with the results</h2><ul>{"".join(f"<li>{e(c)}</li>" for c in CAUTIONS)}</ul>
<h2>Methods</h2><p>{e(methods_text(project))}</p>
<h2>Settings</h2><div class="wide"><table>{settings}</table></div>
<p>Movie SHA-256 <code>{e(project.meta["movie"]["sha256"])}</code></p>
</body></html>
"""


def _pdf(project: Project, path: Path, facts, figs) -> None:
    import textwrap

    with PdfPages(path, metadata={"Title": f"{project.name} – tracking report"}) as pdf:
        page = Figure(figsize=(8.27, 11.69))
        page.text(
            0.09, 0.93, textwrap.shorten(project.name, 50), fontsize=22, weight="bold", color=INK
        )
        subtitle = " · ".join(filter(None, [project.condition, project.meta["modified"][:10]]))
        page.text(0.09, 0.905, subtitle, color=MUTED, fontsize=10)
        for k, (label, value) in enumerate(facts):
            x, y = 0.09 + 0.28 * (k % 3), 0.85 - 0.07 * (k // 3)
            page.text(x, y, label, color=MUTED, fontsize=8.5)
            page.text(x, y - 0.024, value, color=INK, fontsize=16, weight="bold")
        body = ["Methods", methods_text(project), "", "Read this with the results", *CAUTIONS]
        y = 0.68
        for paragraph in body:
            heading = paragraph in (body[0], body[3])
            for text in textwrap.wrap(paragraph, 95) or [""]:
                page.text(0.09, y, text, fontsize=11 if heading else 9.5, color=INK,
                          weight="bold" if heading else "normal")  # fmt: skip
                y -= 0.018
            y -= 0.006
        pdf.savefig(page)
        for note, fig in figs:
            if note:
                fig.supxlabel(note, fontsize=8, color=MUTED)
            pdf.savefig(fig)
