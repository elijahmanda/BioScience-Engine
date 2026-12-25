# Architecture plan

BioScience Engine turns a time-lapse microscopy movie into corrected cell
tracks, lineages and measurements. This is the plan the 1.0 rework is built to.

## Principles

1. **Measured, not claimed.** Every algorithm has a benchmark against marked
   cells or synthetic truth. The README quotes only numbers `bio benchmark` prints.
2. **Data stays local.** The app is a Python server bound to `127.0.0.1` with a
   browser front end. It makes no outbound request except when the user asks
   for a model or dataset.
3. **One pipeline, many doors.** Guided, expert, labeling and batch modes, the
   Python API and the command line all call the same `run()` with the same
   validated `Config`.
4. **Runs are repeatable.** A project stores its config, input hash, software
   versions and every manual edit, in formats other tools can open.

## Data flow

```
file(s) -> io -> Movie(T,C,Z,Y,X + calibration)
        -> preprocess   projection, bleaching, background, denoise, drift
        -> segmentation registry: nuclei | cells | stardist | cellpose(plug-in)
        -> repair       split objects that were merged for a few frames
        -> tracking     global (integer programme) | lap (frame-to-frame)
        -> events       division + death, each with a confidence
        -> Project      labels/*.tif, tracks.csv, project.json, edits.jsonl
        -> editing      paint, erase, split, merge, relink, classify, undo
        -> analysis     morphology, intensity, motility, condition statistics
        -> export       CSV, XLSX, OME-TIFF, CTC format, HTML/PDF report
```

## The central data model

After tracking, a movie is a label image per frame **where the pixel value is
the track id**, plus a table of tracks (`id, start, end, parent, class`). That is
the Cell Tracking Challenge (CTC) convention. Editing, scoring and export all
act on this one structure, so there is no second copy to fall out of step.

## Modules

| Module | Job |
|---|---|
| `io` | TIFF, OME-TIFF, image folders, CTC folders; pixel size, frame interval |
| `preprocess` | Pure functions on one channel `(T,Y,X)` |
| `segmentation` | `Segmenter` interface + registry; each entry states its licence |
| `tracking` | Linkers; both return the same `Tracks` |
| `events` | Division and death scoring |
| `metrics` | SEG, DET, TRA, LNK, division F1 |
| `analysis` | Measurements, motility, condition comparison |
| `synthetic` | Movies with known masks, lineage and death |
| `project`, `editing` | Storage on disk; edits with undo/redo |
| `export`, `report` | Files for other tools; the readable report |
| `server`, `frontend/` | FastAPI on localhost; React + TypeScript + canvas |
| `cli` | `bio app / run / batch / benchmark / data / models / export` |

## Decisions

- **Global linking as an integer programme.** Links, gaps, appearances,
  divisions and false detections compete in one objective solved by HiGHS
  (shipped in SciPy). Long movies are solved in overlapping windows.
- **StarDist without TensorFlow.** The official BSD-3 weights are downloaded,
  checksum-verified, and rebuilt as an ONNX graph locally. Nothing is
  redistributed.
- **Cellpose is a plug-in, off by default.** Its code is BSD-3 but its models are
  trained on CC-BY-NC data, so the user must accept that explicitly.
- **2D segmentation.** Z-stacks are loaded and projected. Volumetric
  segmentation is out of scope for 1.0, and the app says so.
- **Built front end is committed** so `pip install` from source needs no Node;
  CI rebuilds it and fails if it differs.
- **Hosted demo is static**: the same front end on a recorded synthetic project.
  It never receives anyone's data. `tools/build_demo.py` records it; publishing is manual.

## Validation protocol

Huh7 sequence 01 and synthetic movies are for tuning. **Huh7 sequence 02 is held
out**: scored, never tuned on. So are the HeLa and GOWT1 nuclei. Death detection has no real labels here, so it is
validated on synthetic movies only, and labelled that way wherever it appears.

## Stages

Each stage is a commit that runs and passes its tests.

1. Engine: io, preprocessing, segmentation, tracking, events, metrics, synthetic
   movies, scored on Huh7 and synthetic truth
2. Projects, editing, analysis, export, report, command line
3. Local server and browser app, every mode
4. Docs, CI, packaging, static demo, README
