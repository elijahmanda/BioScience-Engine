# BioScience Engine

Find cells in time-lapse microscopy movies, follow them, correct the result by hand and measure
what they did. It runs as an app in your browser, on your own computer: your images are never
uploaded.

![Exploring a tracked movie](docs/images/explore.jpg)

## What it does

- **Reads** TIFF, OME-TIFF, ImageJ stacks, image folders and Cell Tracking Challenge folders:
  8-bit, 16-bit and float, several channels, z-stacks, pixel size and frame interval.
- **Finds** nuclei or whole cells with classical methods, or with the StarDist deep model.
- **Follows** them with a global optimiser that closes gaps, repairs merged cells and links
  mothers to daughters.
- **Reports** divisions and deaths, each with a confidence.
- **Lets you correct** everything: paint, erase, outline, cut, merge, swap, link daughters, mark
  deaths, give classes. Every step can be undone.
- **Measures** shape, intensity, speed, directionality, mean squared displacement and cell cycle
  time, and compares conditions using movies as replicates.
- **Exports** CSV, Excel, OME-TIFF labels, Cell Tracking Challenge folders, training pairs, and an
  HTML or PDF report with a methods paragraph.

## Install

You need permission to run it: see [Licence](#licence). It needs Python 3.11 or newer.

```bash
git clone https://github.com/elijahmanda/bioscience-engine
cd bioscience-engine
pip install .            # add the deep model with: pip install ".[dl]"
bio app
```

This opens the app. Choose a sample movie on the first screen to try it without any data. The
version called `bioscience-engine` on PyPI is an older one; install from this repository.

## Ways to use it

| Mode | For |
|---|---|
| Guided | Four steps from movie to tracks, with a live preview of the outlines |
| Expert | Every setting, same live preview |
| Correct | Hand correction, with a list of the places most worth checking |
| Batch | A folder of movies with the same settings, each with its condition |
| Command line | `bio run`, `bio batch`, `bio export`, `bio compare`, `bio score`, `bio benchmark` |
| Python | See below |

```python
from bioscience_engine import PRESETS, open_movie
from bioscience_engine.analysis import track_table
from bioscience_engine.project import analyze

movie = open_movie("movie.ome.tif")
print(movie.shape, movie.pixel_size_um)

project = analyze(movie, "result.bio", PRESETS["nuclei"]["config"], condition="control")
tracks = track_table(project)
print(tracks[["track_id", "parent", "mean_speed", "directionality"]].head())
```

A project folder keeps the settings, software versions, a checksum of the movie and every
correction, so a result can be traced and repeated.

## How accurate it is

Measured with the Cell Tracking Challenge scores, where 1 is perfect, using each preset's default
settings. `bio benchmark --huh7` downloads the Huh7 movies and repeats the Huh7 and synthetic rows. For
the nuclei, get the data with `bio data get hela` or `gowt1`, then use `bio run` and `bio score`
(`--margin 25` for HeLa, `50` for GOWT1).

| Data | SEG | DET | TRA | LNK | Divisions found | Deaths found |
|---|---|---|---|---|---|---|
| HeLa nuclei, 2 sequences, **never used for tuning** | 0.685, 0.750 | 0.911, 0.921 | 0.907, 0.915 | 0.874, 0.871 | 148 of 303 | no labels |
| GOWT1 stem cell nuclei, 2 sequences, **never used for tuning** | 0.531, 0.728 | 0.905, 0.769 | 0.904, 0.765 | 0.899, 0.738 | 0 of 6 | no labels |
| Huh7 whole cells, sequence 02, **never used for tuning** | 0.671 | 0.864 | 0.857 | 0.809 | 0 of 6 | no labels |
| Huh7 whole cells, sequence 01, used for tuning | 0.782 | 0.970 | 0.962 | 0.909 | 0 of 1 | no labels |
| 8 synthetic movies | 0.830 | 0.971 | 0.968 | 0.948 | 70 of 75 | 29 of 30 |

SEG scores outlines, DET detection, TRA tracking and LNK linking.

**Know the limits:**

- **About half of real divisions are found, and only where the stain shows them.** In HeLa nuclei
  148 of the 171 reported were right, out of 303. In Huh7 and GOWT1 all 13 real divisions were
  missed. Check divisions by hand before you count them.
- **Some movies need their settings adjusted.** With the defaults, in GOWT1 sequence 02 about a third of the objects
  found were not marked cells.
- **Death detection has only been tested on synthetic movies.** No real movie here has death labels.
  It reported 36 deaths where 30 were real. Treat them as suggestions to check.
- **The deep model is not the default**, because it scored lower on the held-out Huh7 sequence
  (TRA 0.817 against 0.857).
- **Segmentation is 2D.** Z-stacks are flattened first.
- **Cellpose support is untested** with its real weights, which are for non-commercial use.
- It is research software, not a medical device.

## Screens

| Correcting real cells | Lineage |
|---|---|
| ![Correcting tracked Huh7 cells](docs/images/correct-real-huh7.jpg) | ![Lineage trees](docs/images/lineage.jpg) |
| **Results** | **Comparing conditions** |
| ![Measurements](docs/images/results.jpg) | ![Comparison](docs/images/compare.jpg) |

[See every screen](docs/GALLERY.md), including dark mode and phone.

## Sample data

`bio data list` shows the samples. The synthetic movies are generated on your computer with full
known truth, including deaths. The real ones are downloaded from the Cell Tracking Challenge, with
credit and terms shown beside each. See [THIRD_PARTY.md](THIRD_PARTY.md).

## More

- [Guide](docs/GUIDE.md): preparing movies, choosing settings, correcting, exporting
- [Architecture](docs/ARCHITECTURE.md): how it is built and why
- [Contributing](CONTRIBUTING.md): running the tests

## Licence

Copyright (c) 2025-2026 Elijah Manda. All rights reserved. The source is here to read; running,
copying, changing or sharing it needs written permission. See [LICENSE](LICENSE). Third-party parts
and data keep their own terms, listed in [THIRD_PARTY.md](THIRD_PARTY.md).

Built with NumPy, SciPy, scikit-image, FastAPI and React.
