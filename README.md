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

Python 3.11 or newer.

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

Measured with the Cell Tracking Challenge scores, where 1 is perfect. Reproduce with
`bio benchmark --huh7 data/Fluo-C2DL-Huh7.zip`.

| Data | SEG | DET | TRA | LNK | Divisions found | Deaths found |
|---|---|---|---|---|---|---|
| Huh7 sequence 02, **never used for tuning** | 0.671 | 0.864 | 0.857 | 0.809 | 0 of 6 | no labels |
| Huh7 sequence 01, used for tuning | 0.782 | 0.970 | 0.962 | 0.909 | 0 of 1 | no labels |
| 8 synthetic movies | 0.830 | 0.971 | 0.968 | 0.948 | 70 of 75 | 29 of 30 |

SEG scores outlines, DET detection, TRA tracking and LNK linking.

**Know the limits:**

- **Divisions in Huh7 cells were all missed.** That stain does not light up dividing chromatin.
  Division detection has only been shown to work on synthetic nuclei. Mark divisions by hand in
  data like this.
- **Death detection has only been tested on synthetic movies.** No real movie here has death labels.
  It reported 36 deaths where 30 were real. Treat them as suggestions to check.
- **The deep model is not the default**, because it scored lower on the held-out Huh7 sequence
  (TRA 0.817 against 0.857).
- **Segmentation is 2D.** Z-stacks are flattened first.
- **Cellpose support is untested** with its real weights, which are for non-commercial use.
- It is research software, not a medical device.

## Screens

| Lineage | Results |
|---|---|
| ![Lineage trees](docs/images/lineage.jpg) | ![Measurements](docs/images/results.jpg) |

## Sample data

`bio data list` shows the samples. The synthetic movies are generated on your computer with full
known truth, including deaths. The real ones are downloaded from the Cell Tracking Challenge, with
credit and terms shown beside each. See [THIRD_PARTY.md](THIRD_PARTY.md).

## More

- [Guide](docs/GUIDE.md): preparing movies, choosing settings, correcting, exporting
- [Architecture](docs/ARCHITECTURE.md): how it is built and why
- [Contributing](CONTRIBUTING.md): running the tests

MIT licensed. Built with NumPy, SciPy, scikit-image, FastAPI and React.
