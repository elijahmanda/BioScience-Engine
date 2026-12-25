# Guide

## Before you start

Set the **pixel size** and **time between frames**. The app reads them from the file when they are
there and asks when they are not. Without them, results are in pixels and frames, and movies cannot
be compared with calibrated ones.

If frames, channels or slices look mixed up, set the axis order (T time, C channel, Z slice).

## Choosing a preset

| Your picture | Preset |
|---|---|
| Fluorescent nuclei (H2B, DAPI, Hoechst) | Fluorescent nuclei |
| A stain that fills the cell | Whole cells |

`bio models list` shows every method with its licence. The deep model needs
`pip install ".[dl]"` and one download of the weights.

Check the outlines in two or three frames before you run: early, middle and late.

| You see | Change |
|---|---|
| One nucleus cut in pieces | Larger nucleus diameter, or less splitting |
| Touching cells joined | Smaller diameter, or more splitting |
| Dim cells missing | More sensitivity |
| Specks outlined | Less sensitivity, or a smallest area |
| The whole picture slides | Turn on drift correction |
| Tracks break often | A larger furthest move, or a longer gap |

## Correcting

"Worth a look" lists doubtful events and tracks that begin or end in the middle of the picture. Work
down that list first. Clicking an entry goes to the place; the tick keeps an event and the cross
removes it.

| Key | Tool | | Key | Action |
|---|---|---|---|---|
| V | Select | | Space | Play or pause |
| C | Cut a cell in two | | Left, right | Step a frame |
| M | Merge two cells | | H, I | Outlines, numbers |
| 1 to 9 | Give a class | | Ctrl+Z | Undo |

Hover over a tool to see its key. Corrections are saved at once and kept with their history.

## Comparing conditions

Give each movie a condition. The app then compares one value per movie, because cells in one dish
are not independent. It makes no test with fewer than three movies in a condition. The per-cell view
is there to look at the spread; its p-values are too small to report.

## Without the browser

```bash
bio run movie.ome.tif --preset nuclei --condition control --out control-1.bio
bio batch movies/ --preset cells --out projects/
bio export control-1.bio csv html
bio compare projects/*.bio --metric mean_speed
bio score control-1.bio truth/01_GT
```

Add `--help` to any command for its options.

## Privacy

The app listens only on your own computer, and its address holds a random key made at each start.
It contacts the internet only when you ask it to download a sample or a model.
