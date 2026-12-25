import numpy as np
import pytest

from bioscience_engine import Config, metrics, preprocess, repair, run
from bioscience_engine.config import PRESETS, TrackingConfig
from bioscience_engine.io import Movie
from bioscience_engine.pipeline import linking_table
from bioscience_engine.synthetic import simulate
from bioscience_engine.tracking import track
from bioscience_engine.tracks import Tracks

both = pytest.mark.parametrize("method", ["global", "lap"])


def squares(paths, n_frames, size=100, half=4):
    """Label movie from one ``{frame: (y, x)}`` per object."""
    labels = np.zeros((n_frames, size, size), np.int32)
    for k, spots in enumerate(paths, start=1):
        for t, (y, x) in spots.items():
            labels[t, y - half : y + half + 1, x - half : x + half + 1] = k
    return labels


def link(labels, **settings):
    table = linking_table(labels, None, lambda t: [(labels[t] > 0) * 100.0], 0)
    return track(labels, table, TrackingConfig(**settings))[:2]


@both
def test_gaps_and_window_edges(method):
    paths = [{t: (20, 10 + 2 * t) for t in range(30) if t not in (12, 13)},
             {t: (60, 80 - 2 * t) for t in range(30)}]  # fmt: skip
    _, tracks = link(squares(paths, 30), method=method, window=5, max_distance_px=8)
    assert [(t.start, t.end) for t in tracks] == [(0, 29), (0, 29)]


@both
def test_gap_longer_than_allowed_breaks_the_track(method):
    paths = [{t: (50, 50) for t in range(12) if t not in (4, 5, 6)}]
    _, tracks = link(squares(paths, 12), method=method, max_gap=2, max_distance_px=8)
    assert len(tracks) == 2


@both
def test_division(method):
    paths = [{t: (50, 50) for t in range(5)}, {t: (50, 49 - t) for t in range(5, 10)},
             {t: (50, 51 + t) for t in range(5, 10)}]  # fmt: skip
    labels = squares(paths, 10, half=3)
    _, tracks = link(labels, method=method, max_distance_px=12)
    (division,) = tracks.divisions()
    assert division.frame == 5 and len(division.daughters) == 2
    _, tracks = link(labels, method=method, max_distance_px=12, divisions=False)
    assert not tracks.divisions()


def test_a_single_flash_is_dropped():
    paths = [{t: (50, 50) for t in range(9)}, {4: (20, 20)}]
    labels, tracks = link(squares(paths, 9), max_distance_px=8)
    assert len(tracks) == 1 and labels[4, 20, 20] == 0


def test_empty_movie():
    result = run(Movie.from_array(np.zeros((4, 64, 64), np.uint16)))
    assert len(result.tracks) == 0 and not result.events and result.table.empty


def test_single_frame(sample):
    assert len(run(Movie.from_array(sample.movie.stack(0)[0], "YX")).tracks) >= 9


def test_merge_is_split_only_with_evidence_on_both_sides():
    labels = squares([{t: (50, 45) for t in range(5)}, {t: (50, 55) for t in range(5)}], 5)
    image = (labels > 0) * 1.0
    labels[2][46:55, 41:60] = 1
    fixed, n = repair.split_merges(labels, image)
    assert n == 1 and len(np.unique(fixed[2])) == 3
    division = labels.copy()
    division[:3][division[:3] == 2] = 1
    assert repair.split_merges(division, image)[1] == 0


def test_drift_is_recovered():
    s = simulate(seed=5, n_frames=10, size=300, n_cells=14, drift_px=3.0, speed_px=0.3)
    found = preprocess.estimate_drift(s.movie, 0, Config().preprocess)
    assert np.hypot(*s.drift[-1]) > 20
    assert np.abs(found - s.drift).max() < 2.0


def test_pipeline_accuracy(sample, result):
    s = metrics.tracking_score(sample.labels, sample.tracks, result.labels, result.tracks)
    assert s.TRA > 0.93 and s.DET > 0.93
    d = metrics.division_score(sample.labels, sample.tracks, result.labels, result.tracks, 15)
    assert d.truth >= 5 and d.f1 > 0.75


def test_labels_and_tracks_agree(result):
    fresh = {(t.id, t.start, t.end) for t in Tracks.from_labels(result.labels)}
    assert fresh == {(t.id, t.start, t.end) for t in result.tracks}
    for t in result.tracks:
        if t.parent:
            assert result.tracks[t.parent].end < t.start


def test_runs_are_repeatable(sample, result):
    again = run(sample.movie, Config())
    np.testing.assert_array_equal(again.labels, result.labels)
    assert again.events == result.events


def test_synthetic_truth_is_consistent(sample):
    for d in sample.tracks.divisions():
        assert sample.tracks[d.parent].end == d.frame - 1
    assert not set(sample.deaths) & set(sample.tracks.children())


def test_every_preset_is_valid():
    for preset in PRESETS.values():
        assert Config.model_validate(preset["config"].model_dump()) == preset["config"]
