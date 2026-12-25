import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from bioscience_engine import Config, analysis
from bioscience_engine.analysis import cell_table, compare, frame_table, track_table
from bioscience_engine.batch import find_movies, run_batch
from bioscience_engine.cli import main
from bioscience_engine.editing import EditError, Editor
from bioscience_engine.export import KINDS, export
from bioscience_engine.io import open_movie, write_ome_tiff
from bioscience_engine.pipeline import run
from bioscience_engine.project import Project, analyze
from bioscience_engine.synthetic import write_sample
from bioscience_engine.tracks import Track, Tracks, read_ctc


@pytest.fixture(scope="session")
def movie_file(sample, tmp_path_factory):
    return write_sample(tmp_path_factory.mktemp("sample"), sample)


@pytest.fixture(scope="session")
def analysed(movie_file):
    movie = open_movie(movie_file)
    return movie, run(movie)


@pytest.fixture
def project(analysed, tmp_path):
    return Project.create(tmp_path / "exp.bio", *analysed, condition="control")


@pytest.fixture
def simple(tmp_path):
    """Two still cells (1 and 2) for ten frames, and a third (3) from frame 5."""
    labels = np.zeros((10, 60, 80), np.int32)
    labels[:, 10:20, 10:20] = 1
    labels[:, 10:20, 40:50] = 2
    labels[5:, 40:50, 10:20] = 3
    write_ome_tiff(tmp_path / "m.ome.tif", (labels > 0).astype(np.uint16) * 500, "TYX", 0.5, 60)
    movie = open_movie(tmp_path / "m.ome.tif")
    result = run(movie)
    result.labels, result.tracks, result.events = labels, Tracks.from_labels(labels), []
    return Project.create(tmp_path / "simple.bio", movie, result)


def state(p):
    return p.labels.stack().tobytes(), [vars(t) for t in p.tracks], [vars(e) for e in p.events]


# Storage


def test_reopening_gives_the_same_project(project):
    again = Project.open(project.folder)
    assert state(again) == state(project)
    assert again.condition == "control" and again.verify_input()
    assert again.meta["software"]["bioscience-engine"]
    pd.testing.assert_frame_equal(cell_table(again), cell_table(project))


def test_saved_settings_repeat_the_run(project):
    config = Config.model_validate(Project.open(project.folder).meta["config"])
    np.testing.assert_array_equal(run(project.movie, config).labels, project.labels.stack())


def test_existing_folders_are_protected(project, movie_file, tmp_path):
    with pytest.raises(FileExistsError):
        analyze(movie_file, project.folder)
    other = tmp_path / "photos"
    other.mkdir()
    (other / "cat.jpg").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        analyze(movie_file, other, overwrite=True)
    assert (other / "cat.jpg").exists()


def test_moved_movie_is_explained(project):
    project.meta["movie"]["path"] = "/nowhere/m.tif"
    with pytest.raises(FileNotFoundError, match="has moved"):
        _ = project.movie


# Editing


def edits():
    return {
        "paint new": lambda e: e.paint(3, [(60, 45), (66, 45)], 4),
        "paint": lambda e: e.paint(3, [(20, 15)], 3, 1),
        "outline": lambda e: e.outline(3, [(55, 35), (70, 35), (70, 50)]),
        "erase": lambda e: e.erase(3, [(10, 10)], 3),
        "cut": lambda e: e.cut(3, 1, (14, 0), (14, 30)),
        "delete cell": lambda e: e.delete(1, 3),
        "delete track": lambda e: e.delete(1),
        "merge": lambda e: e.merge(1, 2),
        "merge frame": lambda e: e.merge(1, 2, 3),
        "split track": lambda e: e.split_track(1, 5),
        "swap": lambda e: e.swap(1, 2, 5),
        "divide": lambda e: e.mark_division(1, 1, 3, 5),
        "class": lambda e: e.set_class([1, 2], "tumour"),
        "death": lambda e: e.add_death(1, 9),
    }


@pytest.mark.parametrize("name", edits())
def test_every_edit_can_be_undone_and_redone(simple, name):
    editor = Editor(simple)
    before = state(simple)
    edits()[name](editor)
    after = state(simple)
    assert after != before
    fresh = Tracks.from_labels(simple.labels.stack())
    assert {(t.id, t.start, t.end) for t in simple.tracks} == {
        (t.id, t.start, t.end) for t in fresh
    }
    editor.undo()
    assert state(simple) == before
    reopened = Project.open(simple.folder)  # undo history survives closing the app
    Editor(reopened).redo()
    assert state(reopened) == after


def test_division_marked_by_hand(simple):
    a, b = Editor(simple).mark_division(1, 1, 3, 5)
    (d,) = simple.tracks.divisions()
    assert (d.parent, d.frame, set(d.daughters)) == (1, 5, {a, b})
    assert simple.tracks[1].end == 4 and b == 3
    (event,) = simple.events
    assert event.kind == "division" and event.source == "user"
    Editor(simple).review_event("division", 1, accept=False)
    assert not simple.events and not simple.tracks.divisions()


def test_deleting_a_mother_clears_the_link(simple):
    editor = Editor(simple)
    editor.mark_division(1, 1, 3, 5)
    editor.delete(1)
    assert all(t.parent == 0 for t in simple.tracks) and not simple.events


def test_swap_and_join(simple):
    editor = Editor(simple)
    editor.swap(1, 2, 5)
    assert simple.labels[4][15, 15] == 1 and simple.labels[5][15, 15] == 2
    new = editor.split_track(3, 7)
    editor.merge(3, new)
    assert (simple.tracks[3].start, simple.tracks[3].end) == (5, 9)


def test_gaps_are_filled(simple):
    editor = Editor(simple)
    editor.delete(1, 4)
    editor.delete(1, 5)
    assert editor.fill_gaps(1) == 2
    assert (simple.labels[4] == 1).sum() == 100


@pytest.mark.parametrize(
    "bad",
    [
        lambda e: e.paint(99, [(1, 1)], 3),
        lambda e: e.paint(0, [(15, 15)], 2, 2),
        lambda e: e.merge(1, 1),
        lambda e: e.cut(0, 1, (0, 0), (5, 0)),
        lambda e: e.set_parent(2, 1),
        lambda e: e.delete(77),
        lambda e: e.split_track(1, 0),
        lambda e: e.mark_division(1, 2, 3, 5),
        lambda e: e.undo(),
    ],
)
def test_impossible_edits_change_nothing(simple, bad):
    before = state(simple)
    with pytest.raises(EditError):
        bad(Editor(simple))
    assert state(simple) == before and simple.edits() == []


def test_a_new_edit_ends_the_redo_branch(simple):
    editor = Editor(simple)
    editor.set_class([1], "a")
    editor.undo()
    editor.set_class([1], "b")
    assert not editor.can_redo and [e["op"] for e in simple.edits()] == [
        "set_class",
        "undo",
        "set_class",
    ]


# Analysis


def moving(simple, path_x):
    """Give cell 1 a known path."""
    labels = np.zeros_like(simple.labels.stack())
    for t, x in enumerate(path_x):
        labels[t, 10:15, x : x + 5] = 1
        simple.labels[t] = labels[t]
    simple.tracks = Tracks([Track(1, 0, len(path_x) - 1)])
    simple.events = []
    simple.frames_changed(list(range(len(path_x))))
    simple._tables.clear()
    return simple


def test_straight_motion_in_physical_units(simple):
    p = moving(simple, range(5, 55, 5))  # 5 px a frame = 2.5 um a minute
    row = track_table(p).iloc[0]
    assert row["mean_speed"] == pytest.approx(2.5)
    assert row["directionality"] == pytest.approx(1)
    assert row["persistence"] == pytest.approx(1)
    assert row["msd_exponent"] == pytest.approx(2, abs=0.01)
    assert row["mean_area"] == pytest.approx(25 * 0.25)
    assert row["net_displacement"] == pytest.approx(22.5) and row["duration"] == 9


def test_going_there_and_back(simple):
    p = moving(simple, [10, 20, 30, 40, 50, 40, 30, 20, 10, 10])
    row = track_table(p).iloc[0]
    assert row["net_displacement"] == 0 and row["path_length"] == pytest.approx(40)


def test_msd_respects_gaps():
    frames = np.array([0, 1, 3, 4])
    xy = np.stack([frames, np.zeros(4)], 1).astype(float)
    np.testing.assert_allclose(analysis.msd(xy, frames, 3), [1, 4, 9])


def test_drift_is_removed_from_positions(simple):
    p = moving(simple, range(5, 55, 5))
    p.drift = np.stack([np.zeros(10), np.arange(10) * 5.0], 1)
    assert track_table(p).iloc[0]["path_length"] == pytest.approx(0, abs=1e-6)


def test_counts_match_labels(project):
    frames = frame_table(project)
    assert frames["cells"].tolist() == [len(np.unique(f)) - 1 for f in project.labels.stack()]
    assert frames["divisions"].sum() == sum(e.kind == "division" for e in project.events)


def test_comparison_uses_movies_as_replicates(simple, monkeypatch):
    rng = np.random.default_rng(0)
    made = []

    class Fake:
        def __init__(self, name, condition, shift):
            self.name, self.condition = name, condition
            self.pixel_size_um, self.frame_interval_s = 1.0, 60.0
            self.table = pd.DataFrame({"mean_speed": rng.normal(1 + shift, 0.1, 50)})

    for k in range(4):
        made += [Fake(f"c{k}", "control", 0), Fake(f"d{k}", "drug", 0.5)]
    monkeypatch.setattr(analysis, "track_table", lambda p: p.table)
    r = compare(made)
    (pair,) = r["pairs"]
    assert [g["n"] for g in r["groups"]] == [4, 4] and not r["warnings"]
    assert pair["difference"] == pytest.approx(0.5, abs=0.05) and pair["p_adjusted"] < 0.001
    assert "too small" in compare(made, level="cell")["warnings"][0]
    few = compare(made[:3])
    assert not few["pairs"] and "Fewer than 3" in few["warnings"][0]


def test_holm():
    assert analysis.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# Exports and the command line


def test_every_export(project, tmp_path):
    made = {k: export(project, k, tmp_path / "out") for k in KINDS}
    tracks = pd.read_csv(made["csv"] / "tracks.csv", encoding="utf-8-sig")
    assert len(tracks) == len(project.tracks) and "mean_speed (µm/min)" in tracks
    assert set(pd.ExcelFile(made["xlsx"]).sheet_names) == {
        "tracks",
        "cells",
        "frames",
        "events",
        "about",
    }
    np.testing.assert_array_equal(open_movie(made["labels"]).stack(3)[0], project.labels[3])
    labels, _ = read_ctc(made["ctc"])
    np.testing.assert_array_equal(labels > 0, project.labels.stack() > 0)
    mask = tifffile.imread(made["training"] / "masks" / "t0000.tif")
    assert mask.max() == len(np.unique(mask)) - 1
    assert made["pdf"].read_bytes()[:4] == b"%PDF"
    text = made["html"].read_text(encoding="utf-8")
    assert "synthetic movies only" in text and 'src="http' not in text


def test_report_escapes_names(project, tmp_path):
    project.set_details(name="<script>alert(1)</script>")
    assert "<script>" not in export(project, "html", tmp_path).read_text(encoding="utf-8")


def test_batch_survives_a_bad_movie(movie_file, tmp_path):
    good = tmp_path / "in" / "drug"
    good.mkdir(parents=True)
    (good / "a.ome.tif").write_bytes(movie_file.read_bytes())
    (tmp_path / "in" / "list.csv").write_text(
        "movie,condition\ndrug/a.ome.tif,drug\nmissing.tif,x\n"
    )
    assert [i.condition for i in find_movies(tmp_path / "in")] == ["drug"]
    done, failed = run_batch(find_movies(tmp_path / "in" / "list.csv"), tmp_path / "out", Config())
    assert len(done) == 1 and done[0].condition == "drug"
    assert len(failed) == 1 and "missing.tif" in failed[0][1]


def test_command_line(movie_file, tmp_path, capsys):
    out = tmp_path / "cli.bio"
    assert main(["run", str(movie_file), "--out", str(out), "--set", "tracking.max_gap=1"]) == 0
    assert Project.open(out).config.tracking.max_gap == 1
    assert main(["export", str(out), "csv"]) == 0
    capsys.readouterr()
    assert main(["score", str(out), str(movie_file.parent / "01_GT")]) == 0
    assert json.loads(capsys.readouterr().out)["TRA"] > 0.9
    assert main(["run", str(movie_file), "--out", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["models", "list"]) == 0 and "CC-BY-NC" in capsys.readouterr().out
    assert main(["data", "list"]) == 0


def test_stored_measurements_follow_edits(project):
    def fresh():
        copy = Project.open(project.folder)
        for old in copy.folder.glob("measurements-r*.csv"):
            old.rename(old.with_suffix(".hidden"))
        table = copy.measurements()
        for new in copy.folder.glob("measurements-r*.csv"):
            new.unlink()
        for old in copy.folder.glob("*.hidden"):
            old.rename(old.with_suffix(".csv"))
        return table

    def check():
        reopened = Project.open(project.folder).measurements()
        pd.testing.assert_frame_equal(reopened, fresh(), check_dtype=False)
        pd.testing.assert_frame_equal(project.measurements(), reopened, check_dtype=False)

    check()
    editor = Editor(project)
    editor.paint(1, [(4, 4)], 3)
    check()
    editor.undo()
    editor.paint(3, [(6, 6)], 4)  # same number of edits as before the undo, other pixels
    check()
    assert len(list(project.folder.glob("measurements-r*.csv"))) == 1
