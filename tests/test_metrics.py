import numpy as np
import pytest

from bioscience_engine.metrics import (
    centre_match_score,
    crop_to_field,
    division_score,
    match_events,
    seg_score,
    tracking_score,
)
from bioscience_engine.tracks import Track, Tracks, read_ctc, write_ctc


def movie():
    """Cell 1 divides into 2 and 3 at frame 2; cell 4 stays."""
    m = np.zeros((4, 40, 40), np.int32)
    m[:2, 5:15, 10:20] = 1
    m[2:, 3:9, 10:20] = 2
    m[2:, 12:18, 10:20] = 3
    m[:, 28:36, 28:36] = 4
    return m, Tracks([Track(1, 0, 1), Track(2, 2, 3, 1), Track(3, 2, 3, 1), Track(4, 0, 3)])


def test_perfect_result():
    m, t = movie()
    s = tracking_score(m, t, m, t)
    assert (s.DET, s.TRA, s.LNK) == (1, 1, 1)
    assert seg_score([(m[0], m[0])]) == 1
    assert division_score(m, t, m, t, 10).f1 == 1


def test_costs_by_hand():
    m, t = movie()
    r = m.copy()
    r[1][r[1] == 4] = 0  # one miss (10) and the two links around it (2 * 1.5)
    s = tracking_score(m, t, r, Tracks.from_labels(r, {2: 1, 3: 1}))
    # The result links cell 4 across the gap: one link that truth does not have (1).
    n_links = 1 + 1 + 1 + 3 + 2  # within cells 1 to 4, then parent to each daughter
    assert s.truth_cells == 10 and s.truth_links == n_links
    assert s.missed == 1 and s.links_missing == 2 and s.links_wrong == 1
    assert pytest.approx(1 - 10 / 100) == s.DET
    assert pytest.approx(1 - 14 / (100 + 1.5 * n_links)) == s.TRA


def test_merge_and_wrong_link_kind():
    m, t = movie()
    r = m.copy()
    r[r == 2] = 1  # the parent carries on as one daughter
    s = tracking_score(m, t, r, Tracks([Track(1, 0, 3), Track(3, 2, 3, 1), Track(4, 0, 3)]))
    assert s.links_wrong_kind == 1
    merged = m.copy()
    merged[2:, 3:18, 10:20] = 2
    assert tracking_score(m, t, merged, Tracks.from_labels(merged)).merged == 2


def test_empty_result_scores_zero():
    m, t = movie()
    s = tracking_score(m, t, np.zeros_like(m), Tracks())
    assert (s.DET, s.TRA, s.LNK) == (0, 0, 0)
    assert seg_score([(m[0], np.zeros_like(m[0]))]) == 0


def test_ctc_round_trip_splits_gaps(tmp_path):
    m, t = movie()
    m[1][m[1] == 4] = 0
    write_ctc(tmp_path, m, t)
    labels, tracks = read_ctc(tmp_path)
    (piece,) = [x for x in tracks if x.parent == 4]
    assert (piece.start, piece.end) == (2, 3)
    assert tracks[2].parent == 1
    np.testing.assert_array_equal(labels > 0, m > 0)


def test_centre_matching_and_events():
    m, _ = movie()
    assert centre_match_score(m, np.roll(m, 3, axis=2), 5).recall == 1
    assert centre_match_score(m[:, :24], np.roll(m, 12, axis=2)[:, :24], 5).recall == 0
    assert match_events([(3, 0, 0)], [(5, 0, 0)], 5, 1).correct == 0
    assert match_events([(3, 0, 0)], [(4, 0, 3)], 5, 1).correct == 1


def test_field_of_interest():
    m = np.zeros((20, 20), int)
    m[0:3, 0:3], m[8:12, 8:12], m[3:7, 0:9] = 1, 2, 3
    assert set(np.unique(crop_to_field(m, 5))) == {0, 2, 3}
