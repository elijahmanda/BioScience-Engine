import numpy as np
import pytest
import tifffile
from PIL import Image

from bioscience_engine.io import Movie, MovieError, open_movie, write_ome_tiff


def test_ome_tiff_keeps_axes_and_calibration(tmp_path):
    data = np.random.default_rng(0).integers(0, 60000, (3, 2, 4, 20, 30), dtype=np.uint16)
    write_ome_tiff(tmp_path / "m.ome.tif", data, "TCZYX", 0.32, 90.0, ["DAPI", "GFP"])
    movie = open_movie(tmp_path / "m.ome.tif")
    assert movie.shape == data.shape and movie.dtype == np.uint16
    assert movie.pixel_size_um == pytest.approx(0.32)
    assert movie.frame_interval_s == pytest.approx(90)
    assert movie.channel_names == ["DAPI", "GFP"]
    np.testing.assert_array_equal(movie.stack(2, 1), data[2, 1])


@pytest.mark.parametrize("unit,value,microns", [("nm", 650, 0.65), ("mm", 0.001, 1.0)])
def test_ome_units_are_converted(tmp_path, unit, value, microns):
    meta = {"axes": "TYX", "PhysicalSizeX": value, "PhysicalSizeXUnit": unit,
            "TimeIncrement": 2, "TimeIncrementUnit": "min"}  # fmt: skip
    tifffile.imwrite(tmp_path / "u.ome.tif", np.zeros((2, 8, 8), np.uint8), ome=True, metadata=meta)
    movie = open_movie(tmp_path / "u.ome.tif")
    assert movie.pixel_size_um == pytest.approx(microns)
    assert movie.frame_interval_s == pytest.approx(120)


def test_imagej_calibration(tmp_path):
    tifffile.imwrite(
        tmp_path / "ij.tif", np.zeros((4, 16, 16), np.uint16), imagej=True,
        resolution=(2.0, 2.0), metadata={"axes": "TYX", "unit": "um", "finterval": 30.0},
    )  # fmt: skip
    movie = open_movie(tmp_path / "ij.tif")
    assert movie.n_frames == 4
    assert movie.pixel_size_um == pytest.approx(0.5)
    assert movie.frame_interval_s == pytest.approx(30)


def test_plain_stack_is_time_and_axes_can_be_overridden(tmp_path):
    tifffile.imwrite(tmp_path / "s.tif", np.zeros((5, 16, 16), np.uint8), photometric="minisblack")
    assert open_movie(tmp_path / "s.tif").shape == (5, 1, 1, 16, 16)
    assert open_movie(tmp_path / "s.tif", axes="ZYX").shape == (1, 1, 5, 16, 16)


def test_folder_sorts_numbers_naturally(tmp_path):
    for i in (10, 2, 1):
        Image.fromarray(np.full((8, 8), i, np.uint8)).save(tmp_path / f"img{i}.png")
    movie = open_movie(tmp_path)
    assert [int(movie.stack(t).max()) for t in range(3)] == [1, 2, 10]


def test_folder_with_channel_tokens(tmp_path):
    for t in range(3):
        for c in (1, 2):
            image = np.full((8, 8), 10 * t + c, np.uint16)
            tifffile.imwrite(tmp_path / f"exp_t{t:03d}_c{c}.tif", image)
    movie = open_movie(tmp_path)
    assert movie.shape[:3] == (3, 2, 1)
    assert movie.stack(2, 1).max() == 22


def test_folder_with_missing_channel_file_is_refused(tmp_path):
    for name in ("a_t0_c1", "a_t0_c2", "a_t1_c1"):
        tifffile.imwrite(tmp_path / f"{name}.tif", np.zeros((8, 8), np.uint16))
    with pytest.raises(MovieError, match="do not fill"):
        open_movie(tmp_path)


def test_clear_errors(tmp_path):
    (tmp_path / "empty.tif").write_bytes(b"")
    with pytest.raises(MovieError, match="not a readable TIFF"):
        open_movie(tmp_path / "empty.tif")
    (tmp_path / "a.czi").write_bytes(b"x")
    with pytest.raises(MovieError, match="OME-TIFF"):
        open_movie(tmp_path / "a.czi")
    with pytest.raises(FileNotFoundError):
        open_movie(tmp_path / "nope.tif")
    folder = tmp_path / "zeros"
    folder.mkdir()
    (folder / "t000.tif").write_bytes(b"")
    with pytest.raises(MovieError, match="the file is empty"):
        open_movie(folder)


def test_frames_of_different_sizes_are_refused(tmp_path):
    tifffile.imwrite(tmp_path / "t0.tif", np.zeros((8, 8), np.uint8))
    tifffile.imwrite(tmp_path / "t1.tif", np.zeros((9, 8), np.uint8))
    with pytest.raises(MovieError, match="different size"):
        open_movie(tmp_path).stack(1)


def test_checksum_tracks_content():
    a, b = (Movie.from_array(np.full((2, 4, 4), v, np.uint8)) for v in (0, 1))
    assert a.checksum() == Movie.from_array(np.zeros((2, 4, 4), np.uint8)).checksum()
    assert a.checksum() != b.checksum()
