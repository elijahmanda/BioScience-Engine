import hashlib
import io

import numpy as np
import pytest

from bioscience_engine import Config, metrics
from bioscience_engine.config import PRESETS, SegmentationConfig
from bioscience_engine.pipeline import segment_one
from bioscience_engine.segmentation import ModelUnavailable, segment_frame
from bioscience_engine.segmentation import stardist as sd


def discs(brightness, r=9, gap=60, shape=(120, 260)):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.random.default_rng(0).normal(100, 3, shape)
    for k, b in enumerate(brightness):
        image += b * (np.hypot(yy - 60, xx - 60 - k * gap) < r)
    return image.astype(np.float32)


def count(image, **settings):
    return int(segment_frame(image, SegmentationConfig(diameter_px=18, **settings))[0].max())


def test_dim_cell_next_to_bright_one_is_found():
    labels, _ = segment_frame(discs([2000, 60, 2000]), SegmentationConfig(diameter_px=18))
    assert labels.max() == 3
    areas = np.bincount(labels.ravel())[1:]
    assert np.all(np.abs(areas / (np.pi * 81) - 1) < 0.45)


@pytest.mark.parametrize("method", ["nuclei", "cells"])
def test_empty_images_give_nothing(method):
    noise = np.random.default_rng(1).normal(100, 5, (128, 128)).astype(np.float32)
    assert count(np.zeros((128, 128), np.float32), method=method) == 0
    assert count(noise, method=method) == 0


def test_size_and_border_filters():
    image = discs([500, 500, 500])
    assert count(image) == 3
    assert count(image, min_area_px=2000) == 0
    assert count(image, max_area_px=20) == 0
    assert count(image[:, 60:], exclude_border=True) == 2


@pytest.mark.parametrize("preset,floor", [("nuclei", 0.95), ("cells", 0.85)])
def test_synthetic_accuracy(sample, preset, floor):
    frames = list(range(0, 24, 6))
    found = np.stack([segment_one(sample.movie, PRESETS[preset]["config"], t)[0] for t in frames])
    assert metrics.centre_match_score(sample.labels[frames], found, 12).recall >= floor


def test_whole_cells_return_nuclei(sample):
    labels, nuclei = segment_one(sample.movie, PRESETS["cells"]["config"], 0)
    assert nuclei.dtype == bool and 0 < nuclei.sum() < (labels > 0).sum()


def test_channel_out_of_range(sample):
    with pytest.raises(ValueError, match="channels 0 to 1"):
        segment_one(sample.movie, Config().updated(segmentation={"channel": 5}), 0)


def test_noncommercial_model_needs_consent():
    with pytest.raises(ModelUnavailable, match="accept_noncommercial_weights"):
        count(np.zeros((32, 32), np.float32), method="cellpose")


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="unknown segmentation method"):
        count(np.zeros((8, 8), np.float32), method="magic")
    with pytest.raises(ValueError):
        SegmentationConfig(min_cell_size=3)


def test_tampered_model_is_refused(monkeypatch, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("h5py")
    monkeypatch.setenv("BIOSCIENCE_ENGINE_HOME", str(tmp_path))
    monkeypatch.setattr(sd.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"evil"))
    with pytest.raises(ModelUnavailable, match=hashlib.sha256(b"evil").hexdigest()):
        sd.download()
    assert not sd.model_path().exists()


def test_polygon_suppression_keeps_the_most_probable():
    prob, dist = np.zeros((40, 40)), np.full((40, 40, 32), 10.0)
    prob[10, 10], prob[10, 13], prob[28, 28] = 0.9, 0.8, 0.7
    assert sd.polygons_to_labels(prob, dist, 0.5, (80, 80)).max() == 2


@pytest.mark.network
def test_stardist_on_synthetic(sample):
    pytest.importorskip("onnxruntime")
    sd.download()
    labels, _ = segment_one(sample.movie, PRESETS["stardist"]["config"], 0)
    assert metrics.centre_match_score(sample.labels[:1], labels[None], 12).recall >= 0.95
