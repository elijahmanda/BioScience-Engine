"""StarDist nuclei model, run with ONNX Runtime instead of TensorFlow.

Schmidt et al., "Cell Detection with Star-convex Polygons", MICCAI 2018.
The official ``2D_versatile_fluo`` weights (BSD-3-Clause, trained on a subset of
the 2018 Data Science Bowl nuclei) are downloaded from the authors' release,
checked against the checksum in the StarDist source, and rebuilt as an ONNX graph.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import polygon
from skimage.transform import resize

from ..config import SegmentationConfig
from .base import Method, ModelUnavailable, register
from .classical import estimate_diameter

URL = "https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_fluo.zip"
SHA256 = "4ad678d0758eed6e55625f1b5ae30771e59adb79f1239e09b9772eac8846c3dd"
NMS = 0.3
MODEL_DIAMETER = 20.0  # px; nuclei near this size suit the training data


def model_dir() -> Path:
    root = os.environ.get("BIOSCIENCE_ENGINE_HOME", Path.home() / ".bioscience-engine")
    return Path(root) / "models"


def model_path() -> Path:
    return model_dir() / "stardist-2D_versatile_fluo.onnx"


def download() -> Path:
    """Fetch, verify and convert the model. Does nothing if it is already there."""
    target = model_path()
    if target.exists():
        return target
    try:
        import h5py  # noqa: F401
        import onnx  # noqa: F401
    except ImportError as err:
        raise ModelUnavailable('install the extra: pip install "bioscience-engine[dl]"') from err
    with urllib.request.urlopen(URL, timeout=60) as response:
        payload = response.read()
    if (digest := hashlib.sha256(payload).hexdigest()) != SHA256:
        raise ModelUnavailable(f"the downloaded model has an unexpected checksum: {digest}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        weights = archive.read("weights_best.h5")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(_to_onnx(weights))
    partial.replace(target)
    return target


def _to_onnx(weights: bytes) -> bytes:
    """Rebuild the published U-Net (grid 2, depth 3, 32 rays) from its Keras weights."""
    import h5py
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, consts = [], []
    with h5py.File(io.BytesIO(weights)) as store:

        def conv(name: str, source: str, activation: str | None = "Relu") -> str:
            group = store[name][name]
            kernel = np.asarray(group["kernel:0"]).transpose(3, 2, 0, 1)
            consts.append(numpy_helper.from_array(kernel, f"{name}.w"))
            consts.append(numpy_helper.from_array(np.asarray(group["bias:0"]), f"{name}.b"))
            pad = kernel.shape[2] // 2
            out = f"{name}.out"
            raw = out if activation is None else f"{name}.raw"
            nodes.append(
                helper.make_node("Conv", [source, f"{name}.w", f"{name}.b"], [raw], pads=[pad] * 4)
            )
            if activation:
                nodes.append(helper.make_node(activation, [raw], [out]))
            return out

        def pool(source: str, name: str) -> str:
            nodes.append(
                helper.make_node("MaxPool", [source], [name], kernel_shape=[2, 2], strides=[2, 2])
            )
            return name

        consts.append(numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "twice"))
        x = pool(conv("conv2d_2", conv("conv2d_1", "image")), "grid")
        skips = []
        for level in range(3):
            x = conv(f"down_level_{level}_no_1", conv(f"down_level_{level}_no_0", x))
            skips.append(x)
            x = pool(x, f"pool{level}")
        x = conv("middle_2", conv("middle_0", x))
        for level in reversed(range(3)):
            nodes.append(
                helper.make_node(
                    "Resize", [x, "", "twice"], [f"up{level}"], mode="nearest",
                    coordinate_transformation_mode="asymmetric", nearest_mode="floor",
                )
            )  # fmt: skip
            nodes.append(
                helper.make_node("Concat", [f"up{level}", skips[level]], [f"cat{level}"], axis=1)
            )
            x = conv(f"up_level_{level}_no_2", conv(f"up_level_{level}_no_0", f"cat{level}"))
        x = conv("features", x)
        prob, dist = conv("prob", x, "Sigmoid"), conv("dist", x, None)

    def info(name: str, channels: int):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, channels, None, None])

    graph = helper.make_graph(
        nodes, "stardist_2D_versatile_fluo", [info("image", 1)], [info(prob, 1), info(dist, 32)],
        consts,
    )  # fmt: skip
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


@lru_cache(maxsize=1)
def _session(path: str):
    try:
        import onnxruntime
    except ImportError as err:
        raise ModelUnavailable('install the extra: pip install "bioscience-engine[dl]"') from err
    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])


def predict(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Object probability ``(h, w)`` and ray lengths ``(h, w, 32)`` on a 2 px grid."""
    if not model_path().exists():
        raise ModelUnavailable("the StarDist model is not installed: run `bio models get stardist`")
    low, high = np.percentile(image, [1, 99.8])
    norm = ((image - low) / max(high - low, 1e-6)).astype(np.float32)
    h, w = norm.shape
    norm = np.pad(norm, ((0, -h % 16), (0, -w % 16)), mode="reflect")
    session = _session(str(model_path()))
    prob, dist = session.run(None, {"image": norm[None, None]})
    gh, gw = -(-h // 2), -(-w // 2)
    return prob[0, 0, :gh, :gw], np.maximum(dist[0].transpose(1, 2, 0), 1e-3)[:gh, :gw]


def polygons_to_labels(
    prob: np.ndarray, dist: np.ndarray, threshold: float, shape: tuple[int, int], nms: float = NMS
) -> np.ndarray:
    """Greedy non-maximum suppression, most probable first, drawn into a label image."""
    labels = np.zeros(shape, np.int32)
    peak = prob == ndi.maximum_filter(prob, size=3)
    ys, xs = np.nonzero((prob > threshold) & peak)
    order = np.argsort(-prob[ys, xs], kind="stable")
    phi = np.linspace(0, 2 * np.pi, dist.shape[-1], endpoint=False)
    areas = [0]
    for k in order:
        y, x = ys[k], xs[k]
        rays = dist[y, x]
        rr, cc = polygon(2 * y + rays * np.sin(phi), 2 * x + rays * np.cos(phi), shape)
        if not len(rr):
            continue
        under = np.bincount(labels[rr, cc], minlength=len(areas))
        under[0] = 0
        smaller = np.minimum(np.array(areas), len(rr)).clip(1)
        if (under / smaller > nms).any():
            continue
        free = labels[rr, cc] == 0
        labels[rr[free], cc[free]] = len(areas)
        areas.append(int(free.sum()))
    return labels


def nuclei(image: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    diameter = cfg.diameter_px or estimate_diameter(image)
    scale = float(np.clip(MODEL_DIAMETER / diameter, 0.1, 4))
    if 0.8 < scale < 1.6:
        scale = 1.0
    h, w = image.shape
    small = image
    if scale != 1.0:
        size = (max(16, round(h * scale)), max(16, round(w * scale)))
        small = resize(image, size, order=1, preserve_range=True, anti_aliasing=scale < 1)
    prob, dist = predict(small)
    threshold = float(np.clip(0.479 + (0.5 - cfg.sensitivity) * 0.8, 0.05, 0.95))
    nms = float(np.clip(NMS + (cfg.split - 0.5) * 0.4, 0.05, 0.6))
    labels = polygons_to_labels(prob, dist, threshold, small.shape, nms)
    if scale != 1.0:
        labels = resize(labels, (h, w), order=0, preserve_range=True, anti_aliasing=False).astype(
            np.int32
        )
    return labels


register(
    Method(
        name="stardist",
        title="StarDist nuclei",
        description="Deep learning for fluorescent nuclei, strong when they touch.",
        code_licence="BSD-3-Clause",
        weights_licence="BSD-3-Clause",
        run=lambda image, seed, cfg: nuclei(image, cfg),
        is_ready=lambda: model_path().exists(),
        deep_learning=True,
    )
)
