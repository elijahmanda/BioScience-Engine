import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bioscience_engine.server.app import create_app
from bioscience_engine.synthetic import write_sample

TOKEN = "test-token"


@pytest.fixture(scope="module")
def movie_file(sample, tmp_path_factory):
    return write_sample(tmp_path_factory.mktemp("movies"), sample)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app = create_app(tmp_path_factory.mktemp("ws"), TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8420") as c:
        c.headers["Authorization"] = f"Bearer {TOKEN}"
        yield c


def finish(client, job, seconds=60):
    until = time.time() + seconds
    while time.time() < until:
        now = next(j for j in client.get("/api/jobs").json() if j["id"] == job["id"])
        if now["state"] not in ("waiting", "running"):
            return now
        time.sleep(0.05)
    raise AssertionError(f"job still {now}")


def unpack(data):
    _, h, w, size = np.frombuffer(data[:16], "<u4")
    return np.frombuffer(data[16:], f"<u{size}").reshape(h, w)


@pytest.fixture(scope="module")
def project(client, movie_file):
    body = {"path": str(movie_file), "name": "First / movie", "condition": "control"}
    job = finish(client, client.post("/api/analyze", json=body).json())
    assert job["state"] == "done", job
    return job["result"]["project"]


def test_strangers_are_kept_out(tmp_path):
    app = create_app(tmp_path, TOKEN)
    outside = TestClient(app, base_url="http://127.0.0.1:8420", follow_redirects=False)
    assert outside.get("/api/info").status_code == 401
    assert outside.get("/?token=wrong").status_code == 401
    assert outside.get(f"/api/info?token={TOKEN}").status_code == 401  # only the front page
    first = outside.get(f"/?token={TOKEN}")
    assert first.status_code == 303 and "HttpOnly" in first.headers["set-cookie"]
    assert outside.get("/api/info").status_code == 200  # the cookie is now held
    assert outside.get("/api/info", headers={"Origin": "http://evil.test"}).status_code == 403
    assert outside.get("/api/info", headers={"Host": "evil.test:8420"}).status_code == 403


def test_info_describes_the_installation(client):
    info = client.get("/api/info").json()
    assert {p["id"] for p in info["presets"]} >= {"nuclei", "cells"}
    assert "SegmentationConfig" in info["schema"]["$defs"]
    assert all(m["weights_licence"] for m in info["methods"])


def test_movie_info_image_and_preview(client, movie_file, sample):
    q = {"path": str(movie_file)}
    info = client.get("/api/movie", params=q).json()
    assert info["frames"] == sample.movie.n_frames and info["pixel_size_um"]
    image = unpack(client.get("/api/movie/image", params={**q, "t": 3}).content)
    np.testing.assert_array_equal(image, sample.movie.stack(3, 0)[0])
    shown = client.post("/api/movie/preview", json={**q, "frame": 0})
    labels = unpack(shown.content)
    assert int(shown.headers["X-Cells"]) == len(np.unique(labels)) - 1 > 3
    bad = client.post(
        "/api/movie/preview", json={**q, "config": {"segmentation": {"sensitivity": 7}}}
    )
    assert bad.status_code == 422 and "sensitivity" in bad.json()["detail"]
    assert client.get("/api/movie", params={"path": "/nowhere.tif"}).status_code == 404
    assert client.get("/api/movie/image", params={**q, "t": 999}).status_code == 404


def test_float_movies_keep_their_range(client, tmp_path):
    import tifffile

    data = np.random.default_rng(0).normal(0.5, 0.1, (3, 40, 50)).astype(np.float32)
    tifffile.imwrite(tmp_path / "f.tif", data, imagej=True, metadata={"axes": "TYX"})
    q = {"path": str(tmp_path / "f.tif")}
    scale = client.get("/api/movie", params=q).json()["channels"][0]
    got = unpack(client.get("/api/movie/image", params={**q, "t": 1}).content)
    back = got * scale["gain"] + scale["offset"]
    ok = (got > 0) & (got < 65535)
    np.testing.assert_allclose(back[ok], data[1][ok], atol=1e-3)


def test_upload(client, movie_file):
    sent = client.put("/api/uploads/abcdef123456/a%20b.ome.tif", content=movie_file.read_bytes())
    path = sent.json()["path"]
    assert path.endswith("a b.ome.tif")
    assert client.get("/api/movie", params={"path": path}).status_code == 200
    assert client.put("/api/uploads/abcdef123456/run.exe", content=b"x").status_code == 415
    assert client.put("/api/uploads/..%2F..%2Fx/a.tif", content=b"x").status_code >= 400


def test_project_can_be_read(client, project):
    assert "/" not in project
    p = client.get(f"/api/projects/{project}").json()
    assert p["card"]["name"] == "First / movie" and p["card"]["condition"] == "control"
    assert p["has_truth"] and not p["missing"]
    labels = unpack(client.get(f"/api/projects/{project}/labels/0").content)
    g = p["geometry"]
    first = [i for i, f in enumerate(g["frame"]) if f == 0]
    assert {g["track"][i] for i in first} == set(np.unique(labels)) - {0}
    a = client.get(f"/api/projects/{project}/analysis").json()
    assert a["summary"]["tracks"] == len(p["tracks"]) == len(a["tracks"]["track_id"])
    assert a["units"]["mean_speed"] == "µm/min"
    scored = client.get(f"/api/projects/{project}/score").json()
    assert scored["TRA"] > 0.9
    assert client.get("/api/projects").json()[0]["id"] == project
    assert client.get(f"/api/projects/{project}/thumb").content.startswith(b"\x89PNG")


@pytest.mark.parametrize("name", ["..", "%2E%2E", "nope.bio", "..%2Fx.bio", "a%2Fb.bio"])
def test_only_projects_in_the_workspace_are_served(client, name):
    r = client.get(f"/api/projects/{name}")
    assert r.status_code == 404


def test_edit_undo_redo(client, project):
    url = f"/api/projects/{project}"
    before = client.get(url).json()
    edit = {"op": "paint", "args": {"t": 2, "points": [[5, 5], [9, 5]], "radius": 3}}
    after = client.post(f"{url}/edit", json=edit).json()
    assert after["frames"] == [2] and after["can_undo"]
    assert after["result"] in {t["id"] for t in after["tracks"]}
    assert set(after["geometry"]["frame"]) == {2}
    undone = client.post(f"{url}/undo").json()
    assert undone["tracks"] == before["tracks"] and undone["frames"] == [2] and undone["can_redo"]
    assert client.post(f"{url}/redo").json()["tracks"] == after["tracks"]
    client.post(f"{url}/undo")
    wrong = client.post(f"{url}/edit", json={"op": "delete", "args": {"track_id": 9999}})
    assert wrong.status_code == 422 and "9999" in wrong.json()["detail"]
    for body in ({"op": "undo"}, {"op": "_commit"}, {"op": "paint", "args": {"x": 1}}):
        assert client.post(f"{url}/edit", json=body).status_code == 400
    assert [e["op"] for e in client.get(f"{url}/edits").json()] == ["paint", "undo", "redo", "undo"]


@pytest.mark.parametrize("kind", ["csv", "xlsx", "labels", "ctc", "training", "html", "pdf"])
def test_exports_download(client, project, kind):
    r = client.get(f"/api/projects/{project}/export/{kind}")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    if kind in ("csv", "ctc", "training"):
        assert zipfile.ZipFile(io.BytesIO(r.content)).testzip() is None


def test_batch_compare_and_trash(client, movie_file):
    items = client.get("/api/batch/find", params={"path": str(movie_file.parent)}).json()
    assert any(i["path"] == str(movie_file) for i in items)
    rows = [{"path": str(movie_file), "name": f"b{i}", "condition": "xy"[i]} for i in range(2)]
    sent = client.post("/api/batch", json={"items": [*rows, {"path": "/gone.tif"}]}).json()
    assert len(sent["problems"]) == 1
    ids = [finish(client, j)["result"]["project"] for j in sent["jobs"]]
    r = client.get("/api/compare", params={"ids": ids}).json()
    assert len(r["groups"]) == 2 and r["warnings"]
    moved = client.delete(f"/api/projects/{ids[0]}").json()["moved_to"]
    assert json.loads((Path(moved) / "project.json").read_text())["name"] == "b0"
    assert ids[0] not in {p["id"] for p in client.get("/api/projects").json()}


def test_a_job_can_be_cancelled(client, movie_file):
    jobs = [
        client.post("/api/analyze", json={"path": str(movie_file), "name": n}).json()
        for n in ("one", "two")
    ]
    for j in jobs:
        client.delete(f"/api/jobs/{j['id']}")
    assert [finish(client, j)["state"] for j in jobs] == ["cancelled", "cancelled"]
    assert not {"one.bio", "two.bio"} & {p["id"] for p in client.get("/api/projects").json()}


def test_details_change_the_units(client, project):
    url = f"/api/projects/{project}"
    p = client.patch(url, json={"pixel_size_um": None, "frame_interval_s": None}).json()
    assert p["movie"]["pixel_size_um"] is None
    assert client.get(f"{url}/analysis").json()["length"] == "px"
    assert client.patch(url, json={"pixel_size_um": -1}).status_code == 400
