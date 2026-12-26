"""Fit the division and death confidence models on synthetic movies.

    python tools/fit_events.py            # writes bioscience_engine/event_models.json

Training uses seeds 1000 and up; the benchmark and tests use other seeds.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

from bioscience_engine import events, repair, tracking
from bioscience_engine.config import PRESETS
from bioscience_engine.metrics import centroids
from bioscience_engine.pipeline import linking_table, raw_channels, segment_one
from bioscience_engine.synthetic import simulate


def examples(seed: int):
    rng = np.random.default_rng(seed)
    whole = seed % 3 == 0  # a third are whole-cell stains
    s = simulate(
        seed=seed, n_frames=36, size=420, n_cells=int(rng.integers(16, 34)),
        speed_px=float(rng.uniform(1, 3.5)), photons=float(rng.uniform(60, 300)),
        brightening=float(rng.choice([0.0, 0.5, 1.0])), division_rate=0.015, 
        death_rate=0.012, cytoplasm=0.2 if whole else 0.0,
    )  # fmt: skip
    cfg = PRESETS["cells" if whole else "nuclei"]["config"]
    channels = raw_channels(s.movie, cfg)
    n = s.movie.n_frames
    found = [segment_one(s.movie, cfg, t) for t in range(n)]
    raw = np.stack([f[0] for f in found])
    nuclei = np.stack([f[1] for f in found]) if whole else None
    raw, _ = repair.split_merges(raw, [channels(t)[0] for t in range(n)])
    # A low division cost offers the model false divisions to learn from.
    loose = cfg.tracking.model_copy(update={"division_cost": float(rng.uniform(0, 1))})
    table = linking_table(raw, nuclei, channels, 0)
    labels, tracks, _ = tracking.track(raw, table, loose)
    table = linking_table(labels, nuclei, channels, 0)
    last = n - 1

    true_div = [(d.frame, d.parent) for d in s.tracks.divisions()]
    spots = {t: centroids(s.labels[t]) for t in range(len(labels))}
    divisions, deaths = [], []
    for d, f in events.division_candidates(table, tracks, last):
        row = table[table["label"] == d.parent].iloc[-1]
        hit = any(
            abs(fr - d.frame) <= 1 and p in spots[fr - 1]
            and np.hypot(spots[fr - 1][p][0] - row.y, spots[fr - 1][p][1] - row.x) < 15
            for fr, p in true_div
        )  # fmt: skip
        divisions.append((f, hit))
    for t, f, row in events.death_candidates(table, tracks, last):
        hit = any(
            -4 <= t.end - end <= 1 and i in spots[t.end]
            and np.hypot(spots[t.end][i][0] - row[1], spots[t.end][i][1] - row[2]) < 15
            for i, end in s.deaths.items()
            if t.end <= end
        )  # fmt: skip
        deaths.append((f, hit))
    return divisions, deaths


def fit(data, names):
    x = np.array([f for f, _ in data])
    y = np.array([hit for _, hit in data], float)
    mean, scale = x.mean(0), x.std(0).clip(1e-3)
    z = np.clip((x - mean) / scale, -4, 4)

    def loss(w):
        margin = z @ w[:-1] + w[-1]
        value = np.mean(np.logaddexp(0, margin) - y * margin) + 0.01 * (w[:-1] @ w[:-1])
        error = 1 / (1 + np.exp(-margin)) - y
        return value, np.append(z.T @ error / len(y) + 0.02 * w[:-1], error.mean())

    w = minimize(loss, np.zeros(z.shape[1] + 1), jac=True).x
    guess = z @ w[:-1] + w[-1] > 0
    print(f"  {len(y)} examples, {int(y.sum())} real, training accuracy {np.mean(guess == y):.3f}")
    print("  " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(names, w, strict=False)))
    return {
        "features": list(names), "mean": mean.round(5).tolist(), "scale": scale.round(5).tolist(),
        "weights": w[:-1].round(5).tolist(), "bias": round(float(w[-1]), 5),
        "examples": len(y), "positives": int(y.sum()),
    }  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(examples, range(1000, 1000 + args.movies)))
    models = {}
    for name, k, features in (
        ("division", 0, events.DIVISION_FEATURES),
        ("death", 1, events.DEATH_FEATURES),
    ):
        print(name)
        models[name] = fit([e for r in results for e in r[k]], features)
    models["fitted_on"] = f"{args.movies} synthetic movies, seeds from 1000"
    events.MODEL_FILE.write_text(json.dumps(models, indent=1) + "\n")
