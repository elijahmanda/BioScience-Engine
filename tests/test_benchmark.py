"""Accuracy floors, a little under the measured values, so a regression fails the build."""

import pytest

from bioscience_engine import benchmark


@pytest.mark.real
@pytest.mark.parametrize(
    "sequence,tra,det,seg", [("01", 0.94, 0.95, 0.75), ("02", 0.83, 0.84, 0.64)]
)
def test_huh7(huh7, sequence, tra, det, seg):
    r = benchmark.huh7(huh7, sequence)
    assert r["TRA"] >= tra and r["DET"] >= det and r["SEG"] >= seg


def test_synthetic_events():
    """Seeds here are never used by tools/fit_events.py."""
    rates = {"division_rate": 0.02, "death_rate": 0.015}
    runs = [
        benchmark.synthetic(s, n_frames=30, size=360, n_cells=18, **rates) for s in (301, 302, 303)
    ]
    assert min(r["TRA"] for r in runs) > 0.9
    assert benchmark.pooled(runs, "division").f1 > 0.8
    death = benchmark.pooled(runs, "death")
    assert death.recall > 0.7 and death.precision > 0.55
