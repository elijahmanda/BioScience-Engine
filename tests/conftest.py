from pathlib import Path

import pytest

from bioscience_engine import Config, run
from bioscience_engine.synthetic import simulate

ARCHIVE = Path(__file__).parents[1] / "data" / "Fluo-C2DL-Huh7.zip"


@pytest.fixture(scope="session")
def sample():
    """A small movie with divisions and deaths."""
    return simulate(seed=43, n_frames=24, size=260, n_cells=10, division_rate=0.03, death_rate=0.02)


@pytest.fixture(scope="session")
def result(sample):
    return run(sample.movie, Config())


@pytest.fixture(scope="session")
def huh7(tmp_path_factory):
    from bioscience_engine.benchmark import extract_huh7

    if not ARCHIVE.exists():
        pytest.skip("data/Fluo-C2DL-Huh7.zip is not here")
    return extract_huh7(ARCHIVE, tmp_path_factory.mktemp("huh7"))
