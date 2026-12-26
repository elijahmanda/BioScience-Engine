import pytest

from bioscience_engine import Config, run
from bioscience_engine.datasets import movies_of
from bioscience_engine.synthetic import simulate


@pytest.fixture(scope="session")
def sample():
    """A small movie with divisions and deaths."""
    return simulate(seed=43, n_frames=24, size=260, n_cells=10, division_rate=0.03, death_rate=0.02)


@pytest.fixture(scope="session")
def result(sample):
    return run(sample.movie, Config())


@pytest.fixture(scope="session")
def huh7():
    ready = movies_of("huh7")
    if not ready:
        pytest.skip("get the real movies first: bio data get huh7")
    return ready[0][0].parent
