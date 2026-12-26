"""BioScience Engine: cell segmentation, tracking and analysis for microscopy movies."""

from .config import PRESETS, Config
from .io import Movie, open_movie
from .pipeline import Result, run

__version__ = "1.0.0"
__all__ = ["PRESETS", "Config", "Movie", "Result", "__version__", "open_movie", "run"]
