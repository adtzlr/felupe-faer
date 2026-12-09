"""Sparse direct solver for FElupe based on the supernodal factorizations of faer."""

from ._core import __version__
from ._solver import FaerSolver, spsolve

__all__ = ["FaerSolver", "spsolve", "__version__"]
