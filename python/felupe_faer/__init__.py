"""Sparse direct solver for FElupe based on the supernodal factorizations of faer."""

from ._core import __version__
from ._factorize import Factorization, factorize
from ._solver import FaerSolver, spsolve

__all__ = ["Factorization", "FaerSolver", "__version__", "factorize", "spsolve"]
