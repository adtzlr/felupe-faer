"""A factorization of a sparse matrix, which solves several right-hand sides (#14)."""

import time
import warnings

import numpy as np
from scipy.sparse import issparse

from ._core import pattern_positions, transpose_map
from ._solver import FaerSolver

# the seed of the random right-hand side of the probe
PROBE_SEED = 0


def factorize(
    A,
    symmetric=None,
    dtype=None,
    ordering="metis",
    pfactor=0,
    refine=10,
    tol=None,
    threads="auto",
    perturbation=None,
    singular="raise",
    scale=True,
):
    r"""Factorize a sparse matrix for the solution of linear equation systems with
    several right-hand sides, like ``f = factorize(A)`` and ``x = f.solve(b)``.

    The decomposition and its precision are chosen like by :class:`FaerSolver`, by
    a probe: the matrix is factorized and solved for a random right-hand side (with a
    fixed seed), and the fallbacks run until the backward error of the solution is below
    the tolerance, see :class:`FaerSolver`. A random right-hand side is not in the range
    of a singular matrix, so a singular matrix is detected, as well as the non-symmetric
    values of a matrix for the symmetric :math:`LDL^T` decomposition. The probe costs one
    solve with refinement. Then the factorization is fixed: :meth:`Factorization.solve`
    only refines the solution and reports its backward error.

    Parameters
    ----------
    A : scipy.sparse.sparray or scipy.sparse.spmatrix
        The square matrix.
    singular : str, optional
        What happens if the matrix is singular: ``"raise"`` (default) raises a
        :class:`numpy.linalg.LinAlgError`; ``"warn"`` keeps the factorization of the
        perturbed matrix with a :class:`~scipy.sparse.linalg.MatrixRankWarning`, e.g.
        for right-hand sides in the range of the matrix. If no decomposition succeeds,
        a :class:`numpy.linalg.LinAlgError` is raised in any case.
    **kwargs
        ``symmetric``, ``dtype``, ``ordering``, ``pfactor``, ``refine``, ``tol``,
        ``threads``, ``perturbation`` and ``scale``, see :class:`FaerSolver`. ``refine``
        and ``tol`` are also the defaults of :meth:`Factorization.solve`.

    Returns
    -------
    Factorization
        The factorization of the matrix.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import diags_array
    >>> import felupe_faer
    >>>
    >>> A = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(5, 5)).tocsc()
    >>> f = felupe_faer.factorize(A)
    >>> f.kind
    'ldlt'
    >>> f.solve(np.ones(5))
    array([2.5, 4. , 4.5, 4. , 2.5])
    >>> f.refactorize(2 * A)  # new values of the same pattern
    >>> f.solve(np.ones(5))
    array([1.25, 2.  , 2.25, 2.  , 1.25])
    """

    return Factorization(
        A,
        symmetric=symmetric,
        dtype=dtype,
        ordering=ordering,
        pfactor=pfactor,
        refine=refine,
        tol=tol,
        threads=threads,
        perturbation=perturbation,
        singular=singular,
        scale=scale,
        _stacklevel=4,
    )


class Factorization:
    r"""The factorization of a sparse matrix, see :func:`factorize`.

    Attributes
    ----------
    info : dict
        The timings and the measures of the last factorization (with the probe) or of
        the last solve, see :class:`FaerSolver`.
    """

    def __init__(self, A, singular="raise", _stacklevel=3, **kwargs):
        if singular not in ("raise", "warn"):
            raise ValueError('singular must be "raise" or "warn".')

        self._solver = FaerSolver(singular=singular, **kwargs)
        self._factorize(A, _stacklevel)

        indptr, indices = self._solver._pattern["indptr"], self._solver._pattern["indices"]
        self._symmetric_pattern = transpose_map(indptr, indices) is not None

    def __repr__(self):
        return (
            f"<Factorization kind={self.kind!r} dtype={self.dtype.name} "
            f"shape={self.shape} factor_nnz={self.factor_nnz}>"
        )

    def _factorize(self, A, stacklevel):
        "Factorize a matrix with the fallbacks of FaerSolver, driven by the probe."

        if not issparse(A):
            raise TypeError("The matrix must be a sparse matrix.")

        if A.shape[0] != A.shape[1]:
            raise ValueError("The matrix must be square.")

        solver = self._solver
        probe = np.random.default_rng(PROBE_SEED).standard_normal(A.shape[0])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = solver(A, probe)

        # no decomposition succeeded, e.g. LU of an exactly singular matrix
        if not np.isfinite(x).all():
            message = solver.info.get("error", "no decomposition succeeded")
            raise np.linalg.LinAlgError(f"Matrix is exactly singular: {message}.")

        for warning in caught:
            warnings.warn(warning.message, warning.category, stacklevel=stacklevel)

        self._kind = solver._kinds[0]
        self._single = solver._single
        self._core = solver._solvers[(self._kind, self._single)]
        self._scale = solver._scale
        self._matrix_dtype = A.dtype
        self.info = dict(solver.info)

    def refactorize(self, A):
        """Factorize the new values of a matrix with the same sparsity pattern or a
        subset of it, without a new analysis. The probe runs again, from the current
        decomposition and precision on: a decomposition or a precision which failed is
        not used again, like by :class:`FaerSolver`.

        Parameters
        ----------
        A : scipy.sparse.sparray or scipy.sparse.spmatrix
            The matrix with the new values.

        Raises
        ------
        ValueError
            If the matrix has entries outside of the analyzed pattern. Then a new
            analysis is needed, :func:`factorize`.
        """

        if not issparse(A):
            raise TypeError("The matrix must be a sparse matrix.")

        pattern = self._solver._pattern
        if A.shape != pattern["shape"]:
            raise ValueError("The matrix does not match the shape of the factorization.")

        if A.format == "csr" and A.has_canonical_format and self._symmetric_pattern:
            # A is a subset of a symmetric pattern if and only if its transpose is, so
            # the CSR arrays (those of the transpose in the CSC format) are checked
            C = A
        else:
            C = A.tocsc() if A.format != "csc" else A
            if not C.has_canonical_format:
                C = C.copy()
                C.sum_duplicates()

        indptr = C.indptr.astype(np.int64, copy=False)
        indices = C.indices.astype(np.int64, copy=False)

        if not self._solver._same_pattern(A.shape, indptr, indices) and (
            pattern_positions(indptr, indices, pattern["indptr"], pattern["indices"]) is None
        ):
            raise ValueError(
                "The matrix has entries outside of the analyzed sparsity pattern, "
                "factorize() it again."
            )

        self._factorize(A, 3)

    def solve(self, b, refine=None, tol=None):
        """Solve ``A x = b`` with the factorization and iterative refinement in double
        precision. Warns if the backward error of a solution exceeds the tolerance.

        Parameters
        ----------
        b : ndarray or scipy.sparse.sparray or scipy.sparse.spmatrix
            The right-hand side(s) with the shape ``(n,)`` or ``(n, m)``.
        refine : int or None, optional
            The maximum number of steps of iterative refinement. If None (default), the
            value of :func:`factorize`.
        tol : float or None, optional
            The tolerance of the normwise backward error. If None (default), the value
            of :func:`factorize`, else the square root of the machine epsilon of the
            lowest precision of the matrix and the right-hand side.

        Returns
        -------
        ndarray
            The solution with the shape of the right-hand side.
        """

        if issparse(b):
            b = b.toarray()

        b = np.asarray(b)
        n = self.shape[0]

        if b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError("The right-hand side does not match the matrix.")

        refine = self._solver.refine if refine is None else refine
        tol = self._solver.tol if tol is None else tol

        if tol is None:
            dtypes = [d for d in [self._matrix_dtype, b.dtype] if np.issubdtype(d, np.inexact)]
            eps = max([np.finfo(d).eps for d in dtypes], default=np.finfo(float).eps)
            tol = float(np.sqrt(eps))

        B = np.asfortranarray(b.reshape(n, -1), dtype=np.float64)
        scale = self._scale

        if scale is not None:
            B = B * scale[:, None]

        X = np.empty_like(B, order="F")
        errors = np.zeros(B.shape[1])
        residuals = np.zeros(B.shape[1])
        steps = 0

        t0 = time.perf_counter()
        for j in range(B.shape[1]):
            column = np.ascontiguousarray(B[:, j])
            X[:, j], errors[j], s, residuals[j] = self._core.solve(column, refine, tol)
            steps = max(steps, s)

        error = float(errors.max(initial=0.0))
        self.info.update(
            solve=time.perf_counter() - t0,
            backward_error=error,
            refinement_steps=steps,
            residual=float(residuals.max(initial=0.0)),
        )

        if not error <= tol:
            warnings.warn(
                f"The backward error {error:.1e} of the solution exceeds the tolerance "
                f"{tol:.1e}.",
                stacklevel=2,
            )

        if scale is not None:
            X = X * scale[:, None]

        dtype = np.result_type(self._matrix_dtype, b.dtype, np.float32)
        return X.reshape(b.shape).astype(dtype, copy=False)

    __call__ = solve

    @property
    def kind(self):
        """The decomposition: ``"ldlt"``, ``"static_lu"`` or ``"lu"``."""
        return self._kind

    @property
    def dtype(self):
        "The precision of the factorization, ``numpy.float32`` or ``numpy.float64``."
        return np.dtype(np.float32 if self._single else np.float64)

    @property
    def shape(self):
        "The shape of the matrix."
        return self._solver._pattern["shape"]

    @property
    def nnz(self):
        "The number of entries of the analyzed sparsity pattern."
        return len(self._solver._pattern["indices"])

    @property
    def factor_nnz(self):
        "The number of stored values of the factor (symmetric kinds and static LU)."
        return self._core.factor_nnz

    @property
    def perturbed_pivots(self):
        "The number of perturbed pivots (static pivoting)."
        return self._core.perturbed_pivots
