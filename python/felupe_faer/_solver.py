import time
import warnings

import numpy as np
from scipy.sparse import csc_array, issparse
from scipy.sparse.linalg import MatrixRankWarning

from ._core import (
    Solver,
    pattern_positions,
    pattern_union,
    scaled_values,
    transpose_map,
)

__all__ = ["FaerSolver", "spsolve"]


class FaerSolver:
    r"""A sparse direct solver function ``x = solver(A, b)`` based on the supernodal
    factorizations of `faer <https://github.com/sarah-quinones/faer-rs>`_, with
    defaults for the linear equation systems of the finite element method.

    Parameters
    ----------
    symmetric : bool or None, optional
        None (default): the matrix is factorized by a symmetric :math:`LDL^T`
        decomposition first (of the lower triangle). If the backward error of the
        solution is above the tolerance, e.g. for non-symmetric values of follower
        loads or frictional contact, it falls back to the :math:`LU` decomposition
        with static pivoting (``"static_lu"``) on the structure of the :math:`LDL^T`,
        and then to the :math:`LU` decomposition with partial pivoting of faer
        (``"lu"``). True: only the :math:`LDL^T` decomposition. False: the
        :math:`LU` decompositions.
    dtype : numpy.dtype or None, optional
        The precision of the factorization, ``numpy.float32`` or ``numpy.float64``.
        If None (default), the precision of the matrix is used. The solution is always
        refined in double precision. If a factorization in single precision does not
        reach the tolerance, the solver switches to double precision.
    ordering : str or array_like, optional
        The fill-reducing ordering of the symmetric decompositions: ``"metis"``
        (default, nested dissection), ``"amd"`` (approximate minimum degree),
        ``"natural"`` or a permutation of the rows (new -> old). It runs once per
        sparsity pattern and is shared by the :math:`LDL^T` and the static :math:`LU`
        decompositions in both precisions. The :math:`LU` decomposition of faer
        (``"lu"``) always uses COLAMD.
    pfactor : int, optional
        METIS orders the vertices with a degree above ``0.1 * pfactor`` times the
        average degree last, e.g. the center points of multi-point constraints.
        Default is 0: no vertices are ordered last. METIS compresses the graph (the
        degrees of freedom of a point) only if no vertices were ordered last, and the
        dense vertices do not increase the fill-in of finite element models (#9).
    refine : int, optional
        The maximum number of steps of iterative refinement. Default is 10.
    tol : float or None, optional
        The tolerance of the normwise backward error, see Eq.
        :eq:`faer-backward-error`. If None (default), the square root of the machine
        epsilon of the lowest precision of the matrix and the right-hand side is used,
        e.g. about 1.5e-8 for double precision.
    threads : int or None or str, optional
        The number of threads of the numeric factorization and of the solve. None uses
        all threads of the global rayon pool (see the environment variable
        ``RAYON_NUM_THREADS``). ``"auto"`` (default) uses one thread for a factor
        :math:`L` with less than ``AUTO_THREADS`` (40 million) values, or twice as many
        in single precision, and all threads for a larger one: the threads run the dense kernels of the supernodes, which pay
        off only for the large supernodes of large models. The analysis is always
        single-threaded, and so is everything in WebAssembly (Pyodide).
    perturbation : float or None, optional
        The relative perturbation of tiny pivots of the :math:`LDL^T` decomposition
        (static pivoting). If None (default), the square root of the machine epsilon
        of the factorization.
    singular : str, optional
        What happens if the matrix is singular, see the notes: ``"nan"`` (default)
        returns NaN-values with a :class:`~scipy.sparse.linalg.MatrixRankWarning`, like
        :func:`scipy.sparse.linalg.spsolve` for an exactly singular matrix;
        ``"warn"`` returns the solution of the perturbed matrix with the warning;
        ``"raise"`` raises a :class:`numpy.linalg.LinAlgError`.
    scale : bool, optional
        True (default): the matrix is scaled symmetrically,
        :math:`\boldsymbol{D}\ \boldsymbol{A}\ \boldsymbol{D}` with
        :math:`D_{ii} = 1 / \sqrt{\max_j |A_{ij}|}`, before it is factorized, and
        the solution is scaled back. So the pivots are perturbed relative to the values
        of their own rows, not of the largest values of the matrix, e.g. of a saddle
        point problem of a stiff material (#35). The backward errors and the residual of
        ``info`` are those of the scaled system.

    Notes
    -----
    The ordering and the symbolic factorization (the analysis) are kept as long as the
    sparsity pattern of the matrix is a subset of the analyzed pattern, i.e. only the
    numeric factorization runs again for new values, e.g. in the Newton-Raphson
    iterations. The values of a subset are scattered into the analyzed pattern, with
    zeros elsewhere. For a pattern with new entries, e.g. of contact with a changing
    active set, the union with the analyzed pattern is analyzed, so the analyzed
    pattern grows and covers the patterns of the next iterations; if the union has
    more than 1.5 times the entries of the matrix, only its pattern is analyzed. The
    key ``pattern`` of ``info`` is ``"same"``, ``"subset"``, ``"union"`` or ``"new"``.
    The normwise backward error of a solution is

    ..  math::
        :label: faer-backward-error

        \eta = \frac{
            \| \boldsymbol{b} - \boldsymbol{A}\ \boldsymbol{x} \|_\infty
        }{
            \| \boldsymbol{A} \|_\infty\ \| \boldsymbol{x} \|_\infty
            + \| \boldsymbol{b} \|_\infty
        }

    The static pivoting of the :math:`LDL^T` decomposition replaces tiny pivots, so a
    nearby, nonsingular matrix is factorized. For a nonsingular matrix, e.g. of a
    saddle point problem, the iterative refinement with the original matrix recovers
    the solution. For a singular matrix, e.g. of a model without enough boundary
    conditions, the solution of the perturbed matrix is large and its backward error
    is small, because :math:`\| \boldsymbol{A} \|\ \| \boldsymbol{x} \|` is large.
    Hence, the matrix is considered as singular if pivots were perturbed and the
    relative residual

    ..  math::
        :label: faer-residual

        \rho = \frac{
            \| \boldsymbol{b} - \boldsymbol{A}\ \boldsymbol{x} \|_\infty
        }{
            \| \boldsymbol{b} \|_\infty
        }

    of the solution is above the square root of the tolerance of the backward error,
    i.e. the part of the right-hand side outside the range of the matrix (e.g. the
    unbalanced forces of a body without supports) remains.

    The normwise measures are dominated by the largest values of the matrix, e.g. of
    the displacements of a stiff material, so they hide the error in the rows of small
    values, e.g. of the pressure and the volume ratio of a saddle point problem. The
    matrix is therefore scaled (see ``scale``), and with perturbed pivots, the
    solution of the :math:`LDL^T` decomposition is accepted only if also its
    componentwise backward error

    ..  math::
        :label: faer-componentwise-error

        \omega = \max_i \frac{
            | \boldsymbol{b} - \boldsymbol{A}\ \boldsymbol{x} |_i
        }{
            ( | \boldsymbol{A} |\ | \boldsymbol{x} | + | \boldsymbol{b} | )_i
        }

    is below the square root of the tolerance, like the relative residual. Otherwise it
    is handled like a suspected singular matrix:
    a factorization in single precision is repeated in double precision, and then the
    :math:`LU` decomposition solves it and is used for the pattern from now on.

    The fallbacks to double precision and to the :math:`LU` decompositions are sticky:
    they are kept for the pattern, i.e. the next calls start with the decomposition and
    the precision of the last successful solve. :meth:`reset` restores the
    decompositions and the precision of the first attempt, e.g. at the beginning of a
    new load step of a Newton-Raphson method, after the (nearly) singular matrix of a
    diverged attempt. The analysis of the pattern is kept.

    The attribute ``info`` holds the timings, the backward error, the relative
    residual, the number of perturbed pivots and the componentwise backward error
    (None without perturbed pivots) of the last call.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import diags_array
    >>> import felupe_faer
    >>>
    >>> A = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(5, 5)).tocsc()
    >>> b = np.ones(5)
    >>> solver = felupe_faer.FaerSolver()
    >>> solver(A, b)
    array([2.5, 4. , 4.5, 4. , 2.5])
    """

    def __init__(
        self,
        symmetric=None,
        dtype=None,
        ordering="metis",
        pfactor=0,
        refine=10,
        tol=None,
        threads="auto",
        perturbation=None,
        singular="nan",
        scale=True,
    ):
        if dtype is not None:
            dtype = np.dtype(dtype)
            if dtype not in (np.float32, np.float64):
                raise ValueError("dtype must be None, numpy.float32 or numpy.float64.")
        if symmetric not in (None, True, False):
            raise ValueError("symmetric must be None, True or False.")
        if not (threads is None or threads == "auto" or (isinstance(threads, int) and threads >= 1)):
            raise ValueError('threads must be a positive integer, None or "auto".')
        if singular not in ("nan", "warn", "raise"):
            raise ValueError('singular must be "nan", "warn" or "raise".')

        self.symmetric = symmetric
        self.dtype = dtype
        self.ordering = ordering
        self.pfactor = pfactor
        self.refine = refine
        self.tol = tol
        self.threads = threads
        self.perturbation = perturbation
        self.singular = singular
        self.scale = scale

        self._pattern = None
        self._solvers = {}
        self._perm = None
        self._map = None
        self._kinds = []
        self._single = False
        self.info = {}

    def __repr__(self):
        ordering = self.ordering if isinstance(self.ordering, str) else "<permutation>"
        dtype = None if self.dtype is None else self.dtype.name
        return (
            f"FaerSolver(symmetric={self.symmetric!r}, dtype={dtype}, "
            f"ordering={ordering!r}, refine={self.refine!r}, tol={self.tol!r}, "
            f"scale={self.scale!r})"
        )

    def reset(self):
        """Restore the decompositions and the precision of the first attempt for the
        analyzed pattern, i.e. undo the sticky fallbacks to double precision and to the
        :math:`LU` decompositions of the previous calls.

        The analysis of the pattern (the ordering and the symbolic factorizations of
        all decompositions and precisions which were used so far) is kept, i.e. no
        analysis runs again. Call it at the beginning of a new load step of a
        Newton-Raphson method, e.g. if a diverged attempt of a cutback had a (nearly)
        singular matrix, which moved the solver on to the :math:`LU` decomposition. A
        solver without an analysis is not changed.

        Examples
        --------
        >>> import numpy as np
        >>> from scipy.sparse import csc_array
        >>> import felupe_faer
        >>>
        >>> solver = felupe_faer.FaerSolver()
        >>> A = csc_array(np.array([[1.0, 2.0], [-2.0, 1.0]]))  # non-symmetric
        >>> x = solver(A, np.ones(2))
        >>> solver.info["kind"]
        'static_lu'
        >>> B = csc_array(np.array([[2.0, 1.0], [1.0, 2.0]]))  # symmetric, same pattern
        >>> x = solver(B, np.ones(2))
        >>> solver.info["kind"]  # sticky
        'static_lu'
        >>> solver.reset()
        >>> x = solver(B, np.ones(2))
        >>> solver.info["kind"], solver.info["pattern"]
        ('ldlt', 'same')
        """

        if self._pattern is not None:
            self._kinds = self._initial_kinds()
            self._single = self._dtype == np.float32

    def _initial_kinds(self):
        "Return the decompositions of the first attempt (in this order)."

        return {
            None: ["ldlt", "static_lu", "lu"],
            True: ["ldlt"],
            False: ["static_lu", "lu"],
        }[self.symmetric]

    def _tolerance(self, A, b):
        "Return the tolerance of the backward error."

        if self.tol is not None:
            return self.tol

        dtypes = [d for d in [A.dtype, b.dtype] if np.issubdtype(d, np.inexact)]
        eps = max([np.finfo(d).eps for d in dtypes], default=np.finfo(float).eps)

        return float(np.sqrt(eps))

    def _same_pattern(self, shape, indptr, indices):
        "Whether a pattern (CSC) is the analyzed pattern."

        pattern = self._pattern
        return (
            pattern is not None
            and pattern["shape"] == shape
            and np.array_equal(pattern["indptr"], indptr)
            and np.array_equal(pattern["indices"], indices)
        )

    def _update_pattern(self, shape, indptr, indices, same):
        """Update the analyzed sparsity pattern for a matrix (CSC) and return the
        positions of its values in the analyzed pattern (None for the same pattern).

        A pattern which is a subset of the analyzed pattern re-uses the analysis, its
        values are scattered into the analyzed pattern (zeros elsewhere). Otherwise, the
        union of both patterns is analyzed, so that the analyzed pattern grows and
        covers changing patterns, e.g. of contact with a changing active set, after a
        few Newton-Raphson iterations. If the union would have more than
        ``GROWTH`` times the entries of the matrix, only the pattern of the matrix is
        analyzed."""

        pattern = self._pattern

        if same:
            self.info["pattern"] = "same"
            return None

        if pattern is not None and pattern["shape"] == shape:
            analyzed = (pattern["indptr"], pattern["indices"])
            positions = pattern_positions(indptr, indices, *analyzed)
            if positions is not None:
                self.info["pattern"] = "subset"
                return positions

            union = pattern_union(*analyzed, indptr, indices)
            if len(union[1]) <= GROWTH * len(indices):
                self._analyze(shape, *union, "union")
                return pattern_positions(indptr, indices, *union)

        self._analyze(shape, indptr.copy(), indices.copy(), "new")
        return None

    def _analyze(self, shape, indptr, indices, kind):
        "Reset the analysis for a new pattern."

        self._pattern = {"shape": shape, "indptr": indptr, "indices": indices}
        self._solvers = {}
        self._perm = None
        self._map = None
        self._kinds = self._initial_kinds()
        self._single = self._dtype == np.float32
        self.info["pattern"] = kind

    def _solver(self, A, kind, single):
        "Return the solver (analysis) of a kind and precision for the pattern."

        key = (kind, single)

        if key not in self._solvers:
            perm = None
            ordering = self.ordering

            if not isinstance(ordering, str):
                perm = np.asarray(ordering, dtype=np.int64)
                ordering = "custom"

                if len(perm) != A.shape[0]:
                    raise ValueError("The ordering does not match the matrix.")

            # the ordering runs once per pattern: further kinds and precisions take
            # the ordering of the first analysis (METIS orders the graph of A + A^T for
            # all of them); LU orders by COLAMD itself (#40)
            elif kind != "lu" and self._perm is not None:
                perm = self._perm
                ordering = "custom"

            t0 = time.perf_counter()
            other = self._solvers.get((kind, not single))

            if other is not None:
                # the other precision of the kind: the same symbolic factorization (#42)
                solver = other.to_precision(single)

            else:
                solver = Solver(
                    self._pattern["indptr"],
                    self._pattern["indices"],
                    A.shape[0],
                    kind=kind,
                    single=single,
                    ordering=ordering,
                    perm=perm,
                    pfactor=self.pfactor,
                    threads={None: 0, "auto": 1}.get(self.threads, self.threads),
                )

            self.info["analyze"] += time.perf_counter() - t0

            if self._perm is None:
                self._perm = solver.perm

            if self.threads == "auto":
                solver.threads = self._auto_threads(solver, A)

            if self.perturbation is not None:
                solver.perturbation = self.perturbation

            self._solvers[key] = solver

        return self._solvers[key]

    def _auto_threads(self, solver, A):
        """The threads of ``threads="auto"`` for a solver: all (0) for a factor with at
        least ``AUTO_THREADS`` values (twice as many in single precision), else one. The
        LU with partial pivoting has no size of its factor before the numeric
        factorization: it takes the threads of a decomposition with the symbolic
        factorization of the pattern (LDLT or static LU), else its factor is estimated by
        ten times the entries of A."""

        values = solver.factor_nnz

        if solver.kind == "lu":
            symmetric = [s for (kind, _), s in self._solvers.items() if kind != "lu"]
            values = symmetric[0].factor_nnz if symmetric else 10 * A.nnz

        # single precision: half of the work, so the threads pay off from twice as many
        # values on
        limit = AUTO_THREADS * (2 if solver.single else 1)
        return 0 if values >= limit else 1

    def _solve_sparse(self, A, b):
        "Solve a linear equation system with a sparse matrix."

        if A.shape[0] != A.shape[1]:
            raise ValueError("The matrix must be square.")

        if A.format not in ("csr", "csc"):
            A = A.tocsc()

        if not A.has_canonical_format:  # sorted indices, no duplicates
            A = A.copy()
            A.sum_duplicates()

        self._dtype = A.dtype if self.dtype is None else self.dtype
        self.info["analyze"] = 0.0
        tol = self._tolerance(A, b)
        self.info["singular"] = False
        dtype = np.result_type(A.dtype, b.dtype, np.float32)

        indptr = A.indptr.astype(np.int64, copy=False)
        indices = A.indices.astype(np.int64, copy=False)
        same = self._same_pattern(A.shape, indptr, indices)
        transposed = None

        if A.format == "csr":
            # the arrays of a CSR matrix with a symmetric pattern are those of its CSC
            # format, only the values are reordered by the map of the pattern (#13)
            transposed = self._map if same and self._map is not None else None
            if transposed is None:
                transposed = transpose_map(indptr, indices)

            if transposed is None:
                A = A.tocsc()
                indptr = A.indptr.astype(np.int64, copy=False)
                indices = A.indices.astype(np.int64, copy=False)
                same = self._same_pattern(A.shape, indptr, indices)

        positions = self._update_pattern(A.shape, indptr, indices, same)

        if transposed is not None and self.info["pattern"] in ("same", "new"):
            self._map = transposed

        # the values in the CSC format and the symmetric diagonal scaling D A D of the
        # matrix and D b of the right-hand side, the solution is D y (#35)
        data = A.data.astype(np.float64, copy=False)
        data, scale = scaled_values(indptr, indices, data, transposed, self.scale)
        A = csc_array((data, A.indices, A.indptr), shape=A.shape)
        self._scale = scale  # the scaling of the last matrix, for Factorization (#14)

        def solution(X):
            if scale is not None:
                X = X * scale[:, None]
            return X.reshape(b.shape).astype(dtype, copy=False)

        if positions is not None:
            # the values of a subset of the analyzed pattern, zeros elsewhere
            values = np.zeros(len(self._pattern["indices"]))
            values[positions] = data
            data = values
        B = np.asfortranarray(b.reshape(len(b), -1), dtype=np.float64)
        if scale is not None:
            B = B * scale[:, None]

        while True:
            X, error = self._attempt(A, data, B, self._kinds[0], self._single, tol)

            if error <= tol:
                x = solution(X)

                if not self._suspected(tol):
                    return x

                # a singular matrix is suspected: first the fallback to double
                # precision (the static pivoting in single precision perturbs more
                # pivots, e.g. of a saddle point problem), sticky for the pattern
                if self._single:
                    self._single = False
                    continue

                # then LU confirms it: a nonsingular matrix has a small residual of
                # LU, which is used for the pattern from now on
                if "lu" in self._kinds[1:]:
                    suspected = dict(self.info)
                    Y, lu_error = self._attempt(A, data, B, "lu", False, tol)

                    if lu_error <= tol and not self._suspected(tol, lu=True):
                        self._kinds = ["lu"]
                        return solution(Y)

                    self.info = suspected

                return self._singular(x)

            # the fallbacks (sticky for the pattern): double precision, then LU. A
            # non-symmetric matrix moves on from the LDLT in the same precision (#38)
            if self._single and not (
                self._kinds[0] == "ldlt" and len(self._kinds) > 1 and nonsymmetric(A, tol)
            ):
                self._single = False

            elif len(self._kinds) > 1:
                self._kinds = self._kinds[1:]

            else:
                if np.isfinite(error):
                    warnings.warn(
                        f"The backward error {error:.1e} of the solution exceeds the "
                        f"tolerance {tol:.1e}.",
                        stacklevel=3,
                    )
                    return solution(X)

                warnings.warn("Matrix is exactly singular", MatrixRankWarning, stacklevel=3)
                return np.full(b.shape, np.nan, dtype=dtype)

    def _attempt(self, A, data, B, kind, single, tol):
        """Factorize and solve with a kind and a precision. Return the solutions and the
        largest backward error (infinite if the factorization failed)."""

        solver = self._solver(A, kind, single)
        X = None

        try:
            t0 = time.perf_counter()
            solver.factorize(data)
            t1 = time.perf_counter()

            X = np.empty_like(B, order="F")
            errors = np.zeros(B.shape[1])
            residuals = np.zeros(B.shape[1])
            steps = 0

            for j in range(B.shape[1]):
                X[:, j], errors[j], s, residuals[j] = solver.solve(B[:, j], self.refine, tol)
                steps = max(steps, s)

            error = errors.max(initial=0.0)
            perturbed = solver.perturbed_pivots
            self.info.update(
                kind=kind,
                dtype="float32" if single else "float64",
                threads=solver.threads,
                factorize=t1 - t0,
                solve=time.perf_counter() - t1,
                backward_error=float(error),
                refinement_steps=steps,
                residual=float(residuals.max(initial=0.0)),
                perturbed_pivots=perturbed,
                # the rows of small values of a badly scaled matrix, e.g. of the
                # pressure of a saddle point problem, are hidden in the normwise
                # measures (#35)
                componentwise_error=(
                    componentwise_error(A, X, B) if perturbed > 0 and np.isfinite(error) else None
                ),
            )

        except RuntimeError as exception:
            self.info["error"] = str(exception)
            error = np.inf

        return X, error

    def _suspected(self, tol, lu=False):
        """Whether the relative residual of the last attempt remains above the square
        root of the tolerance, for the LDLT only with perturbed pivots, or, with
        perturbed pivots, its componentwise backward error (#35)."""

        perturbed = self.info.get("perturbed_pivots", 0) > 0
        residual = self.info.get("residual", 0.0) > np.sqrt(tol)
        componentwise = (self.info.get("componentwise_error") or 0.0) > np.sqrt(tol)
        return bool((perturbed and (residual or componentwise)) or (lu and residual))

    def _singular(self, x):
        "Return a solution of a singular matrix, see ``singular``."

        perturbed = self.info.get("perturbed_pivots", 0)
        residual = self.info.get("residual", 0.0)
        kind = {"static_lu": "static LU"}.get(self.info.get("kind"), "LDLT")
        self.info["singular"] = True

        message = (
            f"Matrix is singular: {perturbed} pivot(s) of the {kind} decomposition were "
            f"perturbed and the relative residual {residual:.1e} of the solution "
            "remains, e.g. of a model without enough boundary conditions."
        )

        if self.singular == "raise":
            raise np.linalg.LinAlgError(message)

        warnings.warn(message, MatrixRankWarning, stacklevel=4)

        if self.singular == "warn":
            return x

        return np.full_like(x, np.nan)

    def __call__(self, A, b):
        """Solve the linear equation system ``A x = b``.

        Parameters
        ----------
        A : scipy.sparse.sparray or scipy.sparse.spmatrix or ndarray
            The square matrix of the linear equation system.
        b : ndarray or scipy.sparse.sparray or scipy.sparse.spmatrix
            The right-hand side(s) with the shape ``(n,)``, ``(n, 1)`` or ``(n, m)``.

        Returns
        -------
        ndarray
            The solution with the shape ``(n,)`` for a single right-hand side or
            ``(n, m)`` for multiple right-hand sides.
        """

        if issparse(b):
            b = b.toarray()

        b = np.asarray(b)

        if not issparse(A):
            x = np.linalg.solve(A, b)

        else:
            x = self._solve_sparse(A, b)

        # a single right-hand side returns a 1d-array, like scipy.sparse.linalg.spsolve
        if b.ndim == 2 and b.shape[1] == 1:
            x = x.ravel()

        return x


_solvers = {}


def nonsymmetric(A, tol):
    r"""Whether the values of a sparse matrix are non-symmetric, i.e.
    :math:`\max |A - A^T| > tol \max |A|`.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import csc_array
    >>> from felupe_faer._solver import nonsymmetric
    >>>
    >>> nonsymmetric(csc_array(np.array([[2.0, 1.0], [1.0, 2.0]])), 1e-8)
    False
    >>> nonsymmetric(csc_array(np.array([[2.0, 1.0], [0.5, 2.0]])), 1e-8)
    True
    """

    amax = abs(A).max() if A.nnz else 0.0
    return bool(A.nnz and abs(A - A.T).max() > tol * amax)


def componentwise_error(A, X, B):
    r"""Return the componentwise backward error of the solutions ``X`` of a sparse
    matrix ``A`` with the right-hand sides ``B`` (#35), see Eq.
    :eq:`faer-componentwise-error`. A row whose denominator is at the round-off of
    :math:`\| \boldsymbol{A}_i \|_\infty\ \| \boldsymbol{x} \|_\infty` takes it
    in addition (Arioli, Demmel and Duff 1989)."""

    A = A.astype(np.float64, copy=False)
    absolute = abs(A)
    rows = absolute.max(axis=1)
    rows = rows.toarray().ravel() if issparse(rows) else np.ravel(rows)

    R = np.abs(B - A @ X)
    X = np.abs(X)
    B = np.abs(B)
    denominator = absolute @ X + B
    scale = rows[:, None] * X.max(axis=0, initial=0.0)
    roundoff = 1000 * A.shape[0] * np.finfo(np.float64).eps * (scale + B)
    denominator = np.where(denominator > roundoff, denominator, denominator + scale)

    with np.errstate(divide="ignore", invalid="ignore"):
        errors = np.where(R > 0, R / denominator, 0.0)

    return float(errors.max(initial=0.0))

# the number of values of the factor L from which threads="auto" uses all threads, see
# benchmarks/threads.py: the threads pay off only for the large supernodes of large models
AUTO_THREADS = 40_000_000

# the maximum number of entries of the union of the analyzed pattern and the pattern
# of a matrix, relative to the entries of the matrix, see FaerSolver._update_pattern()
GROWTH = 1.5


def spsolve(A, b, **kwargs):
    r"""Solve the sparse linear equation system ``A x = b``, a replacement of
    :func:`scipy.sparse.linalg.spsolve` with defaults for the finite element method.

    Parameters
    ----------
    A : scipy.sparse.sparray or scipy.sparse.spmatrix
        The square sparse matrix.
    b : ndarray or scipy.sparse.sparray or scipy.sparse.spmatrix
        The right-hand side(s) with the shape ``(n,)``, ``(n, 1)`` or ``(n, m)``.
    **kwargs : dict, optional
        Optional keyword arguments of :class:`FaerSolver`.

    Returns
    -------
    ndarray
        The solution with the shape ``(n,)`` for a single right-hand side or
        ``(n, m)`` for multiple right-hand sides.

    Notes
    -----
    The matrix is factorized by a symmetric :math:`LDL^T` decomposition with a nested
    dissection ordering by METIS. If the backward error is too large, it falls back to
    the :math:`LU` decomposition with static pivoting on the structure of the
    :math:`LDL^T`, and then to the :math:`LU` decomposition with partial pivoting. The
    precision of the factorization follows the matrix (float32 or float64), the solution
    is refined in double precision. For several right-hand sides, one after another, see
    :func:`factorize`.

    The analysis of the sparsity pattern is cached by a module-level
    :class:`FaerSolver` for each set of keyword arguments, i.e. repeated calls with
    matrices of the same pattern (e.g. in Newton-Raphson iterations) only factorize
    the values. This cache is not thread-safe; use one :class:`FaerSolver` per thread.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import diags_array
    >>> import felupe_faer
    >>>
    >>> A = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(5, 5))
    >>> felupe_faer.spsolve(A, np.ones(5))
    array([2.5, 4. , 4.5, 4. , 2.5])
    """

    key = tuple(sorted((k, _hashable(v)) for k, v in kwargs.items()))

    if key not in _solvers:
        _solvers[key] = FaerSolver(**kwargs)

    return _solvers[key](A, b)


def _hashable(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return ("array", np.asarray(value).tobytes())
    if isinstance(value, type) or isinstance(value, np.dtype):
        return np.dtype(value).name
    return value
