import warnings

import numpy as np
import pytest
from scipy.sparse import bmat, csr_matrix, diags_array, eye_array, random_array
from scipy.sparse.linalg import MatrixRankWarning
from scipy.sparse.linalg import spsolve as scipy_spsolve

import felupe_faer as ff
from felupe_faer._core import Solver


def laplace(n, dim=2):
    "A symmetric positive definite matrix (finite differences in 2d or 3d)."
    T = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n))
    I = eye_array(n)
    if dim == 2:
        return (_kron(T, I) + _kron(I, T)).tocsc()
    return (_kron(_kron(T, I), I) + _kron(_kron(I, T), I) + _kron(_kron(I, I), T)).tocsc()


def _kron(A, B):
    from scipy.sparse import kron

    return kron(A, B, format="csr")


def nonsymmetric(n=200, seed=1):
    "A non-symmetric matrix with a symmetric pattern, not diagonally dominant."
    A = laplace(int(np.sqrt(n)), dim=2)
    rng = np.random.default_rng(seed)
    S = A.copy()
    S.data = rng.uniform(-1.0, 1.0, size=S.nnz)
    S = S - S.T  # skew-symmetric part with the same pattern
    return (A + 3.0 * S).tocsc()


def check(A, x, b, tol=1e-10):
    r = b - A @ x
    error = np.abs(r).max() / (abs(A).sum(axis=1).max() * np.abs(x).max() + np.abs(b).max())
    assert error < tol, error


@pytest.mark.parametrize("ordering", ["metis", "amd", "natural"])
@pytest.mark.parametrize("symmetric", [None, True, False])
def test_spd(ordering, symmetric):
    A = laplace(20, dim=3)
    b = np.arange(A.shape[0], dtype=float)
    solver = ff.FaerSolver(symmetric=symmetric, ordering=ordering)
    x = solver(A, b)
    np.testing.assert_allclose(x, scipy_spsolve(A, b), rtol=1e-10, atol=1e-10)
    assert solver.info["kind"] == ("static_lu" if symmetric is False else "ldlt")


def test_custom_ordering():
    A = laplace(15, dim=2)
    b = np.ones(A.shape[0])
    perm = np.random.default_rng(2).permutation(A.shape[0])
    x = ff.FaerSolver(ordering=perm)(A, b)
    check(A, x, b)

    with pytest.raises(ValueError):
        ff.FaerSolver(ordering=perm[:-1])(A, b)


def test_fallback_lu():
    A = nonsymmetric()
    b = np.ones(A.shape[0])
    solver = ff.FaerSolver()
    x = solver(A, b)
    check(A, x, b)
    assert solver.info["kind"] == "static_lu"

    # sticky: the next solve with the same pattern starts with the static LU
    x = solver(A, 2 * b)
    assert solver.info["kind"] == "static_lu"
    check(A, x, 2 * b)

    # a symmetric-only solver warns
    with pytest.warns(UserWarning, match="backward error"):
        ff.FaerSolver(symmetric=True, refine=1)(A, b)


def test_reset(monkeypatch):
    "reset() restores the LDLT after a fallback, without a new analysis."
    calls = []

    def solver(*args, **kwargs):
        calls.append((kwargs["kind"], kwargs["single"]))
        return Solver(*args, **kwargs)

    monkeypatch.setattr(ff._solver, "Solver", solver)
    A = nonsymmetric(196)
    L = laplace(14)  # symmetric values of the same pattern
    assert np.array_equal(A.indptr, L.indptr) and np.array_equal(A.indices, L.indices)
    b = np.ones(A.shape[0])

    s = ff.FaerSolver()
    s.reset()  # a solver without an analysis is not changed
    check(A, s(A, b), b)
    assert s.info["kind"] == "static_lu" and s.info["pattern"] == "new"

    # sticky: the symmetric values of the same pattern start with the static LU
    check(L, s(L, b), b)
    assert s.info["kind"] == "static_lu" and s.info["pattern"] == "same"

    # reset: the LDLT again, with the analysis of the first call
    analyzed = list(calls)
    s.reset()
    check(L, s(L, b), b)
    assert s.info["kind"] == "ldlt" and s.info["pattern"] == "same"
    assert s.info["analyze"] == 0.0 and calls == analyzed

    # the non-symmetric values fall back to the static LU again, also without analysis
    s.reset()
    check(A, s(A, b), b)
    assert s.info["kind"] == "static_lu" and calls == analyzed


def test_reset_lu_and_precision():
    "reset() restores the LDLT and the single precision after a confirmed LU."
    A = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0 + 1e-10]]))  # ill-conditioned
    B = csr_matrix(np.array([[2.0, 1.0], [1.0, 2.0]]))  # same pattern
    b = np.array([1.0, 2.0])

    s = ff.FaerSolver(dtype=np.float32)
    s(A, b)
    assert s.info["kind"] == "lu" and s.info["dtype"] == "float64"

    check(B, s(B, b), b)
    assert s.info["kind"] == "lu"

    s.reset()
    check(B, s(B, b), b, tol=1e-8)  # the tolerance of the solver
    assert s.info["kind"] == "ldlt" and s.info["dtype"] == "float32"
    assert s.info["pattern"] == "same"


@pytest.mark.parametrize("ordering", ["metis", "amd", "natural"])
def test_ordering_of_the_core(ordering):
    "The ordering of the analysis, shared by the LDLT and the static LU (#40)."
    A = nonsymmetric(400)
    args = A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0]
    ldlt = Solver(*args, kind="ldlt", ordering=ordering)
    static_lu = Solver(*args, kind="static_lu", ordering=ordering)
    assert np.array_equal(np.sort(ldlt.perm), np.arange(A.shape[0]))
    if ordering != "amd":
        # METIS orders the graph of A + A^T for both
        assert np.array_equal(ldlt.perm, static_lu.perm)
    assert Solver(*args, kind="lu").perm is None

    # a custom ordering is kept
    custom = Solver(*args, kind="static_lu", perm=ldlt.perm)
    assert np.array_equal(custom.perm, ldlt.perm)


@pytest.mark.parametrize("dtype", [None, np.float32])
def test_ordering_once_per_pattern(dtype, monkeypatch):
    "Further kinds and precisions of a pattern take the first ordering (#40)."
    calls = []

    def solver(*args, **kwargs):
        calls.append((kwargs["kind"], kwargs["single"], kwargs["ordering"]))
        return Solver(*args, **kwargs)

    monkeypatch.setattr(ff._solver, "Solver", solver)
    A = nonsymmetric(400)
    b = np.ones(A.shape[0])
    s = ff.FaerSolver(dtype=dtype)
    x = s(A, b)
    check(A, x, b)
    assert s.info["kind"] == "static_lu"
    assert calls[0] == ("ldlt", dtype == np.float32, "metis")
    assert len(calls) > 1 and all(ordering == "custom" for *_, ordering in calls[1:])

    # a new pattern is ordered again
    B = (A + 0.1 * eye_array(A.shape[0], k=25)).tocsc()
    calls.clear()
    check(B, s(B, b), b)
    assert s.info["pattern"] in ["union", "new"]
    assert calls[0][2] == "metis"


@pytest.mark.parametrize("kind", ["llt", "ldlt", "lblt", "lu", "static_lu"])
@pytest.mark.parametrize("single", [False, True])
def test_to_precision(kind, single):
    "The same analysis in the other precision, without a new analysis (#42)."
    A = laplace(12, dim=2) if kind in ["llt", "ldlt", "lblt"] else nonsymmetric(400)
    b = np.ones(A.shape[0])
    args = A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0]
    solver = Solver(*args, kind=kind, single=single, ordering="metis")
    other = solver.to_precision(not single)
    assert other.kind == kind and other.single != single and other.n == solver.n
    assert other.factor_nnz == solver.factor_nnz
    assert (other.perm is None and solver.perm is None) or np.array_equal(
        other.perm, solver.perm
    )
    with pytest.raises(RuntimeError):
        other.solve(b, 10, 1e-14)  # not factorized yet

    for s in [solver, other]:
        s.factorize(A.data)
        x, error, _, _ = s.solve(b, 10, 1e-14)
        check(A, x, b)


def test_precision_fallback_shares_the_analysis(monkeypatch):
    "The fallback to double precision takes the symbolic factorization (#42)."
    calls = []

    def solver(*args, **kwargs):
        calls.append((kwargs["kind"], kwargs["single"]))
        return Solver(*args, **kwargs)

    monkeypatch.setattr(ff._solver, "Solver", solver)
    A = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    s = ff.FaerSolver(dtype=np.float32, symmetric=True)
    with pytest.warns(MatrixRankWarning):
        s(A, np.array([1.0, 2.0]))
    assert s.info["dtype"] == "float64" and s.info["kind"] == "ldlt"
    assert calls == [("ldlt", True)]
    assert set(s._solvers) == {("ldlt", True), ("ldlt", False)}


def test_saddle_point():
    "Symmetric indefinite with a zero diagonal block (static pivoting + refinement)."
    K = laplace(10, dim=2)
    rng = np.random.default_rng(3)
    B = random_array((20, K.shape[0]), density=0.05, rng=rng) + eye_array(20, K.shape[0])
    A = bmat([[K, B.T], [B, None]]).tocsc()
    b = np.ones(A.shape[0])
    solver = ff.FaerSolver()
    x = solver(A, b)
    check(A, x, b, tol=1.5e-8)  # refined until the default tolerance sqrt(eps)
    assert solver.info["kind"] == "ldlt"
    assert solver.info["backward_error"] <= 1.5e-8

    # a tighter tolerance
    x = ff.FaerSolver(tol=1e-15)(A, b)
    check(A, x, b, tol=1e-14)


def test_dtypes():
    A = laplace(12, dim=3)
    b = np.ones(A.shape[0])

    # float32 matrix: factorization and result in single precision
    solver = ff.FaerSolver()
    x = solver(A.astype(np.float32), b.astype(np.float32))
    assert x.dtype == np.float32
    assert solver.info["dtype"] == "float32"
    np.testing.assert_allclose(x, scipy_spsolve(A, b), rtol=1e-4)

    # mixed precision: single precision factorization, double precision result
    solver = ff.FaerSolver(dtype=np.float32)
    x = solver(A, b)
    assert x.dtype == np.float64
    assert solver.info["dtype"] == "float32"
    assert solver.info["backward_error"] <= 1.5e-8  # refined to the default tolerance
    np.testing.assert_allclose(x, scipy_spsolve(A, b), rtol=1e-7)

    with pytest.raises(ValueError):
        ff.FaerSolver(dtype=np.int32)


def test_shapes():
    A = laplace(8, dim=2)
    n = A.shape[0]
    B = np.random.default_rng(4).random((n, 3))
    solver = ff.FaerSolver()

    X = solver(A, B)
    assert X.shape == (n, 3)
    np.testing.assert_allclose(X, scipy_spsolve(A, B), rtol=1e-10)

    assert solver(A, B[:, :1]).shape == (n,)
    assert solver(A, csr_matrix(B[:, :1])).shape == (n,)
    assert solver(A.toarray(), B[:, 0]).shape == (n,)  # dense matrix
    assert ff.spsolve(A, B[:, 0]).shape == (n,)


def test_pattern_change():
    solver = ff.FaerSolver()
    for n, pattern in zip([5, 6, 6, 7], ["new", "new", "same", "new"]):
        A = laplace(n, dim=2)
        b = np.ones(A.shape[0])
        check(A, solver(A, b), b)
        assert solver.info["pattern"] == pattern
    assert solver._pattern["shape"] == (49, 49)


def couple(A, pairs, value=-0.1):
    "Add symmetric couplings to a matrix (like contact between points)."
    A = A.tolil()
    for i, j in pairs:
        A[i, j] = A[j, i] = value
        A[i, i] += 2 * abs(value)
        A[j, j] += 2 * abs(value)
    return A.tocsc()


@pytest.mark.parametrize("symmetric", [None, False])
@pytest.mark.parametrize("dtype", [None, np.float32])
def test_changing_patterns(symmetric, dtype):
    "Patterns of a changing active set re-use the analysis of their union (#8)."
    K = laplace(8, dim=2)
    b = np.arange(K.shape[0], dtype=float)
    solver = ff.FaerSolver(symmetric=symmetric, dtype=dtype)
    A1 = couple(K, [(0, 63), (5, 40)])
    A2 = couple(K, [(0, 63), (7, 56)])  # a new coupling: the union is analyzed
    A3 = couple(K, [(7, 56)])  # a subset of the union
    for A, pattern in [(A1, "new"), (A2, "union"), (A3, "subset"), (A1, "subset"), (K, "subset")]:
        x = solver(A, b)
        check(A, x, b)
        assert solver.info["pattern"] == pattern
        assert solver.info["analyze"] > 0 if pattern in ("new", "union") else solver.info["analyze"] == 0
    assert solver._pattern["indices"].size == couple(K, [(0, 63), (5, 40), (7, 56)]).nnz


def test_pattern_growth_is_limited():
    "The union is analyzed only up to 1.5 times the entries of the matrix."
    n = 30
    b = np.ones(n)
    D = diags_array([2.0, -1.0, -1.0], offsets=[0, 1, -1], shape=(n, n)).tolil()
    # a dense block of 10 x 10 entries (90 more than the tridiagonal 88)
    block = D.copy()
    block[:10, :10] = block[:10, :10].toarray() - 0.01 * (1 - np.eye(10))
    # couplings of the first and the last point, outside of the block
    corner = D.copy()
    corner[0, n - 1] = corner[n - 1, 0] = -0.5
    corner[0, 0] = corner[n - 1, n - 1] = 3.0

    solver = ff.FaerSolver()
    for A, pattern in [(block, "new"), (D, "subset"), (corner, "new"), (D, "subset")]:
        A = A.tocsc()
        check(A, solver(A, b), b)
        assert solver.info["pattern"] == pattern
    assert solver._pattern["indices"].size == corner.nnz


def test_spsolve_cache():
    A = laplace(6, dim=2)
    b = np.ones(A.shape[0])
    ff.spsolve(A, b)
    ff.spsolve(A, b, ordering="amd")
    ff.spsolve(A, b, ordering="amd")
    keys = list(ff._solver._solvers)
    assert len(keys) == len(set(keys))
    assert (("ordering", "amd"),) in keys


def test_singular():
    A = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    b = np.array([1.0, 2.0])

    # LU: zero pivot -> NaN-values and a warning, like scipy.sparse.linalg.spsolve
    with pytest.warns(MatrixRankWarning):
        x = ff.FaerSolver(symmetric=False)(A, b)
    assert np.isnan(x).all()

    # LDLT: the zero pivot is perturbed (static pivoting), and the residual of the
    # solution of the nearby matrix remains -> NaN-values and a warning, too
    solver = ff.FaerSolver(symmetric=True)
    with pytest.warns(MatrixRankWarning, match="1 pivot"):
        x = solver(A, b)
    assert np.isnan(x).all()
    assert solver.info["perturbed_pivots"] == 1
    assert solver.info["singular"]
    assert solver.info["residual"] > 0.1
    # the backward error of the large solution is small
    assert solver.info["backward_error"] < 1e-8

    # the solution of the perturbed matrix with the warning, or an exception
    with pytest.warns(MatrixRankWarning):
        x = ff.FaerSolver(symmetric=True, singular="warn")(A, b)
    assert np.abs(x).max() > 1e6
    with pytest.raises(np.linalg.LinAlgError, match="Matrix is singular"):
        ff.FaerSolver(symmetric=True, singular="raise")(A, b)
    with pytest.raises(ValueError, match="singular must be"):
        ff.FaerSolver(singular="ignore")


def test_singular_spd_part():
    "A Laplacian with a free (Neumann) boundary: singular with a one-dimensional null space."
    n = 30
    T = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n)).tolil()
    T[0, 0] = T[-1, -1] = 1.0
    A = T.tocsc()
    rng = np.random.default_rng(0)
    b = rng.standard_normal(n)
    for dtype in [None, np.float32]:
        solver = ff.FaerSolver(dtype=dtype)
        with pytest.warns(MatrixRankWarning, match="1 pivot"):
            x = solver(A, b)
        assert np.isnan(x).all()
        assert solver.info["kind"] == "ldlt"
    # a right-hand side in the range of the matrix (no net force): the solution is
    # one of many, with a small residual -> no warning
    b -= b.mean()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = solver(A, b)
    check(A, x, b)
    assert not solver.info["singular"]


def test_ill_conditioned_is_confirmed_by_lu():
    "A pivot below the static pivoting of a nonsingular matrix (condition 4e10)."
    A = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0 + 1e-10]]))
    b = np.array([1.0, 2.0])
    x_ref = np.linalg.solve(A.toarray(), b)

    # LU confirms or rejects a suspected singular matrix of the LDLT; it solves this
    # one, and is used for the pattern from now on
    solver = ff.FaerSolver()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            x = solver(A, b)
            np.testing.assert_allclose(x, x_ref, rtol=1e-6)
            assert solver.info["kind"] == "lu" and not solver.info["singular"]

    # without LU, the LDLT can't tell it from a singular matrix
    solver = ff.FaerSolver(symmetric=True)
    with pytest.warns(MatrixRankWarning, match="Matrix is singular"):
        solver(A, b)


def test_nonsingular_with_perturbed_pivots():
    "A zero pivot of a nonsingular matrix is perturbed and recovered by the refinement."
    A = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    b = np.array([1.0, 2.0])
    solver = ff.FaerSolver(symmetric=True, ordering="natural")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = solver(A, b)
    np.testing.assert_allclose(x, [2.0, 1.0])
    assert solver.info["perturbed_pivots"] == 1
    assert not solver.info["singular"]
    # no perturbed pivots of a positive definite matrix
    solver = ff.FaerSolver()
    solver(laplace(10), np.ones(100))
    assert solver.info["perturbed_pivots"] == 0
    assert solver.info["residual"] < 1e-12


def test_dense_row():
    "A hub vertex coupled to many others (like the center point of an MPC)."
    K = laplace(30, dim=2).tolil()
    n = K.shape[0]
    hub = n - 1
    K[hub, :] = 1e-3
    K[:, hub] = 1e-3
    K[hub, hub] = n
    A = K.tocsc()
    b = np.ones(n)
    for pfactor in [0, 100]:
        x = ff.FaerSolver(pfactor=pfactor)(A, b)
        check(A, x, b)


def test_threads():
    A = laplace(14, dim=3)
    b = np.ones(A.shape[0])
    x1 = ff.FaerSolver(threads=1)(A, b)
    x2 = ff.FaerSolver(threads=None)(A, b)
    np.testing.assert_allclose(x1, x2, rtol=1e-12)
    with pytest.raises(ValueError, match="threads must be"):
        ff.FaerSolver(threads=0)


@pytest.mark.parametrize("symmetric", [None, False])
def test_auto_threads(symmetric, monkeypatch):
    "One thread for a small factor, all threads from AUTO_THREADS values on (#11)."
    A = laplace(14, dim=3)
    b = np.ones(A.shape[0])
    solver = ff.FaerSolver(symmetric=symmetric)
    x1 = solver(A, b)
    assert solver.info["threads"] == 1

    monkeypatch.setattr(ff._solver, "AUTO_THREADS", 1)
    solver = ff.FaerSolver(symmetric=symmetric)
    x2 = solver(A, b)
    assert solver.info["threads"] == 0
    np.testing.assert_allclose(x1, x2, rtol=1e-12)


def test_threads_of_the_core():
    "The threads of a solver change without a new analysis."
    A = laplace(10, dim=3)
    b = np.ones(A.shape[0])
    solver = Solver(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0], threads=1)
    solver.factorize(A.data)
    x1 = solver.solve(b, 10, 1e-14)[0]
    solver.threads = 0
    assert solver.threads == 0
    solver.factorize(A.data)
    x2 = solver.solve(b, 10, 1e-14)[0]
    np.testing.assert_allclose(x1, x2, rtol=1e-12)


@pytest.mark.parametrize("kind", ["llt", "ldlt", "lblt", "lu", "static_lu"])
def test_core(kind):
    A = laplace(10, dim=2)
    b = np.ones(A.shape[0])
    solver = Solver(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0], kind=kind)
    assert solver.kind == kind and solver.n == A.shape[0] and solver.nnz == A.nnz
    solver.factorize(A.data)
    x, error, _, _ = solver.solve(b, 10, 1e-14)
    assert error < 1e-14
    check(A, x, b)

    with pytest.raises(ValueError):
        Solver(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0], kind="qr")
    with pytest.raises(ValueError):
        Solver(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0], ordering="rcm")
    with pytest.raises(RuntimeError):
        solver.factorize(A.data[:-1])


def test_tiny():
    for n in [1, 2]:
        A = csr_matrix(np.eye(n) * 2.0)
        np.testing.assert_allclose(ff.spsolve(A, np.ones(n)), 0.5)
    A = csr_matrix(np.diag([1.0, 2.0, 3.0]))  # no off-diagonal entries (METIS)
    np.testing.assert_allclose(ff.FaerSolver()(A, np.ones(3)), [1.0, 0.5, 1 / 3])


def test_componentwise_error():
    "The componentwise backward error of a solution (#35)."
    from felupe_faer._solver import componentwise_error

    A = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(5, 5)).tocsc()
    B = np.ones((5, 1))
    X = np.array([[2.5, 4.0, 4.5, 4.0, 2.5]]).T
    assert componentwise_error(A, X, B) == 0.0

    # a wrong first value: |r_0| / (|A| |x| + |b|)_0 = 0.2 / (5.2 + 4 + 1)
    Y = X.copy()
    Y[0] += 0.1
    assert componentwise_error(A, Y, B) == pytest.approx(0.2 / 10.2)


def test_static_lu_in_single_precision():
    "A non-symmetric matrix moves on from the LDLT in single precision (#38)."
    A = nonsymmetric()
    b = np.ones(A.shape[0])
    solver = ff.FaerSolver(dtype=np.float32)
    x = solver(A, b)
    check(A, x, b, tol=1e-6)
    assert solver.info["kind"] == "static_lu"
    assert solver.info["dtype"] == "float32"
    assert ff._solver.nonsymmetric(A, 1e-8)
    assert not ff._solver.nonsymmetric(laplace(5), 1e-8)


def test_static_lu_of_a_non_symmetric_pattern():
    "The structure of A + A^T contains a pattern which is not symmetric (#38)."
    rng = np.random.default_rng(5)
    n = 300
    A = (random_array((n, n), density=0.02, rng=rng) + 4.0 * eye_array(n)).tocsc()
    assert (A != A.T).nnz > 0
    b = rng.standard_normal(n)
    solver = ff.FaerSolver(symmetric=False)
    x = solver(A, b)
    np.testing.assert_allclose(x, scipy_spsolve(A, b), rtol=1e-10, atol=1e-12)
    assert solver.info["kind"] == "static_lu"


@pytest.mark.parametrize("n", [2, 40, 150])
def test_static_lu_pivots_inside_a_supernode(n):
    """A dense matrix with a zero diagonal is one supernode: its rows are interchanged
    inside the diagonal block (recursively for more than 32 columns), and no pivot is
    perturbed (#38)."""
    rng = np.random.default_rng(n)
    D = rng.standard_normal((n, n))
    np.fill_diagonal(D, 0.0)
    A = csr_matrix(D)
    b = rng.standard_normal(n)
    solver = ff.FaerSolver(symmetric=False, scale=False)
    x = solver(A, b)
    np.testing.assert_allclose(x, np.linalg.solve(D, b), rtol=1e-8, atol=1e-10)
    assert solver.info["kind"] == "static_lu"
    assert solver.info["perturbed_pivots"] == 0


def test_static_lu_of_a_saddle_point():
    "A non-symmetric saddle point with a zero diagonal block (#38)."
    K = nonsymmetric(400)
    rng = np.random.default_rng(3)
    B = random_array((30, K.shape[0]), density=0.05, rng=rng) + eye_array(30, K.shape[0])
    C = random_array((30, K.shape[0]), density=0.05, rng=rng) + eye_array(30, K.shape[0])
    A = bmat([[K, B.T], [C, None]]).tocsc()
    b = np.ones(A.shape[0])
    for symmetric in [None, False]:
        solver = ff.FaerSolver(symmetric=symmetric)
        x = solver(A, b)
        np.testing.assert_allclose(x, scipy_spsolve(A, b), rtol=1e-8, atol=1e-10)
        assert solver.info["kind"] == "static_lu"
        assert not solver.info["singular"]


@pytest.mark.parametrize("symmetric", [None, True, False])
def test_csr_without_conversion(symmetric, monkeypatch):
    """A CSR matrix with a symmetric pattern is not converted to CSC: its arrays are
    those of the CSC format, its values are reordered by the transposition map of the
    pattern, computed once (#13). The non-symmetric values are solved, not those of the
    transposed matrix."""
    A = laplace(15) if symmetric else nonsymmetric(400)
    b = np.arange(A.shape[0], dtype=float)
    solver = ff.FaerSolver(symmetric=symmetric)
    reference = ff.FaerSolver(symmetric=symmetric)(A.tocsc(), b)

    calls = []
    transpose_map = ff._solver.transpose_map
    monkeypatch.setattr(
        ff._solver, "transpose_map", lambda *args: calls.append(1) or transpose_map(*args)
    )
    monkeypatch.setattr(type(A.tocsr()), "tocsc", lambda *args, **kwargs: pytest.fail("tocsc"))

    for pattern in ["new", "same"]:
        x = solver(A.tocsr(), b)
        assert solver.info["pattern"] == pattern
        np.testing.assert_array_equal(x, reference)

    assert len(calls) == 1


def test_csr_of_a_non_symmetric_pattern():
    "A CSR matrix with a non-symmetric pattern is converted to CSC (#13)."
    rng = np.random.default_rng(4)
    D = np.triu(rng.standard_normal((20, 20))) + 5 * np.eye(20)
    A = csr_matrix(D)
    b = np.ones(20)
    solver = ff.FaerSolver()
    for pattern in ["new", "same"]:
        np.testing.assert_allclose(solver(A, b), np.linalg.solve(D, b), rtol=1e-10)
        assert solver.info["pattern"] == pattern
    assert solver._map is None


def test_csr_subset_and_csc():
    """The transposition map belongs to the matrix: a CSR subset of the analyzed pattern
    and a CSC matrix of the same pattern are solved with their own values (#13)."""
    A = nonsymmetric(400).tocsr()
    b = np.ones(A.shape[0])
    solver = ff.FaerSolver()
    solver(A, b)

    # a symmetric subset of the pattern: without some couplings of neighbors
    C = A.tocoo()
    keep = ~((abs(C.row - C.col) == 1) & (np.minimum(C.row, C.col) % 7 == 0))
    subset = csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=A.shape)
    assert subset.nnz < A.nnz
    assert ff._core.transpose_map(
        subset.indptr.astype(np.int64), subset.indices.astype(np.int64)
    ) is not None

    for matrix, pattern in [(subset, "subset"), (A.tocsc(), "same"), (A, "same")]:
        x = solver(matrix, b)
        assert solver.info["pattern"] == pattern
        check(matrix, x, b)


def test_non_canonical_input_is_not_changed():
    "A matrix with duplicates and unsorted indices is copied before it is summed (#13)."
    A = csr_matrix(
        (np.array([1.0, 2.0, 1.0, 3.0]), np.array([1, 0, 0, 1]), np.array([0, 3, 4])),
        shape=(2, 2),
    )  # [[3, 1], [0, 3]] with the entry (0, 0) twice
    indices, data = A.indices.copy(), A.data.copy()
    x = ff.FaerSolver()(A, np.array([4.0, 3.0]))
    np.testing.assert_allclose(x, [1.0, 1.0])
    np.testing.assert_array_equal(A.indices, indices)
    np.testing.assert_array_equal(A.data, data)


def test_scaled_values():
    """The scaling in Rust gives the values of the former scaling in NumPy bit for bit
    (#13, #35)."""
    from felupe_faer._core import scaled_values

    A = nonsymmetric(400)
    A.data[:5] = 0.0
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)

    rows = np.zeros(A.shape[0])
    np.maximum.at(rows, A.indices, np.abs(A.data))
    rows[~(rows > 0) | ~np.isfinite(rows)] = 1.0
    scale = 1 / np.sqrt(rows)
    columns = np.repeat(np.arange(A.shape[1]), np.diff(A.indptr))
    values = A.data * scale[A.indices] * scale[columns]

    data, d = scaled_values(indptr, indices, A.data)
    np.testing.assert_array_equal(d, scale)
    np.testing.assert_array_equal(data, values)

    data, d = scaled_values(indptr, indices, A.data, None, False)
    assert d is None
    np.testing.assert_array_equal(data, A.data)

    with pytest.raises(ValueError):
        scaled_values(indptr, indices, A.data[:-1])
