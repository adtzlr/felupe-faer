import warnings

import felupe_faer as ff
import numpy as np
import pytest
from scipy.sparse import bmat, csr_matrix, diags_array, eye_array, random_array
from scipy.sparse.linalg import MatrixRankWarning
from test_spsolve import check, laplace, nonsymmetric


def test_factorize():
    A = laplace(20)
    rng = np.random.default_rng(1)
    f = ff.factorize(A)

    assert isinstance(f, ff.Factorization)
    assert f.kind == "ldlt" and f.dtype == np.float64
    assert f.shape == A.shape and f.nnz == A.nnz
    assert f.factor_nnz > 0 and f.perturbed_pivots == 0
    assert "ldlt" in repr(f)

    # one, several and sparse right-hand sides, also with the call
    b = rng.standard_normal(A.shape[0])
    x = f.solve(b)
    assert x.shape == b.shape
    check(A, x, b)
    np.testing.assert_array_equal(f(b), x)
    np.testing.assert_allclose(x, ff.spsolve(A, b), rtol=1e-10, atol=1e-12)

    B = rng.standard_normal((A.shape[0], 3))
    X = f.solve(B)
    assert X.shape == B.shape
    for j in range(3):
        check(A, X[:, j], B[:, j])
    np.testing.assert_allclose(f.solve(csr_matrix(B)), X)
    assert f.info["backward_error"] < 1e-10

    with pytest.raises(ValueError, match="does not match"):
        f.solve(np.ones(3))


def test_factorize_formats():
    "CSR (with a symmetric pattern), COO and float32 matrices."
    A = laplace(15)
    b = np.ones(A.shape[0])
    for M in [A.tocsr(), A.tocoo(), A.astype(np.float32)]:
        x = ff.factorize(M).solve(b)
        check(A, x, b, tol=1e-5 if M.dtype == np.float32 else 1e-10)
    f = ff.factorize(A.astype(np.float32))
    assert f.solve(b).dtype == np.float64
    assert f.solve(b.astype(np.float32)).dtype == np.float32

    with pytest.raises(TypeError, match="sparse"):
        ff.factorize(A.toarray())
    with pytest.raises(ValueError, match="square"):
        ff.factorize(random_array((3, 4), density=0.5, format="csc"))
    with pytest.raises(ValueError, match="singular must be"):
        ff.factorize(A, singular="nan")


def test_factorize_kinds():
    "The probe chooses the decomposition and the precision, like FaerSolver."
    # non-symmetric values: LDLT is rejected by the probe
    A = nonsymmetric(200)
    b = np.ones(A.shape[0])
    f = ff.factorize(A)
    assert f.kind in ("static_lu", "lu")
    check(A, f.solve(b), b)
    assert ff.factorize(A, symmetric=False).kind in ("static_lu", "lu")

    # a symmetric indefinite saddle point matrix stays LDLT
    K = laplace(10)
    C = random_array((20, K.shape[0]), density=0.2, random_state=2)
    S = bmat([[K, C.T], [C, None]]).tocsc()
    f = ff.factorize(S)
    assert f.kind == "ldlt"
    c = np.ones(S.shape[0])
    check(S, f.solve(c), c)

    # mixed precision: the factorization is single precision if sufficient
    A = laplace(15)
    f = ff.factorize(A, dtype=np.float32)
    assert f.dtype == np.float32
    b = np.ones(A.shape[0])
    check(A, f.solve(b), b)
    assert f.solve(b).dtype == np.float64

    # the same choices as FaerSolver
    for M in [nonsymmetric(200), S, A]:
        solver = ff.FaerSolver(dtype=np.float32)
        solver(M, np.random.default_rng(0).standard_normal(M.shape[0]))
        f = ff.factorize(M, dtype=np.float32)
        assert (f.kind, f.dtype.name) == (solver.info["kind"], solver.info["dtype"])


def test_refactorize():
    A = laplace(15)
    b = np.ones(A.shape[0])
    f = ff.factorize(A)
    analyze = f.info["analyze"]
    assert analyze > 0

    # new values of the same pattern
    f.refactorize(2 * A)
    assert f.info["pattern"] == "same" and f.info["analyze"] == 0
    np.testing.assert_allclose(f.solve(b), ff.spsolve(A, b) / 2, rtol=1e-10)

    # a subset of the pattern (and CSR)
    D = (A + 2 * eye_array(A.shape[0])).tocsr()
    f = ff.factorize(D)
    f.refactorize(eye_array(A.shape[0], format="csr"))
    assert f.info["pattern"] == "subset"
    np.testing.assert_allclose(f.solve(b), b)

    # new entries need a new analysis
    with pytest.raises(ValueError, match="outside of the analyzed"):
        ff.factorize(eye_array(A.shape[0], format="csc")).refactorize(A)
    with pytest.raises(ValueError, match="shape"):
        f.refactorize(laplace(10))
    with pytest.raises(TypeError, match="sparse"):
        f.refactorize(A.toarray())


def test_refactorize_sticky():
    "A decomposition rejected by the probe is not used again for the pattern."
    A = nonsymmetric(200)
    f = ff.factorize(A)
    kind = f.kind
    assert kind != "ldlt"
    # symmetric values of the same pattern would pass the LDLT
    f.refactorize((A + A.T).multiply(A != 0).tocsc() + 0 * A)
    assert f.kind == kind


def test_factorize_singular():
    A = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))

    for symmetric in [None, True, False]:
        with pytest.raises(np.linalg.LinAlgError, match="singular"):
            ff.factorize(A, symmetric=symmetric)

    # the factorization of the perturbed matrix, e.g. for a right-hand side in the
    # range of the matrix
    with pytest.warns(MatrixRankWarning, match="1 pivot"):
        f = ff.factorize(A, symmetric=True, singular="warn")
    assert f.perturbed_pivots == 1
    np.testing.assert_allclose(A @ f.solve(np.array([1.0, 1.0])), [1.0, 1.0])

    # the solve warns if the backward error exceeds the tolerance
    with pytest.warns(UserWarning, match="backward error"):
        f.solve(np.array([1.0, 2.0]), tol=1e-30)

    # a Laplacian with a free boundary, singular with a one-dimensional null space
    n = 30
    T = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n)).tolil()
    T[0, 0] = T[-1, -1] = 1.0
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        ff.factorize(T.tocsc())
    with pytest.warns(MatrixRankWarning):
        f = ff.factorize(T.tocsc(), singular="warn")
    b = np.random.default_rng(0).standard_normal(n)
    b -= b.mean()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = f.solve(b)
    check(T.tocsc(), x, b)


def test_factorize_warning_location():
    "The warnings of the probe point to the caller."
    A = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.warns(MatrixRankWarning) as record:
        ff.factorize(A, symmetric=True, singular="warn")
    assert record[0].filename == __file__
