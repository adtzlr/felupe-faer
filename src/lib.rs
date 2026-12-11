//! Python bindings (PyO3) of the sparse direct solver, see `felupe_faer._core.Solver`.

pub mod ordering;
pub mod pattern;
pub mod scaling;
pub mod solver;
pub mod static_lu;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use solver::{Kind, Ordering, Solver};

fn to_usize(v: &[i64], what: &str) -> PyResult<Vec<usize>> {
    v.iter()
        .map(|&i| usize::try_from(i).map_err(|_| PyValueError::new_err(format!("negative {what}"))))
        .collect()
}

/// A sparse direct solver for a fixed sparsity pattern (CSC format).
///
/// The constructor runs the fill-reducing ordering and the symbolic factorization,
/// ``factorize(data)`` the numeric factorization (for new values on the same pattern)
/// and ``solve(b, max_refinement, tol)`` the triangular solves with iterative
/// refinement in double precision. For the symmetric kinds (``"llt"``, ``"ldlt"``,
/// ``"lblt"``) the full pattern is required, the lower triangle is factorized.
#[pyclass(module = "felupe_faer._core", name = "Solver")]
struct PySolver {
    inner: Solver,
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature = (indptr, indices, n, kind = "ldlt", single = false, ordering = "amd", perm = None, pfactor = 0, threads = 0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        n: usize,
        kind: &str,
        single: bool,
        ordering: &str,
        perm: Option<PyReadonlyArray1<'_, i64>>,
        pfactor: i32,
        threads: usize,
    ) -> PyResult<Self> {
        let kind = Kind::parse(kind).map_err(PyValueError::new_err)?;
        let ordering = match (ordering, perm) {
            (_, Some(p)) => Ordering::Custom(to_usize(p.as_slice()?, "permutation entry")?),
            ("amd", None) => Ordering::Amd,
            ("metis", None) => Ordering::Metis { pfactor },
            ("natural", None) => Ordering::Natural,
            (other, None) => {
                return Err(PyValueError::new_err(format!(
                    "unknown ordering '{other}' (amd, metis, natural or a permutation)"
                )))
            }
        };
        let col_ptr = to_usize(indptr.as_slice()?, "index pointer")?;
        let row_idx = to_usize(indices.as_slice()?, "index")?;
        let inner = py
            .detach(|| Solver::new(n, col_ptr, row_idx, kind, single, ordering, threads))
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// A solver of the same analysis (ordering and symbolic factorization) in another
    /// precision, without a new analysis. ``factorize(data)`` is required.
    fn to_precision(&self, py: Python<'_>, single: bool) -> Self {
        let inner = &self.inner;
        Self {
            inner: py.detach(|| inner.to_precision(single)),
        }
    }

    /// Numeric factorization of the values (float64, in the order of ``indices``).
    fn factorize(&mut self, py: Python<'_>, data: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let data = data.as_slice()?;
        let inner = &mut self.inner;
        py.detach(|| inner.factorize(data))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// Solve ``A x = b``. Returns the solution, the normwise backward error, the
    /// number of refinement steps and the relative residual ``|b - A x| / |b|``.
    #[pyo3(signature = (b, max_refinement = 10, tol = 0.0))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        b: PyReadonlyArray1<'py, f64>,
        max_refinement: usize,
        tol: f64,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, usize, f64)> {
        let b = b.as_slice()?;
        let inner = &mut self.inner;
        let (x, info) = py
            .detach(|| inner.solve(b, max_refinement, tol))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok((
            x.into_pyarray(py),
            info.backward_error,
            info.refinement_steps,
            info.residual,
        ))
    }

    /// The number of rows and columns.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    /// The number of stored entries of the matrix.
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// The number of stored values of the factor L (symmetric kinds, 0 for LU).
    #[getter]
    fn factor_nnz(&self) -> usize {
        self.inner.factor_nnz()
    }

    /// The fill-reducing ordering ``perm[new] = old`` of the analysis, e.g. for the
    /// analysis of another kind or precision of the same pattern (``perm=...``). None
    /// for ``"lu"`` (COLAMD, computed in the numeric factorization).
    #[getter]
    fn perm<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i64>>> {
        self.inner.ordering().map(|p| {
            p.into_iter()
                .map(|i| i as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py)
        })
    }

    /// The kind of the factorization.
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind().name()
    }

    /// True for a factorization in single precision.
    #[getter]
    fn single(&self) -> bool {
        self.inner.is_single_precision()
    }

    /// The number of perturbed pivots of the last factorization (static pivoting of
    /// the LDLT; 0 for the other kinds).
    #[getter]
    fn perturbed_pivots(&self) -> usize {
        self.inner.perturbed_pivots()
    }

    /// The threads of the numeric factorization and of the solve (1: sequential, 0: all
    /// threads of the global rayon pool). The analysis stays when they are changed.
    #[getter]
    fn get_threads(&self) -> usize {
        self.inner.threads()
    }

    #[setter]
    fn set_threads(&mut self, threads: usize) {
        self.inner.set_threads(threads);
    }

    /// The relative perturbation of tiny pivots of the LDLT (default: sqrt(eps)).
    #[getter]
    fn get_perturbation(&self) -> f64 {
        self.inner.perturbation
    }

    #[setter]
    fn set_perturbation(&mut self, value: f64) {
        self.inner.perturbation = value;
    }
}

/// The positions of the entries of a pattern ``(indptr, indices)`` in the analyzed
/// pattern ``(sup_indptr, sup_indices)`` (CSC, sorted row indices), or None if it is
/// not a subset of it.
#[pyfunction]
fn pattern_positions<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    sup_indptr: PyReadonlyArray1<'py, i64>,
    sup_indices: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
    let (indptr, indices) = (indptr.as_slice()?, indices.as_slice()?);
    let (sup_indptr, sup_indices) = (sup_indptr.as_slice()?, sup_indices.as_slice()?);
    pattern::check(indptr, indices.len()).map_err(PyValueError::new_err)?;
    pattern::check(sup_indptr, sup_indices.len()).map_err(PyValueError::new_err)?;
    let found = py.detach(|| pattern::positions(indptr, indices, sup_indptr, sup_indices));
    Ok(found.map(|p| p.into_pyarray(py)))
}

/// A pattern ``(indptr, indices)`` as NumPy arrays.
type PyPattern<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// The union ``(indptr, indices)`` of two patterns (CSC, sorted row indices).
#[pyfunction]
fn pattern_union<'py>(
    py: Python<'py>,
    a_indptr: PyReadonlyArray1<'py, i64>,
    a_indices: PyReadonlyArray1<'py, i64>,
    b_indptr: PyReadonlyArray1<'py, i64>,
    b_indices: PyReadonlyArray1<'py, i64>,
) -> PyResult<PyPattern<'py>> {
    let (a_indptr, a_indices) = (a_indptr.as_slice()?, a_indices.as_slice()?);
    let (b_indptr, b_indices) = (b_indptr.as_slice()?, b_indices.as_slice()?);
    pattern::check(a_indptr, a_indices.len()).map_err(PyValueError::new_err)?;
    pattern::check(b_indptr, b_indices.len()).map_err(PyValueError::new_err)?;
    if a_indptr.len() != b_indptr.len() {
        return Err(PyValueError::new_err(
            "the patterns have different numbers of columns",
        ));
    }
    let (indptr, indices) = py.detach(|| pattern::union(a_indptr, a_indices, b_indptr, b_indices));
    Ok((indptr.into_pyarray(py), indices.into_pyarray(py)))
}

/// The transposition map of a pattern (CSC, sorted row indices): the values of the
/// transposed matrix are ``values[map]``, or None if the pattern is not symmetric. The
/// arrays of a CSR matrix with a symmetric pattern are those of its CSC format (#13).
#[pyfunction]
fn transpose_map<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
    let (indptr, indices) = (indptr.as_slice()?, indices.as_slice()?);
    pattern::check(indptr, indices.len()).map_err(PyValueError::new_err)?;
    let map = py.detach(|| pattern::transpose(indptr, indices));
    Ok(map.map(|m| m.into_pyarray(py)))
}

/// The values and the diagonal of the scaling as NumPy arrays.
type PyScaled<'py> = (Bound<'py, PyArray1<f64>>, Option<Bound<'py, PyArray1<f64>>>);

/// The values of a matrix in the CSC format, ``data[map]`` (or ``data`` without a
/// map), scaled by ``D A D`` with ``D_ii = 1 / sqrt(max_j |A_ij|)`` if ``scale``.
/// Returns the values and the diagonal ``D`` (None without scaling), see #35 and #13.
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, map = None, scale = true))]
fn scaled_values<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    data: PyReadonlyArray1<'py, f64>,
    map: Option<PyReadonlyArray1<'py, i64>>,
    scale: bool,
) -> PyResult<PyScaled<'py>> {
    let (indptr, indices, data) = (indptr.as_slice()?, indices.as_slice()?, data.as_slice()?);
    let map = map.as_ref().map(|m| m.as_slice()).transpose()?;
    pattern::check(indptr, indices.len()).map_err(PyValueError::new_err)?;
    let (values, d) = py
        .detach(|| scaling::values(indptr, indices, data, map, scale))
        .map_err(PyValueError::new_err)?;
    Ok((values.into_pyarray(py), d.map(|d| d.into_pyarray(py))))
}

#[cfg(target_family = "wasm")]
fn simd128() -> bool {
    cfg!(target_feature = "simd128") && gemm_common::get_wasm_simd128()
}

#[cfg(not(target_family = "wasm"))]
fn simd128() -> bool {
    false
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySolver>()?;
    m.add_function(wrap_pyfunction!(pattern_positions, m)?)?;
    m.add_function(wrap_pyfunction!(pattern_union, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_map, m)?)?;
    m.add_function(wrap_pyfunction!(scaled_values, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // true if the extension was compiled for WebAssembly with SIMD (simd128) and the
    // dense kernels of gemm use it
    m.add("simd128", simd128())?;
    Ok(())
}
