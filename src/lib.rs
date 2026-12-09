//! Python bindings (PyO3) of the sparse direct solver, see `felupe_faer._core.Solver`.

pub mod ordering;
pub mod solver;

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
    #[pyo3(signature = (indptr, indices, n, kind = "ldlt", single = false, ordering = "amd", perm = None, pfactor = 100, threads = 0))]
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
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // true if the extension was compiled for WebAssembly with SIMD (simd128) and the
    // dense kernels of gemm use it
    m.add("simd128", simd128())?;
    Ok(())
}
