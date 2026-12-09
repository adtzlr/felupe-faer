# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- `felupe_faer.spsolve(A, b)`, a replacement of `scipy.sparse.linalg.spsolve()` with defaults for the finite element method.
- `felupe_faer.FaerSolver`, a solver function `x = solver(A, b)` which caches the analysis of the sparsity pattern, with a symmetric `LDLᵀ` decomposition, a fallback to `LU`, single/double/mixed precision, iterative refinement and the normwise backward error.
- The orderings METIS (nested dissection, default), AMD, natural or a custom permutation.
- The low-level class `felupe_faer._core.Solver` (PyO3) with the phases analysis, factorization and solve.
- A Pyodide (WebAssembly) wheel, compiled with WebAssembly SIMD (`simd128`), and the flag `felupe_faer._core.simd128`.
