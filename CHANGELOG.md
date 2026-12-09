# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.1.0] - 2026-12-09

### Added
- `felupe_faer.spsolve(A, b)`, a replacement of `scipy.sparse.linalg.spsolve()` with defaults for the finite element method.
- `felupe_faer.FaerSolver`, a solver function `x = solver(A, b)` which caches the analysis of the sparsity pattern, with a symmetric `LDLᵀ` decomposition, a fallback to `LU`, single/double/mixed precision, iterative refinement and the normwise backward error.
- The orderings METIS (nested dissection, default), AMD, natural or a custom permutation.
- The low-level class `felupe_faer._core.Solver` (PyO3) with the phases analysis, factorization and solve.
- A Pyodide (WebAssembly) wheel, compiled with WebAssembly SIMD (`simd128`), and the flag `felupe_faer._core.simd128`.

[Unreleased]: https://github.com/adtzlr/felupe-faer/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/adtzlr/felupe-faer/releases/tag/v0.1.0
