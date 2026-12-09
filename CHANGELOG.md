# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Detect singular matrices of the `LDLᵀ` decomposition with static pivoting (#7): the solver counts the perturbed pivots, and with perturbed pivots, the iterative refinement continues until the relative residual `‖b − A x‖ / ‖b‖` is below the tolerance. If it stays above the square root of the tolerance, the matrix is singular, e.g. of a model without enough boundary conditions: `FaerSolver(singular="nan")` (default) returns NaN-values with a `MatrixRankWarning`, `"warn"` the solution of the perturbed matrix with the warning, `"raise"` raises a `numpy.linalg.LinAlgError`. `solver.info` has `perturbed_pivots`, `residual` and `singular`.
- `_core.Solver.perturbed_pivots`, and `_core.Solver.solve()` returns the relative residual, too.

## [0.1.1] - 2026-12-09

### Added
- A benchmark in Pyodide, in Node (wheel workflow) and in the browser (`benchmarks/browser.html`).

### Fixed
- Enable the simd128 kernels of gemm (the dense kernels of faer) in WebAssembly, which are disabled by default. The numeric factorization in Pyodide is about 1.3 (f64) to 2 (f32) times faster. `felupe_faer._core.simd128` also checks them.

## [0.1.0] - 2026-12-09

### Added
- `felupe_faer.spsolve(A, b)`, a replacement of `scipy.sparse.linalg.spsolve()` with defaults for the finite element method.
- `felupe_faer.FaerSolver`, a solver function `x = solver(A, b)` which caches the analysis of the sparsity pattern, with a symmetric `LDLᵀ` decomposition, a fallback to `LU`, single/double/mixed precision, iterative refinement and the normwise backward error.
- The orderings METIS (nested dissection, default), AMD, natural or a custom permutation.
- The low-level class `felupe_faer._core.Solver` (PyO3) with the phases analysis, factorization and solve.
- A Pyodide (WebAssembly) wheel, compiled with WebAssembly SIMD (`simd128`), and the flag `felupe_faer._core.simd128`.

[Unreleased]: https://github.com/adtzlr/felupe-faer/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/adtzlr/felupe-faer/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/adtzlr/felupe-faer/releases/tag/v0.1.0
