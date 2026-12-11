# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.5.0] - 2026-12-11

### Added
- `FaerSolver.reset()` restores the decompositions and the precision of the first attempt for the analyzed pattern, i.e. it undoes the sticky fallbacks to double precision, the static `LU` and the `LU` of the previous calls. The analysis of the pattern is kept: the next call starts with the `LDLᵀ` again, without a new ordering or symbolic factorization. FElupe's `FElupeSolver` calls it at the beginning of each Newton-Raphson solve (#50, adtzlr/felupe#1332). Before, a (nearly) singular matrix of a diverged attempt of a cutback moved the solver on to the `LU` for all remaining substeps of the job.

## [0.4.0] - 2026-12-11

### Added
- `factorize(A)` returns a `Factorization` for several right-hand sides, one after another (#14), like `scipy.sparse.linalg.factorized()`: `f.solve(b)` (or `f(b)`) refines the solution in double precision and warns if the backward error is above the tolerance, without a new factorization. The decomposition and its precision are chosen like by `FaerSolver`, by a probe: a solve of a random right-hand side with a fixed seed. A singular matrix raises a `LinAlgError` (`singular="warn"`: the factorization of the perturbed matrix with a `MatrixRankWarning`). `f.refactorize(A2)` factorizes new values of the same pattern or a subset, with the probe from the current decomposition on. The properties `kind`, `dtype`, `shape`, `nnz`, `factor_nnz`, `perturbed_pivots` and `info` describe the factorization. For a matrix of FElupe with 86,490 unknowns, 20 right-hand sides take 2.4 s instead of 59 s by 20 calls of `FaerSolver`. The behavior and the performance of `FaerSolver` and `spsolve` are unchanged.

### Changed
- Less Python overhead per call (#13): a CSR matrix with a symmetric pattern, e.g. of FElupe, is no longer converted to CSC. Its arrays are those of the CSC format, and its values are reordered by a transposition map, computed once per pattern (`_core.transpose_map`). The reordering and the scaling `D A D` (#35) run in one pass in Rust (`_core.scaled_values`), with the same values as before. For a matrix of FElupe with 86,490 unknowns, the overhead of a call with the same pattern is 0.07 s instead of 0.14 s (factorization: 3.0 s); with 11,520 unknowns 0.009 s instead of 0.013 s (factorization: 0.09 s). A matrix with duplicates or unsorted indices is copied before it is summed, instead of being changed in place.

## [0.3.0] - 2026-12-10

### Added
- An `LU` decomposition with static pivoting for non-symmetric matrices, `kind="static_lu"` (#38), like PARDISO: the METIS ordering and the supernodal symbolic factorization of `A + Aᵀ` are shared by `L` and `Uᵀ`, the supernodes are factorized right-looking with dense kernels of faer, rows are interchanged only inside the diagonal block of a supernode, and pivots below the perturbation are perturbed as for the `LDLᵀ`. The `LU` of faer (partial pivoting, COLAMD) has the structure of `AᵀA` with about three times the values: a non-symmetric tangent of a NeoHooke cube with 29,084 unknowns is analyzed and factorized in 2.2 s instead of 5.8 s (PyPardiso: 1.4 s), one with 75,660 unknowns in 10.3 s instead of running out of memory (PyPardiso: 8.6 s). The zero diagonal of a non-condensed three-field variation u-p-J is handled by the pivoting inside the supernodes, without perturbed pivots.
- `benchmarks/meshes.py`: the orderings METIS and AMD for unstructured meshes of Gmsh, a mixed mesh of hexahedrons and tetrahedrons and models with multi-point constraints (#9). METIS gives 1.2 to 3 times fewer values of `L` than AMD.

### Changed
- The default of `pfactor` is 0 (#9): METIS no longer orders the vertices of a very high degree last, e.g. the center points of multi-point constraints. On unstructured meshes of Gmsh with MPC (`benchmarks/meshes.py`), this did not reduce the fill-in, but METIS then did not compress the graph to the points and took 1.5 times longer (1.86 s instead of 1.15 s for 81,867 unknowns). `FaerSolver(pfactor=100)` restores the previous behavior.
- The fallback from single to double precision takes the symbolic factorization of the same decomposition (#42), only the numeric factorization runs again. For a matrix with 75,660 unknowns, the symbolic factorization of the static `LU` takes 1.48 s, its conversion 0.06 s. `_core.Solver.to_precision(single)` returns a solver of the same analysis in another precision.
- The ordering runs once per sparsity pattern (#40): further kinds and precisions of the pattern (the fallback from the `LDLᵀ` to the static `LU`, or to double precision) take the ordering of the first analysis. For a non-symmetric tangent with 29,084 unknowns, the analysis of the `LDLᵀ` and the static `LU` takes 0.79 s instead of 1.23 s. `_core.Solver.perm` is the ordering of an analysis (None for `"lu"`, which orders by COLAMD).
- The fallback for non-symmetric values (`symmetric=None`) is the static `LU`, then the `LU` of faer: `symmetric=None` tries `["ldlt", "static_lu", "lu"]`, `symmetric=False` `["static_lu", "lu"]` (#38). A matrix with non-symmetric values (`max|A − Aᵀ| > tol · max|A|`) moves on from the `LDLᵀ` to the static `LU` in single precision, instead of switching to double precision first.

## [0.2.1] - 2026-12-10

### Added
- `FaerSolver(scale=True)` (default): the matrix is scaled symmetrically, `D A D` with `Dᵢᵢ = 1 / √maxⱼ|aᵢⱼ|`, before it is factorized, and the solution is scaled back (#35). The pivots of the `LDLᵀ` decomposition are perturbed relative to the values of their own rows, not of the largest values of the matrix. A u-p-J cube of steel (hexahedrons, 17,534 unknowns) has no perturbed pivots, and the `LDLᵀ` solves it in 0.17 s instead of 2.3 s of `LU` (SuperLU: 1.3 s); a matrix in single precision of a u-p-J model of rubber is factorized in single precision instead of falling back to double precision. The backward errors and the residual of `info` are those of the scaled system.

### Fixed
- With perturbed pivots, the solution of the `LDLᵀ` decomposition is also checked by its componentwise backward error `max_i |b − A x|_i / (|A| |x| + |b|)_i` (#35). In a badly scaled saddle point problem, e.g. the three-field variation of steel, the refinement stagnated at a solution with a normwise backward error and a relative residual below the tolerances, which was wrong in the rows of the pressure and the volume ratio, and the Newton-Raphson method of FElupe converged with a loose tolerance to a wrong state (forces of 0.6 instead of 210). Above the square root of the tolerance (like the relative residual), the solution is handled like that of a suspected singular matrix: double precision first, then `LU`, which is used for the pattern from now on. `solver.info["componentwise_error"]` has its value (None without perturbed pivots).

## [0.2.0] - 2026-12-09

### Changed
- The default of `threads` is `"auto"` (#11): one thread for a factor `L` with less than 40 million values (80 million in single precision), all threads for a larger one. faer runs the dense kernels of the supernodes on the threads, which pay off only for large models (`benchmarks/threads.py`, the workflow `benchmark`). It was `threads=1`.
- `_core.Solver.solve()` returns the relative residual as a fourth value: `x, backward_error, steps, residual` (#7).

### Added
- Detect singular matrices of the `LDLᵀ` decomposition with static pivoting (#7): the solver counts the perturbed pivots, and with perturbed pivots, the iterative refinement continues until the relative residual `‖b − A x‖ / ‖b‖` is below the tolerance. If it stays above the square root of the tolerance, the matrix is singular, e.g. of a model without enough boundary conditions: `FaerSolver(singular="nan")` (default) returns NaN-values with a `MatrixRankWarning`, `"warn"` the solution of the perturbed matrix with the warning, `"raise"` raises a `numpy.linalg.LinAlgError`. `solver.info` has `perturbed_pivots`, `residual` and `singular`.
- Before a matrix is considered as singular, a factorization in single precision is repeated in double precision, and `LU` confirms it (with `symmetric=None`): a nonsingular, ill-conditioned matrix is solved by `LU`, which is used for the pattern from now on (#10). The static pivoting of a saddle point problem (e.g. u-p-J) in single precision perturbs far more pivots, so a model in single precision was considered as singular.
- `_core.Solver.perturbed_pivots`, the number of perturbed pivots of the last factorization.
- Changing sparsity patterns, e.g. of contact (#8): a pattern which is a subset of the analyzed pattern re-uses the analysis (its values are scattered into the analyzed pattern), a pattern with new entries is analyzed together with the analyzed one (their union, up to 1.5 times the entries of the matrix). Contact jobs of FElupe and felupe-contact need 6-15 instead of 19-59 analyses, the solver is 16-36 % faster. `solver.info["pattern"]` is `"same"`, `"subset"`, `"union"` or `"new"`, and `info["analyze"]` the time of the analysis of the call (0 without one).
- `_core.pattern_positions()` and `_core.pattern_union()` of patterns in the CSC format (linear merges in Rust).
- `_core.Solver.threads` changes the threads after the analysis. `solver.info["threads"]` has the threads of the last factorization (0: all).
- Wheels for Windows on ARM64 (`win_arm64`).
- The installation in Termux (Android) from the source distribution, in the README.
- `benchmarks/indefinite.py`: `LDLᵀ`, `LBLᵀ` and `LU` for saddle point problems and buckling (#10). `LBLᵀ` is not used as a fallback: it pivots only inside the supernodes, is slower than `LU` and fails for Lagrange multipliers.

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

[Unreleased]: https://github.com/adtzlr/felupe-faer/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/adtzlr/felupe-faer/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/adtzlr/felupe-faer/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/adtzlr/felupe-faer/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/adtzlr/felupe-faer/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/adtzlr/felupe-faer/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/adtzlr/felupe-faer/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/adtzlr/felupe-faer/releases/tag/v0.1.0
