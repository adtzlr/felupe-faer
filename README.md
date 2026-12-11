# felupe-faer

A sparse direct solver for [FElupe](https://github.com/adtzlr/felupe), based on the
supernodal factorizations of [faer](https://github.com/sarah-quinones/faer-rs). It
provides `felupe_faer.spsolve(A, b)` as a replacement for
`scipy.sparse.linalg.spsolve(A, b)`, with defaults for the linear equation systems of
the finite element method. It runs on the desktop and, as a WebAssembly wheel, in
Pyodide (e.g. for felupe-studio).

> [!NOTE]
> This is an early prototype. The API may still change.

## Installation

```bash
pip install felupe-faer
```

In Pyodide (e.g. in the browser), install the WebAssembly wheel from PyPI with micropip.

```python
import micropip
await micropip.install("felupe-faer")
```

The package depends only on NumPy and SciPy, not on FElupe. Wheels are built with
maturin for Linux, macOS and Windows, each for x86-64 and ARM64 (Python ≥ 3.11,
`abi3`). The Rust sources include
faer and METIS (vendored, no system libraries).

For Pyodide, the wheel is built with `pyodide build` for `wasm32-unknown-emscripten`
with WebAssembly SIMD (`simd128`), which is supported by all current browsers and Node.
`felupe_faer._core.simd128` shows whether the extension was compiled with SIMD.

### Termux (Android)

There are no wheels for Termux. pip may pick the `manylinux` wheel for aarch64, which
fails to import (`dlopen failed: cannot locate symbol "PyBool_Type"`): on Android, an
extension module has to link to `libpython`. Build it from the source distribution
instead, with NumPy and SciPy of Termux, Rust and Clang (for METIS):

```bash
pkg install python python-numpy python-scipy rust clang
RUSTFLAGS="-C link-arg=-L$PREFIX/lib -C link-arg=-lpython3.14" \
  pip install --no-binary felupe-faer --no-cache-dir felupe-faer
```

Replace `3.14` with the version of the Python of Termux.

## Usage

```python
import felupe_faer as ff

x = ff.spsolve(A, b)                  # like scipy.sparse.linalg.spsolve(A, b)

solver = ff.FaerSolver(ordering="metis", dtype=None, symmetric=None)
x = solver(A, b)                      # a solver function, e.g. for FElupe

f = ff.factorize(A)                   # like scipy.sparse.linalg.factorized(A)
x = f.solve(b)                        # several right-hand sides, one after another
```

In FElupe, pass the solver to a job (or `newtonraphson()`):

```python
import felupe as fem
import felupe_faer as ff

job = fem.Job(steps=[step])
job.evaluate(solver=ff.FaerSolver())  # or solver=ff.spsolve
```

### Defaults

| Parameter | Default | |
|---|---|---|
| `symmetric` | `None` | Factorize by a symmetric `LDLᵀ` decomposition first. If the backward error is above the tolerance (non-symmetric values, e.g. of follower loads or frictional contact), fall back to an `LU` decomposition with static pivoting on the structure of `A + Aᵀ` (see [Non-symmetric matrices](#non-symmetric-matrices)), then to the `LU` decomposition of faer with partial pivoting. `True`: only `LDLᵀ`, `False`: only the `LU` decompositions. |
| `dtype` | `None` | The precision of the factorization follows the matrix (`float32` or `float64`). `dtype=numpy.float32` with a `float64` matrix gives a mixed-precision solve: the factorization is in single precision, about twice as fast with half the memory, and the solution is refined in double precision. If single precision does not reach the tolerance, the solver switches to double precision. |
| `ordering` | `"metis"` | Nested dissection by METIS. With `pfactor > 0`, vertices of a very high degree, e.g. the center points of multi-point constraints, are ordered last (see [Unstructured meshes](#unstructured-meshes)). Alternatives are `"amd"`, `"natural"` or a custom permutation. |
| `refine`, `tol` | `10`, `None` | Iterative refinement in double precision until the normwise backward error is below the tolerance. By default, the tolerance is the square root of the machine epsilon of the lowest precision of `A` and `b`, as in FElupe's `SuperLUSolver`. |
| `threads` | `"auto"` | One thread for a factor `L` with less than 40 million values (80 million in `float32`), all threads for a larger one (see [Threads](#threads)). An integer, or `None` for all threads of the rayon pool. Always single-threaded in Pyodide. |
| `singular` | `"nan"` | A singular matrix (see below) returns NaN-values with a `MatrixRankWarning`, like `scipy.sparse.linalg.spsolve`. `"warn"`: the solution of the perturbed matrix with the warning, `"raise"`: a `numpy.linalg.LinAlgError`. |

The ordering and the symbolic factorization (the analysis) are kept as long as the
sparsity pattern of the matrix does not change, i.e. over all Newton-Raphson iterations
and substeps. For new values, only the numeric factorization runs again. The ordering
runs once per pattern: a fallback to another decomposition (the static `LU`) or to
double precision takes the ordering of the first analysis. The fallback to double
precision also takes the symbolic factorization of the same decomposition in single
precision, so no analysis runs again; the static `LU` runs its own symbolic
factorization. The `LU` of faer orders by COLAMD itself.

The fallbacks are sticky: the next calls with the same pattern start with the
decomposition and the precision of the last successful solve. `solver.reset()` restores
the `LDLᵀ` (and the precision of `dtype`) for the next call, without a new analysis,
e.g. at the beginning of a load step after the (nearly) singular matrix of a diverged
attempt of a cutback. FElupe's default solver `FElupeSolver` calls it at the beginning
of each Newton-Raphson solve.

With contact, the pattern changes in almost every Newton-Raphson iteration, because the
couplings of the active contact points come and go. A pattern which is a subset of the
analyzed one re-uses its analysis (its values are scattered into the analyzed pattern,
zeros elsewhere). A pattern with new entries is analyzed together with the analyzed one
(their union), so the analyzed pattern grows and covers the next iterations; only if
the union has more than 1.5 times the entries of the matrix, its own pattern is
analyzed. With FElupe's `ContactRigidPlane`, `MultiPointContact` and felupe-contact's
`SolidBodyContact` (a block with a curved top, pressed by a rigid plane or by a second
block, 3 552 to 7 806 degrees of freedom), 6 to 15 instead of 19 to 59 analyses remain
(the new contact points of every load step), and the time of the solver drops by
16-36 %. `solver.info["pattern"]` says what happened:
`"same"`, `"subset"`, `"union"` or `"new"`.

`spsolve()` caches its
solvers at the module level for this, and is therefore not thread-safe. Use one
`FaerSolver` per thread instead.

The `LDLᵀ` decomposition uses static pivoting. With a fixed ordering, the supernodal
factorization cannot interchange rows and columns across supernodes without
invalidating the cached symbolic factorization. Instead, pivots smaller than
`ε · max|aᵢⱼ|` are replaced by `±ε · max|aᵢⱼ|`, i.e. a nearby matrix is factorized.
The iterative refinement with the original matrix recovers the solution, and the
backward error shows whether this succeeded (otherwise, the solver falls back to an
`LU` decomposition). This also solves saddle-point problems with a zero diagonal block,
e.g. of mixed-field formulations.

A singular matrix, e.g. of a model without enough boundary conditions, would give a
large solution of the nearby matrix, with a small backward error (because `‖A‖ ‖x‖` is
large). With perturbed pivots, the refinement therefore continues until the relative
residual `‖b − A x‖ / ‖b‖` is small, too. For a nonsingular matrix, it converges; for a
singular matrix, the part of `b` outside the range of `A` remains, e.g. the unbalanced
forces of a body without supports. If pivots were perturbed and the relative residual
stays above the square root of the tolerance, a singular matrix is suspected. A
factorization in single precision is repeated in double precision first, because the
static pivoting in single precision perturbs far more pivots, e.g. of a saddle point
problem. In double precision, `LU` (with `symmetric=None`) confirms it: a nonsingular
but ill-conditioned matrix, with a pivot below the perturbation, has a small residual
of `LU`, which is then used for the pattern. Otherwise, the matrix is singular: by
default, the solver returns NaN-values with a `MatrixRankWarning`, like
`scipy.sparse.linalg.spsolve` for an exactly singular matrix, so the Newton-Raphson
method of FElupe stops at once with this message:

```
MatrixRankWarning: Matrix is singular: 6 pivot(s) of the LDLT decomposition were perturbed
and the relative residual 7.1e+00 of the solution remains, e.g. of a model without enough
boundary conditions.
```

The number of perturbed pivots is the number of the missing constraints, e.g. the six
rigid body motions of a body without supports. `FaerSolver(singular="warn")` returns
the solution of the perturbed matrix with the warning, `singular="raise"` raises a
`numpy.linalg.LinAlgError`. `solver.info` has the number of `perturbed_pivots`, the
relative `residual` and whether the matrix was `singular`.

The normwise measures are dominated by the largest values of the matrix. In a badly
scaled saddle point problem, e.g. the three-field variation of steel, these are the
values of the displacements (of the order of the Young's modulus), and the refinement
may stagnate at a solution that satisfies these rows, but not the rows of the pressure
and the volume ratio (#35): its backward error and its relative residual are small,
but the solution is wrong. Therefore, the matrix is scaled symmetrically, `D A D` with
`Dᵢᵢ = 1 / √maxⱼ|aᵢⱼ|` (`FaerSolver(scale=True)`, the default), so the pivots are
perturbed relative to the values of their own rows. A u-p-J cube of steel with 17,534
unknowns then has no perturbed pivots, and the `LDLᵀ` solves it in 0.17 s instead of
2.3 s of `LU` (SuperLU: 1.3 s). With perturbed pivots, the solver also checks the
componentwise backward error `max_i |b − A x|_i / (|A| |x| + |b|)_i` (Arioli, Demmel
and Duff 1989), `solver.info["componentwise_error"]`: above the square root of the
tolerance, the solution is handled like that of a suspected singular matrix, double
precision first, then `LU`, which is used for the pattern from now on.

### Non-symmetric matrices

The `LU` decomposition of faer pivots by rows (partial pivoting) with a column ordering
by COLAMD. Its symbolic structure is that of `AᵀA`, so the factors of a 3D model are
about three times larger than those of the `LDLᵀ`: for a non-symmetric tangent of 75 660
unknowns, it runs out of memory. Non-symmetric matrices of finite elements, e.g. of
follower loads or frictional contact, still have a symmetric pattern. Hence, the default
fallback for non-symmetric values is an `LU` decomposition with static pivoting
(`kind="static_lu"`), like PARDISO: the METIS ordering and the supernodal symbolic
factorization of `A + Aᵀ` are shared by `L` and `Uᵀ`, and the supernodes are factorized
right-looking with dense kernels of faer. Rows are interchanged (partial pivoting) only
inside the diagonal block of a supernode, so the structure stays fixed. This also
handles the zero diagonal of a non-condensed three-field variation u-p-J, whose pivots
are found inside the supernodes: a u-p-J cube of steel has no perturbed pivots. Pivots
below `ε · max|aᵢⱼ|` are perturbed as for the `LDLᵀ`, and the iterative refinement
recovers the solution. If its backward error remains above the tolerance, the solver
falls back to the `LU` decomposition of faer. A matrix in single precision with
non-symmetric values stays in single precision for the static `LU`.

Non-symmetric tangents of a NeoHooke cube with 30 % non-symmetric values (METIS, two
threads; times in seconds of the analysis + the numeric factorization, values of the
factors):

| n | static `LU` | `LU` of faer | PyPardiso (`mtype=11`, total) |
|---|---|---|---|
| 29 084 | 0.63 + 1.59 (31.6 M) | 5.8 | 1.43 |
| 75 660 | 2.43 + 7.84 (120.9 M) | out of memory (> 7 GB) | 8.6 |

The `LDLᵀ` of the symmetric part, with the same structure but without `U`, factorizes
in 0.86 s and 4.41 s. The analysis runs once per sparsity pattern. After a failed
`LDLᵀ` (the default `symmetric=None`), the static `LU` takes its METIS ordering: the
analysis of both takes 0.79 s instead of 1.23 s (29 084 unknowns) and 2.66 s instead of
3.89 s (75 660 unknowns).

### Indefinite matrices

Saddle point problems (constraints by Lagrange multipliers, the three-field variation
u-p-J) and the tangents of unstable structures (buckling) are indefinite. The
`LDLᵀ` decomposition with static pivoting solves all of them in double precision,
with a few refinement steps for the perturbed pivots of the saddle points; the
negative pivots of a buckled column are no problem. The `LBLᵀ` decomposition of faer
(`kind="lblt"` of the core) pivots only inside the supernodes: it is 2 to 7 times
slower than `LDLᵀ`, mostly slower than `LU`, and fails for the Lagrange multipliers of
tie constraints, whose zero pivots can't be interchanged within their supernode. Hence,
it is not used as a fallback; the static `LU` (with pivoting inside the supernodes,
too, but perturbed pivots instead of a failure) and `LU` are faster and more robust. In
single precision, the static pivoting perturbs many more pivots of the saddle points
(343 instead of 135 for u-p-J), and the refinement fails: the solver switches to double
precision.

Numeric factorization in double precision (`benchmarks/indefinite.py`, METIS):

| matrix | n | `LDLᵀ` | `LBLᵀ` | `LU` | static `LU` | perturbed pivots of `LDLᵀ` / static `LU` |
|---|---|---|---|---|---|---|
| saddle point, random constraints | 1 384 | 10 ms | 21 ms | 36 ms | 13 ms | 0 / 0 |
| tie constraints, Lagrange multipliers | 1 533 | 10 ms | fails | 21 ms | 20 ms | 189 / 189 |
| three-field variation, bulk 5000 | 1 854 | 8 ms | 53 ms | 32 ms | 10 ms | 135 / 0 |
| three-field variation, bulk 5·10⁵, stretch 1.3 | 1 854 | 8 ms | 47 ms | 42 ms | 12 ms | 304 / 162 (9 / 10 refinement steps) |
| column near buckling | 1 392 | 7 ms | 26 ms | 6 ms | 10 ms | 0 / 0 |
| column beyond buckling | 6 372 | 47 ms | 132 ms | 69 ms | 78 ms | 0 / 0 |

The benchmark factorizes the matrices without scaling. The pivoting of the static `LU`
inside the supernodes finds pivots of the pressure and the volume ratio of u-p-J which
the `LDLᵀ` perturbs.

### Several right-hand sides

`FaerSolver` chooses the decomposition by the backward error of the solution of the
actual right-hand side, so it factorizes the matrix for each call. If the right-hand
sides come one after another, e.g. the steps of an explicit time integration or the
load cases of a linear model, `factorize()` factorizes the matrix once:

```python
f = ff.factorize(A)                   # the decomposition is chosen by a probe
f.kind, f.dtype, f.factor_nnz         # ("ldlt", dtype('float64'), ...)

x = f.solve(b)                        # or f(b), b with the shape (n,) or (n, m)
f.refactorize(A2)                     # new values of the same pattern (or a subset)
```

The decomposition and its precision are chosen like by `FaerSolver`, but by a probe: a
solve of a random right-hand side (with a fixed seed). A random right-hand side is not
in the range of a singular matrix, so `factorize()` raises a `LinAlgError` for a
singular matrix; `singular="warn"` keeps the factorization of the perturbed matrix with
a `MatrixRankWarning`, e.g. for right-hand sides in the range of the matrix (free
boundaries without net forces). Then, `f.solve()` refines the solution and warns if its
backward error is above the tolerance, but never factorizes again.
`f.refactorize()` runs the probe again, from the current decomposition on; new entries
outside of the analyzed pattern raise a `ValueError`.

For a matrix of FElupe with 86,490 unknowns (`LDLᵀ`), the factorization with the probe
takes 2.8 s (spsolve: 3.1 s), a solve 0.13 s; 20 right-hand sides take 2.4 s instead of
59 s by 20 calls of `FaerSolver`.

## Benchmarks

The matrices are the reduced tangent stiffness matrices `K[dof1][:, dof1]` of FElupe
(NeoHooke, deformed state). Times are in seconds, on one thread of an x86-64 CPU. For
felupe-faer, they include the analysis (ordering, symbolic factorization), which runs
once per sparsity pattern. SuperLU is FElupe's default `SuperLUSolver` (FElupe 12.3).
All solutions reach a backward error of at most 1.5e-8.

| model | n | SuperLU | faer AMD | faer METIS | faer METIS f32 |
|---|---|---|---|---|---|
| hex8 12³ | 4 344 | 0.088 | 0.033 | 0.032 | 0.028 |
| hex8 18³ | 15 588 | 1.73 | 0.42 | 0.27 | 0.19 |
| quad4 200² | 79 201 | 0.90 | 0.22 | 0.42¹ | 0.39¹ |
| hex20 13³ | 22 007 | 9.05 | 1.66 | 0.79 | 0.62 |
| hex8 25³ | 43 175 | 16.1 | 2.84 | 1.55 | 0.91 |
| tet10 13³ | 43 175 | 23.0 | 3.05 | 1.58 | 1.01 |

¹ The METIS ordering itself takes 0.3 s here. With the analysis cached, the numeric
factorization takes 0.13 s (METIS) instead of 0.14 s (AMD).

For comparison, PyPardiso (MKL, symmetric indefinite, one thread) took 1.80 s for the
hex8 25³ model and 2.19 s for the tet10 13³ model on the same machine.

Reproduce with `python benchmarks/benchmark.py hex8:18 hex20:13 tet10:13`.

### Unstructured meshes

Tetrahedral meshes of Gmsh, a mixed mesh and models with multi-point constraints (MPC)
of FElupe (`benchmarks/meshes.py`, NeoHooke, undeformed state). Times in seconds of the
ordering and of the numeric `LDLᵀ` factorization (one thread), values of `L` in
millions:

| model | n | METIS | METIS, `pfactor=100` | AMD |
|---|---|---|---|---|
| tet10, block with holes | 54 012 | 0.46 / 1.15 (27.3 M) | 0.56 / 1.12 (27.3 M) | 0.25 / 1.86 (43.0 M) |
| tet4, block with holes | 48 807 | 0.33 / 0.65 (22.4 M) | 0.30 / 0.63 (22.4 M) | 0.11 / 1.33 (35.3 M) |
| tet10, thin plate with holes | 71 334 | 0.61 / 0.63 (17.6 M) | 0.70 / 0.49 (17.6 M) | 0.20 / 0.61 (20.8 M) |
| hex8 + tet4, mixed | 79 488 | 1.09 / 3.32 (70.0 M) | 1.19 / 3.22 (70.0 M) | 0.17 / 24.5 (206.7 M) |
| tet10, four bodies, MPC of the end faces | 81 867 | 1.15 / 0.82 (27.8 M) | 1.86 / 0.77 (27.9 M) | 0.36 / 1.22 (36.1 M) |
| tet10, block, MPC of the surface (5 113 points) | 54 015 | 0.92 / 1.07 (27.6 M) | 1.40 / 1.06 (27.4 M) | 0.23 / 1.92 (40.0 M) |

METIS gives 1.2 to 3 times fewer values of `L` than AMD, and the factorization is up to
7 times faster. On a thin plate, the difference is small. METIS takes longer to order,
but the ordering runs only once per pattern. Ordering the center points of the MPC last
(`pfactor=100`) does not reduce the fill-in, but METIS then orders the graph of the
degrees of freedom without compressing it to the points, which takes 1.5 times longer.
Hence, the default is `pfactor=0`. Ordering the compressed graph of the points directly
is tracked in #44.

### Threads

faer factorizes the supernodes one after another and runs the dense kernels of a
supernode on the threads. So the threads pay off only for the large supernodes of
large models, the top separators of the nested dissection; for small models, they cost
time. `threads="auto"` (the default) therefore uses one thread for a factor `L` with
less than 40 million values (80 million in single precision, with half of the work)
and all threads for a larger one. The numeric factorization with 4 threads of the
runners of GitHub (Linux and Windows, `benchmarks/threads.py`, workflow `benchmark`),
relative to one thread:

| model | n | values of `L` | float64 | float32 |
|---|---|---|---|---|
| hex8:20 | 21 640 | 13 M | 0.8–0.9× | 0.7–0.9× |
| hex8:24 | 38 064 | 28 M | 1.0–1.2× | 0.8–1.0× |
| hex8:27 | 54 729 | 47 M | 1.1× | 0.9–1.1× |
| hex8:30 | 75 660 | 73 M | 1.2–1.5× | 1.0–1.3× |
| hex8:40 | 182 480 | 247 M | 1.4–1.6× | 1.1–1.6× |
| tet10:20 | 168 909 | 223 M | 1.3–1.7× | 1.2–1.5× |

A Galaxy S24 (Exynos 2400 with cores of three different speeds, Termux, float64) fits
the same limit with all threads, but two threads are much slower:

| model | values of `L` | 2 threads | 4 threads | 10 threads (all) |
|---|---|---|---|---|
| hex8:20 | 13 M | 0.5× | 0.7× | 0.7× |
| hex8:24 | 28 M | 0.5× | 0.9× | 1.1× |
| hex8:27 | 47 M | 0.5× | 1.1× | 1.1× |
| hex8:30 | 73 M | 0.9× | 1.4× | 1.5× |

The runners are virtual machines with 4 threads, probably on 2 cores. On a desktop
with more cores, measure with `python benchmarks/threads.py hex8:30 hex8:40 hex8:50` (other numbers of
threads e.g. with `--threads 1,2,4,8,16`).

### In Pyodide

The same script runs in Pyodide. In the browser, serve the folder `benchmarks` (e.g.
`python -m http.server -d benchmarks`) and open `browser.html`: it installs
felupe-faer (from PyPI or the URL of a wheel) and FElupe with micropip in a web worker
and runs the models. In Node, run it in a Pyodide venv (`pyodide venv`). The wheel
workflow runs it in Node and natively on the same runner and shows both tables in the
summary of the job `pyodide`.

Pyodide 314 in Node (GitHub runner, x86-64), times in seconds. For felupe-faer: total
(analysis and numeric factorization) / numeric factorization alone, i.e. one
Newton-Raphson iteration with a cached analysis.

| model | n | SuperLU | SuperLU f32 | faer AMD | faer METIS | faer METIS f32 |
|---|---|---|---|---|---|---|
| hex8 16³ | 10 784 | 1.72 | 0.91 | 0.52 / 0.48 | 0.33 / 0.24 | 0.22 / 0.15 |
| hex20 10³ | 9 458 | 2.95 | 1.55 | 0.71 / 0.64 | 0.41 / 0.31 | 0.27 / 0.19 |
| tet10 10³ | 18 449 | 6.39 | 3.40 | 1.48 / 1.41 | 0.84 / 0.69 | 0.56 / 0.40 |

On the same runner, WebAssembly is about 2.5–3 times slower than native code for the
numeric factorization of faer (128-bit SIMD without fused multiply-add, compared to
AVX2 with FMA), and about 2 times slower for SuperLU.

## Development

```bash
pip install maturin pytest felupe
maturin develop --release
pytest tests
```

## License

felupe-faer is licensed under the MIT license. The compiled extension includes faer
(MIT) and METIS/GKlib (Apache-2.0), see [`LICENSES`](LICENSES). The wheels are
therefore distributed under `MIT AND Apache-2.0`.
