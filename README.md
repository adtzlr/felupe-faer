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
| `symmetric` | `None` | Factorize by a symmetric `LDLᵀ` decomposition first. If the backward error is above the tolerance (non-symmetric values, e.g. of follower loads or frictional contact), fall back to `LU`. `True`: only `LDLᵀ`, `False`: only `LU`. |
| `dtype` | `None` | The precision of the factorization follows the matrix (`float32` or `float64`). `dtype=numpy.float32` with a `float64` matrix gives a mixed-precision solve: the factorization is in single precision, about twice as fast with half the memory, and the solution is refined in double precision. If single precision does not reach the tolerance, the solver switches to double precision. |
| `ordering` | `"metis"` | Nested dissection by METIS. Vertices of a very high degree, e.g. the center points of multi-point constraints, are ordered last (`pfactor=100`). Alternatives are `"amd"`, `"natural"` or a custom permutation. |
| `refine`, `tol` | `10`, `None` | Iterative refinement in double precision until the normwise backward error is below the tolerance. By default, the tolerance is the square root of the machine epsilon of the lowest precision of `A` and `b`, as in FElupe's `SuperLUSolver`. |
| `threads` | `"auto"` | One thread for a factor `L` with less than 40 million values (80 million in `float32`), all threads for a larger one (see [Threads](#threads)). An integer, or `None` for all threads of the rayon pool. Always single-threaded in Pyodide. |
| `singular` | `"nan"` | A singular matrix (see below) returns NaN-values with a `MatrixRankWarning`, like `scipy.sparse.linalg.spsolve`. `"warn"`: the solution of the perturbed matrix with the warning, `"raise"`: a `numpy.linalg.LinAlgError`. |

The ordering and the symbolic factorization (the analysis) are kept as long as the
sparsity pattern of the matrix does not change, i.e. over all Newton-Raphson iterations
and substeps. For new values, only the numeric factorization runs again.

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
backward error shows whether this succeeded (otherwise, the solver falls back to
`LU`). This also solves saddle-point problems with a zero diagonal block, e.g. of
mixed-field formulations.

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

### Indefinite matrices

Saddle point problems (constraints by Lagrange multipliers, the three-field variation
u-p-J) and the tangents of unstable structures (buckling) are indefinite. The
`LDLᵀ` decomposition with static pivoting solves all of them in double precision,
with a few refinement steps for the perturbed pivots of the saddle points; the
negative pivots of a buckled column are no problem. The `LBLᵀ` decomposition of faer
(`kind="lblt"` of the core) pivots only inside the supernodes: it is 2 to 7 times
slower than `LDLᵀ`, mostly slower than `LU`, and fails for the Lagrange multipliers of
tie constraints, whose zero pivots can't be interchanged within their supernode. Hence,
it is not used as a fallback; `LU` is faster and more robust. In single precision, the
static pivoting perturbs many more pivots of the saddle points (343 instead of 135 for
u-p-J), and the refinement fails: the solver switches to double precision.

Numeric factorization in double precision (`benchmarks/indefinite.py`, METIS):

| matrix | n | `LDLᵀ` | `LBLᵀ` | `LU` | perturbed pivots of `LDLᵀ` |
|---|---|---|---|---|---|
| saddle point, random constraints | 1 384 | 6 ms | 17 ms | 23 ms | 0 |
| tie constraints, Lagrange multipliers | 1 533 | 9 ms | fails | 13 ms | 189 |
| three-field variation, bulk 5000 | 1 854 | 6 ms | 39 ms | 26 ms | 135 |
| three-field variation, bulk 5·10⁵, stretch 1.3 | 1 854 | 5 ms | 38 ms | 23 ms | 304 (9 refinement steps) |
| column near buckling | 1 392 | 5 ms | 17 ms | 4 ms | 0 |
| column beyond buckling | 6 372 | 38 ms | 86 ms | 36 ms | 0 |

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
