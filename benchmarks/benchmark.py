"""Benchmark felupe-faer against FElupe's SuperLUSolver (and PyPardiso, if installed).

    python benchmarks/benchmark.py [--threads 1] [--repeat 2] hex8:18 hex20:13 tet10:13

It also runs in Pyodide, in Node (``pyodide venv``) or in the browser
(``benchmarks/browser.html``), with ``main(["hex8:12"])``.

The matrices are the reduced tangent stiffness matrices ``K[dof1][:, dof1]`` of a
compressible NeoHooke cube (clamped, uniaxial compression) at a deformed state. The
times of felupe-faer include the analysis (ordering and symbolic factorization), which
runs once per sparsity pattern, and the numeric factorization. The second time of the
faer columns is the numeric factorization alone, i.e. of a Newton-Raphson iteration
with a cached analysis. SuperLU (``scipy.sparse.linalg.splu``) has no separate analysis.
"""

import argparse
import platform
import sys
import time

import felupe as fem
import numpy as np

import felupe_faer as ff
from felupe_faer import _core
from felupe_faer._core import Solver


def matrix(kind, n):
    if kind == "hex8":
        mesh, element, quadrature = fem.Cube(n=n), fem.Hexahedron(), fem.GaussLegendre(1, 3)
    elif kind == "hex20":
        mesh = fem.Cube(n=n).add_midpoints_edges()
        element, quadrature = fem.QuadraticHexahedron(), fem.GaussLegendre(2, 3)
    elif kind == "tet10":
        mesh = fem.Cube(n=n).triangulate().add_midpoints_edges()
        element, quadrature = fem.QuadraticTetra(), fem.TetrahedronQuadrature(order=2)
    elif kind == "quad4":
        mesh, element, quadrature = fem.Rectangle(n=n), fem.Quad(), fem.GaussLegendre(1, 2)
    else:
        raise ValueError(kind)

    region = fem.Region(mesh, element, quadrature)
    field = fem.FieldContainer([fem.Field(region, dim=mesh.dim)])
    boundaries, loadcase = fem.dof.uniaxial(field, clamped=True, return_loadcase=True)
    # a deformed state: 10 % compression in the last direction
    field[0].values[:, -1] = -0.1 * mesh.points[:, -1]
    solid = fem.SolidBody(fem.NeoHookeCompressible(mu=1.0, lmbda=5.0), field)
    K = solid.assemble.matrix()
    dof1 = loadcase["dof1"]
    return K[dof1][:, dof1].tocsc()


def best(fun, repeat):
    t = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fun()
        t = min(t, time.perf_counter() - t0)
    return t, out


def faer(A, ordering, single, threads):
    solver = Solver(
        A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0],
        kind="ldlt", single=single, ordering=ordering, threads=threads,
    )
    solver.factorize(A.data)
    return solver


def environment():
    "A line with the platform and the versions."
    return (
        f"{sys.platform} {platform.machine()}, Python {platform.python_version()}, "
        f"felupe-faer {ff.__version__} (simd128={_core.simd128}), "
        f"FElupe {fem.__version__}, NumPy {np.__version__}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", help="mesh:n, e.g. hex8:18")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args(argv)

    try:
        import pypardiso
    except ImportError:
        pypardiso = None

    print(environment() + "\n")
    columns = ["SuperLU", "SuperLU f32", "faer AMD", "faer METIS", "faer METIS f32"]
    if pypardiso is not None:
        columns.insert(1, "PARDISO")
    print(f"| model | n | nnz | {' | '.join(columns)} |")
    print("|" + "---|" * (len(columns) + 3))

    for case in args.cases:
        kind, n = case.split(":")
        A = matrix(kind, int(n))
        b = np.ones(A.shape[0])
        times = {}
        times["SuperLU"], _ = best(lambda: fem.solve.SuperLUSolver().factorize(A), args.repeat)
        A32 = A.astype(np.float32)
        times["SuperLU f32"], _ = best(
            lambda: fem.solve.SuperLUSolver().factorize(A32), args.repeat
        )

        if pypardiso is not None:
            def pardiso():
                solver = pypardiso.PyPardisoSolver(mtype=11)
                solver.factorize(A.tocsr())
                return solver
            times["PARDISO"], _ = best(pardiso, args.repeat)

        for column, ordering, single in [
            ("faer AMD", "amd", False),
            ("faer METIS", "metis", False),
            ("faer METIS f32", "metis", True),
        ]:
            total, solver = best(lambda: faer(A, ordering, single, args.threads), args.repeat)
            numeric, _ = best(lambda: solver.factorize(A.data), args.repeat)
            times[column] = (total, numeric)
            x, error, steps = solver.solve(b, 10, 1.5e-8)
            assert error <= 1.5e-8, (column, error)

        x = ff.spsolve(A, b)
        assert np.abs(A @ x - b).max() < 1e-6 * np.abs(b).max() * 1e3
        cells = " | ".join(
            f"{times[c][0]:.3f} / {times[c][1]:.3f}" if isinstance(times[c], tuple)
            else f"{times[c]:.3f}"
            for c in columns
        )
        print(f"| {kind} {n} | {A.shape[0]} | {A.nnz} | {cells} |", flush=True)


if __name__ == "__main__":
    main()
