"""Indefinite matrices of the finite element method (#10): the LDLT decomposition
with static pivoting (the default of FaerSolver), the LBLT decomposition with
Bunch-Kaufman pivoting inside the supernodes, LU and the static LU (#38) with
partial pivoting inside the supernodes, in double and single precision:
the time of the numeric factorization, the backward error, the relative residual,
the refinement steps and the perturbed pivots.

    python benchmarks/indefinite.py

Needs FElupe. The matrices are saddle point problems (random constraints, tie
constraints by Lagrange multipliers, the three-field variation u-p-J) and the
tangents of a slender column under compression, near and beyond buckling.
"""

import itertools
import time

import felupe as fem
import numpy as np
from felupe_faer._core import Solver
from scipy.sparse import bmat, csr_matrix


def stiffness(n=8, bulk=5.0):
    mesh = fem.Cube(n=n)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=bulk), field)
    bounds = {"fix": fem.Boundary(field[0], fx=0)}
    _dof0, dof1 = fem.dof.partition(field, bounds)
    K = solid.assemble.matrix().tocsr()[dof1][:, dof1]
    return K, mesh, field, dof1


def saddle_random(m=40, n=8):
    K, *_ = stiffness(n)
    rng = np.random.default_rng(0)
    B = csr_matrix(
        rng.standard_normal((m, K.shape[0])) * (rng.random((m, K.shape[0])) < 0.02)
    )
    return bmat([[K, B.T], [B, None]]).tocsc()


def lagrange_ties(n=8):
    "Tie constraints u_i - u_j = 0 between points of the face x = 1 by multipliers."
    K, mesh, _field, dof1 = stiffness(n)
    pos = {d: k for k, d in enumerate(dof1)}
    right = np.flatnonzero(np.isclose(mesh.points[:, 0], 1.0))
    rows, cols, vals = [], [], []
    r = 0
    for a, b in itertools.pairwise(right):
        for c in range(3):
            i, j = pos[3 * a + c], pos[3 * b + c]
            rows += [r, r]
            cols += [i, j]
            vals += [1.0, -1.0]
            r += 1
    C = csr_matrix((vals, (rows, cols)), shape=(r, K.shape[0]))
    return bmat([[K, C.T], [C, None]]).tocsc()


def three_field(n=6, bulk=5000.0, stretch=1.0):
    mesh = fem.Cube(n=n)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldsMixed(region, n=3)
    bounds = fem.dof.uniaxial(field, clamped=True)
    umat = fem.ThreeFieldVariation(fem.NeoHooke(mu=1.0, bulk=bulk))
    solid = fem.SolidBody(umat, field)
    _dof0, dof1 = fem.dof.partition(field, bounds)
    if stretch != 1.0:
        field[0].values[:, 0] = (stretch - 1) * mesh.points[:, 0]
    A = solid.assemble.matrix(field).tocsr()[dof1][:, dof1]
    return A.tocsc()


def column(compression, n=(31, 4, 4), length=10.0):
    "A slender column (clamped at x = 0, x-sliding at x = L), homogeneous compression."
    mesh = fem.Cube(b=(length, 1, 1), n=n)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)
    bounds = {
        "left": fem.Boundary(field[0], fx=0),
        "right": fem.Boundary(field[0], fx=length),
    }
    _dof0, dof1 = fem.dof.partition(field, bounds)
    # homogeneous compression with free lateral expansion (approximately)
    field[0].values[:, 0] = -compression * mesh.points[:, 0]
    K = solid.assemble.matrix(field).tocsr()[dof1][:, dof1]
    return K.tocsc()


def run(A, kind, ordering="metis", single=False, tol=1.5e-8, repeat=3):
    A = A.tocsc()
    A.sum_duplicates()
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    solver = Solver(
        indptr, indices, A.shape[0], kind=kind, single=single, ordering=ordering
    )
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        solver.factorize(A.data.astype(float))
        times.append(time.perf_counter() - t0)
    _, error, steps, residual = solver.solve(b, 10, tol)
    return min(times), error, residual, steps, solver.perturbed_pivots


CASES = [
    ("saddle point, random constraints", saddle_random, "metis"),
    ("saddle point, random constraints", saddle_random, "natural"),
    ("tie constraints, Lagrange multipliers", lagrange_ties, "metis"),
    ("three-field variation, bulk 5e3", lambda: three_field(8, 5e3), "metis"),
    (
        "three-field variation, bulk 5e5, stretch 1.3",
        lambda: three_field(8, 5e5, 1.3),
        "metis",
    ),
    ("column, near buckling (compression 0.0195)", lambda: column(0.0195), "metis"),
    ("column, beyond buckling (compression 0.03)", lambda: column(0.03), "metis"),
    (
        "column, beyond buckling (compression 0.03), n=(61, 6, 6)",
        lambda: column(0.03, n=(61, 6, 6)),
        "metis",
    ),
]


def main():
    print(
        "| matrix | ordering | kind | precision | factorization | backward error | residual | steps | perturbed |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for name, make, ordering in CASES:
        A = make()
        for kind in ["ldlt", "lblt", "lu", "static_lu"]:
            for single in [False, True]:
                t, error, residual, steps, perturbed = run(A, kind, ordering, single)
                print(
                    f"| {name} (n={A.shape[0]}) | {ordering} | {kind} | "
                    f"{'f32' if single else 'f64'} | {1e3 * t:.1f} ms | {error:.1e} | "
                    f"{residual:.1e} | {steps} | {perturbed} |"
                )


if __name__ == "__main__":
    main()
