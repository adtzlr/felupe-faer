"""Unstructured meshes and models with several bodies (#9): the fill-in and the times
of the orderings METIS (with and without ordering dense vertices last, ``pfactor``)
and AMD for the LDLT decomposition.

    python benchmarks/meshes.py [scale]

Needs FElupe, Gmsh and meshio. The meshes are tetrahedrons of Gmsh (a block with
holes, a thin plate with holes), a mixed mesh of hexahedrons and tetrahedrons, four
bodies whose end faces are coupled to one center point by a multi-point constraint
(MPC) and a block whose surface is coupled to a center point. The matrices are the
reduced tangent stiffness matrices of FElupe (NeoHooke, undeformed state). ``scale``
refines the meshes (default 1).

The time of an ordering is the time of the analysis minus the time of the symbolic
factorization with the same ordering as a custom permutation, the median of three
runs. The numeric factorization runs on one thread (the best of three runs).
"""

import os
import sys
import tempfile
import time

import felupe as fem
import gmsh
import meshio
import numpy as np
from felupe_faer._core import Solver

UMAT = fem.NeoHooke(mu=1.0, bulk=5.0)


def gmsh_mesh(geometry, size, order):
    "A tetrahedral mesh of Gmsh (OpenCASCADE geometry) as a FElupe mesh."
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        geometry(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size / 3)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "mesh.msh")
            gmsh.write(path)
            mesh = meshio.read(path)
    finally:
        gmsh.finalize()

    cell_type = "tetra10" if order == 2 else "tetra"
    cells = np.vstack([c.data for c in mesh.cells if c.type == cell_type])
    used = np.unique(cells)
    index = np.full(len(mesh.points), -1)
    index[used] = np.arange(len(used))
    return fem.Mesh(mesh.points[used], index[cells], cell_type)


def block_with_holes(occ):
    box = occ.addBox(0, 0, 0, 100, 40, 40)
    holes = [occ.addCylinder(x, 20, 0, 0, 0, 40, 8) for x in (25, 50, 75)]
    occ.cut([(3, box)], [(3, h) for h in holes])


def thin_plate(occ):
    box = occ.addBox(0, 0, 0, 200, 200, 4)
    holes = [
        occ.addCylinder(x, y, 0, 0, 0, 4, 15) for x in (60, 140) for y in (60, 140)
    ]
    occ.cut([(3, box)], [(3, h) for h in holes])


def region(mesh):
    regions = {
        "tetra": fem.RegionTetra,
        "tetra10": fem.RegionQuadraticTetra,
        "hexahedron": fem.RegionHexahedron,
    }
    return regions[mesh.cell_type](mesh)


def reduced(K, field):
    "The matrix without the degrees of freedom of the points at x = 0."
    fixed = fem.Boundary(field[0], fx=0).dof
    dof1 = np.setdiff1d(np.arange(K.shape[0]), fixed)
    return K.tocsr()[dof1][:, dof1].tocsc()


def body(mesh):
    field = fem.FieldContainer([fem.Field(region(mesh), dim=3)])
    return reduced(fem.SolidBody(UMAT, field).assemble.matrix(), field)


def mixed(n):
    "A cube of hexahedrons and a cube of tetrahedrons, merged at their common face."
    hexahedrons = fem.Cube(n=n)
    tetrahedrons = fem.Cube(a=(1, 0, 0), b=(2, 1, 1), n=n).triangulate()
    mesh_hex, mesh_tet = fem.MeshContainer(
        [hexahedrons, tetrahedrons], merge=True
    ).meshes
    field_hex = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh_hex), dim=3)])
    field_tet = fem.FieldContainer([fem.Field(fem.RegionTetra(mesh_tet), dim=3)])
    field_tet.link(field_hex)
    K = (
        fem.SolidBody(UMAT, field_hex).assemble.matrix()
        + fem.SolidBody(UMAT, field_tet).assemble.matrix()
    )
    return reduced(K, field_hex)


def with_mpc(meshes, points):
    """Bodies (not connected) and a center point, coupled to the points selected by
    ``points(coordinates)`` by a multi-point constraint."""
    offsets = np.cumsum([0] + [len(m.points) for m in meshes])
    coordinates = np.vstack([m.points for m in meshes])
    center = [1.2 * coordinates[:, 0].max(), *coordinates[:, 1:].mean(axis=0)]
    cells = np.vstack([m.cells + offset for m, offset in zip(meshes, offsets)])
    mesh = fem.Mesh(np.vstack([coordinates, center]), cells, meshes[0].cell_type)
    field = fem.FieldContainer([fem.Field(region(mesh), dim=3)])
    mpc = fem.MultiPointConstraint(
        field, points=points(coordinates), centerpoint=len(mesh.points) - 1
    )
    K = fem.SolidBody(UMAT, field).assemble.matrix() + mpc.assemble.matrix()
    return reduced(K, field)


def four_bodies(size):
    mesh = gmsh_mesh(block_with_holes, size, 2)
    meshes = [mesh.translate(50.0 * i, axis=1) for i in range(4)]
    return with_mpc(meshes, lambda x: np.where(np.isclose(x[:, 0], x[:, 0].max()))[0])


def surface(size):
    def points(x):
        outer = np.zeros(len(x), dtype=bool)
        for axis in range(3):
            outer |= np.isclose(x[:, axis], x[:, axis].min())
            outer |= np.isclose(x[:, axis], x[:, axis].max())
        return np.where(outer & ~np.isclose(x[:, 0], 0))[0]

    return with_mpc([gmsh_mesh(block_with_holes, size, 2)], points)


def analyze(A, **kwargs):
    args = A.indptr.astype(np.int64), A.indices.astype(np.int64), A.shape[0]
    times, symbolic = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        solver = Solver(*args, kind="ldlt", threads=1, **kwargs)
        t1 = time.perf_counter()
        Solver(*args, kind="ldlt", threads=1, perm=solver.perm)
        t2 = time.perf_counter()
        times.append((t1 - t0) - (t2 - t1))
        symbolic.append(t2 - t1)

    factorize = []
    for _ in range(3):
        t0 = time.perf_counter()
        solver.factorize(A.data)
        factorize.append(time.perf_counter() - t0)

    b = np.random.default_rng(0).standard_normal(A.shape[0])
    _, error, _, _ = solver.solve(b, 10, 1e-14)
    return (
        np.median(times),
        np.median(symbolic),
        solver.factor_nnz,
        min(factorize),
        error,
    )


def main(scale=1.0):
    models = [
        (
            "tet10, block with holes",
            lambda: body(gmsh_mesh(block_with_holes, 4 / scale, 2)),
        ),
        (
            "tet4, block with holes",
            lambda: body(gmsh_mesh(block_with_holes, 2 / scale, 1)),
        ),
        (
            "tet10, thin plate with holes",
            lambda: body(gmsh_mesh(thin_plate, 5 / scale, 2)),
        ),
        ("hex8 + tet4, mixed", lambda: mixed(round(24 * scale))),
        ("tet10, four bodies, MPC of the end faces", lambda: four_bodies(6 / scale)),
        ("tet10, block with holes, MPC of the surface", lambda: surface(4 / scale)),
    ]
    orderings = [
        ("METIS, pfactor=0", {"ordering": "metis", "pfactor": 0}),
        ("METIS, pfactor=100", {"ordering": "metis", "pfactor": 100}),
        ("AMD", {"ordering": "amd"}),
    ]
    print(
        "| model | n | ordering | ordering [s] | symbolic [s] | values of L [M] "
        "| factorization [s] | backward error |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for name, make in models:
        A = make()
        A.sum_duplicates()
        for label, kwargs in orderings:
            t, t_symbolic, nnz, t_factorize, error = analyze(A, **kwargs)
            print(
                f"| {name} | {A.shape[0]} | {label} | {t:.2f} | {t_symbolic:.2f} | "
                f"{nnz / 1e6:.1f} | {t_factorize:.2f} | {error:.0e} |",
                flush=True,
            )


if __name__ == "__main__":
    main(*map(float, sys.argv[1:]))
