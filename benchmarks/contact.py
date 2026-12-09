"""Contact jobs of FElupe and felupe-contact with FaerSolver: how often does the
sparsity pattern change, and what do the analyses cost? Compares the analysis of
every new pattern (``exact``) with the analysis of the union of the patterns
(``union``, the default, #8).

    python benchmarks/contact.py [n]

Needs FElupe and felupe-contact. ``n`` is the number of points per edge (default 13);
the model with two bodies uses at most 13.
"""

import sys
import time
import warnings

import felupe as fem
import felupe_faer as ff
import felupe_faer._solver as solver_module
import numpy as np


class Counting(ff.FaerSolver):
    "A FaerSolver which counts the solves and the analyses and sums their times."

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = self.analyses = 0
        self.t_analyze = self.t_factorize = self.t_total = 0.0

    def __call__(self, A, b):
        self.calls += 1
        t0 = time.perf_counter()
        x = super().__call__(A, b)
        self.t_total += time.perf_counter() - t0
        self.t_factorize += self.info.get("factorize", 0.0)
        self.t_analyze += self.info["analyze"]
        self.analyses += self.info["pattern"] in ("new", "union")
        return x


def curved_block(n):
    "A block with a curved top, pressed by a rigid plane: the contact zone grows."
    mesh = fem.Cube(a=(-1, -1, 0), b=(1, 1, 1), n=(n, n, n // 2 + 1))
    x, y, z = mesh.points.T
    mesh.points[:, 2] = z * (1 - 0.15 * (x**2 + y**2))
    return mesh


def rigid_plane(n, friction=0.0):
    mesh = curved_block(n)
    top = np.flatnonzero(mesh.points[:, 2] > 0.5)
    mesh.update(points=np.vstack([mesh.points, [0, 0, 1.0]]))
    center = mesh.npoints - 1
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)
    contact = fem.ContactRigidPlane(
        field, top, center, normal=[0, 0, -1], friction=friction, items=[solid]
    )
    bottom = fem.Boundary(field[0], fz=0.0)
    mask = np.zeros(mesh.npoints, dtype=bool)
    mask[center] = True
    move = fem.Boundary(field[0], mask=mask, skip=(1, 1, 0))
    fix = fem.Boundary(field[0], mask=mask, skip=(0, 0, 1))
    boundaries = {"bottom": bottom, "move": move, "fix": fix}
    step = fem.Step(
        items=[solid, contact],
        ramp={move: -np.linspace(0, 0.25, 6)[1:]},
        boundaries=boundaries,
    )
    return step


def multipoint(n):
    mesh = curved_block(n)
    top = np.flatnonzero(mesh.points[:, 2] > 0.5)
    mesh.update(points=np.vstack([mesh.points, [0, 0, 1.0]]))
    center = mesh.npoints - 1
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)
    contact = fem.MultiPointContact(field, top, center, skip=(1, 1, 0))
    bottom = fem.Boundary(field[0], fz=0.0)
    mask = np.zeros(mesh.npoints, dtype=bool)
    mask[center] = True
    move = fem.Boundary(field[0], mask=mask, skip=(1, 1, 0))
    fix = fem.Boundary(field[0], mask=mask, skip=(0, 0, 1))
    step = fem.Step(
        items=[solid, contact],
        ramp={move: -np.linspace(0, 0.25, 6)[1:]},
        boundaries={"bottom": bottom, "move": move, "fix": fix},
    )
    return step


def two_bodies(n):
    "A block pressed on a block with a curved top (felupe-contact, like felupe-studio)."
    from felupe_contact import SolidBodyContact

    lower = curved_block(n)
    upper = fem.Cube(a=(-0.8, -0.8, 1.02), b=(0.8, 0.8, 1.5), n=(n, n, n // 3 + 2))
    mesh = fem.MeshContainer([lower, upper], merge=True).stack()
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=5.0), field)
    contact = SolidBodyContact(solid)
    zmax = mesh.points[:, 2].max()
    boundaries = {
        "fixed": fem.Boundary(field[0], fz=0.0),
        "clamped": fem.Boundary(field[0], fz=zmax, skip=(0, 0, 1)),
        "move": fem.Boundary(field[0], fz=zmax, skip=(1, 1, 0)),
    }
    step = fem.Step(
        items=[solid, contact],
        ramp={boundaries["move"]: -np.linspace(0, 0.2, 9)[1:]},
        boundaries=boundaries,
    )
    return step, field


def main(n=13, repeat=3):
    cases = [
        ("ContactRigidPlane", lambda: rigid_plane(n)),
        ("ContactRigidPlane, friction 0.3", lambda: rigid_plane(n, 0.3)),
        ("MultiPointContact", lambda: multipoint(n)),
        ("SolidBodyContact (two bodies)", lambda: two_bodies(min(n, 13))[0]),
    ]
    print("| model | patterns | solver | analysis | factorization | analyses |")
    print("|---|---|---|---|---|---|")
    for name, make in cases:
        results = {}
        for _ in range(repeat):
            for growth in (0.0, 1.5):
                solver_module.GROWTH = growth
                solver = Counting()
                fem.Job(steps=[make()]).evaluate(solver=solver, verbose=0)
                results.setdefault(growth, []).append(solver)
        for growth in (0.0, 1.5):
            s = min(results[growth], key=lambda s: s.t_total)
            print(
                f"| {name} | {'union' if growth else 'exact'} | {s.t_total:.2f} s | "
                f"{s.t_analyze:.2f} s | {s.t_factorize:.2f} s | {s.analyses}/{s.calls} |"
            )
    solver_module.GROWTH = 1.5


if __name__ == "__main__":
    warnings.simplefilter("ignore")  # the warnings of the models
    main(*[int(a) for a in sys.argv[1:2]])
