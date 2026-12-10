"""Newton-Raphson jobs of FElupe with FaerSolver, compared to FElupe's SuperLUSolver."""

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

import felupe_faer as ff

fem = pytest.importorskip("felupe")


def solve(solver, items_and_boundaries, ramp_values):
    items, boundaries, ramp_key, field = items_and_boundaries()
    step = fem.Step(items=items, ramp={ramp_key(items, boundaries): ramp_values}, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate(solver=solver, verbose=0)
    return field[0].values.copy()


def compare(model, ramp_values, solver):
    u_ref = solve(fem.solve.SuperLUSolver(), model, ramp_values)
    u = solve(solver, model, ramp_values)
    np.testing.assert_allclose(u, u_ref, rtol=1e-8, atol=1e-10 * np.abs(u_ref).max())
    return solver


def compression(nearly_incompressible=False, n=6):
    def model():
        mesh = fem.Cube(n=n)
        region = fem.RegionHexahedron(mesh)
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        boundaries = fem.dof.uniaxial(field, clamped=True)
        if nearly_incompressible:
            solid = fem.SolidBodyNearlyIncompressible(fem.NeoHooke(mu=1.0), field, bulk=5000.0)
        else:
            solid = fem.SolidBody(fem.NeoHookeCompressible(mu=1.0, lmbda=5.0), field)
        return [solid], boundaries, lambda items, b: b["move"], field

    return model


@pytest.mark.parametrize("dtype", [None, np.float32])
@pytest.mark.parametrize("ordering", ["metis", "amd"])
def test_compression(ordering, dtype):
    solver = compare(compression(), [-0.1, -0.2], ff.FaerSolver(ordering=ordering, dtype=dtype))
    assert solver.info["kind"] == "ldlt"


def test_nearly_incompressible():
    solver = compare(compression(nearly_incompressible=True), [-0.1, -0.2], ff.FaerSolver())
    assert solver.info["kind"] == "ldlt"


def test_three_field_variation():
    "A mixed-field formulation (u, p, J) with a zero diagonal block."

    def model():
        mesh = fem.Cube(n=4)
        region = fem.RegionHexahedron(mesh)
        field = fem.FieldsMixed(region, n=3)
        boundaries = fem.dof.uniaxial(field, clamped=True)
        umat = fem.ThreeFieldVariation(fem.NeoHooke(mu=1.0, bulk=5000.0))
        solid = fem.SolidBody(umat, field)
        return [solid], boundaries, lambda items, b: b["move"], field

    compare(model, [-0.1, -0.2], ff.FaerSolver())


def test_multi_point_constraint():
    "The center point of the MPC is coupled to all points of a face (a dense row)."

    def model():
        mesh = fem.Cube(n=6)
        mesh.update(points=np.vstack([mesh.points, [0.5, 0.5, 1.5]]))
        region = fem.RegionHexahedron(mesh)
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        top = np.flatnonzero(np.isclose(mesh.points[:, 2], 1.0))
        center = len(mesh.points) - 1
        mpc = fem.MultiPointConstraint(field, points=top, centerpoint=center)
        mask = np.zeros(len(mesh.points), dtype=bool)
        mask[center] = True
        boundaries = {
            "bottom": fem.Boundary(field[0], fz=0.0),
            "center": fem.Boundary(field[0], mask=mask, skip=(0, 0, 1)),  # fix x, y
            "move": fem.Boundary(field[0], mask=mask, skip=(1, 1, 0)),  # move z
        }
        solid = fem.SolidBody(fem.NeoHookeCompressible(mu=1.0, lmbda=5.0), field)
        return [solid, mpc], boundaries, lambda items, b: b["move"], field

    compare(model, [-0.1, -0.2], ff.FaerSolver())


def test_follower_pressure():
    "The pressure on the deformed surface leads to a non-symmetric tangent -> static LU."

    def model():
        mesh = fem.Cube(n=6)
        region = fem.RegionHexahedron(mesh)
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        top = fem.RegionHexahedronBoundary(mesh, mask=np.isclose(mesh.points[:, 2], 1.0))
        field_top = fem.FieldContainer([fem.Field(top, dim=3)])
        field_top.link(field)
        boundaries = {"bottom": fem.Boundary(field[0], fz=0.0)}
        solid = fem.SolidBody(fem.NeoHookeCompressible(mu=1.0, lmbda=5.0), field)
        pressure = fem.SolidBodyPressure(field_top)
        return [solid, pressure], boundaries, lambda items, b: items[1], field

    solver = compare(model, [0.1, 0.2, 0.3], ff.FaerSolver())
    assert solver.info["kind"] == "static_lu"


@pytest.mark.parametrize("dtype", [None, np.float32])
def test_missing_boundary_conditions(dtype):
    "A body without supports: singular, the Newton-Raphson method fails with NaN-values."
    from scipy.sparse.linalg import MatrixRankWarning

    mesh = fem.Cube(n=4)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(fem.NeoHooke(mu=1.0, bulk=2.0), field)
    right = np.flatnonzero(mesh.points[:, 0] == 1.0)
    load = fem.PointLoad(field, points=right, values=[0.1, 0.0, 0.0])
    step = fem.Step(items=[solid, load], boundaries={})
    solver = ff.FaerSolver(dtype=dtype)

    with pytest.warns(MatrixRankWarning, match="6 pivot"), pytest.raises(Exception, match="NaN"):
        fem.Job(steps=[step]).evaluate(solver=solver, verbose=0)

    # the six rigid body motions
    assert solver.info["perturbed_pivots"] == 6
    assert solver.info["singular"]


def test_supported_body_is_not_singular():
    "The same body, clamped at x = 0: no perturbed pivots."
    solver = compare(compression(), [-0.1], ff.FaerSolver())
    assert solver.info["perturbed_pivots"] == 0
    assert not solver.info["singular"]


@pytest.mark.parametrize("scale", [True, False])
def test_three_field_variation_in_single_precision(scale):
    """Without the scaling, the static pivoting in single precision perturbs many
    pivots of the saddle point problem, and the refinement does not converge: the
    solver switches to double precision instead of considering the matrix as singular
    (#10). With the scaling (#35), the factorization in single precision converges."""
    mesh = fem.Cube(n=6)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldsMixed(region, n=3)
    boundaries = fem.dof.uniaxial(field, clamped=True)
    solid = fem.SolidBody(fem.ThreeFieldVariation(fem.NeoHooke(mu=1.0, bulk=5000.0)), field)
    _, dof1 = fem.dof.partition(field, boundaries)
    A = solid.assemble.matrix(field).tocsr()[dof1][:, dof1]
    b = np.random.default_rng(0).standard_normal(A.shape[0])

    reference = spsolve(A.tocsc(), b)

    for dtype in [None, np.float32]:
        solver = ff.FaerSolver(dtype=dtype, scale=scale)
        x = solver(A.astype(np.float32), b.astype(np.float32))
        assert not solver.info["singular"]
        assert solver.info["kind"] == "ldlt"
        assert solver.info["dtype"] == ("float32" if scale else "float64")
        assert solver.info["perturbed_pivots"] > 0
        # the solution, not only its residual (#35)
        np.testing.assert_allclose(x, reference, rtol=0, atol=1e-4 * np.abs(reference).max())


def test_three_field_variation_of_steel():
    """A badly scaled saddle point problem (#35): with the scaling, the LDLT solves it.
    Without it, the refinement of the LDLT with perturbed pivots stagnates at a wrong
    solution with small normwise measures, which the componentwise backward error
    detects, so LU solves it. Before, the Newton-Raphson method converged with a loose
    tolerance to a wrong state."""

    def curve(solver):
        mesh = fem.Cube(n=3)
        field = fem.FieldsMixed(fem.RegionHexahedron(mesh), n=3)
        lmbda, mu = fem.constitution.lame_converter(E=210000.0, nu=0.3)
        steel = fem.MaterialStrain(
            fem.linear_elastic_plastic_isotropic_hardening,
            statevars=(1, (3, 3)),
            framework="small-strain",
            λ=lmbda,
            μ=mu,
            σy=250.0,
            K=1000.0,
        )
        solid = fem.SolidBody(fem.ThreeFieldVariation(steel), field)
        boundaries = fem.dof.uniaxial(field, axis=0, move=0.0)
        ramp = {boundaries["move"]: fem.math.linsteps([0, 0.005], num=5)}
        step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
        job = fem.CharacteristicCurve(steps=[step], boundary=boundaries["move"])
        job.evaluate(solver=solver, tol=0.01, verbose=0)
        return np.array(job.y)[:, 0]

    reference = curve(fem.solve.SuperLUSolver())

    for scale in [True, False]:
        solver = ff.FaerSolver(scale=scale)
        force = curve(solver)
        # yields at about 210, without the fix 0.6 (within the tolerance of the job)
        np.testing.assert_allclose(force, reference, rtol=0.01, atol=0.01 * reference.max())
        assert not solver.info["singular"]
        # with the scaling the LDLT, without it LU
        assert solver.info["kind"] == ("ldlt" if scale else "lu")

    # the static LU pivots the zero diagonal of the pressure inside the supernodes (#38)
    solver = ff.FaerSolver(symmetric=False)
    force = curve(solver)
    np.testing.assert_allclose(force, reference, rtol=0.01, atol=0.01 * reference.max())
    assert solver.info["kind"] == "static_lu"
    assert solver.info["perturbed_pivots"] == 0
