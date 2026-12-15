"""Mechanical experiments with the public compiler, shell and solver."""

from dataclasses import replace

import numpy as np
import pytest

from crochetsim.language import compile
from crochetsim.mesh import Material, ModelError, make_mesh
from crochetsim.solve import Loads, simulate


@pytest.fixture(scope="module")
def swatch():
    return simulate(compile("part strip flat\nchain 6\n" + "row 6sc\n" * 4))


@pytest.fixture(scope="module")
def body():
    return simulate(
        compile("""part body spiral
mr 6
round 6inc
round (sc inc)*6
round 18sc
round 18sc
round 18sc
round (sc dec)*6
round 6dec
cinch
""")
    )


def test_unloaded_swatch_has_no_prestress(swatch):
    d = swatch.diagnostics
    assert d.converged and d.max_residual < 1e-12
    np.testing.assert_allclose(list(d.energies.values()), 0.0, atol=1e-24)
    np.testing.assert_allclose(d.strain, 0, atol=1e-14)
    np.testing.assert_allclose(d.area_ratio, 1, atol=1e-14)
    np.testing.assert_allclose(d.angles, 0, atol=1e-14)
    assert not d.reactions.any() and not len(d.intersections)
    assert swatch.volumes == {}


@pytest.mark.parametrize("axis", [0, 1], ids=["course", "wale"])
def test_uniaxial_affine_patch_with_free_interior(swatch, axis):
    x = swatch.positions.copy()
    mat = swatch.mesh.material
    k = (mat.course_stiffness, mat.wale_stiffness)[axis]
    coordinate = x[:, axis]
    low = np.flatnonzero(np.isclose(coordinate, coordinate.min()))
    high = np.flatnonzero(np.isclose(coordinate, coordinate.max()))
    ratio = 1.02
    delta = np.eye(3)[axis] * (ratio - 1) * np.ptp(coordinate)
    loads = Loads(pins=tuple(low), displacements={v: delta for v in high})
    result = simulate(swatch.mesh, loads=loads, initial=swatch, tolerance=1e-7)
    d = result.diagnostics
    assert d.converged
    np.testing.assert_array_equal(swatch.positions, x)
    np.testing.assert_allclose(result.positions[low], x[low], atol=1e-14)
    np.testing.assert_allclose(result.positions[high], x[high] + delta, atol=1e-14)

    # The first Piola stress resultant for this membrane is k * E * stretch.
    green = (ratio**2 - 1) / 2
    reaction = np.eye(3)[axis] * k * green * ratio * np.ptp(x[:, 1 - axis])
    np.testing.assert_allclose(d.reactions[high].sum(0), reaction, atol=2e-6)
    np.testing.assert_allclose(d.reactions[low].sum(0), -reaction, atol=2e-6)
    assert np.abs(d.strain - np.eye(3)[axis] * green).max() < 1e-5


def _cantilever(swatch):
    # Fix two strips of vertices to suppress rotation about the support.
    x = swatch.positions[:, 0]
    pins = tuple(np.flatnonzero(x < x.min() + 1.5 * swatch.mesh.material.width))
    return Loads(pins=pins, gravity=(0.0, 0.0, -9.81))


def test_gravity_cantilever_bending_and_force_balance(swatch):
    loads = _cantilever(swatch)
    x = swatch.positions[:, 0]
    end = np.isclose(x, x.max())
    deflections = []
    for factor in (0.5, 2.0):
        m = swatch.mesh.material
        material = replace(m, bending=m.bending * factor)
        result = simulate(swatch.topology, material, loads, tolerance=2e-7)
        d = result.diagnostics
        assert d.converged and d.energies["bend"] > 0
        weight = 9.81 * material.density * result.mesh.areas.sum()
        np.testing.assert_allclose(d.reactions.sum(0), [0, 0, weight], atol=5e-6)
        deflections.append(-result.positions[end, 2].mean())
    assert deflections[0] > deflections[1] > 0


def test_nodal_force_reaction_with_prescribed_vertices(swatch):
    force = np.array([0.001, 0.0, -0.005])
    pins = tuple(range(swatch.mesh.n_vertices))
    loads = Loads(pins=pins, forces={pins[-1]: force})
    result = simulate(swatch.mesh, initial=swatch, loads=loads)
    assert result.diagnostics.converged
    np.testing.assert_allclose(result.diagnostics.reactions[-1], -force, atol=1e-12)


def test_positive_pressure_increases_enclosed_volume(body):
    assert body.diagnostics.converged and body.volumes["body"] > 0
    volumes = [body.volumes["body"]]
    for p in [30.0, 90.0]:
        result = simulate(body.mesh, initial=body, loads=Loads(pressure={"body": p}))
        d = result.diagnostics
        assert d.converged and not len(d.intersections)
        volumes.append(result.volumes["body"])
        assert d.energies["pressure"] == pytest.approx(-p * volumes[-1])
    assert volumes[0] < volumes[1] < volumes[2]


def test_pressure_rejects_reflected_and_self_intersecting_geometry(body):
    loads = Loads(pressure={"body": 30.0})
    reflected = body.positions * [-1, 1, 1]
    with pytest.raises(ModelError, match="inverted"):
        simulate(body.mesh, loads=loads, initial=reflected)
    pierced = body.positions.copy()
    # Pull the start pole through the opposite closing cap.
    pierced[0] = 1.2 * pierced[-1] - 0.2 * pierced[0]
    with pytest.raises(ModelError, match="self-intersecting"):
        simulate(body.mesh, loads=loads, initial=pierced)


def test_same_seed_same_solution(body):
    repeated = simulate(body.mesh, seed=body.seed)
    np.testing.assert_allclose(repeated.positions, body.positions, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        repeated.diagnostics.strain, body.diagnostics.strain, rtol=0, atol=1e-10
    )


def test_iteration_limit_is_reported(swatch):
    result = simulate(
        swatch.mesh,
        loads=_cantilever(swatch),
        initial=swatch,
        max_iterations=1,
        tolerance=1e-9,
    )
    d = result.diagnostics
    assert not d.converged and d.max_residual > 1e-9 and d.warnings
    assert np.isfinite(result.positions).all()


@pytest.mark.parametrize(
    "loads",
    [
        Loads(pressure={"strip": 50.0}),
        Loads(pressure={"unknown": 0.1}),
        Loads(gravity=(0.0, 0.0, -9.81)),
        Loads(forces={1: (0, 0, 0.01)}),
        Loads(forces={-1: (0, 0, 0)}),
        Loads(gravity=(0.0, np.nan, 0.0)),
        Loads(pins=(0,), displacements={0: (1, 0, 0)}),
        Loads(displacements={0: (1, 0)}),
    ],
)
def test_incompatible_loads(swatch, loads):
    with pytest.raises(ModelError):
        simulate(swatch.mesh, loads=loads)


@pytest.mark.parametrize("pressure", [-1.0, np.nan, np.inf])
def test_bad_pressure_value(body, pressure):
    with pytest.raises(ModelError):
        simulate(body.mesh, loads=Loads(pressure={"body": pressure}))


@pytest.mark.parametrize(
    "params",
    [
        {"width": 0.0},
        {"height": -1.0},
        {"course_stiffness": 0.0},
        {"wale_stiffness": np.nan},
        {"shear_stiffness": -1.0},
        {"bending": -0.01},
        {"density": np.inf},
        {"seam_stiffness": 0.0},
    ],
)
def test_unsupported_material(params):
    with pytest.raises(ModelError):
        Material(**params)


def test_material_change_requires_rebuilding_charts(swatch):
    with pytest.raises(ModelError):
        simulate(swatch.mesh, material=replace(swatch.mesh.material, height=0.003))
    # A valid pattern can be outside the supported gauge for a ring.
    ring = compile("part ring spiral\nmr 6")
    with pytest.raises(ModelError):
        make_mesh(ring, Material(width=0.006, height=0.002))
