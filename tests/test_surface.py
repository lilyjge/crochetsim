"""Check contact features, load integration and moving attachment frames."""

import numpy as np
import pytest

import crochetsim as cs
from crochetsim.contact import SurfaceContact, _candidates, _potential
from crochetsim.orientation import SewingAngle

FLAP = """part panel flat
chain 4
row 4 sc
row 4 sc
part flap flat
chain 4
row 4 sc
sew flap[1,1..4] to panel[2,4..1]"""


def check_gradient(x, energy):
    g = np.zeros_like(x)
    assert energy(x, g) > 0
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, g).sum(axis=0), 0, atol=1e-12)
    for index in np.ndindex(x.shape):
        h = np.zeros_like(x)
        h[index] = 1e-8
        diff = energy(x + h, np.zeros_like(x)) - energy(x - h, np.zeros_like(x))
        assert diff / 2e-8 == pytest.approx(g[index], abs=1e-8)


@pytest.mark.parametrize("edge", [True, False])
def test_interior_contact_without_close_vertices(edge):
    if edge:
        x = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0.1], [0, 2, 0.1]])
    else:
        x = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 0.1]])
    faces = np.array([[0, 1, 2]])[: int(not edge)]
    edges = np.array([[0, 1], [2, 3]])[: 2 * int(edge)]
    pairs = _candidates(x, faces, edges, 0.2)
    assert pairs.shape == (1, 5)
    check_gradient(x, lambda y, g: _potential(y, g, pairs, 0.2, 1.0))
    x[-1, 2] = 0
    if edge:
        x[-2, 2] = 0
    g = np.zeros_like(x)
    assert _potential(x, g, pairs, 0.2, 1.0) == pytest.approx(0.02)
    assert np.linalg.norm(g) > 0


def test_surface_rebuild_and_solver():
    top = cs.compile("part a flat\nchain 2\nrow 2sc\npart b flat\nchain 2\nrow 2sc")
    mesh = cs.make_mesh(top)
    patch = np.array([[i, j, 0.0] for j in range(2) for i in range(3)]) * 0.005
    x = np.vstack([patch, patch + [0, 0, 0.01]])
    term = SurfaceContact(mesh, 0.0003)
    assert term.apply(x, np.zeros_like(x), 1.0) == 0
    x[6:, 2] = 0.0002
    assert term.apply(x, np.zeros_like(x), 1.0) > 0
    result = cs.simulate(mesh, initial=x, loads=cs.Loads(surface_distance=0.0003))
    assert result.diagnostics.converged
    assert result.diagnostics.energies["surface_contact"] < 1e-12
    assert not len(result.diagnostics.intersections)
    for bad in [-1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="Contact distance"):
            cs.simulate(mesh, loads=cs.Loads(surface_distance=bad))


@pytest.mark.parametrize("angle", ["181", "-181", "1.2", "", "--90"])
def test_bad_angle(angle):
    assert not cs.validate(FLAP + " angle " + angle).ok
    assert not cs.validate(
        "part a flat\nchain 4\nrow 4sc\ntie a[1,1] to a[2,1] angle 0"
    ).ok


@pytest.mark.parametrize("span", [FLAP, FLAP.replace("1..4", "2").replace("4..1", "3")])
def test_angle_force_and_rotation(span):
    def model(angle):
        return cs.make_mesh(cs.compile(span + f" angle {angle}"))

    mesh = model(-45)
    assert mesh.topology.seams[0].angle == -45
    result = cs.simulate(mesh)
    assert result.diagnostics.converged
    assert result.diagnostics.energies["sewing_angle"] < 1e-10
    other = model(45)
    term = SewingAngle(other, other.topology.seams[0])
    check_gradient(result.positions, lambda x, g: term.apply(x, g, 1.0))
    warm = cs.simulate(other, initial=result)
    assert warm.diagnostics.converged
    assert warm.diagnostics.energies["sewing_angle"] < 1e-10
    assert cs.compile(span + " angle 0").seams[0].angle == 0
    assert cs.compile(span).seams[0].angle is None
