"""Force, volume, closure and solver checks independent of the benchmark."""

import json
from pathlib import Path

import numpy as np
import pytest

import crochetsim as cs
from crochetsim.cli import main
from crochetsim.conditioning import AssemblyCoordinates
from crochetsim.fill import chambers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SEWN = (EXAMPLES / "sewn.crochet").read_text()


@pytest.fixture(scope="module")
def toy():
    return cs.simulate(cs.compile(SEWN))


def test_assembly_coordinate_adjoint(toy):
    rng = np.random.default_rng(37)
    free = rng.random(toy.mesh.n_vertices) > 0.2
    transform = AssemblyCoordinates(toy.mesh, free, 120.0)
    dx, g = rng.normal(size=(2, free.sum(), 3))
    assert np.sum(transform.displacement(dx) * g) == pytest.approx(
        np.sum(dx * transform.gradient(g)), abs=1e-10
    )


def test_force_and_torque_on_sewn_cap(toy):
    (chamber,) = chambers(toy.mesh, {"head": 95e-6})
    x = toy.positions.copy()
    x[chamber.pairs[5, 0]] *= 0.94
    g = np.zeros_like(x)

    def energy(y):
        return chamber.apply(y, np.zeros_like(y), 1.0)

    value = chamber.apply(x, g, 1.0)
    assert value > 0
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(x, g).sum(axis=0), 0, atol=1e-13)
    assert energy(x + [0.2, -0.3, 0.4]) == pytest.approx(value)
    for vertex in [chamber.rim[0], chamber.rim[-1], chamber.pairs[5, 0]]:
        for axis in range(3):
            h = np.zeros_like(x)
            h[vertex, axis] = 1e-8
            assert g[vertex, axis] == pytest.approx(
                (energy(x + h) - energy(x - h)) / 2e-8, abs=1e-9
            )


def test_bulk_pressure_and_local_compression(toy):
    (c,) = chambers(toy.mesh, {"body": 65e-6})
    assert c.pressure(c.target * 1.1) == 0
    assert c.pressure(0.6 * c.target) > 2 * c.pressure(0.8 * c.target)
    x = toy.positions.copy()
    i, j = c.pairs[0]
    x[i] = 0.98 * x[j] + 0.02 * x[i]
    c.target = c.measure(x)[0]
    assert c.pressure(c.target) == 0
    assert c.apply(x, np.zeros_like(x), 1.0) > 0


def test_fill_increases_volume_and_preserves_original(toy):
    before = toy.positions.copy()
    target = {"body": 65e-6, "head": 95e-6}
    result = cs.simulate(toy.mesh, initial=toy, loads=cs.Loads(fiberfill=target))
    d = result.diagnostics
    assert d.converged and d.max_residual <= 2e-6
    assert d.energies["fiberfill"] > 0
    assert result.volumes == {}
    for c in chambers(toy.mesh, target):
        assert c.measure(before)[0] < d.fill_volumes[c.name] < c.target
        assert d.fill_pressures[c.name] == pytest.approx(
            c.pressure(d.fill_volumes[c.name])
        )
    np.testing.assert_array_equal(toy.positions, before)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_bad_amount(toy, value):
    with pytest.raises(cs.ModelError):
        cs.simulate(toy.mesh, loads=cs.Loads(fiberfill={"head": value}))


def test_reject_open_partial_and_scrambled_seams():
    src = SEWN.split("sew head")[0]
    for seam in [
        "",
        "sew head[14,1..11] to body[13,1..11]",
        "sew head[14,1..6] to body[13,1..6]\nsew head[14,7..12] to body[13,12..7]",
    ]:
        with pytest.raises(cs.ModelError, match="rim"):
            cs.simulate(
                cs.compile(src + seam), loads=cs.Loads(fiberfill={"head": 1e-4})
            )


def test_inverted_and_double_loaded_chamber(toy):
    with pytest.raises(cs.ModelError, match="inverted"):
        cs.simulate(
            toy.mesh,
            initial=toy.positions * [-1, 1, 1],
            loads=cs.Loads(fiberfill={"body": 65e-6}),
        )
    sphere = cs.compile((EXAMPLES / "sphere.crochet").read_text())
    with pytest.raises(cs.ModelError, match="one stuffing"):
        cs.simulate(
            sphere, loads=cs.Loads(stuffing={"body": 1e-4}, fiberfill={"body": 1e-4})
        )


def test_cli_units(capsys):
    assert (
        main(
            [
                "simulate",
                str(EXAMPLES / "sewn.crochet"),
                "--fiberfill",
                "body=65",
                "--fiberfill",
                "head=95",
            ]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["fiberfill_m3"]["body"] == pytest.approx(65e-6)
    assert 0 < data["fill_volumes_m3"]["body"] < 65e-6
    assert data["fill_pressures_pa"]["head"] > 0
