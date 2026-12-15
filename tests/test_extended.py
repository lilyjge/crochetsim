"""Small construction, mechanics and rendering checks for mixed stitches."""

from pathlib import Path

import numpy as np
import pytest

import crochetsim as cs
from crochetsim.solve import _penalties


def test_mixed_stitches():
    t = cs.compile(
        "part p joined\nmr 6dc @ff0000\nround (hdc_inc3 dc_dec)*2 blo = 8\nround 8slst"
    )
    assert t.stitches[0].post == "dc"
    assert t.stitches[0].color == "ff0000"
    assert [s.parents for s in t.stitches[6:10]] == [(0,), (0,), (0,), (1, 2)]
    assert t.stitches[9].loop == "blo"
    assert t.stitches[9].post == "dc"
    assert t.stitches[-1].post == "slst"
    mesh = cs.make_mesh(t)
    assert np.count_nonzero(mesh.rest_angles) == 6
    assert np.all(mesh.areas > 0)


@pytest.mark.parametrize(
    "bad",
    [
        "mr 6 blo",
        "mr 6\nround 6sc flo blo",
        "mr 6\nround 6dc @12",
        "mr 6\nround inc1 5sc",
        "mr 6\nround 2dc_dec3 = 4",
        "mr 6\nround 6slst_inc",
        "mr 6\nfold 2sc",
        "mr 6\nfold 3sc\ncinch",
        "mr 6\nfold 3sc\nround 3sc",
        "mr 6\nfold inc dec sc",
        "oval 6",
        "oval 9",
        "mr 6\ntie p[1,1] to p[1,1]",
        "mr 6\nround inc999999999 5sc",
    ],
)
def test_invalid_extensions(bad):
    assert not cs.validate("part p spiral\n" + bad).ok


def test_tall_swatch_and_palette():
    t = cs.compile("part a flat\nchain 5\nrow 5dc @e04142\nrow 5tr\nrow 5slst")
    r = cs.simulate(t)
    assert r.diagnostics.converged
    assert np.ptp(r.positions[:, 1]) == pytest.approx(0.005 * 5.4, rel=0.001)
    scene = cs.build_scene(r)
    assert np.all(scene.colors[scene.owners == 5] == [224, 65, 66])
    assert np.all(cs.build_scene(r, color=(1, 2, 3)).colors == [1, 2, 3])


def test_wide_shaping_and_fold():
    t = cs.compile("part p spiral\noval 10\nround 10sc\nfold 5sc")
    assert t.stitches[-1].parents == (14, 15)
    r = cs.simulate(t)
    assert len(r.mesh.seam_edges) == 5
    assert np.isfinite(cs.build_scene(r).segments).all()
    flat = cs.compile("part p flat\nchain 3\nrow 3inc4\nrow 3dec4")
    assert len(flat.stitches[-1].parents) == 4
    assert np.all(cs.make_mesh(flat).areas > 0)


def test_loop_bend_reverses():
    def bend(loop):
        t = cs.compile("part f flat\nchain 5\nrow 5sc\nrow 5sc " + loop)
        r = cs.simulate(t)
        assert r.diagnostics.converged
        return r.diagnostics.angles[r.mesh.rest_angles != 0]

    np.testing.assert_allclose(bend("flo"), -bend("blo"), atol=0.002)
    assert np.mean(abs(bend("blo"))) > 0.7


def test_fill_and_contact():
    top = cs.compile(
        (Path(__file__).resolve().parents[1] / "examples/sphere.crochet").read_text()
    )
    rest = cs.simulate(top)
    loads = cs.Loads(stuffing={"body": rest.volumes["body"] * 1.1})
    filled = cs.simulate(rest.mesh, initial=rest, loads=loads)
    assert filled.volumes["body"] > rest.volumes["body"]
    assert filled.diagnostics.energies["stuffing"] > 0
    for bad in [cs.Loads(stuffing={"missing": 1}), cs.Loads(contact_distance=-1)]:
        with pytest.raises(cs.ModelError):
            cs.simulate(top, loads=bad)
    sheet = cs.make_mesh(
        cs.compile("part x flat\nchain 2\nrow 2sc\ntie x[1,1] to x[2,1]")
    )
    x = cs.simulate(sheet.topology).positions.copy()
    x[-1] = x[0] + [0, 0, 0.0004]
    grad = np.zeros_like(x)
    contact = cs.Loads(contact_distance=0.001)

    def energy(y):
        return _penalties(sheet, y, np.zeros_like(y), contact, 1)[1]

    assert _penalties(sheet, x, grad, contact, 1)[1] > 0
    step = np.zeros_like(x)
    step[-1, 2] = 1e-9
    assert grad[-1, 2] == pytest.approx((energy(x + step) - energy(x - step)) / 2e-9)
    np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-10)


def test_joined_turn_and_fold_parents():
    t = cs.compile("part a joined\nmr 4\nround inc dec sc turn\nround 4sc\nfold 2sc")
    assert [c.direction for c in t.parts[0].courses] == [1, -1, -1, -1]
    assert t.stitches[4].parents == (3,)
    assert t.stitches[6].parents == (2, 1)
    assert t.stitches[-1].parents == (9, 10)
    mesh = cs.make_mesh(t)
    assert set(mesh.strips[0][-1].lower) == set(mesh.top_edges[[8, 9]].flat)
    assert not cs.validate("part a spiral\nmr 6\nround 6sc turn").ok


def test_tied_wall_initialization():
    from crochetsim.assembly import align

    base = "part base joined\nmr 6\npart strip flat\nchain 3\n" + "row 3sc\n" * 6
    ties = "tie strip[1,1..3] to strip[7,1..3]\n"
    links = "".join(
        f"sew strip[{j + 1},{1 if j % 2 else 3}] to base[1,{j}]\n" for j in range(1, 7)
    )
    mesh = cs.make_mesh(cs.compile(base + ties + links))
    x = np.zeros((mesh.n_vertices, 3))
    theta = np.arange(6) * np.pi / 3
    x[mesh.strips[0][0].upper[:-1], :2] = 0.005 * np.column_stack(
        [np.cos(theta), np.sin(theta)]
    )
    y, _ = align(mesh, x)
    np.testing.assert_allclose(y[mesh.strips[1][0].upper], y[mesh.strips[1][-1].upper])
    assert np.ptp(y[:, 2]) >= 0.0149


def test_joined_dc_disk_stays_near_planar():
    t = cs.compile(
        "part disk joined\nmr 12dc\nround 12dc_inc\nround (dc dc_inc)*12\nround (2dc dc_inc)*12\nround (3dc dc_inc)*12"
    )
    r = cs.simulate(t)
    assert r.diagnostics.converged
    assert not r.diagnostics.intersections.size
    axes = np.linalg.svd(r.positions - r.positions.mean(axis=0), compute_uv=False)
    assert axes[-1] / axes[0] < 0.15
