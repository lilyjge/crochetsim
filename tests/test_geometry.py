"""Geometric behavior, not a claim of agreement with physical crochet."""

from pathlib import Path

import numpy as np
import pytest

import crochetsim as cs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def pattern(name):
    return (EXAMPLES / f"{name}.crochet").read_text()


def solve(name, phase=0, seed=0):
    r = cs.simulate(
        cs.make_mesh(cs.compile(pattern(name)), diagonal_phase=phase), seed=seed
    )
    assert r.diagnostics.converged, r.diagnostics.message
    assert r.diagnostics.area_ratio.min() > 0.25
    if name != "assembly":
        assert not r.diagnostics.intersections.size
    return r


def spread(r):
    x = r.positions
    return np.linalg.svd(x - x.mean(0), compute_uv=False) / np.sqrt(len(x))


def courses(r):
    anchors = r.anchors
    return [anchors[list(c.ids)] for c in r.topology.parts[0].courses]


@pytest.mark.parametrize("phase,seed", [(0, 0), (0, 42), (1, 0)])
def test_disk_and_excess_growth(phase, seed):
    disk = solve("circle", phase, seed)
    ruffle = solve("ruffle", phase, seed)
    w = disk.mesh.material.width
    assert spread(disk)[2] < 0.1 * w
    assert spread(ruffle)[2] > w
    radii = [np.linalg.norm(x - x.mean(0), axis=1).mean() for x in courses(disk)]
    assert np.allclose(np.diff(radii), w, rtol=0.15)


@pytest.mark.parametrize("phase,seed", [(0, 0), (0, 42), (1, 0)])
def test_round_closed_shell(phase, seed):
    r = solve("sphere", phase, seed)
    v = spread(r)
    assert v[2] / v[0] > 0.84
    assert 6e-5 < r.volumes["body"] < 9e-5
    m = r.mesh
    assert m.n_vertices - len(m.hinges) + len(m.faces) == 2
    assert len(m.hinges) * 2 == len(m.faces) * 3
    assert m.auxiliary.sum() == 14
    assert (m.hinge_faces[:, 0] > m.hinge_faces[:, 1]).all()
    # Large rigid translations must not perturb volume diagnostics.
    assert m.volumes(r.positions + 1e4)["body"] == pytest.approx(
        r.volumes["body"], rel=1e-8
    )


def test_bowl_flare_vs_straight_walls():
    def measure(r):
        c = courses(r)
        rise = np.linalg.norm(c[-1].mean(0) - c[0].mean(0))
        return rise, np.array([np.linalg.norm(t - t.mean(0), axis=1).mean() for t in c])

    depth, b = measure(solve("bowl"))
    length, t = measure(solve("cylinder"))
    assert 0.015 < depth < 0.035 and length > 2 * depth
    assert b[-1] > 1.5 * b[3] and np.all(np.diff(b) > 0)
    assert np.ptp(t[5:]) < 0.001


def test_asymmetric_local_shaping_moves_with_increases():
    src = pattern("asymmetric")
    r = solve("asymmetric")
    other = cs.simulate(
        cs.compile(src.replace("2sc (", "14sc (").replace(")*4 14sc", ")*4 2sc"))
    )
    assert other.diagnostics.converged and not other.diagnostics.intersections.size

    def shift(result):
        rows = courses(result)
        before = rows[4]
        direction = before[6] - before.mean(0)
        return np.dot(rows[7].mean(0) - before.mean(0), direction) / np.linalg.norm(
            direction
        )

    assert shift(r) > 0.004 and shift(other) < -0.004


def test_two_sewn_attachments():
    r = solve("assembly")
    d = r.diagnostics
    assert len(d.seam_gaps) == 8 and max(d.seam_gaps) < 0.0003
    assert np.linalg.norm(d.seam_forces) > 0
    assert r.volumes.keys() == {"body"}
    # Any touching must be localized to the two sewn boundaries.
    for a, b in r.mesh.face_stitches[d.intersections]:
        s, t = r.topology.stitches[a], r.topology.stitches[b]
        assert s.part == "body" and s.course in (3, 4)
        assert t.part in ("left", "right") and t.course == 7


@pytest.mark.parametrize("n", [0, 1, 4, 10])
def test_spiral_starter_does_not_collapse(n):
    r = cs.simulate(cs.compile("part p spiral\nmr 6\n" + "round 6sc\n" * n + "cinch"))
    assert r.diagnostics.converged and r.volumes["p"] > 0
    assert r.diagnostics.area_ratio.min() > 0.5 and not r.diagnostics.intersections.size


@pytest.mark.parametrize("mode", ["spiral", "joined"])
def test_working_side_and_active_edges(mode):
    m = cs.make_mesh(cs.compile(f"part p {mode}\nmr 6\nround 6inc\nround 6dec"))
    for a, b in zip(m.strips[0], m.strips[0][1:]):
        assert (a.upper[0] == a.upper[-1]) == (mode == "joined")
        assert (b.upper[0] == a.upper[-1]) == (mode == "spiral")
    assert 3 * len(m.faces) - 2 * len(m.hinges) == 6 + (mode == "spiral")
    assert m.n_vertices - 2 * len(m.faces) + len(m.hinges) == 1


@pytest.mark.parametrize(
    "source",
    ["part p flat\nchain 4", "part p spiral\nmr 2", "part p joined\nmr 4\nround 2dec"],
)
def test_valid_source_unsupported_shell(source):
    assert cs.validate(source).ok
    with pytest.raises(cs.ModelError):
        cs.make_mesh(cs.compile(source))


@pytest.mark.parametrize("strain", [0.01, 0.1])
def test_planar_compression_can_buckle(strain):
    r = cs.simulate(cs.compile("part s flat\nchain 12\n" + "row 12sc\n" * 4))
    x = r.positions[:, 0]
    lo, hi = np.flatnonzero(x == min(x)), np.flatnonzero(x == max(x))
    load = cs.Loads(
        pins=tuple(lo), displacements={i: (-strain * np.ptp(x), 0.0, 0.0) for i in hi}
    )
    q = cs.simulate(r.mesh, loads=load, initial=r)
    assert q.diagnostics.converged and np.ptp(q.positions[:, 2]) > 0.002
    assert -0.01 < q.diagnostics.reactions[hi, 0].sum() < 0
    with pytest.raises(cs.ModelError):
        cs.simulate(r.mesh, loads=cs.Loads(pins=(True,)))
