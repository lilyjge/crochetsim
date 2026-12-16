"""Rigid assembly on compiled shell meshes with known independent coordinates."""

import numpy as np
import pytest

from crochetsim.assembly import align
from crochetsim.energy import evaluate
from crochetsim.language import compile
from crochetsim.mesh import make_mesh
from crochetsim.solve import Loads, simulate

# A clockwise rim gives the initial fan an outward +Z normal.
BASE = np.array([[0, 0, 0], [-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0]], float)
CAP = BASE.copy()
CAP[0, 2] = 1
TURN = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
PARTS = "part base joined\nmr 4\npart cap joined\nmr 4\n"
FULL = "sew cap[1,1..4] to base[1,1..4]"
FLAP = """part panel flat
chain 4
row 4 sc
row 4 sc
part flap flat
chain 4
row 4 sc
sew flap[1,1..4] to panel[2,4..1]
"""


def _pair(seams=FULL):
    mesh = make_mesh(compile(PARTS + seams))
    return mesh, np.vstack([BASE, CAP @ TURN.T + [5, -7, 1]])


def _assert_sewn(mesh, xyz):
    anchors = mesh.anchors(xyz)
    for seam in mesh.topology.seams:
        child, parent = np.array(seam.pairs).T
        np.testing.assert_allclose(anchors[child], anchors[parent], atol=1e-12)


def test_multiple_seams_fit_as_one_proper_rigid_pose():
    mesh, x = _pair("sew cap[1,1..2] to base[1,1..2]\nsew cap[1,3..4] to base[1,3..4]")
    original = x.copy()
    aligned, warnings = align(mesh, x)
    assert not warnings
    np.testing.assert_array_equal(original, x)
    np.testing.assert_allclose(aligned, np.vstack([BASE, CAP]), atol=1e-12)
    _assert_sewn(mesh, aligned)


def test_reversing_an_ordered_rim_rotates_without_reflecting_and_warns():
    mesh, x = _pair("sew cap[1,1..4] to base[1,4..1]")
    aligned, warnings = align(mesh, x)
    _assert_sewn(mesh, aligned)
    assert any("inward" in warning for warning in warnings)
    assert aligned[5, 2] == pytest.approx(-1)


@pytest.mark.parametrize("span, mode", [("1", "point"), ("1..2", "straight")])
def test_underconstrained_ties_put_unsewn_strip_outside(span, mode):
    mesh, x = _pair(f"sew cap[1,{span}] to base[1,{span}]")
    aligned, warnings = align(mesh, x)
    _assert_sewn(mesh, aligned)
    assert any(mode in w and "underconstrained" in w for w in warnings)
    assert aligned[5:, 2].mean() > 0
    np.testing.assert_array_equal(aligned, align(mesh, x)[0])


def test_parent_first_even_when_parts_and_seams_are_in_reverse_order():
    source = (
        "part tip joined\nmr 4\n" + PARTS + "sew tip[1,1..4] to cap[1,1..4]\n" + FULL
    )
    mesh = make_mesh(compile(source))
    pose = np.eye(4)
    pose[:3, :3] = TURN
    pose[:3, 3] = [10, -12, 8]
    x = np.vstack([CAP + 7, BASE, CAP - 4])
    aligned, warnings = align(mesh, x, {"base": pose})
    _assert_sewn(mesh, aligned)
    assert not warnings
    expected = np.vstack([CAP, BASE, CAP]) @ TURN.T + pose[:3, 3]
    np.testing.assert_allclose(aligned, expected, atol=1e-12)


def test_child_pose_overrides_automatic_fit_without_changing_seam_pairs():
    mesh, x = _pair()
    pose = np.eye(4)
    pose[:3, 3] = [1, -4, 3]
    aligned, _ = align(mesh, x, {"cap": pose})
    np.testing.assert_array_equal(aligned[:5], x[:5])
    np.testing.assert_array_equal(aligned[5:], x[5:] + pose[:3, 3])
    assert len(mesh.seam_edges) == 4


def test_cyclic_dependencies_are_deterministic():
    mesh, x = _pair("sew base[1,1..2] to cap[1,1..2]\nsew cap[1,3..4] to base[1,3..4]")
    aligned, warnings = align(mesh, x)
    assert any("cyclic" in w for w in warnings)
    np.testing.assert_array_equal(aligned, align(mesh, x)[0])
    assert len(mesh.seam_edges) == 4


def test_straight_seam_to_interior_row_transmits_a_balanced_pull():
    mesh = make_mesh(compile(FLAP))
    # The second panel row is worked in reverse, hence the descending span.
    w = mesh.material.width
    panel = np.array([(i, j, 0.0) for j in range(3) for i in range(5)]) * w
    x = np.vstack([panel, panel[:10] + [5 * w, 0, -2 * w]])
    aligned, warnings = align(mesh, x)
    _assert_sewn(mesh, aligned)
    assert any("straight" in w for w in warnings)
    np.testing.assert_allclose(aligned[-5:, 2], w)
    np.testing.assert_array_equal(aligned[:15], panel)

    # Pull the whole flap one millimetre. Internal panel forces sum to zero.
    flap = mesh.vertex_parts == 1
    delta = np.array([0.0, 0.0, 0.001])
    aligned[flap] += delta
    k = mesh.material.seam_stiffness
    energy, gradient, _, _ = evaluate(
        aligned,
        mesh.faces,
        mesh.basis,
        mesh.hinges,
        mesh.weights,
        mesh.seam_edges,
        k,
        np.zeros(len(mesh.faces)),
        np.zeros_like(aligned),
        mesh.material,
    )
    assert energy[3] == pytest.approx(4 * 0.5 * k * np.dot(delta, delta))
    np.testing.assert_allclose(gradient[flap].sum(axis=0), 4 * k * delta, atol=1e-12)
    np.testing.assert_allclose(gradient[~flap].sum(axis=0), -4 * k * delta, atol=1e-12)


def test_joint_solve_transmits_load_across_a_compliant_seam():
    mesh = make_mesh(compile(FLAP))
    panel = np.flatnonzero(mesh.vertex_parts == 0)
    grip = mesh.strips[1][-1].upper
    loads = Loads(
        pins=tuple(panel),
        displacements={i: (0, 0, 0.0003) for i in grip},
    )
    d = simulate(mesh, loads=loads).diagnostics
    assert d.converged
    assert np.all((0 < d.seam_gaps) & (d.seam_gaps < 0.0003))
    assert d.reactions[grip, 2].sum() > 0
    np.testing.assert_allclose(d.reactions.sum(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(
        d.reactions[panel].sum(axis=0), d.seam_forces.sum(axis=0), atol=1e-10
    )


def test_incompatible_seam_scale_is_reported_without_stretching_the_part():
    mesh, x = _pair()
    x[5:] *= 3
    aligned, warnings = align(mesh, x)
    assert any("gaps" in w for w in warnings)
    assert np.linalg.norm(aligned[6] - aligned[7]) == pytest.approx(6)


@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(3),
        np.diag([1, 2, 1, 1]),
        np.diag([-1, 1, 1, 1]),
        np.diag([1, 1, 1, 2]),
        np.diag([1, np.nan, 1, 1]),
        np.eye(4, dtype=complex),
    ],
)
def test_reject_invalid_poses(matrix):
    mesh, x = _pair()
    with pytest.raises(ValueError, match="pose"):
        align(mesh, x, {"cap": matrix})


def test_bad_inputs_are_identified_before_automatic_placement():
    mesh, x = _pair()
    with pytest.raises(ValueError, match="unknown part"):
        align(mesh, x, {"typo": np.eye(4)})
    with pytest.raises(TypeError, match="poses"):
        align(mesh, x, np.eye(4))
    with pytest.raises(ValueError, match="positions"):
        align(mesh, x[:-1])


def test_tacked_groups_move_as_units():
    source = "".join(
        f"part {name} joined\nmr 6\nround 6sc\nround 6sc\n"
        for name in ("a", "b", "c", "d")
    )
    source += "sew b[3,1..6] to a[3,6..1]\nsew d[3,1..6] to c[3,6..1]\n"
    top = compile(source + "sew b[1,1] to d[1,1]")
    result = simulate(top)
    d = result.diagnostics
    assert d.converged
    assert d.seam_gaps[-1] < 1e-12
    assert any("Point tack" in w for w in d.warnings)
    pivot = result.anchors[top.seams[-1].pairs[0][0]]
    left = result.positions[result.mesh.vertex_parts < 2].mean(axis=0) - pivot
    right = result.positions[result.mesh.vertex_parts >= 2].mean(axis=0) - pivot
    assert np.dot(left, right) < 0
    np.testing.assert_allclose(np.cross(left, right), 0, atol=1e-12)
    # A second link closes the cycle, so no spring may be eliminated.
    loop = make_mesh(compile(source + "sew b[1,1] to d[1,1]\nsew a[1,2] to c[1,2]"))
    groups = []
    align(loop, result.positions, point_groups=groups)
    assert not groups


def test_doubled_rim_seed_does_not_change_final_constraints():
    from crochetsim.assembly import closure_edges

    src = "part a joined\nmr 6\npart b joined\nmr 6\nround 6sc\n"
    src += "sew b[2,1..3] to a[1,1..3]\nsew b[2,6..4] to a[1,1..3]"
    mesh = make_mesh(compile(src))
    before = mesh.seam_edges.copy()
    assert closure_edges(mesh).shape == (3, 4)
    np.testing.assert_array_equal(simulate(mesh).mesh.seam_edges, before)
