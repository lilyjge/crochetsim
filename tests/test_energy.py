"""Element-level mechanics, independent of pattern growth and optimization."""

import numpy as np
import pytest

from crochetsim.energy import evaluate
from crochetsim.intersections import intersections
from crochetsim.mesh import Material

M = Material()
EMPTY = np.empty((0, 4), dtype=np.int64)


def _shell(x, faces, basis, *, hinges=EMPTY, seams=EMPTY, pressure=0.0, forces=None):
    return evaluate(
        x,
        np.asarray(faces, np.int64),
        basis,
        hinges,
        np.full(len(hinges), 1.3),
        seams,
        M.seam_stiffness,
        np.full(len(faces), pressure, float),
        np.zeros_like(x) if forces is None else forces,
        M,
    )


def _check_gradient(fn, x):
    before = x.copy()
    _, analytic, _, _ = fn(x)
    np.testing.assert_array_equal(x, before)
    numerical = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = 1.0e-8
        numerical[index] = (fn(x + step)[0].sum() - fn(x - step)[0].sum()) / 2e-8
    np.testing.assert_allclose(analytic, numerical, rtol=2e-7, atol=2e-9)


def test_affine_stretch_and_reaction():
    w, h, ratio = 0.006, 0.004, 1.12
    x = np.array([[0, 0, 0], [ratio * w, 0, 0], [0, h, 0]])
    basis = np.diag([1 / w, 1 / h])[None, :, :]
    energy, g, strain, _ = _shell(x, [[0, 1, 2]], basis)
    epsilon = 0.5 * (ratio**2 - 1)
    np.testing.assert_allclose(strain, [[epsilon, 0, 0]], atol=1e-15)
    assert energy[0] == pytest.approx(0.25 * w * h * M.course_stiffness * epsilon**2)
    np.testing.assert_array_equal(energy[1:], 0)
    assert g[1, 0] == pytest.approx(0.5 * h * M.course_stiffness * epsilon * ratio)
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-14)


@pytest.mark.parametrize("fold", [-0.6, 0.0, 0.6, 2.75])
def test_bending_sign_and_gradient(fold):
    w = 0.005
    x = w * np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -np.cos(fold), -np.sin(fold)]]
    )
    basis = np.array([np.eye(2), -np.eye(2)]) / w

    def potential(y):
        return _shell(y, [[0, 1, 2], [1, 0, 3]], basis, hinges=np.array([[0, 1, 2, 3]]))

    energy, grad, _, angles = potential(x)
    assert angles[0] == pytest.approx(fold)
    assert energy[2] == pytest.approx(0.5 * M.bending * 1.3 * fold**2)
    assert energy[:2].sum() < 1e-25
    np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(x, grad).sum(axis=0), 0, atol=1e-14)
    _check_gradient(potential, x)


def test_all_channels_oblique_basis_and_external_work():
    x = 0.005 * np.array(
        [[0.1, 0.32, -0.6], [1.12, 0.6, 0.11], [0.3, 1.0, -0.42], [-0.2, -0.7, 1.01]]
    )
    forces = np.arange(12).reshape(4, 3) * 0.001
    basis = np.repeat(np.array([[[180.0, 30.0], [-22.0, 135.0]]]), 4, axis=0)
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]

    def potential(y):
        return _shell(
            y,
            faces,
            basis,
            hinges=np.array([[0, 1, 3, 2]]),
            pressure=170.0,
            forces=forces,
            seams=np.array([[0, 3, 1, 2]]),
        )

    energy, g, _, _ = potential(x)
    assert np.all(energy != 0)
    delta = (x[0] + x[3] - x[1] - x[2]) / 2
    assert energy[3] == pytest.approx(0.5 * M.seam_stiffness * (delta @ delta))
    assert energy[5] == pytest.approx(-(x * forces).sum())
    np.testing.assert_allclose(g.sum(axis=0), -forces.sum(axis=0), atol=1e-14)
    _check_gradient(potential, x)


def test_positive_pressure_favors_expansion():
    h = 0.005
    x = h * np.vstack([np.zeros(3), np.eye(3)])
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    basis = np.repeat(np.eye(2)[None, :, :] / h, 4, axis=0)
    energy, g, _, _ = _shell(x, faces, basis, pressure=300.0)
    empty = _shell(x, faces, basis)[1]
    assert energy[4] == pytest.approx(-300.0 * h**3 / 6)
    assert (g - empty)[1, 0] == pytest.approx(-300.0 * h**2 / 6)
    moved = _shell(x + [0.1, -0.2, 0.3], faces, basis, pressure=300.0)
    assert moved[0][4] == pytest.approx(energy[4])
    np.testing.assert_allclose(moved[1], g, atol=1e-13)


def test_compression_guard_finite_and_differentiable():
    w = 0.005
    basis = np.eye(2)[None, :, :] / w

    def potential(x):
        return _shell(x, [[0, 1, 2]], basis)

    x = np.array([[0, 0, 0], [w, 0, 0], [0, 0.11 * w, 0]])
    _check_gradient(potential, x)
    compressed = potential(x)[0][0]
    x[2] = 0
    energy, g, _, _ = potential(x)
    assert np.isfinite(g).all() and np.isfinite(energy).all()
    assert energy[0] > compressed


@pytest.mark.parametrize(
    "extra, face, hit",
    [
        ([[1, 1, 0]], [2, 1, 3], False),  # shared edge
        ([[0.3, 0.1, 0]], [2, 1, 3], True),  # fold-back
        ([[-1, 0, 0], [0, -1, 0]], [0, 3, 4], False),  # just the vertex
        ([[0.3, 0.2, -1], [0.3, 0.2, 1]], [0, 3, 4], True),
        ([[0.2, 0.2, 0], [0.6, 0.2, 0], [0.2, 0.6, 0]], [3, 4, 5], True),
        ([[0.9, 0.9, 0], [1.1, 0.1, 0], [0.1, 1.1, 0]], [3, 4, 5], False),
        ([[0.2, 0.2, -1], [0.2, 0.2, 1], [2, 2, 0.1]], [3, 4, 5], True),
        ([[0.1, 0.1, 0.01], [0.9, 0.1, 0.01], [0.3, 0.5, 0.01]], [3, 4, 5], False),
        ([[0.4, 0.6, 0], [0.5, 0.6, 0], [0.6, 0.6, 0.1]], [3, 4, 5], True),
        ([], [1, 0, 2], True),
    ],
)
def test_intersection_and_topological_adjacency(extra, face, hit):
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], *extra], dtype=float)
    faces = np.array([[0, 1, 2], face])
    expected = np.array([[0, 1]]) if hit else np.empty((0, 2), dtype=int)
    np.testing.assert_array_equal(intersections(x, faces), expected)
    # Rotation, small dimensions, translation and reversed input order.
    rotation, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    np.testing.assert_array_equal(
        intersections(x @ rotation * 0.003 + 2, faces[::-1]), expected
    )
