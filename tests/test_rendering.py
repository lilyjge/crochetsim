"""Offscreen buffers, deterministic selection and source correspondence."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import crochetsim as cs


@pytest.fixture(scope="module")
def body():
    return cs.simulate(
        cs.compile((Path(__file__).parents[1] / "examples/sphere.crochet").read_text())
    )


@pytest.mark.parametrize("mode", ["yarn", "mesh", "graph", "strain", "bend"])
def test_two_views_with_reusable_geometry(body, mode):
    cam = cs.Camera(width=240, height=184)
    scene = cs.build_scene(body, mode)
    image = cs.render_scene(scene, cam)
    again = cs.render(body, camera=cam, mode=mode)
    assert image.rgb.shape == (184, 240, 3) and image.rgb.dtype == np.uint8
    assert image.ids.shape == image.depth.shape == (184, 240)
    assert np.array_equal(image.rgb, again.rgb)
    assert np.array_equal(image.ids, again.ids)
    assert np.array_equal(image.depth, again.depth)
    visible = image.ids >= 0
    assert np.array_equal(visible, np.isfinite(image.depth))
    assert np.all(image.depth[visible] > 0)
    assert 0.15 < visible.mean() < 0.95
    assert np.all(image.ids[visible] < len(body.topology.stitches))
    assert all(
        body.topology.stitches[sid].line > 0 for sid in np.unique(image.ids[visible])
    )
    other = cs.render_scene(scene, replace(cam, azimuth=cam.azimuth + 180))
    assert not np.array_equal(other.ids, image.ids)


def test_selection_changes_albedo_only(body):
    c = cs.Camera(width=200, height=180, span=0.065)
    frame = cs.render(body, c, background=(20, 35, 45))
    sid = np.bincount(frame.ids[frame.ids >= 0]).argmax()
    highlighted = cs.render(body, c, selected=[sid], background=(20, 35, 45))
    assert np.all(frame.rgb[frame.ids < 0] == [20, 35, 45])
    assert np.array_equal(frame.depth, highlighted.depth)
    assert np.array_equal(frame.ids, highlighted.ids)
    changed = np.any(frame.rgb != highlighted.rgb, axis=-1)
    assert np.array_equal(changed, frame.ids == sid)
    assert frame.metres_per_pixel == pytest.approx(0.065 / 180)


def test_yarn_follows_rigid_motion_including_foundation():
    r = cs.simulate(cs.compile("part p flat\nchain 5\nrow 5sc"))
    a = cs.build_scene(r)
    rot = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    b = cs.build_scene(replace(r, positions=r.positions @ rot + 1))
    np.testing.assert_allclose(a.segments @ rot + 1, b.segments, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "solid"},
        {"selected": [-1]},
        {"light": (0, 0, 0)},
        {"background": (0,)},
        {"yarn_radius": 0},
        {"camera": cs.Camera(zoom=-1)},
    ],
)
def test_invalid_settings(body, kwargs):
    with pytest.raises(ValueError):
        cs.render(body, **kwargs)
