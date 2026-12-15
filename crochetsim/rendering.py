"""Orthographic CPU renderer. Visual yarn paths never feed back into mechanics."""

from dataclasses import dataclass
from math import atan2, cos, pi, sin, sqrt

import numpy as np
from numba import njit
from PIL import Image as PILImage
from scipy.interpolate import CubicSpline

from .solve import Result


@dataclass(frozen=True)
class Camera:
    """Angles in degrees from -Y and the XY plane. span sets vertical size in metres."""

    azimuth: float = 45.0
    elevation: float = 25.0
    zoom: float = 1.0
    width: int = 640
    height: int = 520
    target: tuple | None = None
    span: float | None = None


@dataclass
class Image:
    rgb: np.ndarray
    ids: np.ndarray
    depth: np.ndarray
    metres_per_pixel: float
    eye: np.ndarray

    def save(self, path):
        PILImage.fromarray(self.rgb).save(path)


@dataclass
class Scene:
    segments: np.ndarray
    radii: np.ndarray
    owners: np.ndarray
    colors: np.ndarray
    triangles: np.ndarray
    face_ids: np.ndarray
    face_colors: np.ndarray
    mode: str
    gauge: float


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _curve(knots):
    # Give longer portions of the spline more samples.
    p = np.array(knots)
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(t, p, bc_type="natural")(
        np.linspace(0, t[-1], int(t[-1] * 6) + 1)
    )


# Coordinates in a stitch's course, growth, and normal frame. The crown and
# folded legs are visual strands, with a deliberately distinct over/under pass.
_HEAD = _curve(
    [
        (-0.57, 1.01, 0.01),
        (-0.23, 0.91, 0.17),
        (0.16, 0.91, 0.17),
        (0.48, 1.03, 0.04),
        (0.29, 1.1, -0.13),
        (-0.12, 1.09, -0.17),
        (-0.51, 1.01, -0.06),
    ]
)
_POST = _curve(
    [
        (-0.43, 0.98, -0.04),
        (-0.36, 0.74, 0.13),
        (-0.21, 0.43, 0.22),
        (0.03, 0.13, 0.19),
        (0.05, -0.06, 0.0),
        (-0.03, 0.07, -0.20),
        (-0.25, 0.49, -0.19),
        (-0.17, 0.77, -0.14),
        (0.18, 0.81, 0.02),
        (0.34, 0.67, 0.18),
        (0.23, 0.42, 0.24),
        (-0.08, 0.20, 0.25),
        (-0.16, 0.05, 0.11),
        (-0.13, -0.07, -0.05),
        (0.14, 0.23, -0.23),
        (0.29, 0.55, -0.2),
        (0.45, 0.94, -0.04),
    ]
)


def _yarn(result, colors, radius):
    mesh = result.mesh
    sts = mesh.topology.stitches
    x = result.positions
    w, h = mesh.material.width, mesh.material.height
    a, b = x[mesh.top_edges].transpose(1, 0, 2)
    top = (a + b) / 2
    base = np.empty_like(top)
    post = np.ones(len(sts), bool)
    # A decrease has a second pair of insertion legs, sharing the crown.
    extra = []
    roots = []
    for part, strips in zip(mesh.topology.parts, mesh.strips):
        for course in part.courses:
            if course.kind == "chain":
                # Transport the first row direction back to the foundation.
                chain = list(course.ids)
                row = strips[1]
                neighbor = np.column_stack(
                    [
                        np.interp(
                            np.arange(len(chain)) + 0.5, row.sample, x[row.upper, i]
                        )
                        for i in range(3)
                    ]
                )
                base[chain] = top[chain] - _unit(neighbor - top[chain]) * h
                post[chain] = False
                continue
            for sid in course.ids:
                s = sts[sid]
                if s.kind == "mr":
                    base[sid] = x[strips[0].start]
                elif s.kind == "oval":
                    length = (len(course.ids) - 6) // 2
                    j = s.index - 1
                    k = min(j - 0.5, len(course.ids) - 2.5 - j)
                    u = np.clip(k, 0, length)
                    start = strips[0].start
                    base[sid] = (
                        x[start + int(np.floor(u))] + x[start + int(np.ceil(u))]
                    ) / 2
                else:
                    base[sid] = top[s.parents[0]]
                    for parent in s.parents[1:]:
                        extra.append(sid)
                        roots.append(top[parent])
                    if s.post == "slst":
                        post[sid] = False
                    if s.loop != "both":
                        base[sid] += (
                            (0.13 if s.loop == "flo" else -0.13)
                            * _unit(np.cross(b[sid] - a[sid], top[sid] - base[sid]))
                            * w
                        )

    def strands(ids, template, root, narrow=1.0):
        dx = b[ids] - a[ids]
        dy = top[ids] - root
        dz = _unit(np.cross(dx, dy)) * min(w, h)
        basis = np.stack([dx * narrow, dy, dz], axis=1)
        points = root[:, None] + template @ basis
        seg = np.stack([points[:, :-1], points[:, 1:]], axis=2)
        return seg.reshape(-1, 2, 3), np.repeat(ids, len(template) - 1)

    ids = np.arange(len(sts))
    paths = [strands(ids, _HEAD, base), strands(ids[post], _POST, base[post])]
    for kind, turns in (("hdc", 1), ("dc", 2), ("tr", 3)):
        tall = np.array([s.id for s in sts if s.post == kind], dtype=int)
        if len(tall):
            t = np.linspace(0, 1, turns * 12 + 1)
            phase = 2 * np.pi * turns * t
            wrap = np.column_stack(
                [0.29 * np.cos(phase), 0.32 + 0.43 * t, 0.29 * np.sin(phase)]
            )
            paths.append(strands(tall, wrap, base[tall]))
    if extra:
        other = np.array(roots)
        paths.append(strands(np.array(extra), _POST, other, 0.72))
    segs = np.concatenate([p[0] for p in paths])
    owners = np.concatenate([p[1] for p in paths])
    return segs, np.full(len(owners), radius), owners, colors[owners]


def build_scene(
    result: Result, mode="yarn", *, selected=(), color=None, yarn_radius=None
):
    """Build camera-independent geometry once and reuse it across several views."""
    mesh, x = result.mesh, result.positions
    gauge = min(mesh.material.width, mesh.material.height)
    if color is None:
        color = [
            tuple(bytes.fromhex(st.color)) if st.color else (66, 157, 146)
            for st in mesh.topology.stitches
        ]
    colors = np.broadcast_to(
        np.asarray(color, float), (len(mesh.topology.stitches), 3)
    ).copy()
    if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 255)):
        raise ValueError("Expected RGB colors in [0,255]")
    picked = np.zeros(len(colors), bool)
    selected = list(selected)
    if any(
        not isinstance(i, (int, np.integer))
        or isinstance(i, (bool, np.bool_))
        or not 0 <= i < len(colors)
        for i in selected
    ):
        raise ValueError("Selection must contain valid stitch IDs")
    picked[selected] = True
    highlight = (252, 157, 47)
    colors[picked] = highlight
    faces, owners = np.empty((0, 3, 3)), np.empty(0, int)
    fc = np.empty((0, 3))
    if mode == "yarn":
        radius = 0.17 * gauge if yarn_radius is None else yarn_radius
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Expected a positive yarn radius in metres")
        segs, radii, ids, sc = _yarn(result, colors, radius)
    elif mode == "graph":
        anchors = result.anchors
        edges, ids, sc, radii = [], [], [], []

        def edge(i, j, r, c):
            edges.append((i, j))
            ids.append(i)
            sc.append(c)
            radii.append(r * gauge)

        for s in mesh.topology.stitches:
            if s.previous is not None:
                edge(s.id, s.previous, 0.046, (39, 78, 94))
            for par in s.parents:
                edge(s.id, par, 0.037, (179, 128, 80))
            edge(s.id, s.id, 0.142, colors[s.id])
        for seam in mesh.topology.seams:
            for i, j in seam.pairs:
                edge(i, j, 0.10, (232, 83, 45))
        segs = anchors[edges]
        radii, ids, sc = np.array(radii), np.array(ids), np.array(sc, float)
    elif mode in ("mesh", "strain", "bend"):
        faces, owners = x[mesh.faces], mesh.face_stitches
        fc = colors[owners]
        if mode != "mesh":
            d = result.diagnostics
            if mode == "strain":
                v = np.abs(d.strain).max(axis=1) / 0.25
            else:
                v = np.zeros(len(x))
                np.maximum.at(v, mesh.hinges[:, :2].ravel(), np.abs(d.angles).repeat(2))
                v = v[mesh.faces].max(1) / (pi / 3)
            fc = np.column_stack(
                [
                    np.interp(v, [0, 0.5, 1], p)
                    for p in ((33, 255, 198), (92, 204, 48), (126, 100, 42))
                ]
            )
            fc[picked[owners]] = (245, 109, 255)
        segs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
        ids = owners.repeat(3)
        radii = np.full(len(ids), gauge * (0.015 if mode == "mesh" else 0.006))
        sc = fc.repeat(3, axis=0) * (0.44 if mode == "mesh" else 0.7)
    else:
        raise ValueError("Unknown mode, expected yarn, mesh, graph, strain or bend")
    return Scene(segs, radii, ids, sc, faces, owners, fc, mode, gauge)


@njit(cache=True)
def _triangles(tri, ids, colors, zbuf, sids, rgb, light):
    height, width = zbuf.shape
    for i in range(len(tri)):
        a, b, c = tri[i]
        u, v = b - a, c - a
        nx = u[1] * v[2] - u[2] * v[1]
        ny = u[2] * v[0] - u[0] * v[2]
        nz = u[0] * v[1] - u[1] * v[0]
        if abs(nz) < 1e-10:
            continue
        dot = (nx * light[0] + ny * light[1] + nz * light[2]) / sqrt(
            nx * nx + ny * ny + nz * nz
        )
        lum = 0.58 + 0.48 * max(0.0, dot if nz > 0 else -dot)
        for y in range(
            max(0, int(min(a[1], b[1], c[1]))),
            min(height, int(max(a[1], b[1], c[1])) + 1),
        ):
            for x in range(
                max(0, int(min(a[0], b[0], c[0]))),
                min(width, int(max(a[0], b[0], c[0])) + 1),
            ):
                s = ((x - a[0]) * v[1] - (y - a[1]) * v[0]) / nz
                t = ((y - a[1]) * u[0] - (x - a[0]) * u[1]) / nz
                if min(s, t, 1 - s - t) < -1e-8:
                    continue
                z = a[2] + u[2] * s + v[2] * t
                if z > zbuf[y, x]:
                    zbuf[y, x], sids[y, x] = z, ids[i]
                    for k in range(3):
                        rgb[y, x, k] = lum * colors[i, k]


@njit(cache=True)
def _capsules(segs, radii, ids, colors, zbuf, sids, rgb, light, twist):
    # Orthographic ray/capsule test including rounded caps. All units in pixels.
    height, width = zbuf.shape
    arc = 0.0
    for i in range(len(segs)):
        a, b = segs[i]
        r = max(radii[i], 0.51)
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        ll = dx * dx + dy * dy
        length = sqrt(ll + dz * dz)
        if i == 0 or ids[i] != ids[i - 1]:
            arc = 0.0
        for y in range(
            max(0, int(min(a[1], b[1]) - r)), min(height, int(max(a[1], b[1]) + r) + 1)
        ):
            for x in range(
                max(0, int(min(a[0], b[0]) - r)),
                min(width, int(max(a[0], b[0]) + r) + 1),
            ):
                if zbuf[y, x] > max(a[2], b[2]) + r:
                    continue
                px, py = x - a[0], y - a[1]
                if ll > 1e-12:
                    cross = py * dx - px * dy
                    q = r * r - cross * cross / ll
                    if q <= 0:
                        continue
                    t = min(
                        1.0,
                        max(0.0, (px * dx + py * dy) / ll + dz * sqrt(q / ll) / length),
                    )
                else:
                    t = 1.0 if dz > 0.0 else 0.0
                nx, ny = px - t * dx, py - t * dy
                q = r * r - nx * nx - ny * ny
                if q <= 0:
                    continue
                nz = sqrt(q)
                z = a[2] + t * dz + nz
                if z <= zbuf[y, x]:
                    continue
                nx, ny, nz = nx / r, ny / r, nz / r
                lum = (
                    0.46
                    + 0.57 * max(0.0, nx * light[0] + ny * light[1] + nz * light[2])
                    + 0.10 * nz
                )
                if twist and ll > 1e-12:
                    angle = atan2((ny * dx - nx * dy) / sqrt(ll), nz)
                    thread = 3 * angle + 4.7 * (arc + t * length) / r
                    lum *= 1.0 + 0.052 * cos(thread) + 0.028 * cos(4 * thread)
                zbuf[y, x], sids[y, x] = z, ids[i]
                for k in range(3):
                    rgb[y, x, k] = colors[i, k] * lum
        arc += length


@njit(cache=True)
def _shade(z, rgb, scale, bg, ao):
    # Screen-space shading only. No displacements or physical contact implied.
    h, w = z.shape
    out = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            if z[y, x] == -np.inf:
                out[y, x] = bg
                continue
            occlusion = 0.0
            if ao:
                for i in range(16):
                    r = max(1.0, scale * (0.12 + 0.032 * i))
                    u, v = x + round(cos(2.4 * i) * r), y + round(sin(2.4 * i) * r)
                    if 0 <= u < w and 0 <= v < h:
                        dz = z[v, u] - z[y, x]
                        if dz > 0.0:
                            occlusion += min(1.0, dz / r) * max(
                                0.0, 1.0 - dz / (3.0 * scale)
                            )
            for k in range(3):
                out[y, x, k] = min(255.0, rgb[y, x, k] * (1.0 - 0.044 * occlusion))
    return out


def render_scene(
    scene: Scene,
    camera=Camera(),
    *,
    light=(-0.45, 0.6, 0.8),
    background=(248, 247, 242),
):
    """Render a Scene. Depth is distance along the camera axis in m, +inf on background."""
    w, h = camera.width, camera.height
    if not (
        isinstance(w, int)
        and isinstance(h, int)
        and w > 0
        and h > 0
        and np.isfinite([camera.azimuth, camera.elevation, camera.zoom]).all()
        and camera.zoom > 0
    ):
        raise ValueError("Invalid camera dimensions or orientation")
    a, e = np.deg2rad([camera.azimuth, camera.elevation])
    toward = np.array([sin(a) * cos(e), -cos(a) * cos(e), sin(e)])
    right = np.array([cos(a), sin(a), 0.0])
    rot = np.column_stack([right, -np.cross(toward, right), toward])
    segs = (scene.segments.reshape(-1, 3) @ rot).reshape(-1, 2, 3)
    lo = segs.reshape(-1, 3).min(0) - scene.radii.max()
    hi = segs.reshape(-1, 3).max(0) + scene.radii.max()
    origin = (
        (lo + hi) / 2
        if camera.target is None
        else np.asarray(camera.target, float) @ rot
    )
    span = (
        camera.span
        if camera.span is not None
        else max((hi[0] - lo[0]) * h / w, hi[1] - lo[1]) * 1.12
    )
    if (
        not np.isfinite(span)
        or span <= 0
        or origin.shape != (3,)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("Camera requires a finite target and positive span")
    scale = h * camera.zoom / span
    shift = np.array([(w - 1) / 2, (h - 1) / 2, 0.0]) - origin * scale
    segs *= scale
    segs += shift
    bg = np.asarray(background, float)
    if bg.shape != (3,) or not np.isfinite(bg).all() or np.any((bg < 0) | (bg > 255)):
        raise ValueError("Expected a background RGB triple in [0,255]")
    lamp = np.asarray(light, float)
    if lamp.shape != (3,) or not np.isfinite(lamp).all() or np.linalg.norm(lamp) == 0:
        raise ValueError("Expected a nonzero finite light direction")
    lamp = _unit(lamp) * [1, -1, 1]
    rgb, z, ids = (
        np.empty((h, w, 3)),
        np.full((h, w), -np.inf),
        np.full((h, w), -1, np.int32),
    )
    if len(scene.triangles):
        _triangles(
            (scene.triangles @ rot) * scale + shift,
            scene.face_ids,
            scene.face_colors,
            z,
            ids,
            rgb,
            lamp,
        )
    _capsules(
        segs,
        scene.radii * scale,
        scene.owners,
        scene.colors,
        z,
        ids,
        rgb,
        lamp,
        scene.mode == "yarn",
    )
    pixels = _shade(
        z,
        rgb,
        scene.gauge * scale,
        np.asarray(background, np.uint8),
        scene.mode == "yarn",
    )
    distance = hi[2] - origin[2] + span
    eye = rot @ origin + toward * distance
    return Image(pixels, ids, distance - z / scale, 1 / scale, eye)


def render(
    result: Result,
    camera=Camera(),
    mode="yarn",
    *,
    selected=(),
    color=None,
    yarn_radius=None,
    light=(-0.45, 0.6, 0.8),
    background=(248, 247, 242),
):
    """Build and render one view. Pass a single RGB triple or a color per stitch."""
    return render_scene(
        build_scene(
            result, mode, selected=selected, color=color, yarn_radius=yarn_radius
        ),
        camera,
        light=light,
        background=background,
    )
