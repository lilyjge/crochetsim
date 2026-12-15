"""Stitch operations to a conforming, intrinsically specified triangle shell."""

import itertools
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from .language import Topology, arity


class ModelError(ValueError):
    """An executable pattern, material or experiment is outside the shell model."""


@dataclass(frozen=True)
class Material:
    """Uncalibrated example values in m, N/m, N m, and kg/m²."""

    width: float = 0.005
    height: float = 0.005
    course_stiffness: float = 80.0
    wale_stiffness: float = 45.0
    shear_stiffness: float = 16.0
    bending: float = 0.000055
    density: float = 0.35
    seam_stiffness: float = 120.0

    bulk_modulus: float = 500.0
    contact_stiffness: float = 80.0
    hdc_ratio: float = 1.5
    dc_ratio: float = 2.0
    tr_ratio: float = 3.0
    slst_ratio: float = 0.4

    def rise(self, stitch):
        return self.height * (
            1.0 if stitch.post == "sc" else getattr(self, stitch.post + "_ratio")
        )

    def __post_init__(self):
        for k, v in vars(self).items():
            if (
                not np.isfinite(v)
                or v < 0
                or (v == 0 and k not in ("density", "bending"))
            ):
                raise ModelError(f"Invalid material parameter {k}={v!r}")


@dataclass
class Strip:
    kind: str
    lower: NDArray
    upper: NDArray
    sample: NDArray  # positions on input polyline for each output vertex
    start: int  # first new vertex
    stop: int  # one past last new vertex
    face_start: int
    face_stop: int
    rise: float
    oval_xy: NDArray | None = None


@dataclass
class Mesh:
    topology: Topology
    material: Material
    faces: NDArray
    basis: NDArray
    areas: NDArray
    hinges: NDArray
    hinge_faces: NDArray
    weights: NDArray
    top_edges: NDArray
    face_stitches: NDArray
    auxiliary: NDArray
    face_parts: NDArray
    vertex_parts: NDArray
    strips: tuple[tuple[Strip, ...], ...]
    seam_edges: NDArray
    rest_angles: NDArray

    @property
    def n_vertices(self):
        return len(self.vertex_parts)

    @cached_property
    def neighbor_keys(self):
        a, b = self.faces, np.roll(self.faces, 1, axis=1)
        return np.unique(np.minimum(a, b) * self.n_vertices + np.maximum(a, b))

    def anchors(self, x):
        return x[self.top_edges].mean(axis=1)

    def volumes(self, x):
        """Signed volume in m³ for individually cinched parts only."""
        refs = x[[s[0].start for s in self.strips]]
        a, b, c = (x[self.faces] - refs[self.face_parts, None, :]).transpose(1, 0, 2)
        v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        return {
            p.name: float(v[self.face_parts == i].sum())
            for i, p in enumerate(self.topology.parts)
            if p.cinched
        }


def make_mesh(topology: Topology, material: Material = Material(), *, diagonal_phase=0):
    """Build connectivity and local reference charts, independent of any 3D seed."""
    w, h = material.width, material.height
    bends = {}
    folds = []
    faces, charts, owners, aux, strips = [], [], [], [], []
    vertex_parts, face_parts = [], []
    edges = np.empty((len(topology.stitches), 2), np.int64)

    def vertices(n):
        start = len(vertex_parts)
        vertex_parts.extend([pi] * n)
        return list(range(start, start + n))

    def tri(a, b, c, A, B, C, sid, proxy=False):
        if a == b or b == c or c == a:
            raise ModelError(f"{part.name}: tile collapses on this short frontier")
        faces.append((a, b, c))
        charts.append((A, B, C))
        owners.append(sid)
        face_parts.append(pi)
        aux.append(proxy)

    # Symmetric charts for the two fan caps. The extra spiral ear is w,w,h.
    def fan(a, b, pole, sid, closing=False):
        h = material.height if closing else material.rise(topology.stitches[sid])
        if h <= w / 2:
            raise ModelError("Ring sectors require height > width/2")
        B = (w, 0.0)
        C = (w / 2, np.sqrt(h * h - w * w / 4))
        if not closing:
            a, b = b, a
        tri(a, b, pole, (0.0, 0.0), B, C, sid, True)

    def ear(a, b, c, sid):
        if h >= 2 * w:
            raise ModelError("Spiral transition requires height < 2 × width")
        # (a,b) and (b,c) are w, (c,a) is h.
        tri(
            a,
            b,
            c,
            (0.0, 0.0),
            (w, 0.0),
            (h * h / (2 * w), h * np.sqrt(1 - (h / (2 * w)) ** 2)),
            sid,
            True,
        )

    for pi, part in enumerate(topology.parts):
        if part.mode == "flat" and len(part.courses) < 2:
            raise ModelError(f"{part.name}: an isolated chain has no surface")
        piece = []
        spiral = part.mode == "spiral"
        joined = part.mode == "joined"
        lower = []
        for course in part.courses:
            oval_xy = None
            folding = course.kind == "fold"
            rise = sum(material.rise(topology.stitches[k]) for k in course.ids) / len(
                course.ids
            )
            if all(topology.stitches[k].post == "sc" for k in course.ids):
                rise = h
            if folding:
                half = len(course.ids)
                prev = part.courses[-2].ids
                folds.extend(zip(prev[:half], reversed(prev[half:])))
                lower = (
                    lower[: half + 1] if course.direction > 0 else lower[-half - 1 :]
                )
            start, f0 = len(vertex_parts), len(faces)
            ids = list(course.ids)
            reverse = course.direction < 0
            if reverse:
                ids.reverse()
            count = len(ids)
            samples = []
            if course.kind == "chain":
                upper = vertices(count + 1)
            elif course.kind == "oval":
                # Two straight strips share a spine. Three sectors close each end.
                length = (count - 6) // 2
                spine = vertices(length + 1)
                upper = vertices(count + int(spiral))
                if joined:
                    upper.append(upper[0])
                xy = {v: (w * (j - length / 2), 0.0) for j, v in enumerate(spine)}
                if h <= w / 2:
                    raise ModelError("Oval sectors require height > width/2")
                for j in range(length + 1):
                    xy[upper[1 + j]] = (xy[spine[j]][0], h)
                    xy[upper[count - 2 - j]] = (xy[spine[j]][0], -h)
                for center, offset, sign in [
                    (spine[0], count - 2, -1),
                    (spine[-1], length + 1, 1),
                ]:
                    for k in range(3):
                        j = (offset + k) % count
                        fan(upper[j], upper[(j + 1) % count], center, ids[j])
                    for k in (1, 2):
                        xy[upper[(offset + k) % count]] = (
                            xy[center][0] + sign * w * 0.866,
                            sign * (1.5 - k) * h,
                        )
                for j in [*range(1, length + 1), *range(length + 4, count - 2)]:
                    a, b = upper[j : j + 2]
                    idx = j - 1 if j <= length else count - 2 - j
                    c, d = spine[idx], spine[idx + (1 if j <= length else -1)]
                    tri(b, a, c, xy[b], xy[a], xy[c], ids[j], True)
                    tri(b, c, d, xy[b], xy[c], xy[d], ids[j], True)
                if spiral:
                    ear(upper[-1], upper[-2], upper[0], ids[-1])
                    xy[upper[-1]] = (xy[upper[0]][0] - w, 0.0)
                oval_xy = np.array([xy[v] for v in range(start, len(vertex_parts))])
            elif course.kind == "mr":
                if count < 3:
                    raise ModelError(
                        f"{part.name}: ring needs at least 3 stitches for a shell"
                    )
                (pole,) = vertices(1)
                upper = vertices(count + int(spiral))
                if joined:
                    upper.append(upper[0])
                for j, sid in enumerate(ids):
                    fan(upper[j], upper[(j + 1) % count], pole, sid)
                if spiral:
                    # Vertex order (tip, penultimate, first) gives a shared reverse halfedge.
                    ear(upper[-1], upper[-2], upper[0], ids[-1])
            else:
                if joined and not folding and count < 3:
                    raise ModelError(
                        f"{part.name}: joined shell needs ≥3 stitches per round"
                    )
                if spiral and not folding and count < 2:
                    raise ModelError(
                        f"{part.name}: spiral shell needs ≥2 stitches per round"
                    )
                if folding:
                    upper = vertices(count + 1)
                elif joined:
                    upper = vertices(count)
                    upper.append(upper[0])
                elif spiral:
                    upper = [lower[-1], *vertices(count)]
                else:
                    upper = vertices(count + 1)
                i = j = 0
                samples = [0.0]
                while j < count:
                    sid = ids[j]
                    st = topology.stitches[sid]
                    m, n = arity(st.kind)
                    if st.loop != "both":
                        for parent in st.parents:
                            bends[tuple(sorted(edges[parent]))] = (
                                (1 if st.loop == "blo" else -1)
                                * course.direction
                                * np.pi
                                / 4
                            )
                    height = material.rise(st)
                    dx = (m - n) * w / 2
                    if min(abs(dx), w / 2) >= height:
                        raise ModelError("Shaping tiles require height > width/2")
                    dy = np.sqrt(height * height - min(abs(dx), w / 2) ** 2)
                    a, b = lower[i], lower[i + m]
                    c, d = upper[j], upper[j + n]
                    A, B, C, D = (0.0, 0.0), (m * w, 0.0), (dx, dy), (dx + n * w, dy)
                    if max(m, n) > 2:
                        # Fan from each short-edge endpoint to half of the long edge.
                        split = max(m, n) // 2
                        if n > 2:
                            for k in range(n):
                                v, V = (a, A) if k < split else (b, B)
                                tri(
                                    v,
                                    upper[j + k + 1],
                                    upper[j + k],
                                    V,
                                    (dx + (k + 1) * w, dy),
                                    (dx + k * w, dy),
                                    ids[j + k],
                                )
                            tri(a, b, upper[j + split], A, B, (dx + split * w, dy), sid)
                        else:
                            for k in range(m):
                                v, V = (c, C) if k < split else (d, D)
                                tri(
                                    lower[i + k],
                                    lower[i + k + 1],
                                    v,
                                    (k * w, 0.0),
                                    ((k + 1) * w, 0.0),
                                    V,
                                    sid,
                                )
                            tri(lower[i + split], d, c, (split * w, 0.0), D, C, sid)
                    elif n == 2:
                        mid, M = upper[j + 1], (dx + w, dy)
                        tri(a, mid, c, A, M, C, sid)
                        tri(a, b, mid, A, B, M, sid)
                        tri(b, d, mid, B, D, M, ids[j + 1])
                    elif m == 2:
                        mid, M = lower[i + 1], (w, 0.0)
                        tri(a, mid, c, A, M, C, sid)
                        tri(mid, d, c, M, D, C, sid)
                        tri(mid, b, d, M, B, D, sid)
                    elif (j + course.index + diagonal_phase) % 2:
                        tri(a, b, d, A, B, D, sid)
                        tri(a, d, c, A, D, C, sid)
                    else:
                        tri(a, b, c, A, B, C, sid)
                        tri(b, d, c, B, D, C, sid)
                    samples.extend(i + m * k / n for k in range(1, n + 1))
                    i += m
                    j += n
                if i != len(lower) - 1:
                    raise ModelError("Input boundary does not match consumed loops")
            edges[ids] = (
                list(zip(upper[1:], upper[:-1]))
                if reverse
                else list(itertools.pairwise(upper))
            )
            piece.append(
                Strip(
                    course.kind,
                    np.asarray(lower, int),
                    np.asarray(upper, int),
                    np.asarray(samples, float),
                    start,
                    len(vertex_parts),
                    f0,
                    len(faces),
                    rise,
                    oval_xy,
                )
            )
            lower = upper
        if part.cinched:
            start, f0 = len(vertex_parts), len(faces)
            ring = lower
            if spiral:
                # Lower edge x0->x1, diagonal x1->tip, working side tip->x0.
                ear(lower[0], lower[1], lower[-1], ids[0])
                ring = [*lower[1:], lower[1]]
            if len(ring) >= 4:
                (pole,) = vertices(1)
                for j, (a, b) in enumerate(itertools.pairwise(ring)):
                    fan(a, b, pole, ids[(j + int(spiral)) % len(ids)], True)
            piece.append(
                Strip(
                    "cinch",
                    np.asarray(lower),
                    np.empty(0, int),
                    np.empty(0),
                    start,
                    len(vertex_parts),
                    f0,
                    len(faces),
                    h,
                )
            )
        strips.append(tuple(piece))

    if not faces:
        raise ModelError("A foundation chain alone has no shell surface")
    faces = np.asarray(faces, np.int64)
    charts = np.asarray(charts, float)
    Dm = (charts[:, 1:] - charts[:, :1]).transpose(0, 2, 1)
    area = np.abs(np.linalg.det(Dm)) * 0.5
    basis = np.ascontiguousarray(np.linalg.inv(Dm))
    # Match paired oriented halfedges, checking manifold incidence and metric compatibility.
    pending, done, hinges, hinge_faces, weights = {}, set(), [], [], []
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for j, (u, v, t) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
            key = (min(u, v), max(u, v))
            if key in done:
                raise ModelError(
                    f"Non-manifold edge {key}, try a longer piece before cinching"
                )
            if key in pending:
                p, q, r, fj, k = pending.pop(key)
                if (p, q) != (v, u):
                    raise ModelError(f"Inconsistent orientation at {key}")
                delta = charts[fi, j] - charts[fi, (j + 1) % 3]
                prev = charts[fj, k] - charts[fj, (k + 1) % 3]
                l2 = delta[0] ** 2 + delta[1] ** 2
                if abs(l2 - (prev[0] ** 2 + prev[1] ** 2)) > l2 * 1e-9:
                    # Unequal neighboring post heights impose competing side lengths.
                    pair = [topology.stitches[owners[f]] for f in (fi, fj)]
                    if all(st.post == "sc" and max(arity(st.kind)) <= 2 for st in pair):
                        raise ModelError(f"Incompatible edge length at {key}")
                    l2 = (l2 + np.dot(prev, prev)) / 2
                hinges.append((u, v, t, r))
                hinge_faces.append((fi, fj))
                weights.append(1.5 * l2 / (area[fi] + area[fj]))
                done.add(key)
            else:
                pending[key] = (u, v, t, fi, j)
    for a, b in pending:
        if topology.parts[vertex_parts[a]].cinched:
            raise ModelError("Open edge on cinched surface")
    pairs = [pair for seam in topology.seams for pair in seam.pairs] + folds
    seam_edges = edges[np.asarray(pairs, np.int64).reshape(-1, 2)].reshape(-1, 4)
    return Mesh(
        topology,
        material,
        faces,
        basis,
        area,
        np.asarray(hinges, np.int64).reshape(-1, 4),
        np.asarray(hinge_faces, np.int64).reshape(-1, 2),
        np.asarray(weights, float),
        edges,
        np.asarray(owners),
        np.asarray(aux),
        np.asarray(face_parts),
        np.asarray(vertex_parts),
        tuple(strips),
        seam_edges,
        np.array([bends.get((min(a, b), max(a, b)), 0.0) for a, b, _, _ in hinges]),
    )
