"""Compressible fiberfill surrogate on closed or fully sewn round pieces."""

from dataclasses import dataclass

import numpy as np

from .intersections import intersections
from .mesh import ModelError


@dataclass
class Chamber:
    name: str
    index: int
    target: float
    modulus: float
    faces: np.ndarray
    rim: np.ndarray
    pairs: np.ndarray
    spans: np.ndarray

    def surface(self, x):
        if not len(self.rim):
            return x
        return np.vstack((x, x[self.rim].mean(axis=0)))

    def measure(self, x, check=False):
        """The virtual cap center follows the mean of the rim vertices."""
        points = self.surface(x)
        a, b, c = (points[self.faces] - points[self.faces[0, 0]]).transpose(1, 0, 2)
        volume = float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)
        if check:
            if volume <= 0 or not np.isfinite(volume):
                raise ModelError(f"{self.name}: inverted or empty fiberfill chamber")
            if len(intersections(points, self.faces)):
                raise ModelError(f"{self.name}: self-intersecting fiberfill chamber")
            if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-14):
                raise ModelError(f"{self.name}: collapsed fiberfill chamber")
        return volume, (a, b, c)

    def pressure(self, volume):
        strain = max(0.0, 1 - volume / self.target)
        return self.modulus * strain * (1 + 4 * strain**2)

    def apply(self, x, gradient, factor):
        volume, (a, b, c) = self.measure(x)
        strain = max(0.0, 1 - volume / self.target)
        energy = factor * self.modulus * self.target * (0.5 * strain**2 + strain**4)
        if strain:
            pressure = factor * self.pressure(volume)
            g = np.zeros((len(x) + 1, 3)) if len(self.rim) else gradient
            for ids, u, v in zip(self.faces.T, (b, c, a), (c, a, b)):
                np.add.at(g, ids, (-pressure / 6) * np.cross(u, v))
            if len(self.rim):
                gradient += g[:-1]
                gradient[self.rim] += g[-1] / len(self.rim)
        # Distributed compression springs resist local dents even at constant
        # total volume. No tensile force when the chord exceeds its free length.
        if len(self.pairs):
            i, j = self.pairs.T
            delta = x[i] - x[j]
            length = np.linalg.norm(delta, axis=1)
            compression = np.maximum(0.0, 1 - length / self.spans)
            weight = factor * self.modulus * self.target * 0.25 / len(i)
            energy += 0.5 * weight * (compression @ compression)
            g = (
                delta
                * (weight * compression / (self.spans * np.maximum(length, 1e-30)))[
                    :, None
                ]
            )
            np.add.at(gradient, i, -g)
            np.add.at(gradient, j, g)
        return float(energy)


def chambers(mesh, targets):
    """Build once per solve. Require one continuous attachment around an open rim."""
    if not targets:
        return ()
    topo = mesh.topology
    indices = {p.name: i for i, p in enumerate(topo.parts)}
    attached = {}
    for seam in topo.seams:
        for a, b in seam.pairs:
            for i, j in ((a, b), (b, a)):
                if topo.stitches[i].part != topo.stitches[j].part:
                    attached.setdefault(i, []).append(j)
    result = []
    for name, target in targets.items():
        if name not in indices or not np.isfinite(target) or target <= 0:
            raise ModelError(
                "Fiberfill requires a known part and positive finite volume"
            )
        pi = indices[name]
        part = topo.parts[pi]
        strips = mesh.strips[pi]
        mask = mesh.face_parts == pi
        faces = mesh.faces[mask]
        rim = np.empty(0, dtype=int)
        if not part.cinched:
            ids = part.courses[-1].ids
            mates = [
                [
                    j
                    for j in attached.get(i, [])
                    if topo.parts[indices[topo.stitches[j].part]].mode != "flat"
                ]
                for i in ids
            ]
            if (
                part.mode == "flat"
                or len(ids) < 3
                or strips[-1].kind == "fold"
                or any(len(row) != 1 for row in mates)
            ):
                raise ModelError(
                    f"{name}: fiberfill requires a cinch or a fully sewn round rim"
                )
            targets_st = [topo.stitches[row[0]] for row in mates]
            first = targets_st[0]
            support = topo.parts[indices[first.part]]
            count = len(support.courses[first.course - 1].ids)
            order = np.array([s.index for s in targets_st])
            steps = np.diff(np.r_[order, order[0]]) % count
            if (
                support.courses[first.course - 1].kind == "fold"
                or count != len(ids)
                or any(
                    (s.part, s.course) != (first.part, first.course) for s in targets_st
                )
                or not (np.all(steps == 1) or np.all(steps == count - 1))
            ):
                raise ModelError(
                    f"{name}: rim must follow one matching support round in order"
                )
            rim = strips[-1].upper
            if rim[0] == rim[-1]:
                rim = rim[:-1]
            cap = np.column_stack(
                (rim, np.roll(rim, -1), np.full(len(rim), mesh.n_vertices))
            )
            faces = np.vstack((faces, cap))
        pairs = []
        spans = []
        # Circumferential chords, with a volume-dependent upper bound on loft.
        loft = 4 * target / mesh.areas[mask].sum()
        for strip in strips:
            ring = strip.upper[:-1]
            n = len(ring)
            if n < 4:
                continue
            half = n // 2
            size = half if n % 2 == 0 else n
            pairs.extend(zip(ring[:size], np.roll(ring, -half)[:size]))
            spans.extend([min(loft, 0.9 * n * mesh.material.width / np.pi)] * size)
        result.append(
            Chamber(
                name,
                pi,
                target,
                mesh.material.bulk_modulus,
                faces,
                rim,
                np.array(pairs, dtype=int).reshape(-1, 2),
                np.array(spans),
            )
        )
    return tuple(result)
