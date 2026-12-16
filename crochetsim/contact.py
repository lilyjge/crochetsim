"""Frictionless, two-sided shell contact. All lengths in metres."""

from math import sqrt

import numpy as np
from numba import njit

from .energy import _add, _combine, _cross, _dot, _sub


@njit
def _closest(x, a, b, c, d, edge):
    # Minimize |w + s*u + t*v|² over a square (two segments) or a
    # simplex (triangle minus point). Include all boundary minima.
    u = _sub(x[b], x[a])
    v = _sub(x[d], x[c]) if edge else _sub(x[c], x[a])
    w = _sub(x[a], x[d])
    uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
    wu, wv = _dot(w, u), _dot(w, v)
    normal = _cross(u, v)
    det = _dot(normal, normal)
    s = t = 0.0
    inside = False
    if det > 1e-15 * uu * vv:
        s = (uv * wv - vv * wu) / det
        t = (uv * wu - uu * wv) / det
        inside = 0 <= s <= 1 and 0 <= t <= 1 and (edge or s + t <= 1)
    if not inside:
        best = np.inf
        for i in range(4 if edge else 3):
            if i == 0:
                p, q = min(1.0, max(0.0, -wu / max(uu, 1e-40))), 0.0
            elif i == 1:
                p, q = 0.0, min(1.0, max(0.0, -wv / max(vv, 1e-40)))
            elif not edge:
                z = _sub(v, u)
                q = min(1.0, max(0.0, (wu - wv + uu - uv) / max(_dot(z, z), 1e-40)))
                p = 1.0 - q
            elif i == 2:
                p, q = 1.0, min(1.0, max(0.0, -(wv + uv) / max(vv, 1e-40)))
            else:
                p, q = min(1.0, max(0.0, -(wu + uv) / max(uu, 1e-40))), 1.0
            diff = _combine(1.0, w, 1.0, _combine(p, u, q, v))
            cost = _dot(diff, diff)
            if cost < best:
                best, s, t = cost, p, q
    delta = _combine(1.0, w, 1.0, _combine(s, u, t, v))
    return _dot(delta, delta), delta, s, t, normal


@njit(cache=True)
def _candidates(x, faces, edges, r):
    # Sweep along the widest coordinate. Cache only features within the
    # padded radius, including pairs that are currently inactive.
    axis = np.argmax(np.array([np.ptp(x[:, k]) for k in range(3)]))
    j, k = (axis + 1) % 3, (axis + 2) % 3
    order = np.argsort(x[:, axis])
    line = x[order, axis]
    pairs = []
    for a, b, c in faces:
        lo = min(x[a, axis], x[b, axis], x[c, axis]) - r
        hi = max(x[a, axis], x[b, axis], x[c, axis]) + r
        y0, y1 = min(x[a, j], x[b, j], x[c, j]) - r, max(x[a, j], x[b, j], x[c, j]) + r
        z0, z1 = min(x[a, k], x[b, k], x[c, k]) - r, max(x[a, k], x[b, k], x[c, k]) + r
        for i in range(np.searchsorted(line, lo), np.searchsorted(line, hi, "right")):
            d = order[i]
            if (
                d == a
                or d == b
                or d == c
                or not (y0 <= x[d, j] <= y1 and z0 <= x[d, k] <= z1)
            ):
                continue
            if _closest(x, a, b, c, d, False)[0] <= r * r:
                pairs.append((int(a), int(b), int(c), int(d), 0))
    low = np.minimum(x[edges[:, 0]], x[edges[:, 1]])
    high = np.maximum(x[edges[:, 0]], x[edges[:, 1]])
    order = np.argsort(low[:, axis])
    for index, h in enumerate(order):
        a, b = edges[h]
        for i in range(index + 1, len(order)):
            m = order[i]
            if low[m, axis] > high[h, axis] + r:
                break
            if (
                low[m, j] > high[h, j] + r
                or low[h, j] > high[m, j] + r
                or low[m, k] > high[h, k] + r
                or low[h, k] > high[m, k] + r
            ):
                continue
            c, d = edges[m]
            if a == c or a == d or b == c or b == d:
                continue
            if _closest(x, a, b, c, d, True)[0] <= r * r:
                pairs.append((int(a), int(b), int(c), int(d), 1))
    out = np.empty((len(pairs), 5), dtype=np.int64)
    for i, pair in enumerate(pairs):
        out[i] = pair
    return out


@njit(cache=True)
def _potential(x, g, pairs, r, stiffness):
    energy = 0.0
    for a, b, c, d, edge in pairs:
        dist2, delta, s, t, normal = _closest(x, a, b, c, d, edge)
        if dist2 >= r * r:
            continue
        dist = sqrt(dist2)
        energy += 0.5 * stiffness * (r - dist) ** 2
        # At coincidence choose a separating subgradient when defined.
        if dist < 1e-15:
            delta = normal
        scale = stiffness * (dist - r) / max(sqrt(_dot(delta, delta)), 1e-30)
        _add(g, a, scale * (1 - s if edge else 1 - s - t), delta)
        _add(g, b, scale * s, delta)
        _add(g, c, -scale * t if edge else scale * t, delta)
        _add(g, d, scale * (t - 1 if edge else -1.0), delta)
    return energy


class SurfaceContact:
    def __init__(self, mesh, distance):
        self.faces = mesh.faces.astype(np.int64, copy=False)
        self.edges = np.column_stack(
            divmod(mesh.neighbor_keys, mesh.n_vertices)
        ).astype(np.int64)
        self.radius = distance
        self.skin = mesh.material.width * 0.25
        self.stiffness = mesh.material.contact_stiffness
        self.reference = None

    def apply(self, x, g, factor):
        if (
            self.reference is None
            or np.max(np.sum((x - self.reference) ** 2, axis=1))
            >= (0.5 * self.skin) ** 2
        ):
            self.pairs = _candidates(x, self.faces, self.edges, self.radius + self.skin)
            self.reference = x.copy()
        return _potential(x, g, self.pairs, self.radius, factor * self.stiffness)
