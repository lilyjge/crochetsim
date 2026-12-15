"""Static triangle intersection checks for a solved shell or assembly."""

from math import sqrt

import numpy as np
from numba import njit

from .energy import _cross, _dot, _sub


@njit(inline="always")
def _clip(t0, t1, dp, dq):
    """Clip a parameter interval on p + t(q-p) to a closed half-space."""
    if dp < 0.0:
        if dq < 0.0:
            return 1.0, 0.0
        t0 = max(t0, dp / (dp - dq))
    elif dq < 0.0:
        t1 = min(t1, dp / (dp - dq))
    return t0, t1


@njit(cache=True)
def _edges_hit(x, src, dst, shared, eps):
    # Clip each candidate segment against the plane slab and all three
    # inward edge half-spaces. Coplanar segments use the same clipping test.
    a, b, c = x[dst[0]], x[dst[1]], x[dst[2]]
    normal = _cross(_sub(b, a), _sub(c, a))
    tol = eps * sqrt(_dot(normal, normal))
    if tol == 0.0:
        return False
    for i in range(3):
        u, v = src[i], src[(i + 1) % 3]
        # Two triangles sharing one vertex intersect farther along a ray
        # from it iff at least one opposite edge hits the other triangle.
        if u == shared or v == shared:
            continue
        p, q = x[u], x[v]
        dp, dq = _dot(normal, _sub(p, a)), _dot(normal, _sub(q, a))
        if min(dp, dq) > tol or max(dp, dq) < -tol:
            continue
        low, high = _clip(0.0, 1.0, tol + dp, tol + dq)
        low, high = _clip(low, high, tol - dp, tol - dq)
        for j in range(3):
            start, end = x[dst[j]], x[dst[(j + 1) % 3]]
            side = _cross(normal, _sub(end, start))
            d = eps * sqrt(_dot(side, side))
            low, high = _clip(
                low,
                high,
                _dot(side, _sub(p, start)) + d,
                _dot(side, _sub(q, start)) + d,
            )
            if low > high:
                break
        if low <= high:
            return True
    return False


@njit(cache=True)
def _hit(x, f, g, eps):
    count = 0
    first = second = opposite = -1
    for i in range(3):
        val = f[i]
        if val == g[0] or val == g[1] or val == g[2]:
            if count == 0:
                first = val
            else:
                second = val
            count += 1
        else:
            opposite = val
    if count == 3:
        return True  # duplicated face
    if count == 2:
        # A shared edge is allowed unless the triangles overlap on its
        # same side (a locally folded-flat or duplicated piece of surface).
        a = x[first]
        edge = _sub(x[second], a)
        n = _cross(edge, _sub(x[opposite], a))
        for j in range(3):
            if g[j] != first and g[j] != second:
                other = _sub(x[g[j]], a)
                return (
                    abs(_dot(n, other)) <= eps * sqrt(_dot(n, n))
                    and _dot(n, _cross(edge, other)) > 0.0
                )
        return False
    return _edges_hit(x, f, g, first, eps) or _edges_hit(x, g, f, first, eps)


@njit(cache=True)
def _sweep(x, faces, lower, upper, order, axis, eps):
    pairs = []
    j, k = (axis + 1) % 3, (axis + 2) % 3
    for a in range(len(order)):
        f = order[a]
        for b in range(a + 1, len(order)):
            g = order[b]
            if lower[g, axis] > upper[f, axis] + eps:
                break
            if (
                lower[g, j] > upper[f, j] + eps
                or lower[f, j] > upper[g, j] + eps
                or lower[g, k] > upper[f, k] + eps
                or lower[f, k] > upper[g, k] + eps
            ):
                continue
            if _hit(x, faces[f], faces[g], eps):
                pairs.append((min(f, g), max(f, g)))
    return pairs


def intersections(x, faces):
    """Return sorted pairs of intersecting face indices, ignoring shared features.

    Includes coplanar overlap, folds that overlap beyond a common edge, and
    touching between disconnected faces. This tests the final triangles only.
    It does not resolve contact or test motion between solver steps.
    """
    if len(faces) < 2:
        return np.empty((0, 2), dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    triangles = x[faces]
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    span = upper.max(axis=0) - lower.min(axis=0)
    eps = max(1e-12 * span.max(), 16.0 * np.finfo(float).eps * np.abs(x).max())
    # Sweep along the dimension that spans the most triangle widths.
    axis = int(
        np.argmax(span / np.maximum((upper - lower).mean(axis=0), max(eps, 1e-100)))
    )
    order = np.argsort(lower[:, axis], kind="stable")
    pairs = _sweep(x, faces, lower, upper, order, axis, eps)
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)
