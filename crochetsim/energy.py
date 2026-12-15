"""SI-unit shell potential and its position gradient.

Each triangle has its own planar reference chart. Its two material axes
follow the course and the wale, independently of the initial 3D embedding.
The hinge sign uses the directed shared edge from a to b.
"""

from math import atan2, log, sqrt

import numpy as np
from numba import njit


@njit(inline="always")
def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@njit(inline="always")
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(inline="always")
def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@njit(inline="always")
def _combine(s, a, t, b):
    return (s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2])


@njit(inline="always")
def _add(g, i, s, v):
    for k in range(3):
        g[i, k] += s * v[k]


@njit(cache=True)
def _evaluate(
    x,
    faces,
    basis,
    hinges,
    weights,
    seam_edges,
    stiffness,
    pressure,
    forces,
    kc,
    kw,
    ks,
    bending,
    rest_angles,
):
    energy = np.zeros(6)
    g = -forces.copy()
    strain = np.empty((len(faces), 3))
    angles = np.empty(len(hinges))

    for i in range(len(x)):
        energy[5] -= _dot(x[i], forces[i])

    for i in range(len(faces)):
        a, b, c = faces[i]
        e, f = _sub(x[b], x[a]), _sub(x[c], x[a])
        r, s = basis[i, 0]
        t, u = basis[i, 1]
        area = 0.5 / abs(r * u - s * t)
        # Columns of F = [e f] Dm^{-1} and Green strain (F^T F - I) / 2.
        p, q = _combine(r, e, t, f), _combine(s, e, u, f)
        ec, ew = 0.5 * (_dot(p, p) - 1.0), 0.5 * (_dot(q, q) - 1.0)
        shear = _dot(p, q)
        strain[i, 0], strain[i, 1], strain[i, 2] = ec, ew, shear
        energy[0] += 0.5 * area * (kc * ec * ec + kw * ew * ew)
        energy[1] += 0.5 * area * ks * shear * shear
        dp = _combine(kc * ec, p, ks * shear, q)
        dq = _combine(kw * ew, q, ks * shear, p)

        # Green strain alone has finite cost at collapse. Add a numerical
        # barrier below 25% rest area, C1 at activation. Smooth the norm only
        # at machine-scale ratios so an exactly flat trial stays finite.
        n = _cross(p, q)
        j0 = 0.25
        j = sqrt(_dot(n, n) + 1e-24)
        if j < j0:
            k = max(kc, kw) * j0
            energy[0] += area * k * (j - j0 - j0 * log(j / j0))
            scale = k * (1.0 - j0 / j) / j
            dp = _combine(1.0, dp, scale, _cross(q, n))
            dq = _combine(1.0, dq, scale, _cross(n, p))

        de, df = _combine(r, dp, s, dq), _combine(t, dp, u, dq)
        _add(g, b, area, de)
        _add(g, c, area, df)
        _add(g, a, -area, de)
        _add(g, a, -area, df)

        # The sum is -pressure * signed volume for a closed oriented piece
        # with uniform pressure. Open surfaces must have zero pressure.
        if pressure[i] != 0.0:
            mult = -pressure[i] / 6.0
            # Translation of the origin cancels on each closed pressure component.
            u, v, w = _sub(x[a], x[0]), _sub(x[b], x[0]), _sub(x[c], x[0])
            bc = _cross(v, w)
            energy[4] += mult * _dot(u, bc)
            _add(g, a, mult, bc)
            _add(g, b, mult, _cross(w, u))
            _add(g, c, mult, _cross(u, v))

    for i in range(len(hinges)):
        a, b, c, d = hinges[i]
        e = _sub(x[b], x[a])
        ac, ad = _sub(x[c], x[a]), _sub(x[d], x[a])
        left, right = _cross(e, ac), _cross(ad, e)
        l2, nl2, nr2 = _dot(e, e), _dot(left, left), _dot(right, right)
        # The normal of a collapsed trial triangle is undefined. The area
        # guard above penalizes these states. Check mesh quality after solve.
        if l2 == 0.0 or min(nl2, nr2) <= 1e-28 * l2 * l2:
            angles[i] = 0.0
            continue
        length = sqrt(l2)
        theta = atan2(_dot(e, _cross(left, right)) / length, _dot(left, right))
        angles[i] = theta
        theta -= rest_angles[i]
        moment = bending * weights[i] * theta
        energy[2] += 0.5 * moment * theta
        # Opposite-vertex gradients follow each face normal. The other
        # two contributions enforce zero total force and torque.
        gc, gd = -moment * length / nl2, -moment * length / nr2
        tc, td = _dot(e, ac) / l2, _dot(e, ad) / l2
        _add(g, c, gc, left)
        _add(g, d, gd, right)
        _add(g, b, -tc * gc, left)
        _add(g, b, -td * gd, right)
        _add(g, a, (tc - 1.0) * gc, left)
        _add(g, a, (td - 1.0) * gd, right)

    for i in range(len(seam_edges)):
        a, b, c, d = seam_edges[i]
        delta = _combine(0.5, _sub(x[a], x[c]), 0.5, _sub(x[b], x[d]))
        energy[3] += 0.5 * stiffness * _dot(delta, delta)
        _add(g, a, 0.5 * stiffness, delta)
        _add(g, b, 0.5 * stiffness, delta)
        _add(g, c, -0.5 * stiffness, delta)
        _add(g, d, -0.5 * stiffness, delta)

    return energy, g, strain, angles


def evaluate(
    x,
    faces,
    basis,
    hinges,
    weights,
    seam_edges,
    stiffness,
    pressure,
    forces,
    material,
    rest_angles=None,
):
    """Return energies [J], gradient [N], Green strains and hinge angles [rad].

    Energy order is stretch (including collapse guard), shear, bend, seam,
    pressure and external loads. The final strain column is twice E12.
    Midpoint seams are zero-rest-length vector springs. Forces include gravity.
    Callers supply validated contiguous float64 and int64 arrays in SI units.
    """
    return _evaluate(
        x,
        faces,
        basis,
        hinges,
        weights,
        seam_edges,
        stiffness,
        pressure,
        forces,
        material.course_stiffness,
        material.wale_stiffness,
        material.shear_stiffness,
        material.bending,
        np.zeros(len(hinges)) if rest_angles is None else rest_angles,
    )
