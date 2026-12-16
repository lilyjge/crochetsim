"""Soft sewing angles measured in a moving parent frame."""

import numpy as np

from .mesh import ModelError


def tangent(edges, x):
    if len(edges) == 1:
        return x[edges[0, 1]] - x[edges[0, 0]]
    return x[edges[-1]].mean(axis=0) - x[edges[0]].mean(axis=0)


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-15:
        raise ModelError(
            "Undefined sewing angle (degenerate tangent, normal or child direction)"
        )
    return v / length, length


def _project(z, t):
    return _unit(z - t * (t @ z))


def _back(z, t, u, length, grad):
    """Adjoint of normalize((I - ttᵀ) z), for both z and t."""
    g = (grad - u * (u @ grad)) / length
    return g - t * (g @ t), -g * (z @ t) - z * (g @ t)


class SewingAngle:
    def __init__(self, mesh, seam):
        source, self.target = mesh.top_edges[np.asarray(seam.pairs).T]
        self.child = np.flatnonzero(
            mesh.vertex_parts == mesh.vertex_parts[source[0, 0]]
        )
        self.source = source.ravel()
        self.faces = mesh.faces[np.isin(mesh.faces, self.target).any(axis=1)]
        angle = np.deg2rad(seam.angle)
        self.cos, self.sin = np.cos(angle), np.sin(angle)
        self.stiffness = 4 * mesh.material.bending * len(source)

    def apply(self, x, g, factor):
        t, lt = _unit(tangent(self.target, x))
        a, b, c = self.faces.T
        e, f = x[b] - x[a], x[c] - x[a]
        normal = np.cross(e, f).sum(axis=0)
        bulk = x[self.child].mean(axis=0) - x[self.source].mean(axis=0)
        n, ln = _project(normal, t)
        u, lu = _project(bulk, t)
        diff = u - self.cos * n - self.sin * np.cross(t, n)
        du = self.stiffness * factor * diff
        db, dt = _back(bulk, t, u, lu, du)
        dn, extra = _back(normal, t, n, ln, -self.cos * du - self.sin * np.cross(du, t))
        dt += extra - self.sin * np.cross(n, du)
        axis = (dt - t * (dt @ t)) / lt
        g[self.child] += db / len(self.child)
        np.add.at(g, self.source, -db / len(self.source))
        gb, gc = np.cross(f, dn), np.cross(dn, e)
        np.add.at(g, b, gb)
        np.add.at(g, c, gc)
        np.add.at(g, a, -gb - gc)
        if len(self.target) == 1:
            i, j = self.target[0]
            g[j] += axis
            g[i] -= axis
        else:
            g[self.target[-1]] += axis / 2
            g[self.target[0]] -= axis / 2
        return 0.5 * float(du @ diff)
