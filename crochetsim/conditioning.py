"""Sparse change of coordinates for sewn-shell optimization."""

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu


@njit(cache=True)
def _substitute(ptr, indices, values, rhs, transpose):
    """Solve with the unit lower triangular factor or its transpose, in place."""
    for step in range(len(rhs)):
        i = len(rhs) - step - 1 if transpose else step
        for k in range(ptr[i], ptr[i + 1]):
            j = indices[k]
            if i != j:
                dst, src = (i, j) if transpose else (j, i)
                for axis in range(3):
                    rhs[dst, axis] -= values[k] * rhs[src, axis]
    return rhs


class AssemblyCoordinates:
    """Use the square root of a regularized spring network as a metric."""

    def __init__(self, mesh, free, seam_k):
        n = mesh.n_vertices
        edges = mesh.neighbor_keys
        i, j = edges // n, edges % n
        # One scalar operator shared by all three Cartesian components.
        lap = coo_matrix(
            (
                np.tile([1.0, -1.0, -1.0, 1.0], len(i)),
                (
                    np.column_stack((i, i, j, j)).ravel(),
                    np.column_stack((i, j, i, j)).ravel(),
                ),
            ),
            shape=(n, n),
        ).tocsc()
        seams = mesh.seam_edges
        rows = coo_matrix(
            (
                np.tile([0.5, 0.5, -0.5, -0.5], len(seams)),
                (np.repeat(np.arange(len(seams)), 4), seams.ravel()),
            ),
            shape=(len(seams), n),
        ).tocsc()
        stiffness = max(mesh.material.course_stiffness, mesh.material.wale_stiffness)
        metric = (
            lap * 0.35
            + (rows.T @ rows) * (seam_k / stiffness)
            + eye(n, format="csc") * 1e-4
        )
        lu = splu(
            metric[free, :][:, free],
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0,
            options={"SymmetricMode": True, "Equil": False},
        )
        if not np.array_equal(lu.perm_c, lu.perm_r) or np.any(lu.U.diagonal() <= 0):
            raise ValueError("Invalid symmetric assembly factorization")
        self.order = lu.perm_c
        self.inverse = np.argsort(self.order)
        self.scale = 1 / np.sqrt(lu.U.diagonal()[:, None])
        lower = lu.L
        self.factor = (lower.indptr, lower.indices, lower.data)

    def displacement(self, y):
        return _substitute(*self.factor, y * self.scale, True)[self.order]

    def gradient(self, g):
        return _substitute(*self.factor, g[self.inverse], False) * self.scale
