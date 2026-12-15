"""Rigid initial guesses for separately relaxed, sewn pieces.

Poses and automatic alignment only initialize the joint solve. They impose
neither fixed boundary conditions nor a preferred angle across a seam.
"""

from collections.abc import Mapping

import numpy as np


def _pose(name, value):
    matrix = np.asarray(value)
    if matrix.shape != (4, 4) or matrix.dtype.kind not in "fiu":
        raise ValueError(f"pose for {name!r} must be a real 4x4 matrix")
    matrix = matrix.astype(float)
    rotation = matrix[:3, :3]
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or np.abs(rotation).max() > 1 + 1e-7
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError(f"pose for {name!r} must be a finite proper rigid transform")
    return matrix


def _frame(tangent, direction):
    """Orthonormal frame with the second axis pointing into the chosen side."""
    length = np.linalg.norm(tangent)
    u = tangent / length if length else np.array([1.0, 0.0, 0.0])
    v = direction - u * np.dot(u, direction)
    ambiguous = np.linalg.norm(v) <= 1e-8 * np.linalg.norm(direction)
    if ambiguous:
        axis = np.eye(3)[np.argmin(np.abs(u))]
        v = axis - u * np.dot(u, axis)
    v /= np.linalg.norm(v)
    return np.column_stack((u, v, np.cross(u, v))), ambiguous or not length


def _wrap_wall(mesh, xyz, index, pairs):
    """Seed a tied rectangular strip along a complete sequence of edge anchors."""
    topo = mesh.topology
    part = topo.parts[index]
    rows = part.courses
    width = len(rows[0].ids)
    if part.mode != "flat" or len(rows) < 5 or len(pairs) != len(rows) - 1:
        return False
    if any(len(row.ids) != width for row in rows):
        return False
    joins = {tuple(sorted(pair)) for seam in topo.seams for pair in seam.pairs}
    last = rows[-1].ids[:: rows[-1].direction]
    if not all((a, b) in joins for a, b in zip(rows[0].ids, last)):
        return False
    anchors = dict(pairs)
    for side in (0, -1):
        ids = [r.ids[:: r.direction][side] for r in rows[1:]]
        if all(k in anchors for k in ids):
            break
    else:
        return False
    path = xyz[mesh.top_edges[[anchors[k] for k in ids]]].mean(axis=1)
    # Corner stitches may be shared by both edges. Smooth only the initial guess.
    path = (np.roll(path, 1, axis=0) + 2 * path + np.roll(path, -1, axis=0)) / 4
    centered = path - path.mean(axis=0)
    normal = np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
    if np.linalg.norm(normal) < mesh.material.width**2:
        return False
    distances = (np.arange(width + 1) - 0.5) * mesh.material.width
    offset = distances[:, None] * normal / np.linalg.norm(normal)
    for strip, point in zip(mesh.strips[index], np.vstack([path[-1], path])):
        xyz[strip.upper] = point + (offset if side == 0 else offset[::-1])
    return True


def _place(mesh, xyz, part, name, pairs, warnings):
    """Fit all the child's available anchor pairs with one proper rotation."""
    source, target = mesh.top_edges[np.asarray(pairs).T]
    a, b = xyz[source].mean(axis=1), xyz[target].mean(axis=1)
    origin, destination = a.mean(axis=0), b.mean(axis=0)
    scale = np.linalg.norm(xyz[source[:, 1]] - xyz[source[:, 0]], axis=1).mean()
    u, s, vt = np.linalg.svd((a - origin).T @ (b - destination))

    # The first strip of unsewn fabric gives the child's local bulk direction.
    # For a rim it points along the tube, even when the full piece curves away.
    child_faces = mesh.faces[np.isin(mesh.faces, source).any(axis=1)]
    neighbors = np.setdiff1d(child_faces, source)
    bulk = xyz[neighbors].mean(axis=0) - origin if neighbors.size else np.zeros(3)
    faces = mesh.faces[np.isin(mesh.faces, target).any(axis=1)]
    p, q, r = xyz[faces].transpose(1, 0, 2)
    normals = np.cross(q - p, r - p)
    outward = normals.sum(axis=0)
    if np.linalg.norm(outward) <= 1e-8 * np.linalg.norm(normals, axis=1).sum():
        warnings.append(f"{name}: ambiguous parent surface normal at seam")
        if len(normals):
            outward = normals[np.argmax(np.linalg.norm(normals, axis=1))]

    point = s[0] <= 1e-12 * len(a) * scale**2
    # A shallow arc is just as rotation-sensitive as a straight line.
    # Its tiny curvature can flip a whole part when the growth seed changes.
    if point or s[1] <= 0.025 * s[0]:
        # SVD determines only a line here. Complete the frame locally so a
        # LAPACK-dependent null space cannot decide which side the part is on.
        if point:
            left = xyz[source[0, 1]] - xyz[source[0, 0]]
            right = xyz[target[0, 1]] - xyz[target[0, 0]]
            mode = "point"
        else:
            left, right = u[:, 0], vt[0]
            mode = "straight"
        warnings.append(f"{name}: {mode} seam leaves rotation underconstrained")
        child, weak_child = _frame(left, bulk)
        parent, weak_parent = _frame(right, outward)
        if weak_child or weak_parent:
            warnings.append(f"{name}: ambiguous seam orientation, used a fallback axis")
        rotation = parent @ child.T
    else:
        # Kabsch fit. Correct a mirrored solution along the weakest direction.
        if np.linalg.det(vt.T @ u.T) < 0:
            vt[-1] *= -1
        rotation = vt.T @ u.T
        if np.dot(rotation @ bulk, outward) < -0.1 * np.linalg.norm(
            bulk
        ) * np.linalg.norm(outward):
            warnings.append(
                f"{name}: seam order places the child inward, check winding or set a pose"
            )
    gaps = (a - origin) @ rotation.T + destination - b
    if np.sqrt(np.mean(np.sum(gaps**2, axis=1))) > 0.25 * scale:
        warnings.append(f"{name}: rigid seam fit leaves gaps over a quarter stitch RMS")
    xyz[part] = (xyz[part] - origin) @ rotation.T + destination


def align(mesh, x, poses=None):
    """Return a copy of the aligned positions and a tuple of diagnostic strings.

    Each optional pose maps a named piece's independent positions to world
    coordinates, with column-vector convention and translation in model units.
    Unposed roots keep their independent positions. Child anchors are stitch
    top-edge midpoints. Cycles need a deterministic seed for initialization,
    but all pairs remain in the topology for the joint mechanical solve.
    """
    xyz = np.array(x, dtype=float, copy=True)
    if xyz.shape != (len(mesh.vertex_parts), 3) or not np.isfinite(xyz).all():
        raise ValueError("expected finite 3D positions for all mesh vertices")
    topo = mesh.topology
    indices = {part.name: i for i, part in enumerate(topo.parts)}
    poses = {} if poses is None else poses
    if not isinstance(poses, Mapping):
        raise TypeError("poses must map part names to 4x4 rigid transforms")
    for name, value in poses.items():
        if name not in indices:
            raise ValueError(f"unknown part in poses: {name!r}")
        transform = _pose(name, value)
        part = mesh.vertex_parts == indices[name]
        xyz[part] = xyz[part] @ transform[:3, :3].T + transform[:3, 3]

    by_child = {}
    for seam in topo.seams:
        for child, parent in seam.pairs:
            name = topo.stitches[child].part
            if name != topo.stitches[parent].part:
                by_child.setdefault(name, []).append((child, parent))

    warnings = []
    pending = {
        name: by_child[name]
        for name in indices
        if name in by_child and name not in poses
    }
    while pending:
        for name, pairs in pending.items():
            if all(topo.stitches[p].part not in pending for _, p in pairs):
                if not _wrap_wall(mesh, xyz, indices[name], pairs):
                    _place(
                        mesh,
                        xyz,
                        mesh.vertex_parts == indices[name],
                        name,
                        pairs,
                        warnings,
                    )
                break
        else:
            # Prefer a link to an already placed piece when breaking a cycle.
            name = next(iter(pending))
            for candidate, pairs in pending.items():
                ready = [
                    pair for pair in pairs if topo.stitches[pair[1]].part not in pending
                ]
                if ready:
                    name = candidate
                    _place(
                        mesh,
                        xyz,
                        mesh.vertex_parts == indices[name],
                        name,
                        ready,
                        warnings,
                    )
                    break
            warnings.append(
                f"{name}: cyclic seam dependencies, deferred remaining ties to joint solve"
            )
        del pending[name]
    return xyz, tuple(warnings)
