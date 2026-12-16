"""Quasi-static construction, assembly and equilibrium in SI units."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .assembly import _join_groups, align, closure_edges
from .conditioning import AssemblyCoordinates
from .contact import SurfaceContact
from .energy import evaluate
from .fill import chambers
from .language import Topology
from .mesh import Material, Mesh, ModelError, make_mesh
from .orientation import SewingAngle


@dataclass(frozen=True)
class Loads:
    """Vertex numbers refer to Mesh. All frames are world coordinates, SI units."""

    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    forces: dict = field(default_factory=dict)
    pins: tuple[int, ...] = ()
    displacements: dict = field(default_factory=dict)
    pressure: dict[str, float] = field(default_factory=dict)
    stuffing: dict[str, float] = field(default_factory=dict)
    contact_distance: float = 0.0
    fiberfill: dict[str, float] = field(default_factory=dict)
    surface_distance: float = 0.0


@dataclass
class Diagnostics:
    converged: bool
    message: str
    iterations: int
    max_residual: float
    energies: dict[str, float]
    reactions: np.ndarray
    residual_forces: np.ndarray
    strain: np.ndarray
    angles: np.ndarray
    seam_gaps: np.ndarray
    seam_forces: np.ndarray
    area_ratio: np.ndarray
    intersections: np.ndarray
    warnings: tuple[str, ...]
    fill_volumes: dict[str, float] = field(default_factory=dict)
    fill_pressures: dict[str, float] = field(default_factory=dict)


@dataclass
class Result:
    mesh: Mesh
    positions: np.ndarray
    diagnostics: Diagnostics
    timings: dict[str, float]
    seed: int

    @property
    def topology(self):
        return self.mesh.topology

    @property
    def anchors(self):
        return self.mesh.anchors(self.positions)

    @property
    def volumes(self):
        return self.mesh.volumes(self.positions)


def _unit(v):
    return v / np.maximum(1e-30, np.linalg.norm(v, axis=-1, keepdims=True))


def _penalties(mesh, x, grad, loads, factor):
    """Compression-only bulk fill and a sampled, frictionless contact penalty."""
    fill = contact = 0.0
    if loads.stuffing:
        volumes = mesh.volumes(x)
        for pi, part in enumerate(mesh.topology.parts):
            if part.name not in loads.stuffing:
                continue
            target = loads.stuffing[part.name]
            deficit = max(0.0, target - volumes[part.name])
            pressure = factor * mesh.material.bulk_modulus * deficit / target
            fill += 0.5 * pressure * deficit
            faces = mesh.faces[mesh.face_parts == pi]
            a, b, c = (x[faces] - x[faces[0, 0]]).transpose(1, 0, 2)
            for ids, u, v in zip(faces.T, (b, c, a), (c, a, b)):
                np.add.at(grad, ids, (-pressure / 6) * np.cross(u, v))
    if loads.contact_distance:
        # Edge neighbors already share a stretch energy. Exclude them from contact.
        pairs = cKDTree(x).query_pairs(loads.contact_distance, output_type="ndarray")
        if len(pairs):
            keys = pairs[:, 0] * len(x) + pairs[:, 1]
            i, j = pairs[~np.isin(keys, mesh.neighbor_keys)].T
            diff = x[i] - x[j]
            dist = np.linalg.norm(diff, axis=1)
            overlap = loads.contact_distance - dist
            stiffness = factor * mesh.material.contact_stiffness
            contact = 0.5 * stiffness * np.dot(overlap, overlap)
            force = (stiffness * overlap)[:, None] * _unit(diff)
            np.add.at(grad, i, -force)
            np.add.at(grad, j, force)
    return fill, contact


def _minimize(
    mesh,
    x,
    free,
    pressure,
    forces,
    seam_k,
    iters,
    tol,
    loads=None,
    factor=1.0,
    potentials=(),
):
    """Scale lengths and energy so the tolerances have no hidden dependence on gauge."""
    mat = mesh.material
    w = mat.width
    scale = max(mat.course_stiffness, mat.wale_stiffness) * w * w

    if not np.any(free):
        return 0, "All vertices prescribed"
    coords = (
        AssemblyCoordinates(mesh, free, seam_k)
        if seam_k and len(mesh.seam_edges)
        else None
    )
    origin = x[free].copy() if coords else None

    def objective(y):
        if coords:
            x[free] = origin + w * coords.displacement(y.reshape(-1, 3))
        else:
            x[free] = y.reshape(-1, 3) * w
        energies, grad, _, _ = evaluate(
            x,
            mesh.faces,
            mesh.basis,
            mesh.hinges,
            mesh.weights,
            mesh.seam_edges,
            seam_k,
            pressure,
            forces,
            mat,
            mesh.rest_angles,
        )
        total = energies.sum()
        if loads is not None and (loads.stuffing or loads.contact_distance):
            total += sum(_penalties(mesh, x, grad, loads, factor))
        for potential in potentials:
            total += potential.apply(x, grad, factor)
        g = grad[free]
        if coords:
            g = coords.gradient(g)
        return total / scale, g.ravel() * (w / scale)

    initial = np.zeros(origin.size) if coords else x[free].ravel() / w
    opt = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": iters,
            "ftol": 1e-15,
            "gtol": tol * w / scale * (0.25 if coords else 1.0),
            "maxcor": 24 if coords else 12,
            "maxls": 32,
        },
    )
    if coords:
        x[free] = origin + w * coords.displacement(opt.x.reshape(-1, 3))
    else:
        x[free] = opt.x.reshape(-1, 3) * w
    return opt.nit, str(opt.message)


def _extend(x, mesh, strip, previous, rng, spiral):
    """Transport the frontier along local outward co-normals. No global axis of growth."""
    ids = strip.lower
    a, b, c = x[mesh.faces[previous.face_start : previous.face_stop]].transpose(1, 0, 2)
    normals = np.zeros_like(x)
    n = np.cross(b - a, c - a)
    for col in range(3):
        np.add.at(normals, mesh.faces[previous.face_start : previous.face_stop, col], n)
    N = _unit(normals[ids])
    V = x[ids]
    tangents = _unit(np.diff(V, axis=0))
    tangents = _unit(
        np.vstack([tangents[0], tangents]) + np.vstack([tangents, tangents[-1]])
    )
    if ids[0] == ids[-1]:
        tangents[0] = tangents[-1] = _unit(tangents[0] + tangents[-1])
    out = _unit(np.cross(N, tangents))
    # The perturbation breaks planar stationary points. The optimizer is free to undo it.
    tilt = 0.24 + rng.normal(0, 0.045, len(V))
    projected = V + strip.rise * (
        np.cos(tilt[:, None]) * out - np.sin(tilt[:, None]) * N
    )
    s = strip.sample
    i = np.minimum(s.astype(int), len(V) - 2)
    alpha = (s - i)[:, None]
    seed = projected[i] * (1 - alpha) + projected[i + 1] * alpha
    if spiral:
        # The tip already exists. Smooth the transition into the next few attachments.
        seed += (V[-1] - seed[0]) * np.exp(-s[:, None] / 1.5)
        x[strip.upper[1:]] = seed[1:]
    else:
        x[strip.upper] = seed


def _initialize(mesh, seed):
    """Grow each component, minimizing only a moving band of recent faces."""
    x = np.zeros((mesh.n_vertices, 3))
    rng = np.random.default_rng(seed)
    w, h = mesh.material.width, mesh.material.height
    hmax = mesh.hinges.max(axis=1)
    for part, strips in zip(mesh.topology.parts, mesh.strips):
        spiral = part.mode == "spiral"
        for row, s in enumerate(strips):
            if s.kind == "chain":
                x[s.upper, 0] = (np.arange(len(s.upper)) - (len(s.upper) - 1) / 2) * w
                continue
            if s.kind == "oval":
                x[s.start : s.stop, :2] = s.oval_xy
            elif s.kind == "mr":
                n = len(s.upper) - 1
                t = -np.arange(n) * (2 * np.pi / n)
                x[s.upper[:-1], :2] = (
                    np.column_stack([np.cos(t), np.sin(t)])
                    * w
                    / (2 * np.sin(np.pi / n))
                )
                if spiral:
                    a, b = x[s.upper[0]], x[s.upper[-2]]
                    x[s.upper[-1]] = (
                        a
                        + (b - a) * h * h / (2 * w * w)
                        + _unit(a + b) * h * np.sqrt(1 - (h / (2 * w)) ** 2)
                    )
                if abs(np.linalg.norm(x[s.upper[0]]) - h) > 1e-10 * w:
                    x[s.start, 2] = 0.16 * h
            elif s.kind == "cinch":
                if s.start != s.stop:
                    rim = x[s.lower[1:] if spiral else s.lower[:-1]]
                    normal = _unit(
                        np.cross(
                            rim - rim.mean(0), np.roll(rim, -1, axis=0) - rim.mean(0)
                        ).sum(0)
                    )
                    x[s.start] = rim.mean(0) + 0.2 * h * normal
            elif part.mode == "flat":
                curve = x[s.lower]
                x[s.upper, 0] = (np.arange(len(s.upper)) - (len(s.upper) - 1) / 2) * w
                x[s.upper, 1] = curve[:, 1].mean() + s.rise
                if (
                    len(s.upper) == len(s.lower)
                    and np.all(curve[:, 2] == 0)
                    and all(
                        mesh.topology.stitches[k].kind == "sc"
                        and mesh.topology.stitches[k].loop == "both"
                        for k in part.courses[row].ids
                    )
                ):
                    continue
                x[s.upper, 2] = rng.normal(0, 0.015 * h, len(s.upper))
            else:
                _extend(x, mesh, s, strips[row - 1], rng, spiral and s.kind != "fold")

            # Last three courses can move. Include all adjacent hinges, even those
            # opposite the inner fixed edge of the band.
            first = strips[max(0, row - 2)]
            f = slice(first.face_start, s.face_stop)
            active = (hmax >= first.start) & (mesh.hinge_faces[:, 0] < s.face_stop)
            band = replace(
                mesh,
                faces=mesh.faces[f],
                basis=mesh.basis[f],
                hinges=mesh.hinges[active],
                weights=mesh.weights[active],
                rest_angles=mesh.rest_angles[active],
                seam_edges=mesh.seam_edges[:0],
            )
            free = np.zeros(len(x), bool)
            free[first.start : s.stop] = True
            _minimize(
                band,
                x,
                free,
                np.zeros(len(band.faces)),
                np.zeros_like(x),
                0.0,
                140,
                1e-5,
            )

            # At a spiral seam an entire new triangle can be made of old points.
            # An exactly straight turn has no well-defined normal for bending.
            if spiral and row + 1 < len(strips):
                next_strip = strips[row + 1]
                a, b, tip = s.upper[0], s.upper[1], s.upper[-1]
                if set(mesh.faces[next_strip.face_start]) == {a, b, tip}:
                    cross = np.cross(x[b] - x[a], x[tip] - x[a])
                    if np.linalg.norm(cross) < 0.03 * w * h:
                        incident = mesh.faces[s.face_start : s.face_stop]
                        p, q, r = x[
                            incident[np.any(incident == tip, axis=1)]
                        ].transpose(1, 0, 2)
                        x[tip] -= 0.2 * h * _unit(np.cross(q - p, r - p).sum(0))
    return x


def _vector(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ModelError("Expected a finite 3-vector")
    return a


def _loads(mesh, loads):
    n = mesh.n_vertices
    ids = (*loads.pins, *loads.displacements, *loads.forces)
    if any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or not 0 <= i < n
        for i in ids
    ):
        raise ModelError("Load or constraint vertex outside the mesh")
    if set(loads.pins).intersection(loads.displacements):
        raise ModelError("Pinned vertices cannot also have prescribed displacements")
    free = np.ones(n, bool)
    free[list(loads.pins)] = False
    delta = np.zeros((n, 3))
    for i, v in loads.displacements.items():
        free[i] = False
        delta[i] = _vector(v)
    mass = np.bincount(
        mesh.faces.ravel(), weights=np.repeat(mesh.areas / 3, 3), minlength=n
    )
    forces = (mass * mesh.material.density)[:, None] * _vector(loads.gravity)
    for i, force in loads.forces.items():
        forces[i] += _vector(force)
    pressure = np.zeros(len(mesh.faces))
    closed = {p.name: i for i, p in enumerate(mesh.topology.parts) if p.cinched}
    if any(
        not np.isfinite(d) or d < 0
        for d in (loads.contact_distance, loads.surface_distance)
    ):
        raise ModelError("Contact distance must be finite and nonnegative")
    for name, target in loads.stuffing.items():
        if name not in closed or not np.isfinite(target) or target <= 0:
            raise ModelError(
                "Stuffing requires a cinched piece and positive finite volume"
            )
    for name, value in loads.pressure.items():
        if name not in closed or not np.isfinite(value) or value < 0:
            raise ModelError(
                "Pressure requires a named cinched piece and a finite nonnegative value"
            )
        pressure[mesh.face_parts == closed[name]] = value
    # No quasi-static equilibrium under unbalanced external forces on a free component.
    groups = [{p.name} for p in mesh.topology.parts]
    for seam in mesh.topology.seams:
        names = {mesh.topology.stitches[k].part for k in seam.pairs[0]}
        groups = [g for g in groups if not g.intersection(names)] + [
            set.union(*(g for g in groups if g.intersection(names)))
        ]
    for group in groups:
        mask = np.isin(
            mesh.vertex_parts,
            [i for i, p in enumerate(mesh.topology.parts) if p.name in group],
        )
        if free[mask].all() and np.linalg.norm(forces[mask].sum(0)) > 1e-12:
            raise ModelError("Unbalanced load on a free assembly, supply supports")
    return free, delta, forces, pressure


def _seed_buckling(mesh, x, free, delta, forces, rng):
    """Break the reflection symmetry of a planar patch loaded in compression."""
    for pi, part in enumerate(mesh.topology.parts):
        if part.mode != "flat":
            continue
        part_mask = mesh.vertex_parts == pi
        moving = part_mask & free
        grip = part_mask & ~free
        if not np.any(moving):
            continue
        # Negative in-plane work for an affine dilation indicates compression.
        # Test all directions, including principal directions of simple shear.
        a, b, c = x[mesh.faces[mesh.strips[pi][1].face_start]]
        normal = _unit(np.cross(b - a, c - a))
        if np.ptp(x[part_mask] @ normal) > mesh.material.width * 0.025:
            continue
        plane = np.eye(3) - np.outer(normal, normal)
        for mask, vectors in ((grip, delta), (part_mask, forces)):
            if not np.any(vectors[mask]):
                continue
            cloud = x[mask]
            work = plane @ ((cloud - cloud.mean(0)).T @ vectors[mask]) @ plane
            if np.linalg.eigvalsh(work + work.T)[0] < -1e-14:
                x[moving] += normal * rng.normal(
                    0.01 * mesh.material.height,
                    0.005 * mesh.material.height,
                    (moving.sum(), 1),
                )
                break


def _check_pressure(mesh, x, pressure, hits):
    for pi, p in enumerate(mesh.topology.parts):
        if not np.any(pressure[mesh.face_parts == pi]):
            continue
        if np.any(
            (mesh.face_parts[hits[:, 0]] == pi) & (mesh.face_parts[hits[:, 1]] == pi)
        ):
            raise ModelError(f"{p.name}: self-intersecting shell cannot carry pressure")
        a, b, c = x[mesh.faces[mesh.face_parts == pi]].transpose(1, 0, 2)
        if np.any(
            np.linalg.norm(np.cross(b - a, c - a), axis=1)
            <= 1e-8 * mesh.areas[mesh.face_parts == pi]
        ):
            raise ModelError(f"{p.name}: degenerate pressure surface")
        if mesh.volumes(x)[p.name] <= 0:
            raise ModelError(f"{p.name}: inverted or zero-volume pressure surface")


def simulate(
    topology: Topology | Mesh,
    material: Material | None = None,
    loads: Loads | None = None,
    *,
    seed=0,
    initial=None,
    poses=None,
    max_iterations=1200,
    tolerance=2e-6,
) -> Result:
    """Find equilibrium. 'initial' is a compatible Result or an explicit vertex array in metres."""
    from .intersections import intersections

    start = perf_counter()
    if max_iterations < 1 or tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError(
            "Expected positive iteration limit and finite positive tolerance"
        )
    if isinstance(topology, Mesh):
        mesh = topology
        if material is not None and mesh.material != material:
            raise ModelError("Rebuild the mesh to change material")
    else:
        mesh = make_mesh(topology, material or Material())
    mat = mesh.material
    loads = loads or Loads()
    free, delta, forces, pressure = _loads(mesh, loads)
    if loads.stuffing.keys() & loads.fiberfill.keys():
        raise ModelError("Use one stuffing model per part")
    fillers = chambers(mesh, loads.fiberfill)
    extras = [
        ("sewing_angle", SewingAngle(mesh, s))
        for s in mesh.topology.seams
        if s.angle is not None
    ]
    if loads.surface_distance:
        extras.append(("surface_contact", SurfaceContact(mesh, loads.surface_distance)))
    # Point links allow free rotation. With no external references, choose
    # their orientation again once the connected pieces have relaxed.
    groups = (
        []
        if free.all()
        and not poses
        and not np.any(forces)
        and not extras
        and not loads.contact_distance
        else None
    )
    checked = pressure.copy()
    for pi, part in enumerate(mesh.topology.parts):
        if part.name in loads.stuffing:
            checked[mesh.face_parts == pi] = 1.0
    timings = {"mesh": perf_counter() - start}
    warnings = []
    elapsed_check = 0.0
    cumulative = 0
    with threadpool_limits(limits=1, user_api="blas"):
        t = perf_counter()
        if initial is None:
            x = _initialize(mesh, seed)
            if (
                len(mesh.topology.parts) > 1
                or poses
                or not free.all()
                or np.any(checked)
            ):
                _minimize(
                    mesh,
                    x,
                    np.ones(len(x), bool),
                    np.zeros_like(pressure),
                    np.zeros_like(x),
                    0.0,
                    max_iterations,
                    tolerance,
                )
                # Fold springs close the two layers before we fit the resulting
                # edge to another piece. User seams still ramp in the joint solve.
                folds = closure_edges(mesh)
                if len(folds):
                    folded = replace(mesh, seam_edges=folds)
                    parts = np.unique(mesh.vertex_parts[folded.seam_edges])
                    _minimize(
                        folded,
                        x,
                        np.isin(mesh.vertex_parts, parts),
                        np.zeros_like(pressure),
                        np.zeros_like(x),
                        mat.seam_stiffness,
                        min(max_iterations, 400),
                        tolerance,
                    )
                x, messages = align(mesh, x, poses, point_groups=groups)
                warnings.extend(messages)
        else:
            if poses:
                raise ModelError("Supply either poses or explicit initial positions")
            if isinstance(initial, Result):
                if not np.array_equal(mesh.top_edges, initial.mesh.top_edges):
                    raise ModelError(
                        "Warm start requires matching stitch vertex indexing"
                    )
                initial = initial.positions
            x = np.array(initial, dtype=float, order="C", copy=True)
            if x.shape != (mesh.n_vertices, 3) or not np.isfinite(x).all():
                raise ModelError("Warm start needs finite positions for every vertex")
        timings["initialization"] = perf_counter() - t
        for chamber in fillers:
            chamber.measure(x, check=True)
            if len(chamber.rim):
                warnings.append(f"{chamber.name}: virtual closure across sewn rim")
        ref = x.copy()
        t = perf_counter()
        if np.any(checked):
            _check_pressure(mesh, x, checked, intersections(x, mesh.faces))
            elapsed_check += perf_counter() - t
        factors = (
            (0.1, 0.4, 1.0)
            if (
                len(mesh.seam_edges)
                or extras
                or fillers
                or loads.contact_distance
                or np.any(checked)
                or np.any(delta)
                or np.any(forces)
            )
            else (1.0,)
        )
        rng = np.random.default_rng(seed)
        joint = mesh
        if groups:
            # A free assembly connected by exactly one point can always align
            # that pair with zero force. Eliminate those springs while solving.
            tacks = {(a, b) for _, _, a, b in groups}
            keep = np.ones(len(mesh.seam_edges), dtype=bool)
            pairs = (pair for seam in mesh.topology.seams for pair in seam.pairs)
            for j, pair in enumerate(pairs):
                if pair in tacks:
                    keep[j] = False
            joint = replace(mesh, seam_edges=mesh.seam_edges[keep])
        for factor in factors:
            if np.any(delta) or np.any(forces):
                _seed_buckling(mesh, x, free, delta, forces, rng)
            x[~free] = ref[~free] + factor * delta[~free]
            steps, message = _minimize(
                joint,
                x,
                free,
                pressure * factor,
                forces * factor,
                mat.seam_stiffness * factor,
                max_iterations if factor == 1 else min(160, max_iterations),
                tolerance if factor == 1 else tolerance * 5,
                loads,
                factor,
                (*fillers, *(term for _, term in extras)),
            )
            cumulative += steps
            if groups and factor == 1.0:
                for group in groups:
                    _join_groups(mesh, x, *group)
            if not np.isfinite(x).all():
                raise ModelError("Numerical failure, non-finite vertex coordinates")
            for chamber in fillers:
                chamber.measure(x, check=True)
            if np.any(checked) and factor != 1.0:
                check = perf_counter()
                _check_pressure(mesh, x, checked, intersections(x, mesh.faces))
                elapsed_check += perf_counter() - check
        timings["solve"] = perf_counter() - t - elapsed_check
    t = perf_counter()
    hits = intersections(x, mesh.faces)
    _check_pressure(mesh, x, checked, hits)
    timings["intersections"] = elapsed_check + perf_counter() - t
    energies, g, strain, angles = evaluate(
        x,
        mesh.faces,
        mesh.basis,
        mesh.hinges,
        mesh.weights,
        mesh.seam_edges,
        mat.seam_stiffness,
        pressure,
        forces,
        mat,
        mesh.rest_angles,
    )
    fill, contact = _penalties(mesh, x, g, loads, 1.0)
    fiber_energy = sum(c.apply(x, g, 1.0) for c in fillers)
    extra_energy = {}
    for name, term in extras:
        extra_energy[name] = extra_energy.get(name, 0.0) + term.apply(x, g, 1.0)
    residual = float(np.abs(g[free]).max(initial=0.0))
    unbalanced = -g
    unbalanced[~free] = 0.0
    g[free] = 0.0
    a, b, c = x[mesh.faces].transpose(1, 0, 2)
    area_ratio = np.linalg.norm(np.cross(b - a, c - a), axis=1) / (2 * mesh.areas)
    seam = x[mesh.seam_edges]
    diff = (seam[:, 0] + seam[:, 1] - seam[:, 2] - seam[:, 3]) * 0.5
    if len(hits):
        warnings.append(
            f"{len(hits)} touching or intersecting face pairs (including possible seam contacts)"
        )
    if area_ratio.min() < 0.25:
        warnings.append("Compressed triangles in numerical guard region")
    if np.any(checked) and np.any((area_ratio < 0.25) & (checked > 0)):
        raise ModelError("Collapsed pressure surface")
    converged = (
        residual <= tolerance
        and area_ratio.min() > 1e-8
        and np.all(np.isfinite(energies))
        and np.isfinite(fiber_energy + fill + contact + sum(extra_energy.values()))
    )
    if not converged:
        warnings.append("Equilibrium tolerance or mesh quality check failed")
    terms = dict(
        zip(
            ("stretch", "shear", "bend", "seam", "pressure", "external"),
            map(float, energies),
        )
    )
    terms.update(extra_energy)
    if fillers:
        terms["fiberfill"] = fiber_energy
        for chamber in fillers:
            if np.any(area_ratio[mesh.face_parts == chamber.index] < 0.25):
                raise ModelError(f"{chamber.name}: collapsed fiberfill surface")
    if loads.stuffing:
        terms["stuffing"] = float(fill)
    if loads.contact_distance:
        terms["contact"] = float(contact)
    d = Diagnostics(
        bool(converged),
        message,
        cumulative,
        residual,
        terms,
        g,
        unbalanced,
        strain,
        angles,
        np.linalg.norm(diff, axis=1),
        -mat.seam_stiffness * diff,
        area_ratio,
        hits,
        tuple(warnings),
    )
    for chamber in fillers:
        volume, _ = chamber.measure(x)
        d.fill_volumes[chamber.name] = volume
        d.fill_pressures[chamber.name] = chamber.pressure(volume)
    timings["total"] = perf_counter() - start
    return Result(mesh, x, d, timings, seed)
