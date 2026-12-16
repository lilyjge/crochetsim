# Python API and experiments

Import `crochetsim as cs`. The compiler and its immutable records have no dependency on the numerical engine. Mesh building, simulation and rendering are independently callable. Arrays use zero-based NumPy indices. Pattern line, column, course and within-course indices start at one.

## Execution and geometry

```python
from pathlib import Path
import crochetsim as cs

source = Path("examples/bowl.crochet").read_text()
program = cs.parse(source)
top = cs.compile(program)
prefix = top.prefix(4)
mesh = cs.make_mesh(top, cs.Material(width=0.005, height=0.005))
result = cs.simulate(mesh, seed=0)
```

`compile` also accepts a string. See the [language guide](language.md) for repeats, typed edits and diagnostics. `cs.validate(source)` returns a first-error report without starting the solver. A syntactically or semantically invalid pattern raises `PatternError` through `parse` or `compile`. An executable program can still raise `ModelError` during meshing or simulation. For example a chain on its own has no shell surface.

A compiled course's `ids` are its output loops in working order. Follow `previous` for yarn order and `parents` for insertion targets. `prefix(n)` counts courses across parts. Solving that prefix creates a new equilibrium. Highlighting a course in the workbench displays it in the complete equilibrium.

| Value | Meaning |
|---|---|
| `result.positions` | Vertex positions, N × 3 in metres |
| `result.anchors` | Top-edge midpoints, one per stitch, in metres |
| `result.volumes` | Signed cubic metres by explicitly closed part. Inspect intersections before use |
| `mesh.top_edges` | Two vertex indices per stitch, in working direction |
| `mesh.faces`, `mesh.face_stitches` | Triangles and their representative stitch IDs. The central increase triangle uses its first output |
| `mesh.auxiliary` | True on magic-ring, transition and cinch proxy faces |
| `mesh.basis`, `mesh.areas` | Inverse reference edge matrices and reference areas in m² |
| `mesh.hinges`, `mesh.hinge_faces` | Directed edge and two opposite vertices, plus incident triangle indices |
| `mesh.vertex_parts`, `mesh.face_parts` | Indices into `top.parts` |
| `mesh.seam_edges` | S × 4 vertex indices, the two edge endpoints on each side of a stitch pair |

Treat returned mesh arrays as read-only. Rebuild after an edit or a change of gauge. Use `make_mesh(top, diagonal_phase=1)` to flip the ordinary quad diagonals in a sensitivity check.

## Mechanical experiments

`simulate(topology, material=None, loads=None, *, seed=0, initial=None, poses=None, max_iterations=1200, tolerance=2e-6)` accepts a compiled topology or a prepared mesh. The tolerance is in newtons. A mesh fixes its material. `seed` controls construction and buckling perturbations. Identical inputs and library versions are the reproducibility target. Local minima and floating-point reductions can change results across environments.

- Use `initial=prior_result` to continue from a related equilibrium with matching top-edge indexing, or pass an explicit finite N × 3 position array. Initial arrays are copied. Vertex correspondence for raw arrays is the caller's responsibility. A large edit should normally use a fresh solve. A warm start can select a different equilibrium.
- `poses` maps part names to proper 4 × 4 column-vector rigid transformations of independently relaxed geometry, with translation in metres. This overrides automatic placement for those parts. Poses initialize the solve and do not constrain it. They are mutually exclusive with `initial`.
- `Loads(pins=..., displacements=..., forces=..., gravity=..., pressure=...)` takes pinned vertex IDs, dictionaries mapping vertex IDs to prescribed 3D offsets in metres or external forces in newtons, an acceleration vector in m/s², and a dictionary of nonnegative pascals by closed part name. Constraints act on all three coordinates. The same vertex cannot be both pinned and displaced.
- With `initial`, all offsets and pins refer to those supplied positions. Reusing a displaced result as the next reference accumulates offsets. Without `initial`, the reference for prescribed motion is the independently relaxed, aligned configuration before sewing. To load a sewn object from its sewn pose, pass the unloaded assembly as `initial`. Supply supports for unbalanced forces. Two adjacent vertex columns make a better clamp than a hinge-like single line.

A displacement-controlled test stretches the swatch by 2% along its courses.

```python
import numpy as np
from pathlib import Path
import crochetsim as cs

sheet = cs.simulate(cs.compile(Path("examples/swatch.crochet").read_text()))
x = sheet.positions[:, 0]
left = tuple(np.flatnonzero(np.isclose(x, x.min())))
right = np.flatnonzero(np.isclose(x, x.max()))
dx = 0.02 * np.ptp(x)
load = cs.Loads(pins=left, displacements={i: (dx, 0, 0) for i in right})
trial = cs.simulate(sheet.mesh, initial=sheet, loads=load)
d = trial.diagnostics
assert d.converged and not d.intersections.size
print("right grip force in N", d.reactions[right, 0].sum())
```

The expected grip force is about 0.066 N for the default 40 mm-wide cross section. This is a check of the constitutive law. See [calibration](calibration.md) before comparing it to a sample.

### Reading the solution

`diagnostics.converged` tests the largest absolute free gradient component against the requested tolerance and checks for finite energies and degenerate faces. `message` is the optimizer's final termination reason. `iterations` sums global load stages, excluding construction and independent prealignment. `timings` on the result contains elapsed seconds.

- `energies` separates stretch including the area guard, shear, bend, seam, pressure potential and external potential in joules. Signed external potentials can be negative.
- `strain` holds per-face Green strain components `[E11,E22,2E12]`, `angles` holds signed hinge angles in radians, and `area_ratio` is current over reference area.
- `max_residual` is the largest absolute free force component in N. `residual_forces` contains those force vectors with zeros on prescribed coordinates. `reactions` gives the force applied by the supports, with zeros on free coordinates.
- `seam_gaps` is the distance in metres between paired midpoints, `seam_forces` the force on each left anchor in N. The right side receives the opposite force. Rows follow the declared seam and pair order.
- `intersections` contains pairs of triangle indices. Non-neighbor touches count, including between separately sewn surfaces. Look up `mesh.face_stitches[d.intersections]` to locate them. The check excludes ordinary shared edges and vertices. It does not detect contacts between visual strands or collisions that occurred earlier in optimization.

## Rendering and picking

```python
from pathlib import Path
import numpy as np
import crochetsim as cs

r = cs.simulate(cs.compile(Path("examples/ruffle.crochet").read_text()))
scene = cs.build_scene(r, mode="yarn", color=(78, 120, 166))
view = cs.render_scene(scene, cs.Camera(width=800, height=600, elevation=30))
y, x = np.argwhere(view.ids >= 0)[0]
st = r.topology.stitches[view.ids[y, x]]
print(st.line, st.column, st.end_column, st.repeat_path)
detail = cs.render(r, mode="mesh", selected=[st.id])
```

`render` combines `build_scene` and `render_scene`. Reuse a scene for multiple views. `color` takes either one RGB triple in 0–255 or one per stitch. `yarn_radius` is in metres, default 0.17 times the smaller gauge dimension. `light` is a camera-relative direction (right, up, toward viewer). `background` is an RGB triple. A frame provides `rgb` (uint8), `ids` (−1 background), `depth` (metres, +∞ background), `metres_per_pixel`, `eye` and `save(path)`.

The camera is orthographic. Azimuth starts on −Y and advances toward +X. Elevation starts at the XY plane. Angles are degrees. By default each view is fitted to its projected bounds. Set the same `target=(x,y,z)`, `span` (vertical metres at unit zoom), `zoom` and resolution to compare physical sizes. The axial eye distance is fitted, so use `eye` when reconstructing world points.

| Mode | Display |
|---|---|
| `yarn` | Approximate spline strands with depth shading |
| `mesh` | Faceted mechanical surface and triangulation |
| `graph` | Working order in blue, parent attachments in brown, seams in red |
| `strain` | Largest absolute stored strain component per face, blue at zero, gold at 0.125 and red at 0.25 or higher |
| `bend` | Largest absolute hinge angle incident on a face vertex, blue at zero, gold at 30° and red from 60° |

The overlays include lighting and saturate at the stated limits. Read the arrays for measurements.

For mixed posts, set `Material(hdc_ratio=1.5, dc_ratio=2, tr_ratio=3, slst_ratio=0.4)` to adjust their heights relative to the base gauge. The default renderer reads operation colors. An explicit RGB triple or per-stitch array overrides them. `mesh.rest_angles` stores signed hinge targets in radians. Fold springs follow explicit seam pairs in `mesh.seam_edges`.

For a compression-only fill trial on a closed, intersection-free shell named body, start at its unloaded equilibrium.

```python
target = 1.1 * result.volumes["body"]
filled = cs.simulate(result.mesh, initial=result, loads=cs.Loads(stuffing={"body": target}))
```

The target is in cubic metres. Set `Loads(contact_distance=0.001)` to enable approximate vertex contact at 1 mm. Both loads default to off. See [mechanics](mechanics.md) for the force laws and contact limitations.

### Nonlinear fiberfill

```python
from pathlib import Path
import crochetsim as cs

toy = cs.compile(Path("examples/sewn.crochet").read_text())
empty = cs.simulate(toy)
load = cs.Loads(fiberfill={"body": 65e-6, "head": 95e-6})
filled = cs.simulate(empty.mesh, initial=empty, loads=load)
d = filled.diagnostics
print(d.fill_volumes, d.fill_pressures, d.energies["fiberfill"])
print(d.converged, d.max_residual, len(d.intersections))
```

The Python API uses cubic metres of uncompressed filling. Each key names a cinched piece or a fully sewn round rim. The sample uses 65 and 95 mL. `fill_volumes` includes virtual closures in m³. `result.volumes` continues to report only cinched parts. `fill_pressures` gives the bulk contribution in Pa. The energy in J also includes local compression. Choose either `stuffing` or `fiberfill` per piece. See [chamber assumptions](mechanics.md#fiberfill-chambers).

Use `Loads(surface_distance=0.0003)` for 0.3 mm of [surface clearance](mechanics.md#surface-clearance). Set `Sew.angle` to signed integer degrees for a soft [attachment angle](language.md#attachment-angles). Both options default to disabled.
