# Verification and measured performance

These are numerical checks of the implementation with demonstration material values. No fabrication or external material validation was performed.

## Reproduce

Run from the installed project root. Install the GUI extra to include workbench tests. The Qt tests use the offscreen platform. Use an empty temporary Numba cache to include first-time compilation in the benchmark.

```sh
python -m pytest -q
ruff check crochetsim tests benchmarks
ruff format --check crochetsim tests benchmarks
NUMBA_CACHE_DIR="$(mktemp -d)" python benchmarks/performance.py --repeats 16
```

The recorded run used macOS 15.7.7 on arm64, CPython 3.12.13, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1. The [raw timing report](../benchmarks/results.json) includes dependency versions, warm median and 95th percentile by stage, cold first call, iteration counts and failures.

## Construction checks

All eight [example programs](../examples) converged at seed 0 with the default 2 µN maximum absolute component tolerance. The seven single-piece examples had no detected shell intersections. Two actual yarn views per solution were inspected in the [gallery](gallery.png). The mesh, graph, strain, bend and [desktop selection view](workbench.png) were inspected separately.

| Example | Stitches | Observation |
|---|---:|---|
| Swatch | 108 | 60 × 40 mm, zero unloaded strain and bend to roundoff |
| Circle | 216 | RMS distance to best-fit plane 0.004 mm, final mean anchor radius 37.9 mm |
| Ruffle | 252 | Extra increases in the final two rounds raised RMS nonplanarity to 6.44 mm |
| Bowl | 228 | Distance between first and last course centers 25.0 mm and mean rim radius 29.5 mm |
| Cylinder | 300 | Course-center separation 55.6 mm, mean wall radius about 19.1 mm |
| Sphere | 364 | Closed oriented surface, Euler characteristic 2, 74.95 mL enclosed volume and principal RMS spreads 15.81, 15.43 and 14.44 mm |
| Asymmetric | 308 | Moving the increase and decrease groups half a round changed the sign of the measured lateral offset |
| Assembly | 416 | Eight ties, maximum gap 0.166 mm, 30 touching or intersecting face pairs localized to the two attachment regions |

The assembly deliberately uses narrow attachments. Two rotational warnings and the contact report remain visible. The test checks that every hit involves an attached edge and its neighboring body region. It does not establish that the seam could be made without penetration. Other patterns and initial poses can fold parts through each other.

The sphere grew to 76.62, 80.50 and 86.20 mL at 30, 100 and 200 Pa from the same unloaded initial state. These are shell responses to specified pressure. The closed object is slightly oblate. The free spiral end on open round work produces a visible step. A highly folded surface can reveal gaps or crossings in the illustrative strands even when the shell has no intersections.

### Additional checks

- The compiler tests hand-specified parent IDs, repeated operations and source spans, active counts, reversed rows, scope of pieces, sewn spans, invalid instructions and expansion limits. Validation runs without importing numerical libraries.
- Element gradients are compared with central finite differences, including bending, pressure, seams, oblique reference charts and severe compression. Tests also check rigid-motion invariance, force and torque balance, directional uniaxial reactions, forced nonconvergence, prescribed motion and gravity-driven cantilever response.
- A planar compressed sheet can satisfy first-order equilibrium on an unstable flat branch. A normal seed permits buckling. Regression tests check 1% and 10% shortening. A separate narrow-spiral test checks the previously degenerate transition from a six-stitch ring directly into constant-count work.
- Changing seed from 0 to 42 or reversing ordinary quad diagonals kept the tested disk, ruffle and sphere within the geometric bounds in `tests/test_geometry.py`. Reversing diagonals changed sphere volume from 74.95 to 74.92 mL and ruffle RMS nonplanarity from 6.44 to 6.31 mm. These checks do not bound sensitivity on arbitrary patterns.
- Pixel tests check a second camera, visible IDs, depth and background masks, camera-independent geometry reuse and selection. Workbench tests exercise editing, stale-result invalidation, lookup in both directions, orbit, zoom and diagnostic modes.

## Throughput

Each size uses a fixed spiral construction with an increasing cap, constant-count wall, decreasing cap and cinch. Each timed repeat recompiles the source, constructs and solves from scratch, checks intersections, builds a yarn scene, and renders one 640 × 520 image on the CPU. No initial positions or previous scenes were reused. PNG encoding and disk I/O are excluded. BLAS thread count is restricted to one during minimization.

Values are **median / p95 milliseconds** across 16 warm runs per size. The total simulation column covers mesh construction, initialization, equilibrium solving, intersection checks, final diagnostics and overhead. Rendering includes visual geometry and rasterization. Percentiles of stages do not add.

| Stitches | Compile | Mesh | Initialize | Equilibrium | Intersections | Simulation total | Yarn geometry | Raster | Render total | Global iterations | Failures |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 0.13 / 0.16 | 0.90 / 0.97 | 10.5 / 10.8 | 1.87 / 1.93 | 0.13 / 0.14 | 13.7 / 14.1 | 0.26 / 0.40 | 41.8 / 42.5 | 42.1 / 42.8 | 45 | 0/16 |
| 510 | 0.46 / 0.51 | 4.46 / 4.65 | 55.5 / 57.0 | 24.5 / 24.7 | 0.65 / 0.71 | 85.5 / 87.1 | 0.94 / 1.06 | 57.7 / 59.1 | 58.7 / 60.2 | 166 | 0/16 |
| 1,008 | 0.89 / 0.99 | 8.73 / 14.9 | 125 / 126 | 76.0 / 76.5 | 1.38 / 1.72 | 212 / 219 | 1.84 / 2.05 | 64.3 / 64.8 | 66.2 / 66.9 | 308 | 0/16 |
| 3,042 | 2.70 / 7.65 | 26.2 / 44.9 | 445 / 474 | 422 / 454 | 4.86 / 5.06 | 903 / 957 | 5.50 / 6.24 | 83.4 / 90.7 | 88.9 / 96.9 | 602 | 0/16 |

The first 96-stitch call with a fresh compiler cache took 1.85 s for simulation and 0.88 s for rendering. Imports took another 0.22 s. The first call includes JIT compilation of the kernels it actually uses. Other modes may compile additional kernels on first use.

A benchmark failure here means nonconvergence, detected intersections, nonpositive closed volume or an empty frame. The script aborts on exceptions. These are repeated timing trials on four examples at one seed, not estimates of the failure probability on unfamiliar patterns. Extensive folding, underconstrained seams and more stringent force tolerances can take many more iterations. For reproducible comparisons record source, versions, seed, initial conditions, material, solver settings, camera, timings, final residuals and every warning.
