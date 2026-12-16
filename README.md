# crochetsim

A Python package for executing crochet programs, finding a quasi-static 3D equilibrium, and inspecting the result down to individual stitches. The simulation, renderer and desktop editor all run locally on the CPU. The compiler works with the Python standard library alone.

![Two simulated views of each of the eight example programs](docs/gallery.png)

Each pair shows the same solution from two cameras. The examples use a 5 mm gauge, demonstration stiffnesses and no pressure. Yarn colors and strand thickness are visualization choices. The assembly has two flexible attachment lines. Its contact report includes touching and crossing triangles near the stitches that were sewn together.

## Get started

Use Python 3.11 or later. Development and verification used Python 3.12. From the project root, install in a virtual environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,gui]'
crochetsim workbench examples/sphere.crochet
```

For headless work, install with `python -m pip install -e .`. With uv, use `uv venv --python 3.12` and `uv pip install -e '.[dev,gui]'`. The first simulation and render compile numerical kernels. Keep the Python process alive for repeated evaluations.

```sh
crochetsim validate examples/ruffle.crochet
crochetsim render examples/mixed.crochet -o dish.png
crochetsim render examples/sewn.crochet --fiberfill body=65 --fiberfill head=95 -o toy.png
crochetsim simulate examples/sphere.crochet --pressure body=100 --npz shell.npz
crochetsim render examples/assembly.crochet -o assembly.png --azimuth -48 --elevation 6
python -m pytest -q
```

The editor runs a whole program when you press **Run**. Drag to orbit, scroll to zoom, choose a course or select a stitch to find its source. Switching among yarn, mesh, graph, strain and bend views reuses the same equilibrium. Editing clears stale results. Width and height are in mm in the editor, bending rigidity in µN·m. The Python API uses SI units.

## Python

```python
from pathlib import Path
import crochetsim as cs

text = Path("examples/sphere.crochet").read_text()
report = cs.validate(text)
if not report.ok:
    raise ValueError(report.issues)

topology = report.topology
rest = cs.simulate(topology, seed=42)
loaded = cs.simulate(
    rest.mesh, initial=rest,
    loads=cs.Loads(pressure={"body": 100.0}),
)
print(loaded.diagnostics.converged, loaded.diagnostics.warnings)
print(rest.volumes, loaded.volumes)
frame = cs.render(loaded, cs.Camera(azimuth=25, elevation=15))
frame.save("sphere.png")
```

Check three separate questions before interpreting the output.

1. **Did the program execute?** Inspect `validate`, the ordered stitches, their attachments and the final active loops.
2. **What geometry resulted?** Inspect `positions`, `mesh.faces`, `anchors`, closed volumes and intersection pairs.
3. **Was mechanical equilibrium reached?** Check residual forces, convergence, strain, energy, reactions and seam gaps. A small residual can occur at an unstable or self-intersecting configuration.

## Guides

- [Language, sewing and typed edits](docs/language.md)
- [Python API and experiments](docs/api.md)
- [Command-line tools, return codes and archives](docs/cli.md)
- [Architecture, equations, assumptions and related work](docs/mechanics.md)
- [Verification results, throughput and limitations](docs/verification.md)
- [Protocol for calibration and physical validation](docs/calibration.md)
- [Experiment index and CrochetBench pilot](experiments/README.md)

## Research status

The model predicts an equilibrium of an effective elastic shell. Its material defaults are **uncalibrated**. A valid program or a successful solve provides no guarantee of manufacturability. Use [sewing angles](docs/language.md#attachment-angles) to orient accessories and [surface clearance](docs/mechanics.md#surface-clearance) to discourage overlap. Both vertex and surface repulsion can miss crossings. The [fiberfill approximation](docs/mechanics.md#fiberfill-chambers) supports cinched pieces and fully sewn round rims. Try `body=65 head=95` in the workbench’s Fiberfill (mL) field with [the sewn example](examples/sewn.crochet). The solver does not resolve individual fibers, yarn friction, sliding, hysteresis or tension history. The renderer uses illustrative yarn paths. The package contains no training, scoring or dataset-generation code.
