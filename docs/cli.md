# Command line

Run these examples from the project root with the package installed. The `crochetsim` console script and `python -m crochetsim` use the same commands.

```sh
python -m crochetsim validate examples/sphere.crochet
python -m crochetsim simulate examples/sphere.crochet --seed 8 --pressure body=3 --npz body.npz
python -m crochetsim render examples/sphere.crochet --seed 8 --pressure body=3 \
  --width 800 --height 600 --azimuth 30 --elevation 25 --zoom 1 \
  --mode yarn -o body.png --buffers pixels.npz
python -m crochetsim workbench examples/swatch.crochet
```

Use a UTF-8 pattern file or pass `-` to read standard input for any headless command. The optional workbench opens a local editor with an optional starting file. Install its GUI dependencies with `pip install -e '.[gui]'`.

## Results and exit status

Each headless command prints one JSON object to standard output. Invalid command-line arguments use the standard help and error messages on standard error. Check the exit status before treating outputs as successful.

| Status | Meaning |
| --- | --- |
| 0 | The requested operation succeeded. Review any warnings. |
| 1 | The program failed validation. See `issues` for its kind, message, line and column. |
| 2 | Command-line usage, dependency, encoding or file error. |
| 3 | Invalid simulation or rendering settings, model failure, numerical failure or unsuccessful convergence. |

`validate` reports `valid`, `issues` and, on success, counts of parts, courses, output stitches and sewn pairs. It does no mechanical work. The [language reference](language.md) explains what validity covers.

`simulate` and `render` also report `converged`, optimizer message, iteration count, warnings, residual force, energy terms, axis-aligned size, signed volumes for cinched parts, intersection count, largest absolute strain component, maximum seam gap and timings. A program can pass validation and still fail mechanically. A returned unconverged state can be saved and rendered for debugging. It has `converged: false` and exit status 3. A failure before a result exists reports an `error`.

Both commands accept `--seed` (default 0), `--max-iterations` (default 1200 for the final equilibrium stage) and `--pressure PART=PA` once per loaded piece. Pressure is uniform, nonnegative and in pascals. It requires a cinched, correctly oriented surface without self-intersection. This prescribed load approximates inflation and does not measure stuffing behavior. Use Python for material changes, support conditions, prescribed motion or other mechanical experiments.

`render` requires `-o FILE` for the PNG. Choose `--mode yarn`, `mesh`, `graph`, `strain` or `bend`. The orthographic camera measures azimuth from the negative Y direction and elevation from the XY plane. Its default view has a 640 by 520 pixel frame, 45° azimuth, 25° elevation and unit zoom. `render_s` measures the rendering call separately from the simulation's `timings_s`. Neither includes PNG or archive writing. First calls can include compilation overhead.

## Reading the arrays

Use `--npz FILE` on either simulation command for a compressed archive. It includes the pattern text, simulation summary, mesh connectivity, positions, stitch anchors and source locations, strain and bend values, reactions, seam diagnostics, triangle area ratios and intersecting face pairs. Spatial quantities use metres, forces use newtons, energies use joules and angles use radians. The three strain columns are the two normal Green strains and twice the off-diagonal Green strain. `auxiliary` identifies proxy faces at closures and transitions. Each row of `stitch_sources` is a one-based line and column.

With `render --buffers FILE`, the second archive holds pixel-aligned arrays named `ids` and `depth`. IDs index the stitch array. Depth is distance along the camera axis in metres. Background pixels have ID −1 and infinite depth. Camera settings, mode, eye position and metres per pixel are included. Use the same pattern and solve parameters for both archives, or request both in a single render. This example looks up the first visible stitch in image scan order.

```python
import numpy as np

with np.load("body.npz", allow_pickle=False) as body, np.load("pixels.npz", allow_pickle=False) as pixels:
    ids = pixels["ids"]
    visible = ids[ids >= 0]
    if visible.size:
        stitch = visible[0]
        print(body["stitch_sources"][stitch], body["anchors"][stitch])
```

## Optional loads

Use `--stuffing body=0.000015` for a 15 mL target fill volume on a cinched body. Repeat for other parts. Use `--contact-distance 0.001` for a 1 mm vertex repulsion threshold. These flags apply to simulate and render. The JSON records cubic metres and metres. See [mechanics](mechanics.md) for the limitations of both penalties.

### Fiberfill in millilitres

```sh
crochetsim render examples/sewn.crochet --fiberfill body=65 --fiberfill head=95 -o toy.png
crochetsim workbench examples/sewn.crochet
```

In the workbench, enter `body=65 head=95` in **Fiberfill (mL)** and click **Run**. Clear the field to remove fill. The headless commands accept one `--fiberfill PART=ML` per chamber. This input specifies free fill volume. The JSON fields `fiberfill_m3`, `fill_volumes_m3` and `fill_pressures_pa` give the target, achieved volume and bulk pressure in SI units. The earlier `--stuffing` flag continues to take cubic metres.

For optional vertex–triangle and edge–edge repulsion, pass `--surface-distance 0.0003` to `simulate` or `render`. The equivalent workbench setting is **Surface clearance (mm)** at 0.3. Zero disables the penalty. Inspect convergence and intersections separately. See [surface clearance](mechanics.md#surface-clearance).
