# Assembly stability and fiberfill

Can the solver converge on the same ten [mixed-stitch translations](../002-mixed-stitches/README.md) at the same tolerance? What changes when five of those projects receive fiberfill?

**Sample.** All ten revised fixtures from run 002, with SHA-256 verification before compilation. Five depict stuffed objects. Only their main bodies and heads receive fill. The other five are baskets, scrubbies or a pot cover.

**Commands.** From the repository root with CrochetSim installed, run offline.

```sh
run=experiments/crochetbench/task_c/003-assembly
python "$run/replay.py"
open "$run/local/index.html"
```

**Limitations.** A converged shell can still intersect itself or other pieces. The nonlinear fill law, stitch dimensions and selected volumes are uncalibrated. The reference images provide no measured volumes. Cameras fit each render separately. A forced pose or arm angle could substantially change appearance. The local gallery uses the parent’s saved comparison images when present. Its previous-solver metrics always come from the frozen [002 results](../002-mixed-stitches/results.json).

## Controls

The solver revision is `0d091a65f4d93ffcf740618c3455ba3994112cd6`. The previous solver was `f4a135017338d59ff6639f81eba9f51b075be411`. Use the same [DSL](../002-mixed-stitches/patterns), seed 0, 5 mm base gauge, default material, 1,200 final optimizer iterations and 2 µN maximum free force tolerance. Keep the same pumpkin poses, no contact penalty, no applied pressure, and no fill for the solver comparison. Initialization and coordinate conditioning changed internally. Reported iteration counts sum the load stages, excluding initialization.

The parent derives from [001-astra](../001-astra/baseline.json), CrochetBench test split at `8187e0872c516a86cbdbf51db07e9c8d4402d481`. GPT-6.3 Astra used medium reasoning, the upstream Task C GPT-4o system and user prompts and the Codex CLI output limit. No new model calls, text scoring or translation edits. The script reads previously committed fixtures only and writes local renders, warnings and diagnostics to ignored storage.

## What changed

| Measure | Previous | Current |
| --- | ---: | ---: |
| Compiled and rendered | 10/10 | 10/10 |
| Converged | 3/10 | 10/10 |
| Converged without detected intersections | 2/10 | 2/10 |

Convergence requires finite energy, minimum area ratio above 10⁻⁸ and a maximum absolute free force component at or below tolerance. The [record](results.json) includes residuals in N, seam gaps in mm, and counts of touching or crossing triangle pairs. Seam touches count. The scrubby (98) and pot cover (730) remain the only intersection-free cases. The basket handles stand up more clearly. The heart figures separate, but the single point attachment leaves one upside down. The penguin’s scarf still crosses its face. These are qualitative observations.

## Fill trials

Start from each current unloaded solution and ramp fiberfill with the same tolerance. We chose the volumes below after inspecting the approximate unstressed volumes. These test compression and expansion without fitting the silhouette. Quantities are uncompressed millilitres. No fill was assigned to wings, feet, stems, clothing or other accessories.

| Case | Free volume by part | Outcome |
| --- | --- | --- |
| 143 Pumpkins | small 260, medium 680, large 1,000 | Rejected at the small pumpkin’s self-intersecting shell |
| 460 Bee | body 65, head 95 | Converged |
| 464 Heart friends | pink 360, red 360 | Converged |
| 474 Penguin | body 1,700, head 500 | Converged |
| 695 Apple | body 2,400 | Converged |

Four of five filled trials converged. All four retained some face contacts or crossings. Each filled chamber is checked separately, including its virtual cap if sewn. The recorded pressure is the bulk term in Pa. Local compression forces are additional. See the [mechanical assumptions](../../../../docs/mechanics.md#fiberfill-chambers). Two consecutive local replays produced identical numerical records.
