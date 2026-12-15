# Mixed-stitch replay

How much does a more literal translation change the shape and equilibrium of the ten [001-astra](../001-astra/README.md) projects?

**Sample.** All ten hand-selected Task C test rows from the parent, including failures. Each original DSL file is reused by reference. The revised [fixtures](patterns) start with the manual decisions and remaining omissions.

**Commands.** From the repository root with CrochetSim installed, run offline.

```sh
run=experiments/crochetbench/task_c/002-mixed-stitches
python "$run/replay.py"
open "$run/local/index.html"
crochetsim workbench "$run/patterns/730.crochet"
```

**Limitations.** This selected sample favors round objects. The translations change several details together. All renders use illustrative colors, fitted cameras and uncalibrated height ratios. Neither convergence nor triangle counts measure fidelity to a photo. Arm angles, shaping threads, yarn texture, stuffing and decorative details remain sources of error.

## Controls

- [CrochetBench](https://github.com/Peiyu-Georgia-Li/crochetBench/tree/8187e0872c516a86cbdbf51db07e9c8d4402d481) revision `8187e0872c516a86cbdbf51db07e9c8d4402d481`, split `split_dataset/test.json`. The [parent record](../001-astra/baseline.json) pins the inputs, responses and text metrics. All ten JPEG and ten response SHA-256 digests matched before translation and replay. No model calls. The original GPT-6.3 Astra run used medium reasoning, the pinned Task C GPT-4o system and user prompts, and the Codex CLI output limit. Text scores are unchanged.
- Both columns use simulator `f4a135017338d59ff6639f81eba9f51b075be411`, seed 0, default material, 5 mm base gauge, 1,200 final iterations and 2 µN tolerance. No pressure, stuffing or contact penalty. The pumpkin origins, display palette and camera convention follow the parent. Case 730 uses DSL colors. Case 239 reverses sector order on turned rounds. The second half of the leaf in 695 uses the original leaf color.
- First compare the original fixtures with the frozen simulator record. All ten reproduced their stitch counts, convergence and intersection counts, with residual differences below 10⁻¹² N. Then compare the revised fixtures on the same simulator. The script rejects altered parent data and labels missing photos or responses. A clean checkout can run the DSL alone. Present local files are verified against the parent. The [compact results](results.json) retain both DSL hashes per case. Full warnings and images go under ignored `local/`.

## Findings

| Outcome | Original | Revised |
| --- | ---: | ---: |
| Compiled and rendered | 10/10 | 10/10 |
| Converged | 5/10 | 3/10 |
| Converged with zero intersecting face pairs | 2/10 | 2/10 |
| Baseball scrubby flatness ratio | 0.725 | 0.104 |
| Beach ball scrubby flatness ratio | 0.722 | 0.096 |

Convergence requires the maximum free force component to meet tolerance, finite energies and minimum face area ratio above 10⁻⁸. Intersection counts include seam touches. The flatness ratio divides the smallest singular value of centered main-body vertex positions by the largest. Zero indicates a plane. This diagnostic applies only to the two intended disks, excluding the beach ball patch.

The two dc disks lie much flatter. The mixed-stitch pumpkins have more rounded bodies but still lack their drawn-in lobes. Both basket walls look plausible, although the continuous wall in 121 missed tolerance at 7.0 µN. The two-sided apple leaf in 695 also missed tolerance at 50.1 µN. The heart figures still overlap and the penguin accessories remain misplaced. Cases 98 and 730 alone converged without intersections in both columns. Every revised translation retains some approximation.
