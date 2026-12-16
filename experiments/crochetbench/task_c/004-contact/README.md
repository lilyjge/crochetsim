# Surface clearance and wing orientation

Does 0.3 mm of surface clearance reduce overlap on the ten frozen [assembly cases](../003-assembly/README.md)? Can two explicit sewing angles orient the bee's wings?

**Sample.** All ten [002 translations](../002-mixed-stitches/patterns) with SHA-256 checked against [003](../003-assembly/results.json). A separate manual trial uses case 460 because both wings attach along short spans and appear embedded in the body.

**Commands.** Run offline from the repository root with CrochetSim installed.

```sh
run=experiments/crochetbench/task_c/004-contact
python "$run/replay.py"
python "$run/angles.py"
python "$run/gallery.py"
open "$run/local/comparison/index.html"
```

**Limitations.** The clearance and angles are uncalibrated choices. The solver penalizes proximity at sampled configurations. It can miss crossings and cannot reliably undo penetrations at initialization. Touches along sewn seams count in the intersection test. Five contact results failed the force tolerance, so their images show unfinished solves. Cameras fit each shape independently. These comparisons do not score resemblance to reference photographs or model text quality.

## Controls

Simulator `4f213790c8534dd43890dbbbe500bb8efc339ea7` versus 003's `0d091a65f4d93ffcf740618c3455ba3994112cd6`. The ten control records match 003 exactly. Both arms use seed 0, 5 mm stitch width, default material, 160 iterations at each warm-up stage, 1,200 final iterations and 2 µN tolerance. Case 143 retains the small and large pumpkin x translations of −120 and +140 mm. No fill, vertex repulsion or pressure. The treatment enables surface contact at 0.0003 m and 80 N/m, which also keeps point links active throughout the joint solve.

The [original run](../001-astra/baseline.json) used CrochetBench test revision `8187e0872c516a86cbdbf51db07e9c8d4402d481`, GPT-6.3 Astra, medium reasoning, upstream Task C GPT-4o prompts and Codex CLI output limit. No new model calls. The [wing intervention](angles.py) appends `angle 45` to both `sew wing` lines in 460 only, with surface contact off. This is a manual pose choice independent of the model. Its [output record](angles.json) includes the modified DSL hash. The local gallery links to the modified pattern.

## Results

| Measure | Control | Clearance |
| --- | ---: | ---: |
| Compiled and rendered | 10/10 | 10/10 |
| Converged | 10/10 | 5/10 |
| Converged with zero intersections | 2/10 | 2/10 |
| Total touching or crossing face pairs, all final iterates | 7,249 | 4,506 |

The [paired records](results.json) report the maximum absolute free force component in N, maximum seam midpoint gap in mm, joint iterations across stages and non-neighbor face pair counts. Convergence additionally requires finite energies and minimum area ratio above 10⁻⁸. Cases 22, 239, 460, 464 and 474 exhausted the contact iteration budget. All eight previously intersecting cases had fewer detected pairs. Only 98 and 730 were free of detected intersections in either arm.

The bee's two angled wings extend visibly from the body in both views. This separate run converged at 0.299 µN and reduced the count from 347 to 73 pairs. On the basket (121), the side view changed little despite a drop from 131 to 87 pairs. Keep the angle trial separate from the ten-case comparison.
