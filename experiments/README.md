# Experiment index

Use this index to find a frozen run and its replay instructions. Simulator timing measurements live in the [performance benchmark](../benchmarks/performance.py), with [results and methodology](../docs/verification.md).

| Suite | Task | Run | Question | Result |
| --- | --- | --- | --- | --- |
| CrochetBench | C | [001-astra](crochetbench/task_c/001-astra/README.md) | How well do image-generated instructions translate into single-crochet shells? | 10 hand translations compiled, 5 converged, 2 converged without detected intersections. |
| CrochetBench | C | [002-mixed-stitches](crochetbench/task_c/002-mixed-stitches/README.md) | What changes when the same responses use mixed stitches and new assembly operations? | Both disks flattened, 3/10 converged, 2/10 converged without intersections. |
| CrochetBench | C | [003-assembly](crochetbench/task_c/003-assembly/README.md) | How stable are unchanged translations with the revised solver and optional fiberfill? | 10/10 unloaded solves converged, 2/10 without intersections. 4/5 fill trials converged. |
| CrochetBench | C | [004-contact](crochetbench/task_c/004-contact/README.md) | How do surface clearance and wing angles affect overlap? | 5/10 contact solves converged, 2/10 without intersections. Angled bee wings reduced intersecting pairs from 347 to 73. |

See [AGENTS.md](../AGENTS.md) for the run layout and artifact policy. Run numbers are local to each task.
