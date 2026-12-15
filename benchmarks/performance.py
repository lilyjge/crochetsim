"""Reproducible stage timings on four fixed spiral capsule constructions."""

import argparse
import json
import platform
import sys
from importlib.metadata import version
from time import perf_counter

start = perf_counter()
import numpy as np

import crochetsim as cs

simulate = cs.simulate
build_scene = cs.build_scene
render_scene = cs.render_scene
import_seconds = perf_counter() - start


def capsule(n, straight):
    lines = ["part shell spiral", "mr 6", "round 6inc"]
    lines.extend(f"round ({i - 2}sc inc)*6" for i in range(3, n + 1))
    lines.extend([f"round {6 * n}sc"] * straight)
    lines.extend(f"round ({i - 2}sc dec)*6" for i in range(n, 2, -1))
    return "\n".join(lines + ["round 6dec", "cinch"])


def once(source):
    t0 = perf_counter()
    topology = cs.compile(source)
    t1 = perf_counter()
    result = simulate(topology, seed=0)
    t2 = perf_counter()
    scene = build_scene(result)
    t3 = perf_counter()
    frame = render_scene(scene)
    t4 = perf_counter()
    d = result.diagnostics
    times = dict(
        compile=t1 - t0,
        **result.timings,
        visual_geometry=t3 - t2,
        raster=t4 - t3,
        render=t4 - t2,
        wall=t4 - t0,
    )
    ok = (
        d.converged
        and not len(d.intersections)
        and np.any(frame.ids >= 0)
        and result.volumes["shell"] > 0
    )
    return (
        len(topology.stitches),
        bool(ok),
        d.iterations,
        {k: 1000 * v for k, v in times.items()},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    cases = [(2, 6), (5, 12), (7, 17), (13, 26)]
    report = {
        "machine": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            s: version(s) for s in ("numpy", "scipy", "numba", "llvmlite", "pillow")
        },
        "repeats": args.repeats,
        "import_ms": 1000 * import_seconds,
        "first_call_ms": once(capsule(*cases[0]))[-1],
        "resolution": [640, 520],
        "seed": 0,
        "cases": [],
    }
    for n, rows in cases:
        source = capsule(n, rows)
        runs = [once(source) for _ in range(args.repeats)]
        times = [r[-1] for r in runs]
        timing = {
            key: np.percentile([run[key] for run in times], [50, 95]).round(3).tolist()
            for key in times[0]
        }
        report["cases"].append(
            {
                "stitches": runs[0][0],
                "failures": sum(not r[1] for r in runs),
                "iterations": runs[0][2],
                "median_p95_ms": timing,
            }
        )
        print(
            runs[0][0], timing["total"], timing["render"], file=sys.stderr, flush=True
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
