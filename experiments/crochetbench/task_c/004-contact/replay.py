"""Replay frozen shells and compare optional surface clearance."""

import json
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

import crochetsim as cs

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local" / "comparison"
PARENT = ROOT.parent / "003-assembly"
spec = spec_from_file_location("assembly_run", PARENT / "replay.py")
prev = module_from_spec(spec)
spec.loader.exec_module(prev)
prev.LOCAL = LOCAL
BASE = json.loads((PARENT / "results.json").read_text())


def run():
    LOCAL.mkdir(exist_ok=True, parents=True)
    data = {}
    for key, base in BASE.items():
        i = int(key)
        source = (prev.PARENT / "patterns" / f"{key}.crochet").read_bytes()
        row = data[key] = {"sha256": sha256(source).hexdigest()}
        if row["sha256"] != base["sha256"]:
            raise ValueError(f"Changed translation {key}")
        poses = {}
        if i == 143:
            for name, x in [("small", -0.12), ("large", 0.14)]:
                poses[name] = np.eye(4)
                poses[name][0, 3] = x
        for label, distance in [("control", 0.0), ("contact", 0.0003)]:
            try:
                result = cs.simulate(
                    cs.compile(source.decode()),
                    poses=poses,
                    loads=cs.Loads(surface_distance=distance),
                    seed=0,
                )
                row[label] = prev.record(i, label, result)
            except (ValueError, RuntimeError, OSError) as exc:
                row[label] = {"error": str(exc)}
            print(key, label, row[label], flush=True)
            (LOCAL / "results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run()
