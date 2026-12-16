"""Manual wing orientation trial, independent of the contact comparison."""

import json
from hashlib import sha256

from replay import BASE, LOCAL, prev

import crochetsim as cs


def run():
    LOCAL.mkdir(parents=True, exist_ok=True)
    source = (prev.PARENT / "patterns/460.crochet").read_bytes()
    if sha256(source).hexdigest() != BASE["460"]["sha256"]:
        raise ValueError("Changed wing fixture")
    lines = source.decode().splitlines(keepends=True)
    modified = "".join(
        line.rstrip() + " angle 45\n" if line.startswith("sew wing") else line
        for line in lines
    )
    row = {"sha256": sha256(modified.encode()).hexdigest()}
    (LOCAL / "460-angled.crochet").write_text(modified)
    try:
        result = cs.simulate(cs.compile(modified), seed=0)
        row["angled"] = prev.record(460, "angled", result)
        row["angled"]["sewing_angle_J"] = result.diagnostics.energies["sewing_angle"]
    except (ValueError, RuntimeError, OSError) as exc:
        row["angled"] = {"error": str(exc)}
    (LOCAL / "angles.json").write_text(json.dumps(row, indent=2) + "\n")
    print(row)


if __name__ == "__main__":
    run()
