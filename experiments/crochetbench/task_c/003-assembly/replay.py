"""Offline replay of the mixed-stitch fixtures, with optional fill trials."""

import json
import runpy
from hashlib import sha256
from html import escape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import crochetsim as cs

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
PARENT = ROOT.parent / "002-mixed-stitches"
previous = SimpleNamespace(**runpy.run_path(str(PARENT / "replay.py")))

TARGETS = {
    143: {"small": 260, "medium": 680, "large": 1000},
    460: {"body": 65, "head": 95},
    464: {"pink": 360, "red": 360},
    474: {"head": 500, "body": 1700},
    695: {"body": 2400},
}
BASE = json.loads((PARENT / "results.json").read_text())


def palette(i, top):
    for st in top.stitches:
        if i == 695 and st.part == "other":
            yield "42ac91"
        elif (
            i == 239
            and st.part == "body"
            and top.parts[0].courses[st.course - 1].direction < 0
        ):
            yield previous.pilot.yarn(
                i,
                SimpleNamespace(
                    part=st.part, course=st.course, index=12 * st.course + 1 - st.index
                ),
            )
        else:
            yield st.color or previous.pilot.yarn(i, st)


def record(i, variant, result):
    d = result.diagnostics
    colors = [tuple(bytes.fromhex(c)) for c in palette(i, result.topology)]
    scene = cs.build_scene(result, color=colors)
    rotate = i in (22, 143, 460, 474, 695, 730)
    for view, az, el in [("side", -38, 18), ("top", 30, 70)]:
        frame = cs.render_scene(
            scene,
            cs.Camera(
                width=680, height=600, azimuth=az, elevation=-el if rotate else el
            ),
        )
        Image.fromarray(frame.rgb[::-1, ::-1] if rotate else frame.rgb).save(
            LOCAL / f"{i}-{variant}-{view}.png"
        )
    (LOCAL / f"{i}-{variant}.json").write_text(json.dumps(list(d.warnings), indent=2))
    return {
        "converged": bool(d.converged),
        "residual_N": float(d.max_residual),
        "intersections": len(d.intersections),
        "max_gap_mm": float(d.seam_gaps.max(initial=0) * 1000),
        "iterations": d.iterations,
        "chambers_ml": {k: 1e6 * v for k, v in d.fill_volumes.items()},
        "pressure_Pa": d.fill_pressures,
    }


def run():
    LOCAL.mkdir(exist_ok=True)
    data = {}
    for key, base in BASE.items():
        i = int(key)
        row = data[key] = {}
        try:
            source = (PARENT / "patterns" / f"{key}.crochet").read_bytes()
            row["sha256"] = sha256(source).hexdigest()
            if row["sha256"] != base["revised"]["translation_sha256"]:
                raise ValueError("DSL does not match the frozen translation")
            poses = {}
            if i == 143:
                for name, x in [("small", -0.12), ("large", 0.14)]:
                    poses[name] = np.eye(4)
                    poses[name][0, 3] = x
            result = cs.simulate(cs.compile(source.decode()), poses=poses, seed=0)
            row["unloaded"] = record(i, "unloaded", result)
            if i in TARGETS:
                row["target_ml"] = TARGETS[i]
                loads = cs.Loads(
                    fiberfill={name: v * 1e-6 for name, v in TARGETS[i].items()}
                )
                filled = cs.simulate(result.mesh, initial=result, loads=loads, seed=0)
                row["filled"] = record(i, "filled", filled)
        except (ValueError, RuntimeError, OSError) as exc:
            row["filled" if "unloaded" in row else "unloaded"] = {"error": str(exc)}
        print(key, row, flush=True)
        (LOCAL / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    gallery(data)


def panel(key, variant, title, info):
    if "error" in info:
        return f"<figure><h3>{title}</h3><p>{escape(info['error'])}</p></figure>"
    if variant == "previous":
        stem = f"../../002-mixed-stitches/local/{key}-revised"
    else:
        stem = f"{key}-{variant}"
    picture = (
        f'<a href="{stem}-top.png"><img src="{stem}-side.png" alt="{title}"></a>'
        if (LOCAL / f"{stem}-side.png").exists()
        and (LOCAL / f"{stem}-top.png").exists()
        else "<p>View unavailable</p>"
    )
    state = "Converged" if info["converged"] else "Missed tolerance"
    text = f"{state} · {info['residual_N'] * 1e6:.3g} µN<br>{info['intersections']:,} intersecting face pairs"
    if variant != "previous":
        text += f' · {info["max_gap_mm"]:.2f} mm max gap<br><a href="{stem}.json">Warnings</a>'
    return f"<figure><h3>{title}</h3>{picture}<small>{text}</small></figure>"


def gallery(data):
    counts = []
    for title, rows in [
        ("Previous solver", [v["revised"] for v in BASE.values()]),
        ("Current solver", [v["unloaded"] for v in data.values()]),
        ("Fiberfill trials", [data[str(i)].get("filled", {}) for i in TARGETS]),
    ]:
        solved = sum(bool(row.get("converged")) for row in rows)
        counts.append(f"<b>{solved}/{len(rows)}</b> {title}")
    html = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CrochetSim · Assembly and fiberfill</title>
<style>
body{margin:4vw auto;padding:0 4%;max-width:1200px;background:#faf8f3;color:#193738;font:16px/1.55 system-ui}
h1,h2{font:500 clamp(30px,4vw,52px) Georgia;margin:0 0 .45em}h2{font-size:28px}
h3{font-size:16px;margin:.7em 0}b{font-size:24px;color:#07685e}section{border-top:1px solid #b7ccc6;padding:26px 0}
div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:16px}
figure{margin:0}img{width:100%;aspect-ratio:1.133;object-fit:contain;display:block}a{color:#08635f}
small{display:block;margin:10px 0;color:#3b5758}p{max-width:84ch}header{margin:1em 0 2em}
</style><header>FROZEN TASK C · 003<h1>Assembly and fiberfill</h1>
<p>Ten unchanged translations at 5 mm gauge. Each count below measures force convergence.
Seam contacts count as intersections. A converged model may still overlap or face the wrong way.
Click any render for a second view. Cameras fit each shape independently.</p>"""
    html += "<div>" + "".join(f"<span>{label}</span>" for label in counts) + "</div>"
    html += '<p><a href="results.json">Full numerical results</a></p></header>'
    for key, row in data.items():
        html += f"<section><h2>{key} · {previous.NAMES[key]}</h2><div>"
        html += panel(key, "previous", "Previous solver", BASE[key]["revised"])
        html += panel(key, "unloaded", "Current solver", row["unloaded"])
        if "filled" in row:
            html += panel(key, "filled", "Current solver with fiberfill", row["filled"])
        html += "</div>"
        if "target_ml" in row:
            html += (
                "<p>Free fill volume · "
                + ", ".join(f"{k} {v} mL" for k, v in row["target_ml"].items())
                + "</p>"
            )
            filled = row["filled"]
            for name, ml in filled.get("chambers_ml", {}).items():
                html += f"<small>{name} · {ml:.1f} mL enclosed · {filled['pressure_Pa'][name]:.1f} Pa bulk pressure</small>"
        html += "</section>"
    (LOCAL / "index.html").write_text(html)


if __name__ == "__main__":
    run()
