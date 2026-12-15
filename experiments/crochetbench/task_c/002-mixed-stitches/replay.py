"""Offline paired replay. Never write to the frozen pilot."""

import json
import sys
from hashlib import sha256
from html import escape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import crochetsim as cs

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
PARENT = ROOT.parent / "001-astra"
sys.path.insert(0, str(PARENT))
import render as pilot


def solve(i, src, variant):
    top = cs.compile(src)
    poses = {}
    if i == 143:
        for name, x in (("small", -0.12), ("large", 0.14)):
            poses[name] = np.eye(4)
            poses[name][0, 3] = x
    result = cs.simulate(top, seed=pilot.BASELINE["seed"], poses=poses)
    d = result.diagnostics
    colors = []
    for st in top.stitches:
        color = (
            "42ac91"
            if i == 695 and st.part == "other"
            else st.color or pilot.yarn(i, st)
        )
        if (
            i == 239
            and st.part == "body"
            and top.parts[0].courses[st.course - 1].direction < 0
        ):
            color = pilot.yarn(
                i,
                SimpleNamespace(
                    part=st.part, course=st.course, index=12 * st.course + 1 - st.index
                ),
            )
        colors.append(tuple(bytes.fromhex(color)))
    scene = cs.build_scene(result, color=colors)
    rotate = i in (22, 143, 460, 474, 695, 730)
    for name, az, el in [("side", -38, 18), ("top", 30, 70)]:
        frame = cs.render_scene(
            scene,
            cs.Camera(
                width=680, height=600, azimuth=az, elevation=-el if rotate else el
            ),
        )
        Image.fromarray(frame.rgb[::-1, ::-1] if rotate else frame.rgb).save(
            LOCAL / f"{i}-{variant}-{name}.png"
        )
    shape = {}
    if i in (98, 239):
        # Use the main fabric only, excluding the beach ball's sewn patch.
        x = result.positions[result.mesh.vertex_parts == 0]
        axes = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
        shape["flatness_ratio"] = float(axes[-1] / axes[0])
    return {
        **shape,
        "translation_sha256": sha256(src.encode()).hexdigest(),
        "stitches": len(top.stitches),
        "converged": bool(d.converged),
        "residual_N": float(d.max_residual),
        "intersections": len(d.intersections),
        "warnings": list(d.warnings),
    }


def replay():
    LOCAL.mkdir(exist_ok=True)
    results = {}
    for key, item in pilot.BASELINE["items"].items():
        folder = PARENT / "local" / key
        row = results[key] = {}
        for name, digest in item["sha256"].items():
            file = folder / name
            if file.exists() and sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{file} differs from the pilot")
            row[name] = "verified" if file.exists() else "missing"
        for variant, base in [("original", PARENT), ("revised", ROOT)]:
            try:
                source = (base / "patterns" / f"{key}.crochet").read_text()
                if (
                    variant == "original"
                    and sha256(source.encode()).hexdigest()
                    != item["translation_sha256"]
                ):
                    raise ValueError("changed pilot translation")
                row[variant] = solve(int(key), source, variant)
                print(
                    key,
                    variant,
                    row[variant]["converged"],
                    row[variant]["intersections"],
                    flush=True,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                row[variant] = {"error": str(exc)}
                print(key, variant, exc, flush=True)
        (LOCAL / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    gallery(results)


def gallery(results):
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>CrochetBench · Paired replay</title><style>
body{max-width:1160px;margin:4vw auto;padding:0 3%;background:#faf8f3;color:#193738;font:16px/1.5 system-ui}
h1,h2{font:500 2.6em Georgia;margin-bottom:0}h2{font-size:1.7em}
section{border-top:1px solid #bdc9c5;margin:2em 0}div{display:grid;grid-template-columns:repeat(3,1fr);gap:1%}
img{width:100%;object-fit:contain;aspect-ratio:1.133;background:white}a,summary{color:#08635f;cursor:pointer}
pre{white-space:pre-wrap;background:white;padding:1em}figure{margin:0}small{display:block}</style>
<h1>What changed with mixed stitches?</h1>
<p>Ten frozen GPT-6.3 Astra patterns · CrochetBench C · one solver revision, two hand translations.
Same views and 5 mm base gauge, independently fitted. No fill, contact forces or pressure.
Intersections include seam touches. Click a render for its second view.</p>"""
    html += '<p><a href="results.json">Numerical diagnostics</a> · The values in N are maximum residual forces.</p>'
    for v, title in (("original", "Original"), ("revised", "Revised")):
        solved = [r[v] for r in results.values() if r[v].get("converged")]
        clean = sum(r["intersections"] == 0 for r in solved)
        html += f"<b>{title}</b> · {len(solved)}/10 converged · {clean}/10 converged without intersections<br>"
    for key, row in results.items():
        folder = PARENT / "local" / key
        src = ROOT / "patterns" / f"{key}.crochet"
        html += f"<section><h2>{key} · {NAMES[key]}</h2><p>{escape(src.read_text().splitlines()[0][2:]) if src.exists() else 'Missing translation'}</p><div>"
        photo = f"../../001-astra/local/{key}/input.jpg"
        html += (
            f'<figure>Yarnspirations photo<img src="{photo}" alt="Reference"></figure>'
            if row["input.jpg"] == "verified"
            else "<figure>Photo unavailable</figure>"
        )
        for v, title in [
            ("original", "Original translation"),
            ("revised", "Revised translation"),
        ]:
            info = row[v]
            if "error" in info:
                html += f"<figure>{escape(info['error'])}</figure>"
                continue
            flatness = (
                f" · flatness ratio {info['flatness_ratio']:.3f}"
                if "flatness_ratio" in info
                else ""
            )
            state = "Converged" if info["converged"] else "Unconverged"
            html += f'<figure>{title}<a href="{key}-{v}-top.png"><img alt="{v}" src="{key}-{v}-side.png"></a><small>{state} · {info["intersections"]} face pairs · {info["residual_N"]:.2g} N{flatness}</small></figure>'
        html += "</div>"
        for name, file in [
            ("Frozen response", folder / "pattern.txt"),
            ("Original DSL", PARENT / "patterns" / f"{key}.crochet"),
            ("Revised DSL", src),
        ]:
            if file.exists():
                html += f"<details><summary>{name}</summary><pre>{escape(file.read_text())}</pre></details>"
        html += "</section>"
    (LOCAL / "index.html").write_text(html)


NAMES = dict(
    zip(
        pilot.BASELINE["items"],
        [
            "Round basket",
            "Baseball scrubby",
            "Stash basket",
            "Pumpkins",
            "Beach ball scrubby",
            "Bee",
            "Heart friends",
            "Penguin",
            "Apple pouf",
            "Plant pot cover",
        ],
        strict=True,
    )
)
if __name__ == "__main__":
    replay()
