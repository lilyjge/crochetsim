"""Render the hand translations and build an offline comparison gallery."""

import json
import sys
from hashlib import sha256
from html import escape

import numpy as np
from PIL import Image
from run import BASELINE, LOCAL, ROOT, SAMPLE

import crochetsim as cs


def yarn(i, st):
    p, r, k = st.part, st.course, st.index - 1
    cream, brown, yellow, black = "f0e6d2", "663b30", "ffc637", "302b39"
    pink, red, green, blue = "f58ab2", "c52c43", "82a688", "39b9cf"
    if i == 22:
        return cream if p == "body" else brown
    if i == 121:
        return "999791"
    if i == 143:
        return (
            brown
            if p.endswith("Stem")
            else {"small": "e47649", "medium": "718fac", "large": "30375d"}[p]
        )
    if i == 239 and p == "body":
        return [yellow, cream, "f76639", cream, blue, cream][k // (2 * r)]
    if i == 460:
        if p.startswith("wing"):
            return cream
        return yellow if p == "head" or (p == "body" and not 6 <= r <= 9) else black
    if i == 464:
        return (
            pink if p.startswith("pink") != ("Curl" in p or "Hair" in p) else "942451"
        )
    if i == 474:
        if p == "body":
            return cream if 13 <= r <= 46 and r % 4 in (1, 2) else pink
        if p.startswith("wing"):
            return pink
        if p == "head":
            return red
        return yellow if p == "beak" or p.startswith("foot") else green
    if i == 695:
        return {"body": red, "stem": brown, "leaf": "42ac91"}[p]
    if i == 730:
        mint = "a8dfc8"
        if 2 <= k % 8 < 6:
            if 14 <= r <= 17:
                return blue
            if 19 <= r <= 22:
                return mint
        if (
            24 <= r <= 28
            and k % 10
            in [(3, 4, 5), (2, 3, 4, 5, 6), (2, 3, 5, 6), (2, 3, 4, 5, 6), (3, 4, 5)][
                r - 24
            ]
        ):
            return "ffdf83"
        return {30: mint, 32: blue, 34: blue}.get(r, "e35740")
    return cream


def render(i):
    folder = LOCAL / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "patterns" / f"{i}.crochet").read_text()
    top = cs.compile(source)
    poses = {}
    if i == 143:
        for name, x in [("small", -0.12), ("large", 0.14)]:
            poses[name] = np.eye(4)
            poses[name][0, 3] = x
    result = cs.simulate(top, seed=BASELINE["seed"], poses=poses)
    d = result.diagnostics
    info = {
        "stitches": len(top.stitches),
        "converged": bool(d.converged),
        "intersections": len(d.intersections),
        "residual": float(d.max_residual),
        "warnings": list(d.warnings),
    }
    print(i, info, flush=True)
    colors = [tuple(bytes.fromhex(yarn(i, st))) for st in top.stitches]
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
            folder / f"{name}.png"
        )
    (folder / "result.json").write_text(json.dumps(info, indent=2))


def gallery():
    dataset = LOCAL / "test.json"
    data = json.loads(dataset.read_text()) if dataset.exists() else None
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>CrochetBench · Task C pilot</title>
<style>body{max-width:1150px;margin:4vw auto;padding:0 3%;color:#182f32;background:#faf8f3;font:17px/1.5 system-ui}
h1,h2{font-family:Georgia;font-weight:500;margin-bottom:0}h1{font-size:2.6em}h2{font-size:1.65em}
section{border-top:1px solid #b7c5c3;margin:2em 0}div{display:flex;gap:1%}img{width:100%;height:100%;object-fit:contain}
div a{width:32.6%;background:white;aspect-ratio:1.13;min-width:0}a,summary{cursor:pointer;color:#08635f}
pre{white-space:pre-wrap;background:white;padding:1em;font-size:14px}small{color:#52666b}</style>
<h1>From photo to stitches</h1>GPT-6.3 Astra · CrochetBench Task C · 10 selected projects
<p>Two views of each hand-translated CrochetSim shell. Yarnspirations photos appear at left when available locally.
Approximate pattern colors, 5 mm gauge, no stuffing or pressure. Click a view to enlarge.
Convergence measures force balance only. Intersections include touches along seams.</p>"""

    score_file = LOCAL / "scores.json"
    if score_file.exists() and all(
        (LOCAL / str(i) / "pattern.txt").exists() for i in SAMPLE
    ):
        metrics = json.loads(score_file.read_text())
        if all(
            metrics.get("hashes", {}).get(str(i))
            == sha256((LOCAL / str(i) / "pattern.txt").read_bytes()).hexdigest()
            for i in SAMPLE
        ):
            scores = metrics["mean"]
            summary = " · ".join(f"{key} {value:.3f}" for key, value in scores.items())
            html += f'<p><a href="scores.json">Mean text overlap</a> · {escape(summary)}</p>'
    for i in SAMPLE:
        folder = LOCAL / str(i)
        if not (folder / "result.json").exists():
            continue
        r = json.loads((folder / "result.json").read_text())
        src = (ROOT / "patterns" / f"{i}.crochet").read_text()
        note = " ".join(line[2:] for line in src.splitlines() if line.startswith("# "))
        state = "Converged" if r["converged"] else "Did not converge"
        title = data[i]["pattern_name"].title() if data else "Task C sample"
        html += f"""<section><h2>{i} · {escape(title)}</h2>
        <p>{escape(note)}</p>"""
        record = BASELINE["items"][str(i)]
        if sha256(src.encode()).hexdigest() != record["translation_sha256"]:
            html += "<strong>Translation changed since the pilot.</strong>"
        if any(
            (folder / key).exists()
            and sha256((folder / key).read_bytes()).hexdigest() != digest
            for key, digest in record["sha256"].items()
        ):
            html += (
                "<strong>Input or generation differs from the original pilot.</strong>"
            )
        html += "<div>"
        for file in ["input.jpg", "side.png", "top.png"]:
            if not (folder / file).exists():
                continue
            html += f'<a href="{i}/{file}"><img alt="{file}" src="{i}/{file}"></a>'
        html += f"""</div><p><small>{r["stitches"]:,} stitches · {state} · {r["intersections"]:,} intersecting triangle pairs ·
        <a href="{i}/result.json">Diagnostics</a></small></p>"""
        details = [("CrochetSim translation", src)]
        if (folder / "pattern.txt").exists():
            details.insert(
                0, ("Generated pattern", (folder / "pattern.txt").read_text())
            )
        for title, body in details:
            html += f"<details><summary>{title}</summary><pre>{escape(body)}</pre></details>"
        html += "</section>"
    (LOCAL / "index.html").write_text(html)


if __name__ == "__main__":
    for index in map(int, sys.argv[1:]) if sys.argv[1:] else SAMPLE:
        render(index)
    gallery()
