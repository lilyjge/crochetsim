"""Build the local gallery from completed replays without re-solving."""

import json

from replay import BASE, LOCAL, prev


def gallery():
    rows = json.loads((LOCAL / "results.json").read_text())
    wing = json.loads((LOCAL / "angles.json").read_text())["angled"]
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CrochetSim · Surface clearance and wing angles</title>
<style>
body{max-width:1140px;margin:5vw auto;padding:0 4%;font:16px/1.5 system-ui;color:#153934;background:#f9f7f1}
h1,h2{font:normal clamp(32px,4vw,54px) Georgia;margin:.35em 0}h2{font-size:28px}
section{padding:20px 0;border-top:1px solid #bccbc5}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:24px}
figure{margin:0}img{display:block;width:100%}a{color:#076454}small{display:block;padding:10px 0}
h3{font-size:16px}p{max-width:76ch}strong{color:#963911}
</style><header>CROCHETBENCH &nbsp; / &nbsp; TASK C &nbsp; / &nbsp; 004
<h1>Surface clearance and wing angles</h1>
<p>Each pair uses the same pattern. Select an image for the overhead view.
Cameras fit each shape separately. Intersections include seam touches.
A low force residual alone cannot establish that a shape is physically feasible.</p>"""
    for label, title in [
        ("control", "Original settings"),
        ("contact", "0.3 mm clearance"),
    ]:
        solved = sum(
            rows.get(key, {}).get(label, {}).get("converged", False) for key in BASE
        )
        html += f"<b>{title} · {solved}/{len(BASE)} converged</b><br>"
    html += '<p><a href="results.json">Paired results</a> · <a href="angles.json">Wing trial</a></p></header>'
    for key in sorted(BASE, key=lambda key: key != "460"):
        row = rows.get(key, {})
        html += f"<section><h2>{key} · {prev.previous.NAMES[key]}</h2>"
        if key == "460":
            html += '<p>The third render uses a <a href="460-angled.crochet">manual 45° angle on both wings</a> with clearance off.</p>'
        html += "<div>"
        for variant, title in [
            ("control", "Original settings"),
            ("contact", "0.3 mm clearance"),
            ("angled", "45° wings only"),
        ]:
            if variant == "angled" and key != "460":
                continue
            info = (
                wing
                if variant == "angled"
                else row.get(variant, {"error": "Missing solve"})
            )
            panel = prev.panel(key, variant, title, info)
            html += panel.replace(
                "Missed tolerance", "<strong>Missed tolerance</strong>"
            )
        html += "</div></section>"
    (LOCAL / "index.html").write_text(html + "</html>")


if __name__ == "__main__":
    gallery()
