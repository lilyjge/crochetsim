"""Run the CrochetBench Task C pilot with Codex CLI and ChatGPT sign-in."""

import ast
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ENV = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("OPENAI_", "CODEX_")) or k == "CODEX_HOME"
}
ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
BASELINE = json.loads((ROOT / "baseline.json").read_text())
REV = BASELINE["dataset_commit"]
SAMPLE = [int(i) for i in BASELINE["items"]]
USER = "Generate step-by-step crochet instructions for this image."


def fetch(url, path):
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "75", url, "-o", tmp],
        check=True,
    )
    tmp.replace(path)


def run(index, entry, system):
    folder = LOCAL / str(index)
    folder.mkdir(exist_ok=True)
    output = folder / "pattern.txt"
    if output.exists():
        return
    url = entry["image_link"]
    assert url.startswith("https://www.yarnspirations.com/")
    fetch(url, folder / "original")
    with Image.open(folder / "original") as im:
        im.convert("RGB").save(folder / "input.jpg")
    with tempfile.TemporaryDirectory() as cwd:
        instructions = Path(cwd) / "prompt.txt"
        instructions.write_text(system)
        result = subprocess.run(
            [
                "codex",
                "exec",
                "--ignore-user-config",
                "--ephemeral",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-m",
                BASELINE["model"],
                "-c",
                'forced_login_method="chatgpt"',
                "-c",
                "model_reasoning_effort=" + json.dumps(BASELINE["reasoning"]),
                "-c",
                "model_instructions_file=" + json.dumps(str(instructions)),
                "-c",
                "features.shell_tool=false",
                "-i",
                str(folder / "input.jpg"),
                "--",
                USER,
            ],
            check=False,
            cwd=cwd,
            env=ENV,
            capture_output=True,
            text=True,
            timeout=600,
        )
    if result.returncode:
        raise RuntimeError(result.stderr[-900:])
    if not result.stdout.strip():
        raise ValueError(f"Empty output for {index}")
    output.write_text(result.stdout)
    print(index, entry["pattern_name"], len(result.stdout), flush=True)


def main():
    auth = subprocess.run(
        ["codex", "login", "status"],
        check=False,
        env=ENV,
        capture_output=True,
        text=True,
    )
    if auth.returncode or "Logged in using ChatGPT" not in auth.stdout + auth.stderr:
        raise SystemExit("Sign in with ChatGPT via codex login first.")
    LOCAL.mkdir(exist_ok=True)
    for name in [BASELINE["split"], "benchmark_task/task_c_gpt4o.py"]:
        fetch(
            f"https://raw.githubusercontent.com/Peiyu-Georgia-Li/crochetBench/{REV}/{name}",
            LOCAL / Path(name).name,
        )
    data = json.loads((LOCAL / "test.json").read_text())
    tree = ast.parse((LOCAL / "task_c_gpt4o.py").read_text())
    system = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "SYSTEM_PROMPT"
    )
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(run, i, data[i], system) for i in SAMPLE]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
