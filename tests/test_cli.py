import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from crochetsim.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SWATCH = str(EXAMPLES / "swatch.crochet")
SPHERE = str(EXAMPLES / "sphere.crochet")


def test_module_entrypoint_without_site_packages():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "crochetsim", "validate", SWATCH],
        cwd=EXAMPLES.parent,
        capture_output=True,
        check=True,
        text=True,
    )
    assert json.loads(result.stdout)["valid"]


def test_validation_from_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("part a flat\nchain 4\nrow 3sc"))
    assert main(["validate", "-"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["valid"]
    assert report["issues"][0]["line"] == 3
    assert report["issues"][0]["kind"] == "semantic"
    assert main(["validate", SWATCH]) == 0
    assert json.loads(capsys.readouterr().out)["stitches"] == 108


def test_io_failure_and_protect_input(tmp_path, capsys):
    path = tmp_path / "my.crochet"
    assert main(["validate", str(path)]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    original = "part a flat\nchain 2\nrow 2sc"
    path.write_text(original)
    assert main(["simulate", str(path), "--npz", str(path)]) == 3
    assert path.read_text() == original


def test_simulate_archive_and_pressure(tmp_path, capsys):
    target = tmp_path / "sphere.npz"
    assert (
        main(
            [
                "simulate",
                SPHERE,
                "--pressure",
                "body=3",
                "--seed",
                "8",
                "--npz",
                str(target),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and report["converged"] and report["seed"] == 8
    assert report["energies_j"]["pressure"] == pytest.approx(
        -3 * report["volumes_m3"]["body"]
    )
    with np.load(target, allow_pickle=False) as archive:
        assert json.loads(str(archive["summary"])) == report
        assert archive["stitch_sources"].shape == (report["stitches"], 2)
        assert archive["strain"].shape == (report["faces"], 3)
        assert archive["face_stitches"].max() < report["stitches"]
        assert np.allclose(
            archive["anchors"], archive["positions"][archive["top_edges"]].mean(axis=1)
        )


@pytest.mark.parametrize("value", ["fabric=2", "fabric", "fabric=NaN"])
def test_bad_load_not_a_pattern_failure(value, capsys):
    assert main(["simulate", SWATCH, "--pressure", value]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and "error" in report


def test_nonconverged_diagnostics(capsys):
    assert main(["simulate", SPHERE, "--max-iterations", "1"]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and not report["converged"] and report["warnings"]


def test_workbench_dispatch(monkeypatch):
    called = []
    monkeypatch.setitem(
        sys.modules, "crochetsim.workbench", SimpleNamespace(main=called.append)
    )
    main(["workbench", SWATCH])
    assert called == [Path(SWATCH)]


def test_render_exports_matching_buffers(tmp_path, capsys):
    target, depth = tmp_path / "swatch.png", tmp_path / "pixels.npz"
    assert (
        main(
            [
                "render",
                SWATCH,
                "--mode",
                "mesh",
                "--width",
                "160",
                "--height",
                "120",
                "--azimuth",
                "15",
                "--elevation",
                "60",
                "--zoom",
                "0.8",
                "--buffers",
                str(depth),
                "-o",
                str(target),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["render_s"] > 0
    with Image.open(target) as image, np.load(depth, allow_pickle=False) as arrays:
        assert image.size == (160, 120)
        assert arrays["ids"].shape == arrays["depth"].shape == (120, 160)
        assert np.any(arrays["ids"] >= 0)
        assert np.array_equal(arrays["ids"] >= 0, np.isfinite(arrays["depth"]))
        assert json.loads(str(arrays["camera"])) == report["camera"]
        assert arrays["eye"].shape == (3,) and arrays["metres_per_pixel"] > 0
        assert arrays["ids"].max() < report["stitches"]
