"""Command-line interface. Pattern validation needs only the standard library."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .language import validate


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="crochetsim")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("workbench", help="open the interactive editor").add_argument(
        "input", nargs="?", type=Path
    )
    for name, help_text in (
        ("validate", "check an executable crochet program"),
        ("simulate", "solve and report mechanical diagnostics"),
        ("render", "solve and save an offscreen PNG"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("input", type=Path, help="UTF-8 pattern path or - for stdin")
        if name == "validate":
            continue
        cmd.add_argument("--npz", type=Path, help="save geometry and diagnostics")
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--max-iterations", type=int, default=1200)
        cmd.add_argument(
            "--pressure",
            action="append",
            default=[],
            metavar="PART=PA",
            help="internal pressure in pascals, repeat for separate cinched pieces",
        )
        cmd.add_argument(
            "--stuffing",
            action="append",
            default=[],
            metavar="PART=M3",
            help="target fill volume in cubic metres",
        )
        cmd.add_argument(
            "--fiberfill",
            action="append",
            default=[],
            metavar="PART=ML",
            help="uncompressed fiberfill volume in millilitres per closed or fully sewn part",
        )
        cmd.add_argument(
            "--contact-distance",
            type=float,
            default=0.0,
            help="vertex contact distance in metres",
        )
        cmd.add_argument(
            "--surface-distance",
            type=float,
            default=0.0,
            help="shell contact clearance in metres (zero disables)",
        )
        if name == "render":
            cmd.add_argument(
                "-o", "--output", type=Path, required=True, help="PNG path"
            )
            cmd.add_argument(
                "--buffers", type=Path, help="save stitch IDs and depth in an NPZ"
            )
            cmd.add_argument(
                "--mode",
                choices=("yarn", "mesh", "graph", "strain", "bend"),
                default="yarn",
            )
            cmd.add_argument("--width", type=int, default=640)
            cmd.add_argument("--height", type=int, default=520)
            cmd.add_argument("--azimuth", type=float, default=45)
            cmd.add_argument("--elevation", type=float, default=25)
            cmd.add_argument("--zoom", type=float, default=1)
    return parser.parse_args(argv)


def _pressure(items, option="--pressure PART=PA"):
    pressures = {}
    for item in items:
        part, _, value = item.partition("=")
        if not part or not value or part in pressures:
            raise ValueError(f"Expected one {option} per piece")
        pressures[part] = float(value)
    return pressures


def _simulate(args, topology, source, report):
    import numpy as np

    from .solve import Loads, simulate

    paths = [
        getattr(args, name, None) for name in ("input", "npz", "output", "buffers")
    ]
    paths = [path.resolve() for path in paths if path is not None]
    if len(set(paths)) != len(paths):
        raise ValueError("Input, geometry, PNG and buffer paths must be distinct")
    loads = Loads(
        pressure=_pressure(args.pressure),
        stuffing=_pressure(args.stuffing, "--stuffing PART=M3"),
        fiberfill={
            name: ml * 1e-6
            for name, ml in _pressure(args.fiberfill, "--fiberfill PART=ML").items()
        },
        surface_distance=args.surface_distance,
        contact_distance=args.contact_distance,
    )
    result = simulate(
        topology, loads=loads, seed=args.seed, max_iterations=args.max_iterations
    )
    d, mesh = result.diagnostics, result.mesh
    report.update(
        seed=result.seed,
        pressure_pa=loads.pressure,
        stuffing_m3=loads.stuffing,
        fiberfill_m3=loads.fiberfill,
        fill_volumes_m3=d.fill_volumes,
        fill_pressures_pa=d.fill_pressures,
        surface_distance_m=loads.surface_distance,
        contact_distance_m=loads.contact_distance,
        converged=d.converged,
        message=d.message,
        iterations=d.iterations,
        warnings=d.warnings,
        max_residual_n=d.max_residual,
        energies_j=d.energies,
        timings_s=result.timings,
        size_m=np.ptp(result.positions, axis=0).tolist(),
        volumes_m3=result.volumes,
        vertices=mesh.n_vertices,
        faces=len(mesh.faces),
        intersections=len(d.intersections),
        max_abs_strain=float(np.max(np.abs(d.strain))),
        max_seam_gap_m=float(d.seam_gaps.max(initial=0)),
    )
    if args.npz:
        with args.npz.open("wb") as output:
            np.savez_compressed(
                output,
                source=source,
                summary=json.dumps(report, allow_nan=False),
                positions=result.positions,
                faces=mesh.faces,
                hinges=mesh.hinges,
                hinge_faces=mesh.hinge_faces,
                face_parts=mesh.face_parts,
                areas=mesh.areas,
                anchors=result.anchors,
                top_edges=mesh.top_edges,
                face_stitches=mesh.face_stitches,
                auxiliary=mesh.auxiliary,
                vertex_parts=mesh.vertex_parts,
                seam_edges=mesh.seam_edges,
                stitch_sources=[(s.line, s.column) for s in topology.stitches],
                reactions=d.reactions,
                residual_forces=d.residual_forces,
                strain=d.strain,
                angles=d.angles,
                seam_gaps=d.seam_gaps,
                seam_forces=d.seam_forces,
                area_ratio=d.area_ratio,
                intersections=d.intersections,
            )
    if args.command == "render":
        from PIL import Image

        from .rendering import Camera, render

        camera = Camera(
            azimuth=args.azimuth,
            elevation=args.elevation,
            zoom=args.zoom,
            width=args.width,
            height=args.height,
        )
        start = perf_counter()
        image = render(result, camera=camera, mode=args.mode)
        report.update(
            render_s=perf_counter() - start, mode=args.mode, camera=asdict(camera)
        )
        Image.fromarray(image.rgb).save(args.output, format="PNG")
        if args.buffers:
            with args.buffers.open("wb") as output:
                np.savez_compressed(
                    output,
                    ids=image.ids,
                    depth=image.depth,
                    eye=image.eye,
                    metres_per_pixel=image.metres_per_pixel,
                    camera=json.dumps(asdict(camera)),
                    mode=args.mode,
                )
    return 0 if d.converged else 3


def main(argv=None):
    args = _arguments(argv)
    report = {}
    try:
        if args.command == "workbench":
            from .workbench import main as open_editor

            return open_editor(args.input)
        source = (
            sys.stdin.read()
            if args.input == Path("-")
            else args.input.read_text(encoding="utf-8")
        )
        check = validate(source)
        report.update(valid=check.ok, issues=[asdict(issue) for issue in check.issues])
        status = 1
        if check.ok:
            topo = check.topology
            report.update(
                parts=len(topo.parts),
                courses=sum(len(p.courses) for p in topo.parts),
                stitches=len(topo.stitches),
                sewn_pairs=sum(len(s.pairs) for s in topo.seams),
            )
            status = (
                0
                if args.command == "validate"
                else _simulate(args, topo, source, report)
            )
        print(json.dumps(report, allow_nan=False))
        return status
    except (OSError, ImportError, UnicodeError) as error:
        message = str(error)
        if isinstance(error, ImportError) and args.command == "workbench":
            message += ". Install the gui extra with pip install -e '.[gui]'"
        print(json.dumps({**report, "error": message}))
        return 2
    except (ValueError, ArithmeticError) as error:
        print(json.dumps({"valid": report.get("valid"), "error": str(error)}))
        return 3
