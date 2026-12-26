"""PHerc. 1447 original A via HARMOS point mode and the sharp remount field."""

import argparse
import csv
import json
import os
from pathlib import Path

from . import A, C, fetch, load, mesh, points, provenance


def _source(value):
    if value not in (A, C):
        raise argparse.ArgumentTypeError(f"Use source A ({A}) or C ({C}) for point transfer.")
    return value


def main(argv=None):
    from .point_csv import PointFileError

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("fetch", "Get and verify the small pinned HARMOS transform only."),
        ("points", "Native XYZ CSV from A to C or numerically checked C to A."),
        ("mesh", "Original A TIFXYZ to C, preserving the grid and missing cells."),
        ("crop", "Compare A and resampled C on the native A lattice."),
    ):
        cmd = modes.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument(
            "--cache",
            type=Path,
            default=Path(os.environ.get("PHERC1447_CACHE", "data")),
            help="Folder containing harm1447.json and optional CT cache (default data).",
        )
        if name == "fetch":
            continue
        if name != "crop":
            cmd.add_argument("source", type=Path)
        cmd.add_argument("destination", type=Path, help="New output path")
        cmd.add_argument(
            "--source-id",
            choices=(A, C) if name == "points" else (A,),
            type=_source if name == "points" else str,
            required=name != "mesh",
            help="Volume ID of the input",
        )
        if name == "mesh":
            cmd.add_argument(
                "--common-raster",
                action="store_true",
                help="Preserve the original pixel grid scale for existing labels.",
            )
        if name == "crop":
            cmd.add_argument("--origin", nargs=3, type=int, required=True, metavar=("X", "Y", "Z"))
            cmd.add_argument(
                "--shape", nargs=3, type=int, required=True, metavar=("NX", "NY", "NZ")
            )
            cmd.add_argument(
                "--fetch-blocks",
                action="store_true",
                help="Allow public CT reads for missing blocks. Default offline.",
            )
    args, extras = parser.parse_known_args(argv)
    if extras:
        parser.error("Unexpected arguments. Quote paths with spaces and check option names.")
    try:
        if args.command == "fetch":
            path = fetch(args.cache)
            result = {"file": str(path), "hybrid": provenance()}
        else:
            model = load(args.cache)
            if args.command == "points":
                result = points(model, args.source, args.destination, source_id=args.source_id)
            elif args.command == "mesh":
                result = mesh(
                    model,
                    args.source,
                    args.destination,
                    source_id=args.source_id,
                    common_raster=args.common_raster,
                )
            else:
                from .crops import save

                result = save(
                    model,
                    args.cache,
                    args.destination,
                    args.origin,
                    args.shape,
                    fetch_blocks=args.fetch_blocks,
                )
    except PointFileError as e:
        parser.error(str(e))
    except (OSError, ValueError, KeyError, RuntimeError, csv.Error) as e:
        if args.command == "points":
            reason = (
                "Choose a new destination."
                if isinstance(e, FileExistsError)
                else ("Check the input path, calibration cache and output permissions.")
            )
            parser.error(f"points: {reason} Output not written.")
        parser.error(str(e))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
