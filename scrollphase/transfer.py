"""CLI for native XYZ point lists and tifxyz mesh directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .mesh import transfer_mesh, transfer_points


def transfer_csv(model, source, destination, *, source_id):
    """Transfer an XYZ CSV, optionally retaining point IDs and a volume_id column."""
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        keys = [k.lower().strip() for k in header]
        if (
            len(keys) != len(set(keys))
            or not {"x", "y", "z"} <= set(keys)
            or set(keys) - {"x", "y", "z", "id", "volume_id"}
        ):
            raise ValueError("CSV requires unique x,y,z columns and optionally id,volume_id")
        cols = [keys.index(a) for a in "xyz"]
        frame = keys.index("volume_id") if "volume_id" in keys else None
        rows, coords = [], []
        for line, row in enumerate(reader, 2):
            if len(row) != len(keys):
                raise ValueError(f"Unexpected column count on CSV row {line}")
            if frame is not None and row[frame] != source_id:
                raise ValueError(f"Wrong source volume on CSV row {line}")
            try:
                coords.append([float(row[i]) for i in cols])
            except ValueError as exc:
                raise ValueError(f"Invalid coordinate on CSV row {line}") from exc
            rows.append(row)
    points = transfer_points(model, coords, source_id=source_id)
    target_id = model.new_id if source_id == model.old_id else model.old_id
    dst = Path(destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Open exclusively, even for an existing empty file. Never overwrite input.
    stream = dst.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for row, point in zip(rows, points):
                for i, n in zip(cols, point):
                    row[i] = repr(float(n))
                if frame is not None:
                    row[frame] = target_id
                writer.writerow(row)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return {
        "scroll": model.scroll,
        "source_id": source_id,
        "target_id": target_id,
        "points": len(rows),
        "level": 0,
        "corrected": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Map native L0 voxel-center XYZ coordinates. Every point must fit both volumes."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in (
        ("points", "Transfer a CSV with x,y,z and optional id,volume_id in either direction."),
        ("mesh", "Transfer a source tifxyz into the newer volume, keeping the grid and holes."),
    ):
        sub = commands.add_parser(name, description=summary, help=summary)
        sub.add_argument("scroll", help="Model key, e.g. PHerc1447")
        sub.add_argument("source", type=Path, help="Input CSV or tifxyz directory")
        sub.add_argument("destination", type=Path, help="New output path, must not already exist")
        sub.add_argument(
            "--source-id",
            required=name == "points",
            help="Exact volume ID. For meshes, required if neither name nor metadata identifies it.",
        )
        if name == "mesh":
            sub.add_argument(
                "--common-raster",
                action="store_true",
                help="Keep original UV scale for old pixel labels. Default uses target voxel pitch.",
            )
    args = parser.parse_args(argv)
    try:
        from .model import load_model

        model = load_model(args.scroll)
        if args.command == "points":
            info = transfer_csv(model, args.source, args.destination, source_id=args.source_id)
        else:
            info = transfer_mesh(
                model,
                args.source,
                args.destination,
                source_id=args.source_id,
                common_raster=args.common_raster,
            )
    except (ValueError, KeyError, OSError, csv.Error, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(info, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
