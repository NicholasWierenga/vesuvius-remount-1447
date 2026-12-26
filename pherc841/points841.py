"""Offline PHerc.841 XYZ point transfer. Supply the frozen model841 package."""
import argparse
import csv
from itertools import islice
import json
import os
from pathlib import Path
import tempfile

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from model841 import load_model
from official.r2 import f0_to_f2, f2_to_f0


# XYZ counts, not ZYX array shapes. The last F2 cell is partially padded.
SHAPES = {"D0": (7703, 7703, 19400), "F0": (30469, 30469, 15121), "F2": (7618, 7618, 3781)}
INPUT = ["id", "x", "y", "z"]
OUTPUT = INPUT + ["source_frame", "target_frame", "support_weight", "source_oob", "target_oob", "f0_oob"]


def _outside(xyz, frame):
    return np.any((xyz < 0) | (xyz > np.asarray(SHAPES[frame])-1), axis=1)


def transform(model, xyz, source, target):
    """Return output XYZ, D0 gate weight and out-of-bounds flags. Never clip."""
    if source not in SHAPES or target not in SHAPES or (source == "D0") == (target == "D0"):
        raise ValueError("Choose D0 to F0/F2, or F0/F2 to D0")
    p = np.asarray(xyz, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite XYZ rows")
    with np.errstate(over="raise", invalid="raise"):
        if source == "D0":
            weight = model.support(p)
            fine = model.forward(p)
            result = f0_to_f2(fine) if target == "F2" else fine
        else:
            fine = f2_to_f0(p) if source == "F2" else p
            result = model.inverse(fine)
            # The correction is evaluated at the solved D0 point.
            weight = model.support(result)
    if (not np.isfinite(result).all() or not np.isfinite(fine).all()
            or not np.all((weight >= 0) & (weight <= 1))):
        raise ValueError("Invalid transformed coordinates or support")
    flags = np.column_stack((_outside(p, source), _outside(result, target), _outside(fine, "F0")))
    return result, weight, flags


def _records(stream, source):
    rows = csv.reader(stream, strict=True)
    header = next(rows, None)
    if header not in (INPUT, OUTPUT):
        raise ValueError("Expected id,x,y,z or this tool's exact output header")
    for number, row in enumerate(rows, 2):
        try:
            if len(row) != len(header) or not row[0].strip() or "\0" in row[0]:
                raise ValueError
            if header == OUTPUT:
                if (row[5] != source or row[4] not in SHAPES or (row[4] == "D0") == (row[5] == "D0")
                        or not 0 <= float(row[6]) <= 1 or not set(row[7:]) <= {"0", "1"}):
                    raise ValueError
            coords = tuple(map(float, row[1:4]))
            if not np.isfinite(coords).all():
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid CSV record {number} or mismatched source frame") from None
        yield row[0], coords


def convert(model, source, target, src, out):
    """Stage a complete CSV beside a fresh destination. Keep order and duplicate IDs."""
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use a new destination")
    counts = np.zeros(3, dtype=np.int64)
    total = zero = 0
    stage = None
    try:
        with src.open(encoding="utf-8-sig", newline="") as stream, tempfile.NamedTemporaryFile(
                dir=out.parent, mode="w", newline="", encoding="utf-8", delete=False) as tmp:
            stage = Path(tmp.name)
            writer = csv.writer(tmp)
            writer.writerow(OUTPUT)
            rows = _records(stream, source)
            while block := list(islice(rows, 2048)):
                ids, points = zip(*block)
                mapped, weight, flags = transform(model, points, source, target)
                counts += flags.sum(axis=0)
                total += len(block)
                zero += int((weight == 0).sum())
                for key, point, w, bad in zip(ids, mapped, weight, flags, strict=True):
                    writer.writerow([key, *map(float, point), source, target, float(w), *map(int, bad)])
        if not total:
            raise ValueError("CSV contains no coordinates")
        if os.name == "nt":
            stage.rename(out)  # Windows refuses an existing destination.
        else:
            os.link(stage, out)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)
    return dict(rows=total, zero_support=zero, **dict(zip(OUTPUT[-3:], map(int, counts))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",type=Path,default=Path("model.json"))
    cli.add_argument("--prior",type=Path)
    for arg in ("input", "out"):
        cli.add_argument("--"+arg, type=Path, required=True)
    for arg in ("source", "target"):
        cli.add_argument("--"+arg, choices=SHAPES, required=True)
    args = cli.parse_args()
    try:
        report = convert(load_model(args.model, args.prior), args.source, args.target, args.input, args.out)
    except (ValueError, OSError, csv.Error, RuntimeError, FloatingPointError) as exc:
        cli.error(str(exc))
    print(json.dumps(report))
