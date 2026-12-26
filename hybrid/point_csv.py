"""Strict point CSV. Report one offending logical record, never a partial conversion."""

import csv
import os
from pathlib import Path

import numpy as np

from .reverse import Refusal


class PointFileError(ValueError):
    """Safe for CLI display. Contains no path, coordinates, row text or point ID."""


def _reject(code, detail, index=None, end=None):
    location = "csv_record=1" if index is None else f"index={index} csv_record={index + 2}"
    if end is not None:
        location += f" through_record={end + 2}"
    raise PointFileError(f"points: {code} {location} {detail} Output not written.") from None


def _records(src):
    # Surrogate escapes let us report the damaged record despite text read-ahead.
    with src.open("r", encoding="utf-8-sig", errors="surrogateescape", newline="") as f:
        reader = csv.reader(f, strict=True)
        i = -1
        while True:
            try:
                row = next(reader)
            except StopIteration:
                return
            except csv.Error:
                _reject("CSV_SYNTAX", "Check CSV quoting and field lengths.", None if i < 0 else i)
            if any(
                not value.isascii() and any(0xDC80 <= ord(c) <= 0xDCFF for c in value)
                for value in row
            ):
                _reject("ENCODING", "Save the CSV as UTF-8.", None if i < 0 else i)
            yield row
            i += 1


def _locate(transform, points, base):
    # Only used for unexpected solver failures without a precise bad row.
    # When both halves succeed, keep the original failure and report its range.
    if len(points) > 1:
        m = len(points) // 2
        for start, part in ((0, points[:m]), (m, points[m:])):
            try:
                transform(part)
            except (ValueError, RuntimeError, FloatingPointError):
                _locate(transform, part, base + start)
    _reject(
        "SOLVER",
        "Check the frame and point support in this range.",
        base,
        base + len(points) - 1 if len(points) > 1 else None,
    )


def convert(model, source, destination, source_id):
    src, dst = Path(source), Path(destination)
    if os.path.lexists(dst):
        raise FileExistsError("Choose a new output file")
    if source_id not in (model.old_id, model.new_id):
        raise PointFileError("points: SOURCE_ID Use original A or remount C. Output not written.")
    forward = source_id == model.old_id
    target = model.new_id if forward else model.old_id
    transform = model.old_to_new if forward else model.new_to_old
    records = _records(src)
    header = next(records, [])
    keys = [v.strip().lower() for v in header]
    if (
        len(set(keys)) != len(keys)
        or not {"x", "y", "z"} <= set(keys)
        or set(keys) - {"x", "y", "z", "id", "volume_id"}
    ):
        _reject("HEADER", "Use unique x,y,z columns, optionally id and volume_id.")
    cols = [keys.index(k) for k in "xyz"]
    frame = keys.index("volume_id") if "volume_id" in keys else None
    rows, values = [], []
    for i, row in enumerate(records):
        if len(row) != len(header):
            _reject("COLUMNS", "Check the number of columns.", i)
        if frame is not None and row[frame] != source_id:
            _reject("VOLUME_ID", "The row differs from --source-id.", i)
        try:
            xyz = [float(row[j]) for j in cols]
        except ValueError:
            _reject("BAD_NUMBER", "Use numeric XYZ fields.", i)
        rows.append(row)
        values.append(xyz)
    if not rows:
        _reject("EMPTY", "Supply at least one point.")
    xyz = np.asarray(values)
    try:
        mapped = transform(xyz)
    except Refusal as exc:
        _reject(exc.code, exc.detail, exc.index)
    except (ValueError, RuntimeError, FloatingPointError):
        _locate(transform, xyz, 0)
    if mapped.shape != xyz.shape or not np.isfinite(mapped).all():
        _reject("SOLVER", "Invalid output dimensions or coordinates.", 0, len(rows) - 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    stream = dst.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for row, point in zip(rows, mapped, strict=True):
                for col, v in zip(cols, point, strict=True):
                    row[col] = repr(float(v))
                if frame is not None:
                    row[frame] = target
                writer.writerow(row)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return {
        "scroll": model.scroll,
        "source_id": source_id,
        "target_id": target,
        "points": len(rows),
        "level": 0,
        "corrected": True,
    }
