"""Deterministic candidate frames from the six canonical PHerc1447 source-A meshes.

Reads only the four local tifxyz files per segment. No interpolation, CT, labels,
model, network, registration or transfer. The optional CLI prints counts only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

SOURCE = "20250521151220"
SHAPE_XYZ = (8343, 8343, 24297)
PITCH_UM = 8.64
SIDE = 256
MARGIN = 16
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
# SHA256(meta.json || x.tif || y.tif || z.tif), matching reproduce_meshes.py.
INPUTS = {
    "20250702235910-auto_grown_20250702235910292": "8fd2a0eed19680d3fe70ef9025ed79dfae4cffd0f5e625106e94ba6394d6d75f",
    "20250703025628-auto_grown_20250703025628283": "f62df510c15b22879d0f7fde7e23c03bf431523a546eb7556a7ab5817336c0e7",
    "20250703034159-auto_grown_20250703034159599": "352520de344c359f62314f0f412409860fd6a6b724ed3ff266b8e0260b647179",
    "20260928183143-w058": "5033b657874b0091e24c8927f8b7b0b227ae3b50440295b7c0b7ddb3b33189fd",
    "20260928183144-w060": "c67b0e4d73667e3a4ce4d7bf0da7b3f3f531d66aacaa0adfbf44ced30578ae69",
    "20260928183145-w062": "0c93e95efcccfc6a198b18bb16aeea996ff9c7f694df4b113adca721a2992394",
}
SEGMENTS = tuple(INPUTS)


def source_key(segment):
    if segment not in INPUTS:
        raise ValueError("Expected one of the six pinned source segments")
    return f"PHerc1447/segments/{segment}/mesh/{segment[:14]}-on-{SOURCE}-8.64um.tifxyz"


def read_source(mirror, segment):
    """Check bytes and source frame. Return an unmodified float32 grid and its validity."""
    directory = Path(mirror) / source_key(segment)
    digest = hashlib.sha256()
    for name in FILES:
        digest.update((directory / name).read_bytes())
    if digest.hexdigest() != INPUTS[segment]:
        raise ValueError(f"{segment} source digest mismatch")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8-sig"))
    if meta["scale"] != [0.05, 0.05] or meta["format"] != "tifxyz":
        raise ValueError("Unexpected mesh scale or format")
    grid = np.stack(
        [tifffile.imread(directory / name, maxworkers=1) for name in FILES[1:]], axis=-1
    )
    if grid.ndim != 3 or grid.dtype != np.float32:
        raise ValueError("Expected float32 XYZ")
    valid = np.all(np.isfinite(grid) & (grid >= 0), axis=2)
    if np.any(grid[~valid] != -1) or np.any(grid[valid] > np.subtract(SHAPE_XYZ, 1)):
        raise ValueError("Noncanonical holes or out-of-frame XYZ")
    if not np.array_equal(
        np.stack([grid[valid].min(0), grid[valid].max(0)]), meta["bbox"]
    ):
        raise ValueError("Mesh bounding box disagrees with the data")
    return grid, valid


def central_support(mask):
    """A center and both horizontal and vertical differences require five vertices."""
    complete = np.zeros_like(mask)
    complete[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    return complete


def even_cells(xyz):
    """Native continuous A-space faces at multiples of 256, with an inclusive margin."""
    block = np.floor(xyz / SIDE).astype(np.int32)
    rem = xyz - SIDE * block
    distance = np.minimum(rem, SIDE - rem).min(axis=1)
    even = (block.sum(axis=1) % 2) == 0
    return block, distance, even


def select_segment(mirror, segment):
    """Return all eligible center records in row-major order, plus an accounting dictionary.

    u points along increasing column. v is the positive row derivative projected
    perpendicular to u. n=u×v. Axis orientation follows grid order only.
    """
    grid, valid = read_source(mirror, segment)
    complete = central_support(valid)
    ij = np.argwhere(complete).astype(np.int32)
    points = grid[tuple(ij.T)].astype(np.float64)
    blocks, gap, even = even_cells(points)
    wanted = even & (gap >= MARGIN)
    rc = ij[wanted]
    r, c = rc.T
    dc = (grid[r, c + 1].astype(float) - grid[r, c - 1]) * 0.5
    dr = (grid[r + 1, c].astype(float) - grid[r - 1, c]) * 0.5
    oriented = np.cross(dc, dr)
    lc = np.linalg.norm(dc, axis=1)
    lr = np.linalg.norm(dr, axis=1)
    ln = np.linalg.norm(oriented, axis=1)
    keep = (lc > 0) & (lr > 0) & (ln > 1e-12 * lc * lr)
    u = dc[keep] / lc[keep, None]
    n = oriented[keep] / ln[keep, None]
    v = np.cross(n, u)
    complete9 = (
        valid[r - 1, c - 1]
        & valid[r - 1, c + 1]
        & valid[r + 1, c - 1]
        & valid[r + 1, c + 1]
    )
    arrays = {
        "segment_idx": np.full(
            int(keep.sum()), SEGMENTS.index(segment), dtype=np.uint8
        ),
        "rc": rc[keep],
        "xyz": points[wanted][keep],
        "u": u,
        "v": v,
        "n": n,
        "block_xyz": blocks[wanted][keep],
        "face_distance": gap[wanted][keep],
        "full3x3": complete9[keep],
    }
    stats = {
        "segment": segment,
        "shape": list(grid.shape[:2]),
        "stored": int(valid.size),
        "holes": int((~valid).sum()),
        "valid": int(valid.sum()),
        "incomplete_stencil": int(valid.sum() - complete.sum()),
        "central": len(ij),
        "odd_stencil": int((~even).sum()),
        "even_stencil": int(even.sum()),
        "inside_margin_excluded": int((even & ~wanted).sum()),
        "degenerate": int((~keep).sum()),
        "eligible": len(u),
        "eligible_full3x3": int(arrays["full3x3"].sum()),
        "occupied_even_cells": len(np.unique(arrays["block_xyz"], axis=0)),
    }
    return arrays, stats


def select_all(mirror):
    """Concatenate the six grids in SEGMENTS order, preserving segment_idx and rc."""
    pairs = [select_segment(mirror, name) for name in SEGMENTS]
    arrays = {
        key: np.concatenate([part[key] for part, _ in pairs]) for key in pairs[0][0]
    }
    return arrays, [stats for _, stats in pairs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    args = parser.parse_args()
    arrays, report = select_all(args.mirror)
    print(
        json.dumps(
            {
                "segments": report,
                "eligible": len(arrays["rc"]),
                "occupied_even_cells": len(np.unique(arrays["block_xyz"], axis=0)),
            },
            indent=2,
        )
    )
