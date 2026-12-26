"""Offline readback of the six pinned PHerc. 1447 hybrid transfers.

Run from the checkout root with python -m hybrid.check_meshes --cache CACHE
--sources MIRROR --out OUT. The reference calls the same underlying maps
directly in the texture study's order. This is not an alignment benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import reproduce_meshes as base
from reader.harmos import Transform
from scrollphase.model import PARAMETERS, SHAPES, load_model

from hybrid import load, mesh

HARMOS_SHA = "b95155b115e8734f158dc632a8ae637c946c3c74211edc85487aeed587b72e38"
PITCH_RATIO = 8.139 / 8.640


def _bundle(path):
    if {p.name for p in path.iterdir()} != set(base.FILES):
        raise ValueError(f"Expected exactly four canonical files at {path}")
    return sha256(b"".join((path / f).read_bytes() for f in base.FILES)).hexdigest()


def _reference(xyz, harmos, direct):
    """Point mode, no sheet normal, no affine substitute or second A-to-B map."""
    result = np.empty_like(xyz, dtype=np.float64)
    for start in range(0, len(xyz), 32768):
        sl = slice(start, start + 32768)
        b = harmos.to_new(xyz[sl], "point", None)
        base.require(base.in_frame(b, SHAPES[base.SHARP]).all(), "Outside reconstruction B")
        result[sl] = direct.old_to_new(b, corrected=True)
    base.require(base.in_frame(result, SHAPES[base.TARGET]).all(), "Outside remount C")
    return result


def _check(seg, src, dst, model, harmos, direct):
    a, valid, old = base.read_mesh(src)
    x = a[valid].astype(np.float64)
    base.require(base.in_frame(x, SHAPES[base.SOURCE]).all(), "Outside source A")
    base.require(old["scale"] == [0.05, 0.05], "Unexpected source grid pitch")
    start = process_time()
    info = mesh(model, src, dst, source_id=base.SOURCE, common_raster=False)
    transfer_cpu = process_time() - start
    c, mask, meta = base.read_mesh(dst)
    base.require(a.shape == c.shape and np.array_equal(valid, mask), "Grid or hole change")
    base.require(meta["scrollphase"] == info and bool(info.get("hybrid")), "Missing route")
    base.require(
        meta["volume_id"] == base.TARGET and meta["coordinate_level"] == 0,
        "Expected level-0 C coordinates",
    )
    base.require(
        info["source_id"] == base.SOURCE
        and info["target_id"] == base.TARGET
        and info["raster"] == "native",
        "Frame or raster mismatch",
    )
    base.require(
        info["valid"] == len(x)
        and info["holes"] == int((~valid).sum())
        and info["masked"] == 0
        and "mask" not in meta,
        "Unexpected mask counts",
    )
    base.require(
        np.allclose(meta["scale"], np.multiply(old["scale"], PITCH_RATIO), rtol=1e-12, atol=0),
        "Wrong physical sampling scale",
    )
    for array, key in ((a, "source_xyz_sha256"), (c, "target_xyz_sha256")):
        base.require(
            sha256(array.astype("<f4", copy=False).tobytes()).hexdigest() == info[key],
            f"Wrong {key}",
        )
    base.require(base.in_frame(c[valid], SHAPES[base.TARGET]).all(), "Stored C out of bounds")
    ref = _reference(x, harmos, direct)
    base.require(np.array_equal(c[valid], ref.astype(np.float32)), "Not the point-mode composition")
    error = base.norm(c[valid].astype(float) - ref)
    complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    _, before = base.cell_geometry(a, complete)
    _, after = base.cell_geometry(c, complete)
    base.require(_bundle(src) == base.INPUTS[seg], "Source changed during transfer")
    return {
        "segment": seg,
        "rows": valid.shape[0],
        "columns": valid.shape[1],
        "valid": len(x),
        "holes": info["holes"],
        "complete_cells": int(complete.sum()),
        "opposed_before": int(before.sum()),
        "opposed_after": int(after.sum()),
        "new_opposed": int((after & ~before).sum()),
        "outside_abc": 0,
        "float32_equal": len(x),
        "max_storage_error_c_voxels": float(error.max()),
        "transfer_cpu_s": round(transfer_cpu, 6),
        "output_xyz_sha256": info["target_xyz_sha256"],
        "output_bundle_sha256": _bundle(dst),
    }


def _reverse(model, src, dst):
    """Evaluate every stored (float32) C point, including near-axis vertices."""
    from hybrid.reverse import TOL, _sharp_back

    a, valid, _ = base.read_mesh(src)
    c, mask, _ = base.read_mesh(dst)
    base.require(np.array_equal(mask, valid), "Changed support")
    original = a[valid].astype(float)
    stored = c[valid].astype(float)
    recovered = model.new_to_old(stored)
    b2, c2 = model.stages(recovered)
    b = _sharp_back(model._sharp, stored)
    e_b, e_c = float(abs(b2 - b).max()), float(abs(c2 - stored).max())
    base.require(max(e_b, e_c) <= TOL, "Reverse cycle failed")
    return {
        "reverse_count": len(stored),
        "reverse_max_B": e_b,
        "reverse_max_C": e_c,
        "max_A_component": float(abs(original - recovered).max()),
        "max_A_distance": float(base.norm(original - recovered).max()),
    }


def run(cache, sources, out, reverse=False):
    start = process_time()
    file = cache / "harm1447.json"
    base.require(sha256(file.read_bytes()).hexdigest() == HARMOS_SHA, "HARMOS data differs")
    base.require(
        sha256(PARAMETERS.read_bytes()).hexdigest() == base.PARAM_SHA256,
        "ScrollPhase parameters differ",
    )
    for seg, expected in base.INPUTS.items():
        src = sources / base.source_key(seg)
        base.require(_bundle(src) == expected, f"Source bundle differs: {seg}")
        base.require(src.resolve() not in out.resolve().parents, "Output inside a source grid")
    model = load(cache)
    direct = load_model("PHerc1447-sharp")
    base.require(direct.old_id == base.SHARP and direct.new_id == base.TARGET, "Wrong B to C map")
    harmos = Transform(file)
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    for seg in base.INPUTS:
        row = _check(
            seg, sources / base.source_key(seg), out / base.target_key(seg), model, harmos, direct
        )
        if reverse:
            row.update(_reverse(model, sources / base.source_key(seg), out / base.target_key(seg)))
        rows.append(row)
        print(seg, row["valid"], row["holes"], flush=True)
    with (out / "meshes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "valid",
            "holes",
            "complete_cells",
            "opposed_before",
            "opposed_after",
            "new_opposed",
            "outside_abc",
            "float32_equal",
        )
    }
    result = dict(
        meshes=len(rows),
        **totals,
        max_storage_error_c_voxels=max(r["max_storage_error_c_voxels"] for r in rows),
        transfer_cpu_s=round(sum(r["transfer_cpu_s"] for r in rows), 6),
        check_including_transfer_cpu_s=round(process_time() - start, 6),
        scope="Native grid serialization versus direct evaluation of the same maps.",
    )
    if reverse:
        result["reverse_count"] = sum(r["reverse_count"] for r in rows)
        for key in ("reverse_max_B", "reverse_max_C", "max_A_component", "max_A_distance"):
            result[key] = max(r[key] for r in rows)
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Contains harm1447.json")
    parser.add_argument("--sources", type=Path, required=True, help="Original six-grid S3 mirror")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--reverse", action="store_true", help="Check every stored vertex and fail on any refusal"
    )
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
