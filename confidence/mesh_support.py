"""Summarize review priority on the six released PHerc. 1447 tifxyz vertex grids.

Reads only coordinates and metadata. The source mesh mirror is optional.
"""
from __future__ import annotations

from support import CANDIDATE_SHA, SELECTED, write_csv
from query import release
from scrollphase.model import ORIGINAL, RECON, REMOUNT
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import tifffile


def mesh_grid(path, digest):
    xyz = np.stack([tifffile.imread(path / f"{k}.tif") for k in "xyz"], axis=-1)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.dtype != np.float32:
        raise ValueError(f"Expected float32 vertex grid: {path.name}")
    ok = np.all(np.isfinite(xyz) & (xyz >= 0), axis=2)
    xyz[~ok] = -1
    if sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest() != digest:
        raise ValueError(f"Vertex digest differs for {path.name}")
    return xyz, ok


def summarize(folder, output, source_mirror=None, per_vertex=False):
    screen, decision = release()
    if not decision["old"]["review_cue"]:
        raise ValueError("No A → C review cue was approved by the frozen check")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if (manifest["parameter_file_sha256"] != CANDIDATE_SHA or len(manifest["meshes"]) != 6
            or manifest["source_intermediate_target"] != [ORIGINAL, RECON, REMOUNT]):
        raise ValueError("Wrong model, frames or mesh release")
    output.mkdir(parents=True, exist_ok=True)
    reports, mismatches = [], []
    for entry in manifest["meshes"]:
        path = folder / entry["output"]
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Unexpected path in transfer manifest")
        metadata = json.loads((path / "meta.json").read_text(encoding="utf8"))
        prov = metadata["scrollphase"]
        if (prov["source_id"] != ORIGINAL or prov["target_id"] != REMOUNT
                or prov["target_xyz_sha256"] != entry["output_xyz_sha256"]):
            raise ValueError("Mesh provenance differs from the release")
        xyz, valid = mesh_grid(path, entry["output_xyz_sha256"])
        positions = xyz[valid].astype(float)
        if len(positions) != entry["valid_vertices"] or int((~valid).sum()) != entry["holes"]:
            raise ValueError("Vertex support differs")
        if source_mirror:
            source_path = source_mirror / urlparse(entry["source_url"]).path.lstrip("/")
            if not source_path.resolve().is_relative_to(source_mirror.resolve()):
                raise ValueError("Unexpected source mirror location")
            orig, mask = mesh_grid(source_path, prov["source_xyz_sha256"])
            if not np.array_equal(valid, mask):
                raise ValueError("Source and remount hole positions differ")
            source_points = orig[mask].astype(float)
        chunks, errors = [], []
        for start in range(0, len(positions), 4096):
            sel = slice(start, start + 4096)
            # This restores the original input coordinate for the A → C cue.
            # It is not a calibration of the C → A inverse.
            a = screen.features.model.new_to_old(positions[sel])
            fields = screen.describe("old", a)
            chunks.append({k: fields[k] for k in ("tier", SELECTED, "d1_A", "d1_B")})
            if source_mirror:
                original_fields = screen.describe("old", source_points[sel])
                errors.append((int(np.sum(original_fields["tier"] != fields["tier"])),
                               float(np.max(np.abs(original_fields[SELECTED] - fields[SELECTED])))))
        d = {k: np.concatenate([batch[k] for batch in chunks]) for k in chunks[0]}
        ratio = d[SELECTED] / screen.limits["old"]["threshold"][SELECTED]
        tiers = d["tier"]
        outside, flagged = tiers == "outside", tiers == "review"
        ratio[outside] = np.nan
        row, col = np.nonzero(valid)
        j = int(np.nanargmax(ratio))
        report = dict(segment=entry["segment"], vertices=len(row), holes=int((~valid).sum()),
                      ordinary=int(np.sum(tiers == "ordinary")), review=int(np.sum(flagged)),
                      outside=int(np.sum(outside)), review_or_outside_fraction=float(np.mean(flagged | outside)),
                      median_nearest_A_voxels=float(np.median(d["d1_A"])),
                      median_nearest_B_voxels=float(np.median(d["d1_B"])),
                      median_score_ratio=float(np.nanmedian(ratio)), peak_in_scope_ratio=float(ratio[j]),
                      peak_row=row[j], peak_column=col[j])
        reports.append(report)
        if source_mirror:
            mismatches.append(dict(segment=entry["segment"], tier_changes=sum(t[0] for t in errors),
                                   maximum_score_change=max(t[1] for t in errors)))
        if per_vertex:
            rows = [dict(row=int(row[k]), column=int(col[k]), screen=tiers[k],
                         score_over_review_threshold="" if outside[k] else round(float(ratio[k]), 6))
                    for k in range(len(row))]
            write_csv(output / f"{path.name[:14]}_inspection.csv", rows)
        print(entry["segment"], report["ordinary"], report["review"], report["outside"], flush=True)
    write_csv(output / "mesh_priority.csv", reports)
    if source_mirror:
        write_csv(output / "mesh_sensitivity.csv", mismatches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transferred", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-mirror", type=Path, help="Optional original mirror containing PHerc1447/segments")
    p.add_argument("--per-vertex", action="store_true", help="Write valid zero-based row and column priorities")
    args = p.parse_args()
    summarize(args.transferred, args.out, args.source_mirror, args.per_vertex)
