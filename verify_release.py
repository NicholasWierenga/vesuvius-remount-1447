"""Check the released coordinates, mesh files and reported model discrepancies offline."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from scrollphase.fit import validate_training, read_pairs
from scrollphase.model import PARAMETERS, RECON, ORIGINAL, REMOUNT, Transfer

ROOT = Path(__file__).resolve().parent
PIN = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def data_plan():
    train, dense = [ROOT / "calibration" / n for n in ("train.jsonl", "dense.jsonl")]
    validate_training(train, dense)
    require(
        len(read_pairs([train], "old_sharp")[0]) == 953, "Wrong original calibration"
    )
    require(
        len(read_pairs([train, dense], "sharp_dec")[0]) == 4429,
        "Wrong direct calibration",
    )
    rows = json.loads((ROOT / "sites.json").read_bytes())
    extra = json.loads((ROOT / "extra.json").read_bytes())
    require(
        Counter(row["split"] for row in rows)
        == dict(train=960, dev=192, eval=336, reserve=192),
        "Site counts",
    )
    panel = json.loads((ROOT / "surface/sites.json").read_bytes())["rows"]
    require(len(panel) == 527, "Vertex panel count")
    for frame, key in (("old", "source"), ("sharp", "sharp"), ("dec", "origin")):
        first = np.array([item[frame] for item in rows])
        need = np.array([item[frame] for item in rows if item["split"] != "train"])
        require(not cKDTree(first).query_pairs(1, p=np.inf), "Main block adjacency")
        occupied = set(map(tuple, first))
        if frame != "old":
            more = np.array([item[frame] for item in extra])
            require(
                cKDTree(need).query(more, p=np.inf)[0].min() >= 4,
                "Extra block separation",
            )
            occupied.update(map(tuple, more))
        panel_blocks = {tuple(np.floor_divide(r[key], 64).astype(int)) for r in panel}
        require(
            len(panel_blocks) == 527 and not occupied.intersection(panel_blocks),
            "Follow-up block overlap",
        )
    print("Site plans and calibration checks passed")


def meshes():
    root = ROOT / "transferred"
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(manifest["parameter_file_sha256"] == PIN, "Different mesh calibration")
    files = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        require(name not in files, "Duplicate digest")
        files[name] = h
    actual = {
        p.relative_to(root).as_posix()
        for p in (root / "meshes").rglob("*")
        if p.is_file()
    }
    require(len(files) == 24 and set(files) == actual, "Unexpected mesh inventory")
    for path, digest in files.items():
        require(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == digest,
            "Changed mesh file " + path,
        )
    vertices = holes = 0
    for item in manifest["meshes"]:
        path = root / item["output"]
        meta = json.loads((path / "meta.json").read_bytes())
        require(meta["scrollphase"]["target_id"] == REMOUNT, "Wrong mesh frame")
        xyz = np.stack([tifffile.imread(path / (c + ".tif")) for c in "xyz"], axis=-1)
        mask = np.all((xyz >= 0) & np.isfinite(xyz), axis=-1)
        require(np.all(xyz[~mask] == -1), "Hole encoding")
        require(
            mask.sum() == item["valid_vertices"] and (~mask).sum() == item["holes"],
            "Vertex counts",
        )
        vertices += int(mask.sum())
        holes += int((~mask).sum())
    require((vertices, holes) == (291464, 117360), "Wrong mesh totals")
    print(f"Verified 24 files, {vertices} transferred vertices and {holes} holes")


def positions(model):
    if model is None:
        model = PARAMETERS
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    print("Model SHA-256", digest)
    require(
        hashlib.sha256(PARAMETERS.read_bytes()).hexdigest() == PIN,
        "Shipped parameters changed",
    )
    total = 0
    for split in ("eval", "reserve"):
        refs = [
            json.loads(line)
            for line in (ROOT / "results" / (split + ".jsonl"))
            .read_bytes()
            .splitlines()
        ]
        scores = csv_rows(ROOT / "results" / (split + "_errors.csv"))
        for frame, volume in (("sharp", RECON), ("old", ORIGINAL)):
            f = Transfer(volume, model)
            ref = {r["site_index"]: r for r in refs if r["source"] == frame}
            sub = {int(s["site_index"]): s for s in scores if s["source"] == frame}
            require(
                ref.keys() == sub.keys()
                and len(ref) == (336 if split == "eval" else 192),
                "Wrong score cohort",
            )
            require(
                all(r["status"] == sub[i]["status"] for i, r in ref.items()),
                "Inconsistent rejection",
            )
            keep = [i for i, r in ref.items() if r["status"] == "ok"]
            x = np.array([ref[i]["source_xyz"] for i in keep])
            y = np.array([ref[i]["target_xyz"] for i in keep])
            result = f.old_to_new(x)
            canonical = Transfer(volume).old_to_new(x)
            worst = float(np.linalg.norm(result - canonical, axis=1).max())
            require(worst < 1e-4, "Refit deviates from shipped coordinates")
            np.testing.assert_allclose(f.new_to_old(result), x, atol=1.1e-4, rtol=0)
            residual = np.linalg.norm(y - result, axis=1)
            np.testing.assert_allclose(
                residual,
                [float(sub[i]["scrollphase"]) for i in keep],
                atol=1e-4,
                rtol=0,
            )
            total += len(keep)
            print(
                f"{frame} {split}: {len(keep)} accepted, median {np.median(residual):.5f}, largest change {worst:.3g} C voxels"
            )
    require(total == 1012, "Unexpected total accepted references")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, help="Optional freshly rebuilt model to compare"
    )
    args = p.parse_args()
    data_plan()
    meshes()
    positions(args.model)
