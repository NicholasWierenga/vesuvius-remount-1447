"""Audit overlap of registration inputs with PHerc1447 comparison sites.

Only local coordinate requests, manifests, and public status flags are read.
No image values, new registration, or use of measured errors for selection.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIN = {
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "extra.json": "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3",
    "surface/sites.json": "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5",
    "scrollphase/prior.py": "cb5205bd03a39d3dc37db59e588ee92450e3fc2c02afdf122ebcda6b8ae90040",
}
COHORT = "7d96f3c5fe7b3beb0825606f1cd1cc354fd8e63eaf70e9f3f11726388d0e5595"
STRICT_MASK = "373453d1d0cc59eca1e490b953bc9303553bb241bd0ded0774ab1dac90a33754"
REFERENCE_FIT = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"
REFERENCE_TRACE = "f33cddc8a9a2524e0783554b99e4aa85ddedf193cd6cfe48367abfda48678f59"
SCALES = (1, 2, 8, 32)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(root, name):
    raw = (Path(root) / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == PIN[name], f"Unexpected A5 file {name}")
    return raw


def prior_apply(root):
    name = "scrollphase/prior.py"
    checked(root, name)
    spec = importlib.util.spec_from_file_location("a5_prior", Path(root) / name)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj.apply_map


def direct_inputs(fit):
    fit = Path(fit)
    transform = json.loads((fit / "frozen.json").read_text(encoding="utf8"))
    require(transform["fixed_volume"].startswith("20261223155235-"), "Expected B fixed")
    require(
        "inverse" in transform["deformation"], "Need the complete fitted inverse spline"
    )
    rows = json.loads((fit / "footprints.json").read_text(encoding="utf8"))
    canonical = json.dumps(sorted(rows), separators=(",", ":"), sort_keys=True).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    boxes = {(key, scale): [] for key in ("b", "c") for scale in SCALES}
    for key, s, low, high in rows:
        require((key, s) in boxes, "Unexpected trace frame or pyramid scale")
        a = np.array([low, high])
        require(
            a.shape == (2, 3) and a.dtype.kind in "iu" and (a[0] < a[1]).all(),
            "Malformed half-open read",
        )
        # Level.read stores lower and upper in ZYX at this pyramid level.
        boxes[key, s].append(a[:, ::-1] * s)
    boxes = {
        k: np.asarray(v, dtype=np.int64).reshape(-1, 2, 3) for k, v in boxes.items()
    }
    require(all(len(boxes[k, 1]) > 0 for k in ("b", "c")), "Trace missing native reads")
    fit_digest = hashlib.sha256(
        json.dumps(
            transform, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    info = {
        "fit_sha256": fit_digest,
        "reference_fit": fit_digest == REFERENCE_FIT,
        "trace_sha256": digest,
        "reference_trace": digest == REFERENCE_TRACE,
        "calls": len(rows),
        "landmarks": len(transform["fixed_landmarks"]),
        "reads_by_frame_scale": {f"{k}_{s}": len(a) for (k, s), a in boxes.items()},
    }
    return transform, boxes, info


def block_boxes(blocks):
    lo = np.asarray(blocks, dtype=np.int64).reshape(-1, 3) * 64
    return np.stack((lo, lo + 64), axis=1)


def remount_boxes(root):
    main = json.loads(checked(root, "sites.json"))
    dense = json.loads(checked(root, "extra.json"))
    train = [r for r in main if r["split"] == "train"]
    # Include all attempted calibration blocks, even unsuccessful matches.
    require((len(train), len(dense)) == (960, 3718), "Unexpected trial count")
    return {
        k: block_boxes([r[f] for r in train + dense if f in r])
        for k, f in (("a", "old"), ("b", "sharp"), ("c", "dec"))
    }


def candidates(lo, hi, box):
    """Return indices of half-open boxes with at least one common voxel."""
    possible = np.ones(len(box), bool)
    for k in range(3):
        possible &= (lo[k] < box[:, 1, k]) & (box[:, 0, k] < hi[k])
    return np.flatnonzero(possible)


def touches(blocks, box):
    return np.array([bool(len(candidates(lo, hi, box))) for lo, hi in blocks])


def footprint(samples, box):
    """Check the exact positive-weight trilinear stencil, without filling its bounding box."""
    x = np.asarray(samples).reshape(-1, 3)
    require(np.isfinite(x).all(), "Nonfinite coordinates")
    lo = np.floor(x.min(0)).astype(np.int64)
    hi = np.ceil(x.max(0)).astype(np.int64) + 1
    ids = candidates(lo, hi, box)
    if not len(ids):
        return False
    # For each point exactly one or two integers per axis have nonzero weight.
    # Cartesian products overlap iff the three integer intervals overlap.
    lower = np.floor(x).astype(np.int64)
    upper = np.ceil(x).astype(np.int64) + 1
    return any(
        np.any(np.all((lower < box[j, 1]) & (box[j, 0] < upper), axis=1)) for j in ids
    )


def block_exposure(blocks, reads, training):
    out = {}
    for s in SCALES:
        for k in ("b", "c"):
            out[f"s{s}_{k}"] = touches(blocks[k], reads[k, s])
        out[f"s{s}_either"] = out[f"s{s}_b"] | out[f"s{s}_c"]
    out["direct_native_overlap"] = out["s1_either"]
    out["direct_through8"] = out["s1_either"] | out["s2_either"] | out["s8_either"]
    for k in blocks:
        out["remount_" + k] = touches(blocks[k], training[k])
    out["remount_native_overlap"] = np.logical_or.reduce(
        [out["remount_" + k] for k in blocks]
    )
    return out


def texture_masks(fit, job, root=None):
    """Return frozen row masks for descriptive checks. The main cohort is unmodified."""
    root = Path(root or ROOT)
    job = Path(job)
    apply = prior_apply(root)
    direct, reads, _ = direct_inputs(fit)
    train = remount_boxes(root)
    with np.load(job / "centers.npz", allow_pickle=False) as z:
        ids = z["id"]
        require(
            hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == COHORT,
            "Different surface cohort or row order",
        )
        result = {
            "id": ids,
            "strict": z["strict"],
            "mesh": z["segment_idx"],
            "block_xyz": z["block_xyz"],
        }
        centers = {k: z[k] for k in ("A", "B", "hybrid")}
    n = len(ids)
    require(
        n == 1536 and result["strict"].dtype == bool and result["strict"].sum() == 1208,
        "Wrong strict sensitivity mask",
    )
    require(
        hashlib.sha256(result["strict"].astype("u1").tobytes()).hexdigest()
        == STRICT_MASK,
        "Changed texture sensitivity mask",
    )
    require(
        np.array_equal(result["block_xyz"], np.floor(centers["A"] / 256))
        and np.array_equal(result["mesh"], np.repeat(np.arange(6), 256)),
        "Unexpected texture clustering",
    )
    for k in (
        "direct_native_b",
        "direct_native_c_refit",
        "direct_native_c_hybrid",
        "remount_native_a",
        "remount_native_b",
        "remount_native_c_refit",
        "remount_native_c_hybrid",
        "direct_scale2",
        "direct_scale8",
        "direct_scale32",
    ):
        result[k] = np.zeros(n, bool)
    for start in range(0, n, 12):
        rows = np.arange(start, min(n, start + 12))
        with np.load(job / "queries" / f"q{start:05}.npz", allow_pickle=False) as z:
            require(np.array_equal(z["rows"], rows), "Wrong batch IDs")
            data = {k: z[k] for k in centers}
        for k, x in data.items():
            require(x.shape == (len(rows), 9, 17, 17, 3), "Wrong sample frame")
            require(
                np.allclose(x[:, 4, 8, 8], centers[k][rows], atol=5e-8, rtol=0),
                "Misplaced patch center",
            )
        b = data["B"]
        target = apply(direct, b.reshape(-1, 3), inverse=True).reshape(b.shape)
        for j, i in enumerate(rows):
            for key, frame, patch in (
                ("b", "b", b[j]),
                ("c_refit", "c", target[j]),
                ("c_hybrid", "c", data["hybrid"][j]),
            ):
                result["direct_native_" + key][i] = footprint(patch, reads[frame, 1])
                result["remount_native_" + key][i] = footprint(patch, train[frame])
                for s in (2, 8, 32):
                    result[f"direct_scale{s}"][i] |= footprint(patch, reads[frame, s])
            result["remount_native_a"][i] = footprint(data["A"][j], train["a"])
    for k in ("direct", "remount"):
        result[k + "_native_overlap"] = np.logical_or.reduce(
            [v for name, v in result.items() if name.startswith(k + "_native_")]
        )
    result["direct_through8"] = (
        result["direct_native_overlap"]
        | result["direct_scale2"]
        | result["direct_scale8"]
    )
    result["eligible_disjoint"] = ~(
        result["direct_native_overlap"] | result["remount_native_overlap"]
    )
    result["strict_disjoint"] = result["strict"] & result["eligible_disjoint"]
    return result


def count_masks(masks, use):
    return {
        "rows": int(use.sum()),
        **{
            key: int(np.count_nonzero(v & use))
            for key, v in masks.items()
            if v.dtype == bool
        },
    }


def block_rows(root, split):
    raw = (root / "results" / (split + ".jsonl")).read_text(encoding="utf-8-sig")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rows = [r for r in rows if r["source"] == "sharp"]
    source = json.loads(checked(root, "sites.json"))
    for r in rows:
        m = source[int(r["site_index"])]
        require(
            r["split"] == split
            and r["target"] == "dec"
            and m["band"] == r["band"]
            and m["split"] == split
            and m["sharp"] == r["source_block_xyz"]
            and m["dec"] == r["target_block_xyz"],
            "Incorrect block identity",
        )
    require(
        len({r["site_index"] for r in rows})
        == sum(m["split"] == split for m in source)
        == len(rows),
        "Incomplete or duplicate sites",
    )
    return rows


def shared_cells(a, b, sizes=(64, 256, 512)):
    out = {}
    for side in sizes:
        one, two = (
            {tuple(x) for x in np.floor_divide(v, side).astype(int)} for v in (a, b)
        )
        out[str(side)] = {
            "first": len(one),
            "second": len(two),
            "common": len(one & two),
        }
    return out


def normal_rows(root):
    sites = json.loads(checked(root, "surface/sites.json"))["rows"]
    with (root / "surface" / "scores" / "profiles.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        status = {int(r["id"]): r["status"] for r in csv.DictReader(f)}
    require(len(status) == len(sites) == 527, "Unexpected normal profile cohort")
    return sites, np.array([status[r["id"]] == "ok" for r in sites])


def table(out, records):
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def run(root, fit, job, out):
    root = Path(root).resolve()
    require(
        not out.resolve().is_relative_to(root),
        "Keep output outside the public checkout",
    )
    out.mkdir(parents=True, exist_ok=True)
    _, reads, summary = direct_inputs(fit)
    training = remount_boxes(root)
    dev = [r for r in json.loads(checked(root, "sites.json")) if r["split"] == "dev"]
    held = {
        "b": block_boxes([r["sharp"] for r in dev]),
        "c": block_boxes([r["dec"] for r in dev]),
    }
    fit_usage = {}
    for frame in ("b", "c"):
        left = training[frame]
        right = reads[frame, 1]
        fit_usage[frame] = {
            "remount_attempted_blocks": len(left),
            "intersecting_direct_native_requests": int(touches(left, right).sum()),
            "direct_native_requests": len(right),
            "intersecting_remount_attempts": int(touches(right, left).sum()),
            "remount_dev_blocks_intersecting_direct": int(
                touches(held[frame], right).sum()
            ),
        }
    summary["training_footprints"] = fit_usage
    rows = []
    coords = []
    for split in ("eval", "reserve"):
        sites = block_rows(root, split)
        blocks = {
            k: block_boxes([r[name + "_block_xyz"] for r in sites])
            for k, name in (("b", "source"), ("c", "target"))
        }
        coords.append({k: v[:, 0] for k, v in blocks.items()})
        masks = block_exposure(blocks, reads, training)
        masks["remount_dev_overlap"] = touches(blocks["b"], held["b"]) | touches(
            blocks["c"], held["c"]
        )
        valid = np.array([r["status"] == "ok" for r in sites])
        summary[split] = {
            "attempted": count_masks(masks, np.ones_like(valid)),
            "usable": count_masks(masks, valid),
        }
        rows.extend(
            {
                "split": split,
                "site": r["site_index"],
                "band": r["band"],
                "usable": int(valid[i]),
                **{k: int(v[i]) for k, v in masks.items()},
            }
            for i, r in enumerate(sites)
        )
    table(out / "blocks.csv", rows)
    summary["eval_reserve_cell_sharing"] = {
        k: shared_cells(coords[0][k], coords[1][k]) for k in ("b", "c")
    }
    normals, valid = normal_rows(root)
    loc = {
        k: np.array([r[key] for r in normals])
        for k, key in (("a", "source"), ("b", "sharp"), ("c", "origin"))
    }
    normal = block_exposure(
        {k: block_boxes(x // 64) for k, x in loc.items()}, reads, training
    )
    summary["normals"] = {
        "attempted": count_masks(normal, np.ones_like(valid)),
        "usable": count_masks(normal, valid),
    }
    table(
        out / "normals.csv",
        [
            {
                "id": r["id"],
                "usable": int(valid[i]),
                **{k: int(v[i]) for k, v in normal.items()},
            }
            for i, r in enumerate(normals)
        ],
    )
    if job is not None:
        texture = texture_masks(fit, job, root)
        np.savez(out / "texture_masks.npz", **texture)
        summary["texture"] = {
            k: count_masks(texture, ix)
            for k, ix in (("all", np.ones(1536, bool)), ("strict", texture["strict"]))
        }
        summary["normal_texture_cells_A"] = shared_cells(
            loc["a"], texture["block_xyz"] * 256, (256, 512)
        )
        summary["texture"]["mesh_counts"] = [
            count_masks(texture, texture["mesh"] == i) for i in range(6)
        ]
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--fit", type=Path, required=True)
    cli.add_argument(
        "--job",
        type=Path,
        help="A5 texture evaluation folder with centers.npz and queries",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.fit, args.job, args.out)
