"""Paired native A-to-C surface checks using a fixed texture-study workspace."""

import csv
import hashlib
import json

import numpy as np

CONTROL = ("scrollphase", "harmos_remount", "harmos_refit", "average", "relink", "ck")
EXTRA = "scrollread"
PRIMARY = CONTROL[:4]
SHAPE_C = np.array((8732, 8732, 23878))
LOCK = "7d96f3c5fe7b3beb0825606f1cd1cc354fd8e63eaf70e9f3f11726388d0e5595"
REFIT = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def arrays(f):
    with np.load(f, allow_pickle=False) as n:
        return {k: n[k] for k in n.files}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def counts(x):
    return {str(t): int((x == t).sum()) for t in np.unique(x)}


def inside(x, shape=SHAPE_C):
    return np.isfinite(x).all(-1) & (x >= 0).all(-1) & (x <= shape - 1).all(-1)


def exposure_masks(exposure, kind, n):
    result = {"all": np.ones(n, bool)}
    if exposure is not None:
        for k, v in getattr(exposure, kind)().items():
            require(v.dtype == np.bool_ and v.shape == (n,), "Bad exposure shape")
            result[k] = v
    return result


def differences(errors, mask):
    result = {"n": int(mask.sum()), "methods": {}, "pairs": {}}
    if not mask.any():
        return result
    for name, v in errors.items():
        x = v[mask]
        result["methods"][name] = {
            "median": float(np.median(x)),
            "p90": float(np.quantile(x, 0.9)),
            "above_half": int((x > 0.5).sum()),
            "max": float(x.max()),
        }
    if EXTRA in errors:
        a = errors[EXTRA][mask]
        for name in PRIMARY:
            b = errors[name][mask]
            delta = a - b
            result["pairs"][name] = {
                "median": float(np.median(delta)),
                "wins": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "ties": int((delta == 0).sum()),
                "worst": float(delta.min()),
                "new_above_half": int(((a <= 0.5) & (b > 0.5)).sum()),
                "cleared": int(((a > 0.5) & (b <= 0.5)).sum()),
            }
    return result


def normal_roster(root):
    f = root / "surface/sites.json"
    raw = f.read_bytes().replace(b"\r\n", b"\n")
    require(
        digest(raw)
        == "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5",
        "Wrong profile manifest",
    )
    sites = json.loads(raw)["rows"]
    f = root / "surface/scores/profiles.csv"
    raw = f.read_bytes().replace(b"\r\n", b"\n")
    require(
        digest(raw)
        == "5df5ad7d362c9b7195dd3c813f11fa48b2f3b66a64da69911cb7732eb5700b8d",
        "Wrong profile results",
    )
    rows = list(csv.DictReader(raw.decode("utf8").splitlines()))
    require(
        len(sites) == len(rows) == 527
        and all(
            str(s["id"]) == r["id"] and s["segment"] == r["segment"]
            for s, r in zip(sites, rows, strict=True)
        ),
        "Profile alignment",
    )
    return sites, rows


def normals(root, controls, native=None, exposure=None):
    sites, rows = normal_roster(root)
    x, orig, direction = (
        np.array([s[k] for s in sites]) for k in ("source", "origin", "direction")
    )
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1, atol=1e-7, rtol=0)
    pos = controls(x)
    if native:
        pos[EXTRA] = native.forward_xyz(x)
    status = np.array([r["status"] for r in rows])
    good = status == "ok"
    require(good.sum() == 513, "Wrong accepted profile count")
    reference = np.array(
        [float(r["reference"]) if r["status"] == "ok" else np.nan for r in rows]
    )
    errors = {}
    out = {"attempted": len(x), "status": counts(status), "query_checks": {}}
    for key, y in pos.items():
        require(
            y.shape == x.shape and np.isfinite(y).all(), "Invalid profile prediction"
        )
        lag = np.einsum("ij,ij->i", y - orig, direction)
        errors[key] = np.abs(lag - reference)
        out["query_checks"][key] = {
            "outside_C": int((~inside(y)).sum()),
            "beyond_search_accepted": int(((np.abs(lag) > 4) & good).sum()),
        }
    for name, old in (
        ("average", "average"),
        ("scrollphase", "scrollphase"),
        ("harmos_remount", "harmos_direct"),
        ("ck", "ck"),
        ("relink", "relink"),
    ):
        wanted = [float(r[old + "_error"]) for r in rows if r["status"] == "ok"]
        np.testing.assert_allclose(errors[name][good], wanted, atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        np.median(errors["harmos_refit"][good]), 0.2378310341719423, atol=1e-7, rtol=0
    )
    masks = exposure_masks(exposure, "normals", len(rows))
    out["populations"] = {
        k: {"attempted": int(m.sum()), **differences(errors, good & m)}
        for k, m in masks.items()
    }
    return out


def texture_probes(job):
    from coordinates import frame

    src = arrays(job / "centers.npz")
    require(digest(src["id"].astype("<i8").tobytes()) == LOCK, "Wrong patch cohort")
    result = []
    for i in range(0, len(src["id"]), 12):
        q = frame(src, np.arange(i, i + 12))
        result.append(
            np.stack([q[:, 4, 8, 8], q[:, 0, 0, 0], q[:, -1, -1, -1]], axis=1)
        )
    return np.concatenate(result)


def metrics(src, scores, masks, summarize):
    totals = {}
    for metric, record in scores.items():
        rows = {}
        for cohort, m in masks.items():
            valid = m & np.logical_and.reduce([np.isfinite(x) for x in record.values()])
            row = {"attempts": int(m.sum()), "paired": int(valid.sum())}
            rows[cohort] = row
            idx = src["segment_idx"][valid]
            if len(np.unique(idx)) != 6:
                row["unavailable"] = "Fewer than six represented meshes"
                continue
            by_route = {k: v[valid] for k, v in record.items()}
            means = {
                k: np.array([x[idx == i].mean() for i in range(6)])
                for k, x in by_route.items()
            }
            row["means"] = {k: float(x.mean()) for k, x in means.items()}
            if EXTRA not in record:
                continue
            report = summarize(
                src["xyz"][valid],
                idx,
                by_route,
                [(k, EXTRA) for k in PRIMARY],
                draws=2000,
                seed=4,
            )
            row["comparisons"] = {}
            for k in PRIMARY:
                label = k + " minus " + EXTRA
                d = by_route[k] - by_route[EXTRA]
                entry = report["comparisons"][label]
                comparison = {
                    "gain": entry["delta"],
                    "wins": int((d > 0).sum()),
                    "losses": int((d < 0).sum()),
                    "ties": int((d == 0).sum()),
                    "worst": float(d.min()),
                    "better_meshes": entry["positive_meshes"],
                }
                for scale, g in report["grids"].items():
                    comparison[scale] = {
                        "cells": g["unique_cells"],
                        "usable": g["usable"],
                        "simultaneous95": g["paired"]
                        .get(label, {})
                        .get("simultaneous_95"),
                    }
                if metric == "V" and cohort == "all":
                    comparison["per_mesh"] = (means[k] - means[EXTRA]).tolist()
                row["comparisons"][k] = comparison
        totals[metric] = rows
    return totals


def analyze_texture(args, native=None, exposure=None):
    from acquire import Volume, plans
    from coordinates import frame
    from patch_geometry import GeometryAudit
    from scrollphase.prior import apply_map
    from stats.paired_blocks import summarize
    from texture.patch_ncc import patch_scores

    job = args.texture / "evaluation"
    src = arrays(job / "centers.npz")
    published = arrays(job / "scores.npz")
    require(
        digest(src["id"].astype("<i8").tobytes()) == LOCK
        and np.array_equal(src["id"], published["id"])
        and published["valid"].all(),
        "Wrong texture roster",
    )
    require(src["strict"].sum() == 1208, "Incorrect strict sites")
    refit = json.loads((args.refit / "frozen.json").read_bytes())
    require(
        digest(json.dumps(refit, sort_keys=True, separators=(",", ":")).encode())
        == REFIT,
        "Wrong earlier refit",
    )
    n = len(src["id"])
    arm = CONTROL + ((EXTRA,) if native else ())
    m = {"all": np.ones(n, bool), "strict": src["strict"].astype(bool)}
    options = {
        "cache": args.cache or args.texture / "ct",
        "parent_data": args.data,
        "ink_chunks": args.ink_chunks or args.texture / "unused",
    }
    a, c = Volume("A", **options), Volume("C", **options)
    # Restrict the cache to the original 18-voxel support plan regardless of other local data.
    original = plans(src)
    for volume in (a, c):
        keys = set(volume.plan(original[volume.scan], radius=18))
        require(keys.issubset(volume.blocks), "Incomplete original texture cache")
        volume.blocks = {k: volume.blocks[k] for k in keys}
    geometry = GeometryAudit(src)
    shape = (n,)
    outcomes = {
        k: {name: np.full(shape, np.nan) for name in arm} for k in ("V", "T", "raw")
    }
    status = {k: np.full(n, "unseen", dtype="U20") for k in arm}
    flags = np.zeros((n, 3), bool)
    max_radius = {k: 0 for k in arm}
    names = {
        "phase": "scrollphase",
        "hybrid": "harmos_remount",
        "average": "average",
        "relink": "relink",
        "ck": "ck",
    }
    for start in range(0, n, 12):
        q = arrays(job / "queries" / f"q{start:05}.npz")
        rows = q["rows"]
        require(
            np.array_equal(rows, np.arange(start, start + 12)),
            "Incorrect query sequence",
        )
        xyz = q["A"]
        np.testing.assert_array_equal(xyz, frame(src, rows))
        fields = {v: q[k] for k, v in names.items()}
        fields["harmos_refit"] = apply_map(
            refit, q["B"].reshape(-1, 3), inverse=True
        ).reshape(xyz.shape)
        if native:
            fields[EXTRA] = native.forward_xyz(xyz)
            bits = native.flags_xyz(xyz)
            for j, bit in enumerate((1, 2, 4)):
                flags[rows, j] = ((bits & bit) != 0).reshape(len(rows), -1).any(1)
        geometry.update(rows, {"A": xyz, **fields})
        if exposure is not None:
            extra = exposure.texture(rows, {"A": xyz, "B": q["B"], **fields})
            for k, v in extra.items():
                require(
                    v.shape == (len(rows),)
                    and v.dtype == bool
                    and k not in ("all", "strict"),
                    "Invalid exposure mask",
                )
                m.setdefault(k, np.zeros(n, bool))[rows] = v
        x = a.sample(xyz)
        for k in arm:
            y = fields[k]
            radius = np.max(np.abs(y - y[:, 4:5, 8:9, 8:9]), axis=(1, 2, 3, 4))
            max_radius[k] = max(max_radius[k], float(radius.max()))
            center_valid = inside(y[:, 4, 8, 8])
            patch_valid = inside(y).reshape(len(rows), -1).all(1)
            code = np.select(
                [~center_valid, ~patch_valid, radius > 30],
                ["invalid_center", "out_of_grid", "extent"],
                default="ok",
            )
            intensity = c.sample(y, strict=False)
            code[(code == "ok") & ~np.isfinite(intensity).all(axis=(1, 2, 3))] = (
                "cache_missing"
            )
            status[k][rows] = code
            for key, values in patch_scores(x, intensity).items():
                outcomes[key][k][rows] = np.where(code == "ok", values, np.nan)
        if start % 240 == 0:
            print("Texture sites processed", start + 12, flush=True)
    for j, k in enumerate(("relink", "ck", "average", "scrollphase", "harmos_remount")):
        for key in outcomes:
            np.testing.assert_allclose(
                outcomes[key][k], published["A_" + key][:, j], atol=1e-8, rtol=0
            )
    for key, target in {
        "V": 0.7016839798380078,
        "T": 0.7312564194067837,
        "raw": 0.9014717306449042,
    }.items():
        np.testing.assert_allclose(
            outcomes[key]["harmos_refit"].mean(), target, atol=1e-8, rtol=0
        )
    out = {
        "attempted": n,
        "support": {k: counts(v) for k, v in status.items()},
        "max_radius": max_radius,
        "nonfinite": {
            k: {name: int((~np.isfinite(x)).sum()) for name, x in val.items()}
            for k, val in outcomes.items()
        },
        "endpoints": metrics(src, outcomes, m, summarize),
    }
    if native:
        out["patches_with_any_flag"] = dict(
            zip(
                ("outside_lattice", "any_zero_node", "all_zero_nodes_at_a_point"),
                flags.sum(0).tolist(),
            )
        )
    return out, geometry.summary()
