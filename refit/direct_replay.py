"""Replay PHerc1447 B-to-C registration comparisons from local inputs only.

The FFT and one-dimensional profile references are frozen observations.
The raw grid correlations are recomputed from the original decoded CT cubes.
All per-site files belong in a private work directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
import vc_delta3d
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates

SPLITS = {"eval": 336, "reserve": 192}
SOURCE_ID, TARGET_ID = "20261223155235", "20261223111419"
REFERENCE_FIT = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"
REFERENCE_BOXES = "f33cddc8a9a2524e0783554b99e4aa85ddedf193cd6cfe48367abfda48678f59"
PINS = {
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "calibration/train.jsonl": "57a70e263b936cb2b91d2fb510266192ce4eb9aad5065e76e3cf313dab418bd2",
    "calibration/dense.jsonl": "2d815025178272dd73a26c6a6daef8040c5c88b9f8093bb62f6e3a5e4dc54d72",
    "surface/sites.json": "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5",
    "surface/scores/profiles.csv": "5df5ad7d362c9b7195dd3c813f11fa48b2f3b66a64da69911cb7732eb5700b8d",
    "scrollphase/pherc1447.npz": "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1",
    "results/eval.jsonl": "a2b1f95a6c73626112c12afd2d0f370c106b9d4c12b51504342ee584e7aec92a",
    "results/eval_errors.csv": "0c4cda95395cb80f9497e5e2cee5ab890154b691368ed5cc008c7240ab138312",
    "results/eval_grid.csv": "fd04970d003cbacaf0fbb399f66369156eb1d35e021e68008446857127ed49e3",
    "results/reserve.jsonl": "cc6274fd01193dd72906404801f690ea88e4b508bcef6e0d9ae81f838c3136d8",
    "results/reserve_errors.csv": "e7c7c01eda84e64f12ec71bb817eb9b5372ed96817c895c975a449dc54b8fab6",
    "results/reserve_grid.csv": "f12e4f1fb2e6ed844f1714f1781677d8d4c2e93b3118fa664838c509f6a10c5f",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def direct_map(path):
    """Return the native XYZ B-to-C adapter and canonical JSON digest."""
    from scrollphase.prior import apply_map

    fit = json.loads(path.read_bytes())
    require(fit["fixed_volume"].startswith(SOURCE_ID + "-"), "Expected B fixed")
    if "moving_volume" in fit:
        require(fit["moving_volume"].startswith(TARGET_ID + "-"), "Expected C moving")
    deformation = fit["deformation"]
    require(deformation["kernel"] == "-r" and "inverse" in deformation, "Need inverse TPS")
    for k in ("fixed_landmarks", "moving_landmarks"):
        pts = np.asarray(fit[k], float)
        require(pts.shape == (216, 3) and np.isfinite(pts).all(), "Unexpected direct fit")

    def transform(xyz):
        x = np.asarray(xyz, float)
        require(x.ndim == 2 and x.shape[1] == 3, "Expect N by 3 native XYZ")
        y = apply_map(fit, x, inverse=True)
        require(y.shape == x.shape and np.isfinite(y).all(), "Invalid B-to-C result")
        return y

    return transform, canonical_sha(fit)


def native_boxes(footprints):
    """Native read bounds are half open, stored in volume ZYX order."""
    boxes = {}
    for scan in ("b", "c"):
        bounds = [
            (lo[::-1], hi[::-1]) for s, level, lo, hi in footprints if s == scan and level == 1
        ]
        a = np.asarray(bounds, dtype=np.int64)
        require(
            a.ndim == 3 and a.shape[1:] == (2, 3) and np.all(a[:, 1] > a[:, 0]),
            f"Invalid or missing {scan} native footprints",
        )
        boxes[scan] = a
    return boxes


def overlaps(site, boxes):
    for frame, key in (("sharp", "b"), ("dec", "c")):
        start = 64 * np.asarray(site[frame], dtype=int)
        b = boxes[key]
        if np.any(np.all((b[:, 0] < start + 64) & (b[:, 1] > start), axis=1)):
            return 1
    return 0


def local_spline(root):
    """The original 40-neighbor interpolation control uses only calibration rows."""
    samples = []
    for name in ("train", "dense"):
        path = root / "calibration" / (name + ".jsonl")
        for text in path.read_text(encoding="utf8").splitlines():
            r = json.loads(text)["sharp_dec"]
            if r["ok"] and r["cc"] >= 0.64:
                samples.append(r)
    require(len(samples) == 4429, "Unexpected B-to-C calibration count")
    x, y = (np.asarray([r[k] for r in samples], float) for k in ("xyz", "target"))
    scale = np.array([0.001, 0.001, 0.002])
    fn = RBFInterpolator(
        x * scale, y, neighbors=40, kernel="thin_plate_spline", smoothing=0.15, degree=1
    )
    return lambda q: fn(q * scale)


def references(root, split, sites):
    """Align all accepted and failed FFT records to the pre-existing split."""
    path = root / "results" / (split + ".jsonl")
    all_rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in all_rows if r["source"] == "sharp"]
    index = {r["site_index"]: r for r in rows}
    ids = [i for i, site in enumerate(sites) if site["split"] == split]
    require(
        len(index) == len(rows) == len(ids) == SPLITS[split] and set(index) == set(ids),
        f"Wrong {split} FFT roster",
    )
    for i in ids:
        r, site = index[i], sites[i]
        require(
            r["split"] == split
            and r["band"] == site["band"]
            and r["target"] == "dec"
            and r["source_block_xyz"] == site["sharp"]
            and r["target_block_xyz"] == site["dec"],
            f"Inconsistent frozen site {i}",
        )
    return {i: index[i] for i in ids}


def comparison_table(root, split, label):
    rows = read_csv(root / "results" / f"{split}_{label}.csv")
    return {int(r["site_index"]): r for r in rows if r["source"] == "sharp"}


def site_info(site, i, boxes):
    return {
        "split": site["split"],
        "site": i,
        "band": site["band"],
        "direct_native_overlap": overlaps(site, boxes),
    }


def match_errors(sites, refs, original, comp, direct, spline, boxes):
    accepted = [i for i, r in refs.items() if r["status"] == "ok"]
    require(
        set(refs) == set(original)
        and all(r["status"] == original[i]["status"] for i, r in refs.items()),
        "Original FFT statuses changed",
    )
    xyz = np.array([refs[i]["source_xyz"] for i in accepted])
    observed = np.array([refs[i]["target_xyz"] for i in accepted])
    predicted = comp.predict(xyz, "sharp")
    errors = {k: np.linalg.norm(v - observed, axis=1) for k, v in predicted.items()}
    for key, arr in errors.items():
        np.testing.assert_allclose(
            arr, [float(original[i][key]) for i in accepted], atol=1e-8, rtol=0
        )
    direct_err = np.linalg.norm(direct(xyz) - observed, axis=1)
    spline_err = np.linalg.norm(spline(xyz) - observed, axis=1)
    return [
        dict(
            **site_info(sites[i], i, boxes),
            relink_refit=direct_err[j],
            A5=errors["scrollphase"][j],
            A5data_local_spline=spline_err[j],
            prior_mean=errors["affine_average"][j],
            **{key: v[j] for key, v in errors.items() if key != "scrollphase"},
        )
        for j, i in enumerate(accepted)
    ]


def cube(cache, scan, block_xyz, expected_sha):
    """Load and verify one exact cached 64 x 64 x 64 level-zero byte cube. Never fetch."""
    key = "_".join(str(q) for q in reversed(block_xyz)) + ".bin"
    blob = (cache / scan / "0" / "blocks" / key).read_bytes()
    raw = vc_delta3d.decompress(blob, 64**3) if blob else bytes(64**3)
    require(
        len(raw) == 64**3 and hashlib.sha256(raw).hexdigest() == expected_sha,
        f"Wrong decoded CT cube {scan}/{key}",
    )
    return np.frombuffer(raw, np.uint8).reshape((64,) * 3)


def grid_score(v, ct, positions):
    """Identical point set for every map, including target zero intensities."""
    common = np.ones(len(v), bool)
    for q in positions.values():
        common &= ((q >= 0) & (q <= 63)).all(1)
    n = int(common.sum())
    if n < 100:
        return n, "too_few", {}
    ref = v[common]
    signals = {
        k: map_coordinates(ct, q[common, ::-1].T, output=np.float32, order=1, prefilter=False)
        for k, q in positions.items()
    }
    if ref.std() < 2 or any(a.std() < 2 for a in signals.values()):
        return n, "low_contrast", {}
    return n, "ok", {k: float(np.corrcoef(ref, a)[0, 1]) for k, a in signals.items()}


def raw_grids(sites, refs, original, comp, direct, boxes, cache):
    from scrollphase.compare import grid_for_site

    require(set(refs) == set(original), "Original grid roster changed")
    ids = list(refs)
    rows = []
    for first in range(0, len(ids), 10):
        group = []
        for i in ids[first : first + 10]:
            site, r = sites[i], refs[i]
            b = cube(cache, "sharp", site["sharp"], r["source_sha256"])
            c = cube(cache, "dec", site["dec"], r["target_sha256"]).astype(np.float32)
            points, v = grid_for_site(site, "sharp", b, comp)
            group.append((i, site, c, points, v))
        x = np.concatenate([entry[3] for entry in group])
        mapped = comp.predict(x, "sharp") if len(x) else {}
        extra = direct(x) if len(x) else x
        start = 0
        for i, site, c, _, v in group:
            sl = slice(start, start + len(v))
            base = 64 * np.asarray(site["dec"])
            q = {key: value[sl] - base for key, value in mapped.items()}
            n0, status0, baseline = grid_score(v, c, q)
            old = original[i]
            require(
                int(old["n_source"]) == len(v)
                and int(old["n_shared"]) == n0
                and old["status"] == status0,
                f"Original grid coverage changed at {i}",
            )
            for key, value in baseline.items():
                np.testing.assert_allclose(value, float(old[key]), rtol=0, atol=1e-7)
            q["refit"] = extra[sl] - base
            n, status, scores = grid_score(v, c, q)
            require(n <= n0, "Adding a method increased shared support")
            rows.append(
                dict(
                    **site_info(site, i, boxes),
                    match=refs[i]["status"],
                    n_source=len(v),
                    old_shared=n0,
                    shared=n,
                    published_grid_status=status0,
                    status=status,
                    **scores,
                )
            )
            start += len(v)
        require(start == len(x), "Unassigned native grid positions")
        if first % 50 == 0:
            print("grid", sites[ids[0]]["split"], len(rows), "of", len(ids), flush=True)
    return rows


def profiles(root, comp, direct):
    from scrollphase.model import load_model
    from scrollphase.prior import apply_map

    sites = json.loads((root / "surface/sites.json").read_bytes())["rows"]
    refs = read_csv(root / "surface/scores/profiles.csv")
    require(len(sites) == len(refs) == 527, "Unexpected profile count")
    for site, r in zip(sites, refs, strict=True):
        require(
            all(str(site[k]) == r[k] for k in ("id", "segment", "row", "column")),
            "Surface profile identity mismatch",
        )
    src, sharp, origin, direction = (
        np.asarray([s[k] for s in sites], float) for k in ("source", "sharp", "origin", "direction")
    )
    np.testing.assert_allclose(sharp, comp.harmos(src), rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, rtol=0, atol=1e-7)
    rows = [i for i, r in enumerate(refs) if r["status"] == "ok"]
    require(len(rows) == 513, "Unexpected profile acceptance count")
    observations = np.array([float(refs[i]["reference"]) for i in rows])
    locations = {
        "refit": direct(sharp),
        "A5hybrid": load_model("PHerc1447-sharp").old_to_new(sharp),
        "A5route": load_model("PHerc1447").old_to_new(src),
        "prior": origin,
        "ck": apply_map(comp.ck, src),
        "relink": apply_map(comp.rl, src, inverse=True),
    }
    errors = {}
    for key, pos in locations.items():
        shift = np.einsum("ij,ij->i", pos - origin, direction)[rows]
        errors[key] = np.abs(shift - observations)
    for key, old in (
        ("A5hybrid", "harmos_direct"),
        ("A5route", "scrollphase"),
        ("prior", "average"),
        ("ck", "ck"),
        ("relink", "relink"),
    ):
        expected = [float(refs[i][old + "_error"]) for i in rows]
        np.testing.assert_allclose(errors[key], expected, rtol=0, atol=1e-7)
    scores = [
        dict(id=sites[i]["id"], mesh=sites[i]["segment"], **{k: v[j] for k, v in errors.items()})
        for j, i in enumerate(rows)
    ]
    return scores, dict(Counter(r["status"] for r in refs))


def prepare(a5, data):
    for filename, expected in PINS.items():
        content = (a5 / filename).read_bytes()
        if not filename.endswith(".npz"):
            content = content.replace(b"\r\n", b"\n")
        require(
            hashlib.sha256(content).hexdigest() == expected,
            f"Frozen reference differs from the tested revision: {filename}",
        )
    sys.path.insert(0, str(a5))
    from scrollphase import compare, model

    require(
        Path(compare.__file__).resolve() == a5 / "scrollphase/compare.py"
        and model.PARAMETERS.resolve() == a5 / "scrollphase/pherc1447.npz",
        "Wrong checkout imported",
    )
    # Comparisons verifies the pinned comparator artifacts before importing their code.
    return compare.Comparisons(data)


def run(a5, fit, data, out):
    a5, fit, data, out = (p.resolve() for p in (a5, fit, data, out))
    require(not out.is_relative_to(a5), "Keep private outputs outside the source checkout")
    comp = prepare(a5, data)
    direct, digest = direct_map(fit / "frozen.json")
    footprints = json.loads((fit / "footprints.json").read_bytes())
    boxes = native_boxes(footprints)
    sites = json.loads((a5 / "sites.json").read_bytes())
    sorted_boxes = canonical_sha(sorted(footprints))
    summary = {
        "canonical_fit_sha256": digest,
        "exact_fit": (digest == REFERENCE_FIT),
        "sorted_footprints_sha256": sorted_boxes,
        "exact_read_boxes": (sorted_boxes == REFERENCE_BOXES),
        "canonical_footprints_sha256": canonical_sha(footprints),
        "native_read_count": {k: len(v) for k, v in boxes.items()},
        "splits": {},
    }
    if not summary["exact_fit"]:
        print("WARNING: numeric fit differs from reference. Treat outputs as exploratory.")
    if not summary["exact_read_boxes"]:
        print("WARNING: fit read boxes differ from reference. Check exposure counts separately.")
    spline = local_spline(a5)
    surface, status = profiles(a5, comp, direct)
    summary["profiles"] = status
    summary["profile_attempts"] = sum(status.values())
    summary["profile_usable"] = len(surface)
    matches, grids = [], []
    for split in SPLITS:
        refs = references(a5, split, sites)
        old = comparison_table(a5, split, "errors")
        matches.extend(match_errors(sites, refs, old, comp, direct, spline, boxes))
        summary["splits"][split] = {"fft": dict(Counter(r["status"] for r in refs.values()))}
    print(
        "Accepted FFT references",
        len(matches),
        "accepted surface references",
        len(surface),
        flush=True,
    )
    for split in SPLITS:
        refs = references(a5, split, sites)
        old = comparison_table(a5, split, "grid")
        batch = raw_grids(sites, refs, old, comp, direct, boxes, data)
        grids.extend(batch)
        summary["splits"][split].update(
            attempts=len(batch),
            fft_usable=sum(r["match"] == "ok" for r in batch),
            published_grid_usable=sum(r["published_grid_status"] == "ok" for r in batch),
            grid_usable=sum(r["status"] == "ok" for r in batch),
            grid_and_fft_usable=sum(r["status"] == "ok" and r["match"] == "ok" for r in batch),
            grid_without_fft=sum(r["status"] == "ok" and r["match"] != "ok" for r in batch),
            grid=dict(Counter(r["status"] for r in batch)),
            decoded_cubes=2 * len(batch),
            original_shared=sum(r["old_shared"] for r in batch),
            shared=sum(r["shared"] for r in batch),
            changed_grids=sum(r["shared"] != r["old_shared"] for r in batch),
        )
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "surface.csv", surface)
    save_csv(out / "matched.csv", matches)
    save_csv(out / "grids.csv", grids)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "replay.json").write_text(text + "\n", encoding="utf8")
    print(text, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--a5",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Directory containing the trusted A5 checkout",
    )
    cli.add_argument(
        "--fit", type=Path, required=True, help="Local frozen.json and footprints.json"
    )
    cli.add_argument("--data", type=Path, required=True, help="Local A5 reference and CT cache")
    cli.add_argument("--out", type=Path, required=True, help="Private score output folder")
    args = cli.parse_args()
    run(args.a5, args.fit, args.data, args.out)
