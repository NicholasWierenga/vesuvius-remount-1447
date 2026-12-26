"""Replay scroll-relink's 80 PHerc1447 windows offline, without a second solve.

Supply the local outputs and byte cache of fit_direct.py. The only output is
an aggregate JSON report. No new sites, correspondences, or fitted maps are saved.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

for key in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np

B, C = "20261223155235", "20261223111419"
UM = 8.640  # Residual shifts live on the fixed B lattice, not the C lattice.
CACHE = "25872d3735ec508aea39defe95a14fbee1ee72d45bcd2253ee33af23faa30461"
ORIGINS = "e8395e4a9a5187a48db3176c073654028fd57f6d978c25394c4f6a90bd955dea"
GATE = 0.5
HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def import_file(name, path):
    require(name not in sys.modules, f"Run in a fresh process, found {name}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_inputs(a5, package, fit, driver):
    # The adapter also imports segments.py, outside the registration driver's imports.
    segments = (package / "segments.py").read_bytes().replace(b"\r\n", b"\n")
    require(
        sha(segments)
        == "52a268692cd293629968fbc277fa0f06c40b83b3d9d269918427b7dfb9ddf9b9",
        "Unexpected scroll-relink mesh adapter dependency",
    )
    files = (
        "interop/relink.py",
        "scrollphase/model.py",
        "scrollphase/mesh.py",
        "scrollphase/__init__.py",
        "sites.json",
        "extra.json",
    )
    pins = {f: sha((a5 / f).read_bytes().replace(b"\r\n", b"\n")) for f in files}
    require(
        sha(json.dumps(pins, sort_keys=True).encode())
        == "4f580970fd1a8269e377223f0b227ab906023d83c845cdcca13014a9dcc666ee",
        "Wrong Remount source or training sites",
    )
    checks = driver.verification(fit)
    require(
        set(checks) == {"frozen", "footprints", "transform", "report"}
        and all(v["matches_reference"] for v in checks.values()),
        "Direct fit does not reproduce the reference",
    )
    folder = fit / f"PHerc1447-{C}-to-{B}"
    report = json.loads((folder / "report.json").read_bytes())
    proof = json.loads((folder / "transform.json").read_bytes())
    raw = (fit / "frozen.json").read_bytes().replace(b"\r\n", b"\n")
    frozen = json.loads(raw)
    for key in (
        "schema_version",
        "fixed_volume",
        "transformation_matrix",
        "deformation",
        "fixed_landmarks",
        "moving_landmarks",
    ):
        require(proof[key] == frozen[key], f"Direct fit changed: {key}")
    require(
        (report["scroll"], report["fixed"], report["moving"], report["voxel_um"])
        == ("PHerc1447", B, C, UM),
        "Wrong scan pair, direction or units",
    )
    require(report["stages"] == frozen["fit"]["history"], "Different fitting history")
    # Upstream excludes every final match, including any outliers. Frozen landmarks
    # suffice only because every final match was an inlier in this registration.
    last = report["stages"][-1]
    require(
        last["matched"] == last["inliers"] == len(frozen["fixed_landmarks"]) == 216,
        "Cannot recover the complete set of upstream exclusions",
    )
    return report, np.asarray(frozen["fixed_landmarks"])[:, ::-1]


def windows(rg, fixed, used):
    # Only the result of this exact threshold is consumed by draw_origins.
    # Keep the binary mask to limit peak RAM while enumerating eligible cells.
    tissue = rg.tissue(rg.whole(fixed, 32)) > 0.8
    candidates = rg.draw_origins(
        tissue, fixed.level(1), 320, np.random.default_rng(1000)
    )
    result = [o for o in candidates if (np.abs(used - (o + 63.5)).max(1) >= 128).all()][
        :80
    ]
    require(
        len(result) == 80 and sha(np.asarray(result, dtype="<i8").tobytes()) == ORIGINS,
        "Changed origin selection or order",
    )
    return result


def training(a5):
    regular = json.loads((a5 / "sites.json").read_bytes())
    sites = [s for s in regular if s["split"] == "train"]
    sites.extend(json.loads((a5 / "extra.json").read_bytes()))
    # All requested calibration cubes, even for failed matches. XYZ index to ZYX.
    return [
        np.array([s[key][::-1] for s in sites], dtype=int) * 64
        for key in ("sharp", "dec")
    ]


def overlaps(low, lo, hi):
    """Positive-volume overlap of half-open boxes on one level-zero grid."""
    return bool(np.any(((low < hi) & (low + 64 > lo)).all(axis=1)))


def exposure(rg, o, matrices, low_b, low_c):
    # Same padded C read boxes as register.resample, in both arms. Compute for
    # every origin, including ones rejected for texture or empty support.
    hits = [overlaps(low_b, o, o + 128)]
    corners = o + 127 * np.array(list(np.ndindex(2, 2, 2)))
    for matrix in matrices:
        mapped = rg.apply(np.linalg.inv(matrix), corners)
        lo = np.floor(mapped.min(0)).astype(int) - 2
        hi = np.ceil(mapped.max(0)).astype(int) + 3
        hits.append(overlaps(low_c, lo, hi))
    return hits


def outcome(value):
    if value is None:
        return None
    before, match, shift = (
        value["before"],
        value["match"],
        np.linalg.norm(value["shift"]),
    )
    require(np.isfinite([before, match, shift]).all(), "Nonfinite image match")
    return {"before": float(before), "shift": float(shift), "pass": bool(match >= GATE)}


def verify_reference(value, record, origin):
    require((value is None) == (record is None), "Upstream coverage changed")
    if record is not None:
        require(
            np.array_equal(origin + 63.5, value["fixed"])
            and np.isclose(value["match"], record["ncc"], atol=1e-6, rtol=0)
            and np.max(np.abs(value["shift"] - record["shift_zyx"])) < 1e-5,
            "Upstream NCC or shift did not reproduce",
        )


def paired(rows, key):
    values = [
        (x[key], y[key])
        for x, y in rows
        if x is not None
        and y is not None
        and (key == "before" or (x["pass"] and y["pass"]))
    ]
    if not values:
        return {"n": 0}
    x, y = np.array(values).T
    delta = y - x
    improvement = delta if key == "before" else -delta
    return {
        "n": len(x),
        "relink_median": float(np.median(x)),
        "remount_median": float(np.median(y)),
        "relink_p90": float(np.quantile(x, 0.9)),
        "remount_p90": float(np.quantile(y, 0.9)),
        "median_remount_minus_relink": float(np.median(delta)),
        "remount_closer_or_higher": int((improvement > 0).sum()),
        "remount_farther_or_lower": int((improvement < 0).sum()),
        "ties": int((improvement == 0).sum()),
    }


def summarize(rows):
    def counts(index):
        valid = [pair[index] for pair in rows if pair[index] is not None]
        passed = sum(v["pass"] for v in valid)
        return {
            "no_measurement": len(rows) - len(valid),
            "below_gate": len(valid) - passed,
            "passed": passed,
            "pass_rate": passed / len(rows) if rows else None,
        }

    return {
        "attempted": len(rows),
        "relink": counts(0),
        "remount": counts(1),
        "pre_shift_ncc": paired(rows, "before"),
        "shift_B_voxels": paired(rows, "shift"),
    }


def compare(rg, fixed, moving, direct, remount, a5, used, report):
    require(
        (rg.BLOCK, rg.MIN_STD, rg.MAX_EMPTY, rg.MIN_MATCH) == (128, 10, 0.35, GATE)
        and rg.pyramid_step(8.139 / UM) == 1,
        "Unexpected measurement settings",
    )
    origins = windows(rg, fixed, used)
    fixed_l, moving_l = fixed.level(1), moving.level(1)
    reference = {tuple(v["fixed_zyx"]): v for v in report["held_out"]}
    require(
        len(reference) == len(report["held_out"]) == report["held_out_blocks"] == 78,
        "Missing or duplicate upstream measurements",
    )
    cubes = training(a5)
    pairs, hits = [], []
    for o in origins:
        matrices = [solver.near(o + 63.5, 64) for solver in (direct, remount)]
        hits.append(exposure(rg, o, matrices, *cubes))
        x, y = [rg.measure(fixed_l, moving_l, matrix, o) for matrix in matrices]
        verify_reference(x, reference.pop(tuple(o + 63.5), None), o)
        pairs.append((outcome(x), outcome(y)))
    require(not reference, "Unexpected upstream origins")
    all_sites = summarize(pairs)
    require(
        all_sites["relink"]["passed"] == report["held_out_matched"] == 77,
        "Upstream pass count changed",
    )
    subset = [p for p, h in zip(pairs, hits, strict=True) if not any(h)]
    b, c1, c2 = np.sum(hits, axis=0).tolist()
    return {
        "fixed": B,
        "moving": C,
        "fixed_pitch_um": UM,
        "minimum_ncc": GATE,
        "ordered_origins_sha256": ORIGINS,
        "overlap": {
            "fixed_B": b,
            "moving_C_relink": c1,
            "moving_C_remount": c2,
            "union": len(pairs) - len(subset),
        },
        "all": all_sites,
        "excluding_calibration": summarize(subset),
    }


class Serial:
    """Use the upstream level reader with synchronous chunk iteration."""

    map = staticmethod(map)


def replay(a5, source, fit, cache_dir):
    driver = import_file("fit_direct", HERE / "fit_direct.py")
    package = driver.check_source(source)
    report, used = check_inputs(a5, package, fit, driver)
    cache = driver.DirectCache(cache_dir, offline=True)
    reads = {}

    def fetch(*args, **kwargs):
        key = cache.key(*args, **kwargs)
        raw = cache(*args, **kwargs)
        digest = sha(raw or b"")
        require(reads.setdefault(key, digest) == digest, "Cache changed during replay")
        return raw

    _, transform_file, volumes = driver.load(package)
    volumes._pool.shutdown()
    volumes._pool = Serial()
    volumes.fetch = fetch
    from scroll_relink import register as rg

    import_file("scrollphase", a5 / "scrollphase/__init__.py")
    adapter = import_file("holdout_adapter", a5 / "interop/relink.py")
    fixed, moving = [volumes.Volume(driver.URLS[q]) for q in (B, C)]
    result = compare(
        rg,
        fixed,
        moving,
        transform_file.read(fit / "frozen.json"),
        adapter.for_carry(B, C),
        a5,
        used,
        report,
    )
    require(
        driver.canonical(reads) == CACHE, "Cached source bytes or read ranges changed"
    )
    result.update(
        cache_sha256=CACHE,
        unique_cache_keys=len(reads),
        frozen_canonical_sha256=driver.FROZEN,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        "--relink",
        type=Path,
        required=True,
        help="Local scroll-relink checkout at 8f84ca9",
    )
    p.add_argument(
        "--fit", type=Path, required=True, help="Private fit_direct.py output folder"
    )
    p.add_argument("--cache", type=Path, help="Read-only cache, default FIT/cache")
    p.add_argument("--a5", type=Path, default=HERE.parent, help="Remount checkout")
    p.add_argument("--out", type=Path, help="New aggregate JSON file, default stdout")
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("--out must be a new file")
    result = replay(
        args.a5.resolve(),
        args.source.resolve(),
        args.fit.resolve(),
        args.cache or args.fit / "cache",
    )
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            print(data, file=out)
    else:
        print(data)


if __name__ == "__main__":
    main()
