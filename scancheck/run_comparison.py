"""Offline comparison of the pinned PHerc1447 old-to-second Move and six alternatives."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import paired_stats
import replay_a_to_c as replay
import surface_replay as views
from exposure import Exposure
from native_scrollread import REVISION, load_native
from scrollread_oracle import compare_xyz, load_oracle

HERE = Path(__file__).resolve().parent
ARCHIVE = "95eef2b99cbf06bb78a65985ac6180453793986b0f063d659b2995ab760c0d01"
SEAL = "776b574d8ec29c8df44fce2e3c0693e674987636eba5c19ec920133515236c65"
STORAGE = "aeeacc4c53447387598c439df6b65bf250065603ebc169da45a4e5559a097d48"


def validate_inputs(fit, lock, touches, boxes=None):
    """Verify the producer's disclosure before reading numeric arrays."""
    if hashlib.sha256(fit.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Different second-scan artifact")
    if lock:
        data = lock.read_bytes()
        if hashlib.sha256(data).hexdigest() != SEAL:
            raise ValueError("Unexpected lock bytes")
        manifest = json.loads(data)
        if (
            manifest["site"] != "PHerc1447"
            or manifest["source"] != REVISION
            or manifest["files"]["second.npz"] != ARCHIVE
        ):
            raise ValueError("Archive lock disagrees")
    if touches and hashlib.sha256(touches.read_bytes()).hexdigest() != STORAGE:
        raise ValueError("Wrong storage-footprint table")
    if (
        boxes
        and hashlib.sha256(boxes.read_bytes()).hexdigest()
        != "95d88e33cb30a0dfd6a8fd9db151d81cab6501d0f1fd582ae8903747a8b010c3"
    ):
        raise ValueError("Wrong producer request log")


def dump(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )
    tmp.replace(file)


def one_check(native, oracle, xyz):
    r = compare_xyz(native, oracle, xyz)
    bits = native.flags_xyz(xyz)
    other = oracle.flags_xyz(xyz)
    if not np.array_equal(bits, other):
        raise ArithmeticError("Native and independent interpolation diagnostics differ")
    for flag, key in ((1, "outside_lattice"), (2, "zero_corner"), (4, "zero_all")):
        if np.count_nonzero(bits & flag) != r[key]:
            raise ArithmeticError("Inconsistent validity counts")
    return r


def check_directions(native, oracle, query, root, texture):
    probes = views.texture_probes(texture / "evaluation")
    sites, _ = views.normal_roster(root)
    pts = {
        "fft_attempts": query["fft_xyz"],
        "raw_grid": query["grid_xyz"],
        "profile_centers": np.array([s["source"] for s in sites]),
        "mesh_centers": probes[:, 0],
        "opposite_patch_corners": probes[:, 1:],
    }
    report = {name: one_check(native, oracle, x) for name, x in pts.items()}
    if [r["points"] for r in report.values()] != [528, 384597, 527, 1536, 3072]:
        raise ValueError("Changed oracle population")
    out = {
        "groups": report,
        "nodes": oracle.systems(),
        "total": sum(v["points"] for v in report.values()),
        "max_abs_error": max(v["max_abs_error"] for v in report.values()),
    }
    return out


def run(args):
    start = time.perf_counter()
    repo = args.repo.resolve()
    refsrc = (args.refit_source or repo / "refit").resolve()
    work = args.out.resolve()
    if work.is_relative_to(HERE) or work.is_relative_to(repo):
        raise ValueError(
            "Keep results in a private working directory outside both source trees"
        )
    work.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(repo), str(repo / "texture-study")]
    _, controls, _ = replay.setup(
        repo, args.data.resolve(), args.refit.resolve(), refsrc
    )
    normal_file = work / "normals.json"
    texture_file = work / "texture.json"
    geometry_file = work / "geometry.json"
    native = oracle = exposure = None
    if not args.controls_only:
        rebuilt = getattr(args, "rebuilt_identity", None)
        if rebuilt is None:
            validate_inputs(args.fit, args.lock, args.touches, args.boxes)
        trace_digests = {} if rebuilt is None else {
            "storage_sha": rebuilt["storage_sha256"],
            "boxes_sha": rebuilt["boxes_sha256"],
        }
        native = load_native(args.source, args.fit, expected_sha256=args.sha256)
        oracle = load_oracle(args.fit, expected_sha256=args.sha256)
        exposure = Exposure(
            args.fit, args.touches, root=repo, refit=args.refit, boxes=args.boxes,
            **trace_digests,
        )
        dump(
            work / "api.json",
            {
                "revision": REVISION,
                "sha256": args.sha256,
                "storage_sha256": rebuilt["storage_sha256"] if rebuilt else
                (STORAGE if args.touches else None),
                "lock_sha256": rebuilt["lock_sha256"] if rebuilt else
                (SEAL if args.lock else None),
                "boxes_sha256": hashlib.sha256(args.boxes.read_bytes()).hexdigest()
                if args.boxes
                else None,
                **native.summary(),
            },
        )
    support = replay.run(
        repo,
        args.data,
        args.refit,
        work / "blocks",
        refit=refsrc,
        scrollread=native.forward_xyz if native else None,
        flagger=native.flags_xyz if native else None,
    )
    if native:
        query = views.arrays(work / "blocks/queries.npz")
        cross = check_directions(native, oracle, query, repo, args.texture)
        dump(work / "oracle.json", cross)
        print(
            "Independent coordinates",
            cross["total"],
            cross["max_abs_error"],
            flush=True,
        )
        del query, oracle
        rows = paired_stats.load_rows(repo, work / "blocks/comparison.csv")
        keep = exposure.probes()
        scores = paired_stats.summarize(
            rows, keep, height_stats=refsrc / "height_stats.py"
        )
        dump(work / "paired.json", scores)
    normal = views.normals(repo, controls, native, exposure)
    dump(normal_file, normal)
    texture, geometry = views.analyze_texture(args, native, exposure)
    dump(texture_file, texture)
    dump(geometry_file, geometry)
    if exposure is not None:
        dump(work / "exposure.json", exposure.summary())
    print("All-attempt grid and FFT counts", support["splits"], flush=True)
    print("Completed in", round(time.perf_counter() - start, 2), "seconds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo", type=Path, default=HERE.parent, help="Trusted main PHerc1447 checkout"
    )
    p.add_argument(
        "--refit-source",
        type=Path,
        help="Defaults to the checkout's refit subdirectory",
    )
    p.add_argument(
        "--refit",
        type=Path,
        required=True,
        help="Directory of previously frozen direct scroll-relink fit",
    )
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared public reference and probe cache",
    )
    p.add_argument(
        "--texture",
        type=Path,
        required=True,
        help="Existing texture-study work directory",
    )
    p.add_argument("--out", type=Path, required=True, help="New private destination")
    p.add_argument(
        "--cache", type=Path, help="Existing texture CT cache, default TEXTURE/ct"
    )
    p.add_argument(
        "--ink-chunks", type=Path, help="Optional existing raw CT cache supplement"
    )
    p.add_argument(
        "--controls-only",
        action="store_true",
        help="Validate only the six pre-existing routes",
    )
    p.add_argument(
        "--fit", type=Path, help="Blind scrollread .npz with known provenance"
    )
    p.add_argument(
        "--source", type=Path, help="Git checkout with pinned scrollread revision"
    )
    p.add_argument("--lock", type=Path, help="External lock.json from producer")
    p.add_argument(
        "--touches", type=Path, help="External PHerc1447 storage cube footprint CSV"
    )
    p.add_argument("--boxes", type=Path, help="Sealed 1447 requested windows JSONL")
    p.add_argument("--rebuild-work", type=Path, help="Verified work directory from scrollread-fit")
    p.add_argument("--lock-sha256", help="SHA-256 printed by that new fit")
    args = p.parse_args()
    import rebuild
    rebuild.configure(args, p)
    if args.controls_only and any(
        (args.source, args.fit, args.lock, args.touches, args.boxes)
    ):
        p.error("Keep the control run isolated from the challenger")
    if not args.controls_only:
        if not (args.source and args.fit):
            p.error("Need pinned --source and --fit, or select --controls-only")
        if not args.rebuild_work:
            args.sha256 = ARCHIVE
    run(args)


if __name__ == "__main__":
    main()
