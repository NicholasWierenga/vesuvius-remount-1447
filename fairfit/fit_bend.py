"""Use the public PHerc. 1447 calibration to fit an upstream two-way Bend offline.

Review the pinned upstream checkout before use. The new private output directory
will contain a native transform.json for the 4,429-pair fit and replay parameters.
"""

from __future__ import annotations

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "2"

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

REVISION = "8f84ca91150cd7cf9eed69a6edddf4a14f742add"
B_ID = "20261223155235"
C_ID = "20261223111419"
B_VOLUME = B_ID + "-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr"
NATIVE = f"PHerc1447-{C_ID}-to-{B_ID}"
SOURCE = {
    "scroll_relink/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "scroll_relink/bend.py": "11763095868eb2e97d0c61b6f219400c8d55abb4ffcc037777cc501ead039f12",
    "scroll_relink/register.py": "17bc745f5aa17160920da0032a12c484a2becb1b87767d0ef825e2c12a4cddc5",
    "scroll_relink/transform_file.py": "f38e50d3405e5dcb0ebda871dbad06d01f91bd05f9bda94bafbb0aad8f648e65",
}
REMOUNT = {
    "scrollphase/__init__.py": "e58c2c42a2749f5e951c7ae0046edff0adaa0970eb7dac40922572b046960e31",
    "scrollphase/fit.py": "253851327a211c7a9756399039f3c63db85a1737183593e2c69cb22cad1ce7bb",
    "scrollphase/model.py": "0f582a83128e2303ece3b4c8ea7f6a2b049d32ec7055920ea9acf5f9152067ae",
    "scrollphase/prior.py": "cb5205bd03a39d3dc37db59e588ee92450e3fc2c02afdf122ebcda6b8ae90040",
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "extra.json": "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3",
    "calibration/train.jsonl": "57a70e263b936cb2b91d2fb510266192ce4eb9aad5065e76e3cf313dab418bd2",
    "calibration/dense.jsonl": "2d815025178272dd73a26c6a6daef8040c5c88b9f8093bb62f6e3a5e4dc54d72",
}
DIRECT = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"
TRACE = "f33cddc8a9a2524e0783554b99e4aa85ddedf193cd6cfe48367abfda48678f59"
RADIUS = 6.0
SEED = 1447216
N_DRAWS = 24


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def canonical(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def verify(root, files):
    for name, expected in files.items():
        data = (root / name).read_bytes()
        if not name.endswith(".npz"):
            data = data.replace(b"\r\n", b"\n")
        require(sha256(data).hexdigest() == expected, f"Unexpected input: {name}")


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def check_checkout(source):
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(source.resolve()), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    require(git("rev-parse", "HEAD") == REVISION, f"Use scroll-relink at {REVISION}")
    require(
        not git("status", "--porcelain", "--untracked-files=all"),
        "Use an unmodified upstream checkout",
    )
    verify(source, SOURCE)


def environment(repo, source):
    verify(repo, REMOUNT)
    check_checkout(source)
    sys.path[:0] = [str(repo.resolve()), str(source.resolve())]
    from scroll_relink import bend, register, transform_file
    from scrollphase import fit, model, prior

    for root, name, module in (
        (repo, "scrollphase/fit.py", fit),
        (repo, "scrollphase/model.py", model),
        (repo, "scrollphase/prior.py", prior),
        (source, "scroll_relink/bend.py", bend),
        (source, "scroll_relink/register.py", register),
        (source, "scroll_relink/transform_file.py", transform_file),
    ):
        require(
            Path(module.__file__).resolve() == (root / name).resolve(),
            f"Imported wrong {name}",
        )
    require(register.STEPS[-1] == (1, 220, RADIUS), "Upstream native radius changed")
    return bend, fit


@dataclass
class Data:
    name: str
    b: np.ndarray
    c: np.ndarray
    cc: np.ndarray | None
    draw: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.b)
        for v in (self.b, self.c):
            require(v.shape == (n, 3) and np.isfinite(v).all(), "Invalid XYZ landmarks")
            require(len(np.unique(v, axis=0)) == n, "Duplicate XYZ landmark")
        if self.cc is not None:
            require(
                self.cc.shape == (n,)
                and np.all((self.cc >= 0.64) & (self.cc <= 1.000001)),
                "Invalid NCC",
            )

    def digest(self):
        return sha256(
            np.asarray(np.c_[self.b, self.c], dtype="<f8").tobytes()
        ).hexdigest()


def groups(repo, direct, fit):
    files = [repo / "calibration" / name for name in ("train.jsonl", "dense.jsonl")]
    fit.validate_training(*files)
    b, c, cc = fit.read_pairs(files, "sharp_dec")
    by_file = [
        [json.loads(line) for line in p.read_bytes().splitlines()] for p in files
    ]
    accepted = [
        [r for r in group if r["sharp_dec"]["ok"] and r["sharp_dec"]["cc"] >= 0.64]
        for group in by_file
    ]
    require(list(map(len, accepted)) == [778, 3651], "Unexpected calibration counts")
    rows = accepted[0] + accepted[1]
    np.testing.assert_array_equal(b, [r["sharp_dec"]["xyz"] for r in rows])
    np.testing.assert_array_equal(c, [r["sharp_dec"]["target"] for r in rows])
    bands = np.asarray([r["row"]["band"] for r in rows], dtype=int)
    require(set(bands) == set(range(24)), "Incomplete calibration bands")
    if direct:
        record = json.loads((direct / "frozen.json").read_bytes())
        trace = json.loads((direct / "footprints.json").read_bytes())
        require(
            canonical(record) == DIRECT and canonical(sorted(trace)) == TRACE,
            "Unexpected direct fit or read trace",
        )
        final = record["fit"]["history"][-1]
        require(
            final["scale"] == 1 and final["inliers"] == final["matched"] == 216,
            "Wrong native inputs",
        )
        yield Data(
            "direct216",
            np.asarray(record["fixed_landmarks"]),
            np.asarray(record["moving_landmarks"]),
            None,
        )
    yield Data("dense4429", b, c, cc)
    rng = np.random.default_rng(SEED)
    for index in range(N_DRAWS):
        ids = np.sort(
            np.concatenate(
                [
                    rng.choice(np.flatnonzero(bands == k), 9, replace=False)
                    for k in range(24)
                ]
            )
        )
        require(
            len(np.unique(ids)) == 216 and np.all(np.bincount(bands[ids]) == 9),
            "Incorrect subsample",
        )
        yield Data(f"draw{index:02d}", b[ids], c[ids], cc[ids], ids)


def save_fit(bend, data, out):
    start = time.monotonic()
    x, y = data.b[:, ::-1].copy(), data.c[:, ::-1].copy()
    transform, keep = bend.fit(x, y, RADIUS)
    require(
        keep.shape == (len(x),) and keep.dtype.kind == "b", "Unexpected retained mask"
    )
    np.testing.assert_array_equal(transform.out.points, y[keep])
    np.testing.assert_array_equal(transform.back.points, x[keep])
    require(np.isfinite(transform.matrix).all(), "Nonfinite upstream affine")
    pars = {"keep": keep, "matrix": transform.matrix, "stiffness": transform.stiffness}
    for label, spline in (("out", transform.out), ("back", transform.back)):
        for field in ("centre", "scale", "weights", "affine"):
            vals = getattr(spline, field)
            require(np.isfinite(vals).all(), "Nonfinite upstream spline")
            pars[label + "_" + field] = vals
    path = out / (data.name + ".npz")
    with path.open("xb") as f:
        np.savez(f, **pars)
    return {
        "group": data.name,
        "supplied": len(x),
        "retained": int(keep.sum()),
        "stiffness": transform.stiffness,
        "input_sha256": data.digest(),
        "fit_sha256": sha256(path.read_bytes()).hexdigest(),
        "seconds": round(time.monotonic() - start, 3),
    }


def load_fit(bend, data, out, receipt):
    path = out / (data.name + ".npz")
    require(
        receipt["group"] == data.name and data.digest() == receipt["input_sha256"],
        "Wrong landmark set",
    )
    require(
        sha256(path.read_bytes()).hexdigest() == receipt["fit_sha256"],
        "Altered fit parameters",
    )
    with np.load(path, allow_pickle=False) as arrays:
        keep = arrays["keep"]
        require(int(keep.sum()) == receipt["retained"], "Inlier count mismatch")

        def spline(label, x):
            return bend.Spline(
                x[keep, ::-1].copy(),
                arrays[label + "_centre"],
                float(arrays[label + "_scale"]),
                arrays[label + "_weights"],
                arrays[label + "_affine"],
            )

        transform = bend.Bend(
            arrays["matrix"],
            spline("out", data.c),
            spline("back", data.b),
            float(arrays["stiffness"]),
        )
    return transform, keep


def export_native(data, model, keep, output):
    """Only export a Bend fitted to the repository's public calibration."""
    from scroll_relink import transform_file
    from scrollphase.prior import apply_map

    require(
        data.name == "dense4429" and len(data.b) == 4429,
        "Only the dense training inputs may be exported",
    )
    folder = output / NATIVE
    folder.mkdir(exist_ok=False)
    target = folder / "transform.json"
    b, c = data.b[keep], data.c[keep]
    details = {
        "method": "scroll-relink bend.fit on Remount 1447 calibration",
        "source_revision": REVISION,
        "landmark_pairs": len(b),
        "fixed": B_ID,
        "moving": C_ID,
        "source_sha256": data.digest(),
        "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "credit": "Giorgio Angelotti et al., Vesuvius Challenge (2026), PHerc. 1447, ESRF. Derived by fitting a new map to public Remount calibration.",
    }
    transform_file.write(target, B_VOLUME, model, b[:, ::-1], c[:, ::-1], details)
    reopened = transform_file.read(target)
    record = json.loads(target.read_bytes())
    require(
        record["schema_version"] == "1.3.0" and record["fixed_volume"] == B_VOLUME,
        "Incorrect export",
    )
    np.testing.assert_array_equal(record["fixed_landmarks"], b)
    np.testing.assert_array_equal(record["moving_landmarks"], c)
    changes = {}
    for inverse, points, label in ((True, b, "B_to_C"), (False, c, "C_to_B")):
        original = model.backward if inverse else model.forward
        readback = reopened.backward if inverse else reopened.forward
        largest = 0.0
        for start in range(0, len(points), 512):
            xyz = points[start : start + 512]
            truth = original(xyz[:, ::-1])[:, ::-1]
            pair = readback(xyz[:, ::-1])[:, ::-1]
            separate = apply_map(record, xyz, inverse=inverse)
            np.testing.assert_allclose(truth, pair, atol=1.0e-8, rtol=0)
            np.testing.assert_allclose(truth, separate, atol=1.0e-8, rtol=0)
            largest = max(
                largest,
                float(abs(truth - pair).max()),
                float(abs(truth - separate).max()),
            )
        changes[label] = largest
    report = {
        "scroll": "PHerc1447",
        "moving": C_ID,
        "fixed": B_ID,
        "source": "Public Remount 1447 coordinates. No CT reads or upstream image registration.",
        "landmark_pairs": len(b),
        "max_component_change_on_readback": changes,
        "transform_sha256": sha256(target.read_bytes()).hexdigest(),
    }
    write_json(folder / "report.json", report)
    print(f"Validated upstream two-way transform at {target}", flush=True)


def fit_all(args):
    bend, fit = environment(args.repo, args.source)
    if args.check:
        data = list(groups(args.repo, args.direct, fit))
        print(
            "Verified pinned upstream code and original calibration.",
            len(data),
            "landmark sets.",
        )
        return
    args.out.mkdir(parents=True, exist_ok=False)
    info = []
    for data in groups(args.repo, args.direct, fit):
        print("Upstream bend.fit:", data.name, len(data.b), flush=True)
        rec = save_fit(bend, data, args.out)
        info.append(rec)
        model, keep = load_fit(bend, data, args.out, rec)
        if data.name == "dense4429":
            export_native(data, model, keep, args.out)
        if data.name == "direct216":
            from scrollphase.prior import apply_map

            frozen = json.loads((args.direct / "frozen.json").read_bytes())
            require(keep.all(), "Direct landmarks were rejected in replay")
            probe = model.backward(data.b[:, ::-1])[:, ::-1]
            target = apply_map(frozen, data.b, inverse=True)
            np.testing.assert_allclose(probe, target, rtol=0, atol=1e-7)
            rec["max_anchor_delta"] = float(np.max(np.abs(probe - target)))
        print(
            "Retained",
            rec["retained"],
            "stiffness",
            rec["stiffness"],
            "seconds",
            rec["seconds"],
            flush=True,
        )
    write_json(args.out / "fits.json", info)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--repo", type=Path, default=Path.cwd(), help="Remount repository root"
    )
    cli.add_argument(
        "--source", type=Path, required=True, help="Pinned scroll-relink source root"
    )
    cli.add_argument(
        "--direct",
        type=Path,
        help="Private directory containing frozen.json and footprints.json",
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--out",
        type=Path,
        help="New private directory for the native map and fitted parameters",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify inputs and list the number of groups, without fitting",
    )
    return cli.parse_args()


if __name__ == "__main__":
    fit_all(arguments())
