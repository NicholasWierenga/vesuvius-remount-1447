"""Check the optional hybrid against the original Remount 1447 texture-study points.

Generate centers.npz with the published texture-study/selection.py (the
coordinate-only stage of run_image.py). No scan intensities are used here.
A = 20250521151220, B = 20261223155235, C = 20261223111419. XYZ centers at L0.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

# Canonical little-endian arrays. Pin source vertices exactly and reference
# coordinates at storage precision. Compare the full-precision values below.
PINS = {
    "id": ("<i8", "7d96f3c5fe7b3beb0825606f1cd1cc354fd8e63eaf70e9f3f11726388d0e5595"),
    "A": ("<f8", "ace0a853e272fe582b76cb5afaf1e6d7231227665d5c2373aff157858d0f43fb"),
    "B": ("<f4", "8c05113dd1330e997a5efd7d1bb87c062f137433fba55c6c4d8611e3fb7f6c68"),
    "hybrid": ("<f4", "8018004bfeab2b588b671c49b48bd9848b246ed8351cd6c52c45621da12c6c1b"),
}
FORWARD_ATOL = 5e-8
CYCLE_ATOL = 1e-4


def reference(path):
    with np.load(path, allow_pickle=False) as archive:
        for key, (dtype, digest) in PINS.items():
            values = archive[key]
            shape = (1536,) if key == "id" else (1536, 3)
            if (
                values.shape != shape
                or sha256(values.astype(dtype).tobytes()).hexdigest() != digest
            ):
                raise ValueError(f"Unexpected texture-study reference array {key}")
        return tuple(archive[k].astype(float) for k in ("A", "B", "hybrid"))


def _errors(x, y):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid coordinate result")
    return np.abs(x - y).max(axis=1)


def _summary(values):
    if not len(values):
        return None
    q = np.percentile(values, [50, 90, 99, 100])
    return dict(zip(("median", "p90", "p99", "max"), q.tolist()))


def check(model, centers):
    """Check both forward stages and report, rather than hide, reverse refusals."""
    a, ref_b, ref_c = reference(centers)
    b, c = model.stages(a.copy())
    ab = _errors(b, ref_b)
    ac = _errors(c, ref_c)
    api = _errors(model.old_to_new(a.copy()), ref_c)
    if max(ab.max(), ac.max(), api.max()) > FORWARD_ATOL:
        raise ValueError("Forward results disagree with the texture-study route")

    # Deliberate frame mistake: B and A have equal pitch, but passing B as A
    # repeats the first correction. This is a displacement, not accuracy.
    misuse = _errors(model.old_to_new(b.copy()), c)
    back = np.full_like(a, np.nan)
    residual = np.full(len(a), np.inf)

    def attempt(start, stop):
        sl = slice(start, stop)
        try:
            recovered = model.new_to_old(c[sl].copy())
            rerun = model.old_to_new(recovered)
        except ValueError:
            # Batch APIs may refuse the entire batch on one invalid point.
            if stop - start > 1:
                mid = (start + stop) // 2
                attempt(start, mid)
                attempt(mid, stop)
            return
        residual[sl] = _errors(rerun, c[sl])
        back[sl] = recovered

    attempt(0, len(c))
    accepted = residual <= CYCLE_ATOL
    return {
        "points": len(a),
        "norm": "maximum absolute XYZ component in native voxels",
        "forward_tolerance": FORWARD_ATOL,
        "b_error": _summary(ab),
        "c_error": _summary(ac),
        "point_api_c_error": _summary(api),
        "exact_c_rows": int((api == 0).sum()),
        "b_as_a_misuse_displacement_c": _summary(misuse),
        "inverse_c_tolerance": CYCLE_ATOL,
        "accepted": int(accepted.sum()),
        "refused": int((~accepted).sum()),
        "inverse_api_rejections": int(np.isinf(residual).sum()),
        "accepted_cycle_error_a": _summary(_errors(back[accepted], a[accepted])),
        "accepted_reforward_error_c": _summary(residual[accepted]),
        "interpretation": "Numerical reproduction and closure only. No independent anatomical reference.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Prepared hybrid calibration directory"
    )
    parser.add_argument(
        "--centers", type=Path, required=True, help="Original texture-study centers.npz"
    )
    args = parser.parse_args()
    from hybrid import load

    result = check(load(args.cache), args.centers)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["refused"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
