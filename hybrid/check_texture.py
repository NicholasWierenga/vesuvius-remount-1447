"""Re-evaluate the A texture metric using the packaged hybrid on a completed public study."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scrollphase import model as phase

from hybrid import load
from hybrid.check_points import reference


def run(job, cache, ct, parent_data, ink_chunks):
    study = Path(phase.__file__).resolve().parents[1] / "texture-study"
    sys.path.insert(0, str(study))
    from acquire import Volume
    from coordinates import BATCH, frame
    from selection import NAMES
    from texture.patch_ncc import patch_scores

    model = load(cache)
    reference(job / "centers.npz")
    with np.load(job / "centers.npz", allow_pickle=False) as z:
        src = {k: z[k] for k in ("id", "xyz", "segment_idx", "u", "v", "n")}
    with np.load(job / "scores.npz", allow_pickle=False) as z:
        if not np.array_equal(src["id"], z["id"]) or not z["valid"].all():
            raise ValueError("Expected the complete texture-study sample")
        original = z["A_V"]
    options = {"cache": ct, "parent_data": parent_data, "ink_chunks": ink_chunks}
    a_vol, c_vol = Volume("A", **options), Volume("C", **options)
    count = len(src["id"])
    observed = np.empty(count)
    max_error = 0.0
    for i in range(0, count, BATCH):
        rows = np.arange(i, min(i + BATCH, count))
        a = frame(src, rows)
        b, c = model.stages(a.reshape(-1, 3))
        c = c.reshape(a.shape)
        with np.load(job / "queries" / f"q{i:05}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["rows"], rows)
            np.testing.assert_array_equal(z["A"], a)
            for name, x in (("B", b.reshape(a.shape)), ("hybrid", c)):
                np.testing.assert_allclose(x, z[name], atol=5e-8, rtol=0)
                max_error = max(max_error, float(abs(x - z[name]).max()))
        values = lambda volume, p: np.stack([volume.sample(v) for v in p])
        observed[rows] = patch_scores(values(a_vol, a), values(c_vol, c))["V"]
    if not np.isfinite(observed).all():
        raise ValueError("Missing observed correlations")
    expected = original[:, NAMES.index("hybrid")]
    np.testing.assert_allclose(observed, expected, atol=1e-7, rtol=0)
    delta = observed - original[:, NAMES.index("phase")]
    result = {
        "points": count,
        "samples": count * 9 * 17 * 17,
        "max_abs_coordinate_error": max_error,
        "max_abs_V_error": float(abs(observed - expected).max()),
        "V": float(observed.mean()),
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "gain": int((delta > 0).sum()),
        "loss": int((delta < 0).sum()),
        "loss_over_001": int((delta < -0.01).sum()),
        "worst_id": int(src["id"][np.argmin(delta)]),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--job", type=Path, required=True, help="Existing texture-study evaluation folder"
    )
    p.add_argument("--cache", type=Path, required=True, help="Cache containing harm1447.json")
    p.add_argument("--ct", type=Path, required=True, help="Study CT cache. Never downloads.")
    p.add_argument("--parent-data", type=Path, help="Optional registration cache")
    p.add_argument("--ink-chunks", type=Path, help="Optional second CT block cache")
    run(**vars(p.parse_args()))
