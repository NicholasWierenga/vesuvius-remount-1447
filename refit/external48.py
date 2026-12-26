"""Compare the reviewed remounted refit on ckchmod's 48 fixed A-to-C matches."""

import argparse
import json
import os
import sys
from pathlib import Path

for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from direct_texture import verified_map


def extra_mask(plan, prior, raw, records, screen):
    """Nominal native C boxes and the public affine proxy for B."""
    target = {}
    for key, k in (("a", 0), ("c", 1)):
        target[key] = screen.boxes([pair[k][2:][::-1] for pair in plan["test"]], 128)
    target["b"] = screen.source_proxy(target["a"], raw["relsharp"], prior)
    touched = {}
    for key in ("b", "c"):
        boxes = np.asarray(
            [
                (lo[::-1], hi[::-1])
                for frame, scale, lo, hi in records
                if frame == key and scale == 1
            ]
        )
        if boxes.shape != (220, 2, 3):
            raise ValueError("Need the original native calibration trace")
        touched[key] = (
            screen.box_gap(target[key], (boxes[:, 0] - 0.5, boxes[:, 1] - 0.5)) < 0
        )
    return touched


def contrast(e, left, right, keep):
    strata = np.flatnonzero(keep) // 4
    a, b = left[keep], right[keep]
    if not len(a):
        return {"n": 0}
    out = {
        "n": len(a),
        "strata": len(np.unique(strata)),
        "wins": int((a < b).sum()),
        "ties": int((a == b).sum()),
        "losses": int((a > b).sum()),
        "median_paired_advantage": float(np.median(b - a)),
        "advantage_of_medians": float(np.median(b) - np.median(a)),
        "advantage_of_p90": float(np.percentile(b, 90) - np.percentile(a, 90)),
    }
    if out["strata"] >= 4:
        ix = e.sampled_indices(strata)
        d = e.draw_quantiles(b, ix) - e.draw_quantiles(a, ix)
        out["median_and_p90_low_high"] = np.quantile(d, [0.025, 0.975], axis=0).tolist()
        out["paired_median_ci"] = np.quantile(
            e.draw_quantiles(b - a, ix)[:, 0], [0.025, 0.975]
        ).tolist()
    return out


def run(args):
    root = args.a5.resolve()
    source = root / "held-out-48"
    sys.path[:0] = [str(source), str(root / "texture-study")]
    import evaluate48 as e
    from lib.harmos import Transform

    import overlap as screen

    if Path(screen.__file__).resolve() != source / "overlap.py":
        raise ImportError("Use this script as a standalone CLI")
    prior, compare, model = e.api(root)
    data, rows, x, y, ok = e.read_data(args.cache, compare)
    _, ck = e.reproduce(prior, data, rows, x, y)
    e.check(len(x) == 48 and ok.all(), "Changed external data")
    sharp, full = model.load_model("PHerc1447-sharp"), model.load_model("PHerc1447")
    b = Transform(args.cache / "harm1447.json")(x, back=False, normal=None)
    rel = prior.apply_map(data["relink"], x, inverse=True)
    direct = prior.apply_map(verified_map(args.fit), b, inverse=True)
    routes = {
        "scrollphase": full.old_to_new(x),
        "harmos_then_scrollphase": sharp.old_to_new(b),
        "direct": direct,
        "ckchmod": ck,
        "scroll_relink": rel,
        "coordinate_mean": (ck + rel) * 0.5,
    }
    errors = {}
    for name, q in routes.items():
        e.check(
            np.isfinite(q).all()
            and (q >= 0).all()
            and (q <= np.array(full.new_shape[::-1]) - 1).all(),
            name,
        )
        errors[name] = np.linalg.norm(q - y, axis=1)
    groups, _ = screen.screening(root, data, prior)
    reference = json.loads((source / "results.json").read_bytes())
    records = json.loads((args.fit / "footprints.json").read_bytes())
    touched = extra_mask(data["plan"], prior, data, records, screen)
    clash = touched["b"] | touched["c"]
    groups["native_both"] = groups["disjoint"] & ~clash
    groups["strict_without_direct_native"] = groups["strict"] & ~clash
    result = {
        "units": "native C voxels",
        "strata_seed": e.SEED,
        "draws": e.DRAWS,
        "positive": "smaller discrepancy for the named route compared with HARMOS + direct refit",
        "direct_native_overlap": {
            "proxy_b": int(touched["b"].sum()),
            "c": int(touched["c"].sum()),
            "union": int(clash.sum()),
        },
        "subsets": {},
    }
    for group, m in groups.items():
        summary = (
            {method: e.describe(v[m]) for method, v in errors.items()}
            if m.any()
            else {}
        )
        if group in reference["subsets"]:
            for method, record in reference["subsets"][group]["errors"].items():
                for key, value in record.items():
                    np.testing.assert_allclose(
                        value, summary[method][key], rtol=0, atol=1e-8
                    )
        paired = {
            name: contrast(e, errors[name], errors["direct"], m)
            for name in ("harmos_then_scrollphase", "scrollphase")
        }
        result["subsets"][group] = {
            "n": int(m.sum()),
            "errors": summary,
            "paired": paired,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        "48-site checks complete",
        result["direct_native_overlap"],
        result["subsets"]["all"]["paired"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--a5", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args())
