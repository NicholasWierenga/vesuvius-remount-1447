"""Recompute aggregate geometry diagnostics from the unchanged PHerc. 841 model.

Use local, prepared geometry and controls. No image intensities are read and
no selection is changed. Run as a module, see README.md for the input layout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from .proximity import gaps_by_map


SURFACES = Path(__file__).resolve().parents[1]
ROOT = SURFACES.parent
FINE_UM = 2.403
RADIUS = 160.0
# Floating-point comparison to the unit plateau, never a filter on the study.
ONE_ATOL = 1e-12
SITE_KEY_SHA = "4100f4eb4db7c8b7d5f64d8042ff807d9258fefe052269b1c255629a1f50e0fc"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_sites(source, records):
    """Accept the frozen draw with either the canonical key or the exact file digest."""
    sites = json.loads(source)["sites"]
    keys = [[s[k] for k in ("id", "segment", "row", "column", "D", "F")] for s in sites]
    fingerprint = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    require(fingerprint == SITE_KEY_SHA, "Surface selection differs from the frozen draw")
    require(records["sites"] in (fingerprint, hashlib.sha256(source).hexdigest()),
            "Measurement rows and surface draw disagree")
    return sites


def site_mask(sites, records):
    """Use the original common three-method texture criterion on the same vertex set."""
    source = {row["id"]: row for row in sites}
    by_id = {row["id"]: row for row in records}
    require(len(source) == len(sites) and len(by_id) == len(records)
            and source.keys() == by_id.keys(), "Duplicate or unmatched sites")
    mask = []
    for s in sites:
        r = by_id[s["id"]]
        require(s["segment"] == r["segment"] and np.array_equal(s["d_xyz"], r["d_xyz"]),
                "Mismatched site position")
        flags = [r["methods"][m]["texture"]["status"] == "ok"
                 for m in ("official", "atlas", "candidate")]
        mask.append(all(flags))
    return np.asarray(mask, dtype=bool)


def geometry(meshes, cache, sites):
    """Concatenate existing survey vertices and map site IDs to unambiguous row indices."""
    d, f, eligible, selected = [], [], [], {}
    offset = 0
    for name in meshes.SEGMENTS:
        pair = meshes.load_pair(name, cache)
        present = pair.d_valid
        row = np.full(present.shape, -1, dtype=np.int64)
        row[present] = np.arange(int(present.sum())) + offset
        for s in sites:
            if s["segment"] != name:
                continue
            r, c = s["row"], s["column"]
            require(type(r) is int and type(c) is int and
                    0 <= r < row.shape[0] and 0 <= c < row.shape[1]
                    and pair.support[r, c] and np.array_equal(pair.d0[r, c], s["d_xyz"]),
                    "Invalid site or survey vertex mismatch")
            selected[s["id"]] = int(row[r, c])
        d.append(pair.d0[present].astype(np.float64))
        f.append(pair.f2[present].astype(np.float64))
        eligible.append(pair.support[present])
        offset += len(d[-1])
    require(len(selected) == len(sites) == len(set(selected.values())), "Missing or repeated grid vertices")
    indices = np.array([selected[s["id"]] for s in sites], dtype=np.int64)
    return np.concatenate(d), np.concatenate(f), np.concatenate(eligible), indices


def describe(w, movement_um):
    """Endpoint counting is descriptive. No rows are dropped."""
    w = np.asarray(w, dtype=float)
    m = np.asarray(movement_um, dtype=float)
    require(w.ndim == 1 and w.shape == m.shape and len(w)
            and np.isfinite(w).all() and np.isfinite(m).all()
            and np.all((w >= 0) & (w <= 1)) and np.all(m >= 0), "Invalid model diagnostic")
    zero = w == 0
    full = (1 - w) <= ONE_ATOL
    require(not np.any(m[zero] > 1e-7), "Nonzero displacement outside correction support")
    return dict(n=len(w), zero=int(zero.sum()), plateau=int(full.sum()),
                partial=int((~zero & ~full).sum()),
                minimum_weight=float(w.min()), median_weight=float(np.median(w)),
                movement_um_median=float(np.median(m)),
                movement_um_p90=float(np.percentile(m, 90)),
                movement_um_max=float(m.max()))


def proximity_counts(official, atlas):
    """Inclusive radius on the minimum across the two coordinate frames."""
    a = np.asarray(official, dtype=float)
    b = np.asarray(atlas, dtype=float)
    require(a.ndim == 1 and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and (a >= 0).all() and (b >= 0).all(), "Invalid control distances")
    near_a, near_b = a <= RADIUS, b <= RADIUS
    return dict(n=len(a), official=int(near_a.sum()), atlas=int(near_b.sum()),
                both=int((near_a & near_b).sum()), either=int((near_a | near_b).sum()),
                neither=int((~near_a & ~near_b).sum()))


def summarize(model, prior, d, f2, eligible, selected, common):
    # The support and total movement are different quantities. Movement includes
    # the effect of the full nonlinear official map on the shifted D0 location.
    w = model.support(d)
    y, baseline = model.forward(d), prior(d)
    require(y.shape == baseline.shape == d.shape and w.shape == (len(d),),
            "Expected N x 3 maps and N support weights")
    movement = FINE_UM * np.linalg.norm(y - baseline, axis=1)
    taper = {
        "all_survey_vertices": describe(w, movement),
        "joint_centers": describe(w[eligible], movement[eligible]),
        "selected": describe(w[selected], movement[selected]),
        "common": describe(w[selected[common]], movement[selected[common]]),
    }
    # Calibration distance uses the published fine grid, never the fitted one.
    gaps = gaps_by_map(d[eligible], f2[eligible])
    a, b = gaps["official"], gaps["atlas"]
    index = np.full(len(d), -1, dtype=np.int64)
    index[eligible] = np.arange(int(eligible.sum()))
    pos = index[selected]
    require(np.all(pos >= 0), "A selected center is outside the joint domain")
    exposure = {
        "joint_centers": proximity_counts(a, b),
        "selected": proximity_counts(a[pos], b[pos]),
        "common": proximity_counts(a[pos[common]], b[pos[common]]),
    }
    return dict(radius=RADIUS, plateau_atol=ONE_ATOL, fine_um=FINE_UM,
                support=taper, proximity=exposure)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=ROOT)
    ap.add_argument("--parameters", type=Path, help="Default MODEL_DIR/model.json")
    ap.add_argument("--assessment", type=Path, default=ROOT/"assessment")
    ap.add_argument("--grids", "--meshes", type=Path, help="Prepared mesh cache, or set PHERC841_MESH_CACHE")
    ap.add_argument("--sites", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="New aggregate JSON file. Defaults to stdout.")
    args = ap.parse_args(argv)
    cache = args.grids or os.environ.get("PHERC841_MESH_CACHE")
    if not cache and os.environ.get("PHERC841_CACHE"):
        cache = Path(os.environ["PHERC841_CACHE"])/"meshes"
    if not cache:
        cache = Path.cwd()/"cache"/"pherc841"/"meshes"
    sys.path[:0] = [str(args.model_dir.resolve()), str(args.assessment.resolve()), str(SURFACES)]
    import model841
    from model841 import load_model
    from grids import grid841
    import pair841
    require(Path(model841.__file__).resolve() == (args.model_dir/"model841.py").resolve(),
            "Unexpected model module")
    params = args.parameters or args.model_dir/"model.json"
    source = args.sites.read_bytes()
    data = json.loads(args.rows.read_bytes())
    require(data["model_sha"] == hashlib.sha256(params.read_bytes()).hexdigest(),
            "Model parameters do not match the score records")
    sites = checked_sites(source, data)
    model = load_model(Path(params))
    common = site_mask(sites, data["rows"])
    d, f, eligible, selected = geometry(grid841, Path(cache), sites)
    require(len(d) == 108731 and eligible.sum() == 107619 and len(sites) == 97,
            "Unexpected geometry panel")
    result = summarize(model, pair841.prior, d, f, eligible, selected, common)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text+"\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
