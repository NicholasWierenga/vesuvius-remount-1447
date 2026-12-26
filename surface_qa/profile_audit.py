"""Recompute actual CT profile scores with explicit trilinear weights, offline."""
from __future__ import annotations

from geometry_audit import checked, Prior, unit, require
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np
import vc_delta3d
from scrollphase.model import Transfer, RECON, PARAMETERS


def block(cache, name, xyz):
    start = np.floor(np.asarray(xyz) / 64).astype(int)
    path = cache / name / "0/blocks" / ("_".join(str(v) for v in start[::-1]) + ".bin")
    data = path.read_bytes()
    if not data:
        return np.zeros((64, 64, 64), np.uint8), start * 64
    return np.frombuffer(vc_delta3d.decompress(data, 64**3), dtype="u1").reshape(64, 64, 64), start * 64


def interpolate(image, points):
    q = points.reshape(-1, 3)
    require(np.all((q >= 0) & (q <= 63)), "Footprint left agreed block")
    lo = np.floor(q).astype(int)
    hi = np.ceil(q).astype(int)
    w = q - lo
    raw = np.zeros(len(q), dtype=float)
    unsupported = np.zeros(len(q), dtype=bool)
    for a in (0, 1):
        x = (lo, hi)[a][:, 0]
        for b in (0, 1):
            y = (lo, hi)[b][:, 1]
            for c in (0, 1):
                z = (lo, hi)[c][:, 2]
                prob = ((w[:, 0] if a else 1 - w[:, 0]) *
                        (w[:, 1] if b else 1 - w[:, 1]) * (w[:, 2] if c else 1 - w[:, 2]))
                values = image[z, y, x]
                unsupported |= (values == 0) & (prob > 0)
                raw += prob * values
    return raw.reshape(points.shape[:-1]), bool(unsupported.any())


def measure(cache, row, matrix):
    source = np.asarray(row["source"])
    center = np.asarray(row["origin"])
    a, a0 = block(cache, "old", source)
    c, c0 = block(cache, "dec", center)
    u, v, w = (np.asarray(row[k]) for k in ("col", "ortho", "normal"))
    n = unit(np.linalg.solve(matrix.T, w))
    # Build offsets in independent ray-major order, depth fastest.
    i, j, k = np.indices((3, 3, 41))
    offsets = (2 * (i - 1)[..., None] * u + 2 * (j - 1)[..., None] * v
               + .5 * (k - 20)[..., None] * w)
    offsets = offsets.reshape(9, 41, 3)
    lags = (np.arange(33, dtype=float) - 16) / 4
    target = center - c0 + np.einsum("ij,...j->...i", matrix, offsets)
    pa, missing_a = interpolate(a, source - a0 + offsets)
    pc, missing_c = interpolate(c, target[None, :, :, :] + lags[:, None, None, None] * n)
    f, g = pa.mean(axis=0), pc.mean(axis=1)
    support = dict(missing_corner_A=missing_a, missing_corner_C=missing_c,
                   zero_sample_A=bool((pa == 0).any()), zero_sample_C=bool((pc == 0).any()))
    if missing_a or missing_c:
        return dict(status="missing"), None, support
    if np.std(f) < 3:
        return dict(status="source_contrast"), None, support
    # Independent Pearson calculation and quadratic polynomial vertex.
    with np.errstate(invalid="ignore"):
        r = np.nan_to_num(np.corrcoef(np.vstack((f, g)))[0, 1:], nan=-1.)
    top = int(np.argmax(r))
    gap = r[top] - max(r[abs(np.arange(33) - top) >= 8])
    record = dict(peak=r[top], center_r=r[16], margin=gap)
    if np.std(g[top]) < 3:
        status = "target_contrast"
    elif r[top] < .60:
        status = "weak"
    elif top == 0 or top == 32:
        status = "boundary"
    elif gap < .03:
        status = "ambiguous"
    else:
        _, linear, quadratic = np.polynomial.polynomial.polyfit([-.25, 0, .25], r[top-1:top+2], 2)
        status = "ok" if quadratic < 0 else "ambiguous"
        if status == "ok":
            record["reference"] = lags[top] - linear / (2 * quadratic)
    return dict(record, status=status), r, support


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def compare(repo, cache, scores):
    panel = json.loads(checked(repo / "surface/sites.json", "panel"))["rows"]
    require(sha256(PARAMETERS.read_bytes()).hexdigest() ==
            "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1", "Candidate changed")
    prior = Prior(cache)
    points = np.asarray([r["source"] for r in panel])
    ck, rl = prior.mapped(points)
    candidates = {"average": (ck + rl) / 2, "ck": ck, "relink": rl,
                  "scrollphase": Transfer().old_to_new(points),
                  "harmos_direct": Transfer(RECON).old_to_new(prior.bridge(points))}
    expected = csv_rows(scores / "profiles.csv")
    differences, counts, masks, measured = {}, Counter(), Counter(), []
    for i, (row, original) in enumerate(zip(panel, expected, strict=True)):
        for key in ("id", "segment", "row", "column"):
            require(str(row[key]) == original[key], f"Site key mismatch {i}")
        obs, r, flags = measure(cache, row, prior.matrix)
        masks.update({k: int(v) for k, v in flags.items()})
        if (flags["missing_corner_A"] or flags["missing_corner_C"]) and not (flags["zero_sample_A"] or flags["zero_sample_C"]):
            masks["corners_only"] += 1
        counts[obs["status"]] += 1
        require(obs["status"] == original["status"], f"Status mismatch {i}")
        if obs["status"] == "ok":
            n = unit(np.linalg.solve(prior.matrix.T, row["normal"]))
            for key, target in candidates.items():
                shift = float(np.dot(n, target[i] - row["origin"]))
                obs[key + "_shift"] = shift
                obs[key + "_error"] = abs(shift - obs["reference"])
                if abs(shift) <= 4:
                    fraction, left = np.modf(4 * shift + 16)
                    j = int(left)
                    obs[key + "_r"] = (1 - fraction) * r[j] + fraction * r[min(j + 1, 32)]
        for key in set(original) - {"id", "row", "column", "status", "segment"}:
            require((key in obs) == bool(original[key]), f"Missing observation {key} for {i}")
            if key in obs:
                err = abs(float(original[key]) - obs[key])
                differences[key] = max(float(err), differences.get(key, 0.))
                require(err < 1e-8, f"Value mismatch {key} for {i}")
        measured.append(dict(segment=row["segment"], **obs))
    summaries = csv_rows(scores / "summary.csv")
    require(len(summaries) == 35, "Unexpected number of summaries")
    for summary in summaries:
        seg, name = summary["segment"], summary["method"]
        allrows = [r for r in measured if seg == "all" or seg == r["segment"]]
        ok = [r for r in allrows if r["status"] == "ok"]
        e = [r[name + "_error"] for r in ok]
        delta = [r["average_error"] - r[name + "_error"] for r in ok]
        raw = [r[name + "_r"] for r in ok if name + "_r" in r]
        data = dict(attempted=len(allrows), usable=len(ok),
                    median=statistics.median(e), p90=statistics.quantiles(e, n=10, method="inclusive")[8],
                    above_half=sum(x > .5 for x in e), wins=sum(x > 0 for x in delta),
                    losses=sum(x < 0 for x in delta), median_reduction=statistics.median(delta),
                    r_n=len(raw), r_outside=len(ok) - len(raw), median_r=statistics.median(raw))
        for key, value in data.items():
            require(abs(float(summary[key]) - value) < 1e-8, f"Summary mismatch for {seg}, {name}, {key}")
    return dict(tested=len(panel), statuses=counts, support=masks, max_abs_differences=differences,
                summary_rows=len(summaries), profile_csv_sha256=sha256((scores / "profiles.csv").read_bytes()).hexdigest(),
                summary_csv_sha256=sha256((scores / "summary.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    data = compare(a.repo, a.cache, a.scores)
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    a.out.write_text(text, encoding="utf8", newline="\n")
    print(text)
