"""Measure normal shifts on fixed mesh vertices using local CT profiles."""

from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scroll1447.volumes import Volume
from scrollphase.compare import Comparisons
from scrollphase.model import load_model

HERE = Path(__file__).resolve().parent
MANIFEST = "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5"
NAMES = ("average", "ck", "relink", "scrollphase", "harmos_direct")
DEPTHS = np.linspace(-10, 10, 41)
LAGS = np.linspace(-4, 4, 33)
OFFSETS = np.asarray(list(product([-2.0, 0, 2.0], repeat=2)))


def inputs():
    raw = (HERE / "sites.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Use the frozen follow-up panel.")
    return json.loads(raw)["rows"]


def profile(block, positions):
    if np.min(positions) < 0 or np.max(positions) > 63:
        raise ValueError("Profile leaves designated block")
    axes = np.moveaxis(positions[..., ::-1], -1, 0)
    a = map_coordinates(block.astype(float), axes, order=1, prefilter=False)
    missing = map_coordinates(
        (block == 0).astype(float), axes, order=1, prefilter=False
    )
    if missing.any():
        return None
    return a.mean(axis=-1)


def sample(vols, r, mat):
    p, q = np.array(r["source"]), np.array(r["origin"])
    src, tar = [
        v.read_block(tuple((u[::-1] // 64).astype(int))) for v, u in zip(vols, [p, q])
    ]
    if src is None or tar is None:
        return None, None
    bundle = OFFSETS @ np.array([r["col"], r["ortho"]])
    xyz = DEPTHS[:, None, None] * r["normal"] + bundle[None, :, :]
    xyz_c = (xyz @ mat.T)[None, :, :, :] + LAGS[:, None, None, None] * r["direction"]
    return profile(src, p % 64 + xyz), profile(tar, q % 64 + xyz_c)


def match(a, c):
    if a is None or c is None:
        return {"status": "missing"}, None
    if a.std() < 3:
        return {"status": "source_contrast"}, None
    va = a - a.mean()
    vc = c - c.mean(axis=1, keepdims=True)
    den = np.linalg.norm(va) * np.linalg.norm(vc, axis=1)
    xcorr = np.divide(vc @ va, den, out=np.full(len(den), -1.0), where=den > 0)
    j = int(np.argmax(xcorr))
    step = LAGS[1] - LAGS[0]
    data = dict(
        peak=float(xcorr[j]),
        center_r=float(xcorr[len(LAGS) // 2]),
        margin=float(xcorr[j] - xcorr[np.abs(LAGS - LAGS[j]) >= 2].max()),
    )
    rejection = None
    if c[j].std() < 3:
        rejection = "target_contrast"
    elif data["peak"] < 0.60:
        rejection = "weak"
    elif j in (0, len(xcorr) - 1):
        rejection = "boundary"
    elif data["margin"] < 0.03:
        rejection = "ambiguous"
    if rejection is not None:
        return dict(data, status=rejection), xcorr
    left, mid, right = xcorr[j - 1 : j + 2]
    curvature = 2 * mid - left - right
    if curvature <= 0:
        return dict(data, status="ambiguous"), xcorr
    peak = LAGS[j] + (right - left) * step / (2 * curvature)
    return dict(data, status="ok", reference=float(peak)), xcorr


def compute(cache):
    table = inputs()
    comp = Comparisons(cache)
    mat = np.asarray(comp.ck["transformation_matrix"])[:, :3]
    vols = [Volume(name, 0, cache) for name in ("old", "dec")]
    a = np.array([r["source"] for r in table])
    c = np.array([r["origin"] for r in table])
    n = np.array([r["direction"] for r in table])
    maps = comp.predict(a, "old")
    h = comp.harmos(a)
    np.testing.assert_allclose(h, [r["sharp"] for r in table], rtol=0, atol=1e-6)
    maps["harmos_direct"] = load_model("PHerc1447-sharp").old_to_new(h)
    np.testing.assert_allclose(maps["average"], c, rtol=0, atol=1e-6)
    delta = {key: np.sum((v - c) * n, axis=1) for key, v in maps.items()}
    for i, r in enumerate(table):
        record = {k: r[k] for k in ("id", "segment", "row", "column")}
        ref, xcorr = match(*sample(vols, r, mat))
        record.update(ref)
        if record["status"] == "ok":
            for name in NAMES:
                shift = float(delta[name][i])
                record[name + "_shift"] = shift
                record[name + "_error"] = abs(shift - record["reference"])
                if LAGS[0] <= shift <= LAGS[-1]:
                    record[name + "_r"] = float(np.interp(shift, LAGS, xcorr))
        yield record


def aggregate(rows):
    for seg in ["all"] + sorted(set(r["segment"] for r in rows)):
        col = [r for r in rows if seg == "all" or r["segment"] == seg]
        rows1 = [r for r in col if r["status"] == "ok"]
        prior = np.array([r["average_error"] for r in rows1])
        for name in NAMES:
            out = dict(segment=seg, method=name, attempted=len(col), usable=len(rows1))
            if rows1:
                d = np.array([r[name + "_error"] for r in rows1])
                corr = [r[name + "_r"] for r in rows1 if name + "_r" in r]
                out.update(
                    median=float(np.median(d)),
                    p90=float(np.quantile(d, 0.9)),
                    above_half=int((d > 0.5).sum()),
                    wins=int((d < prior).sum()),
                    losses=int((d > prior).sum()),
                    median_reduction=float(np.median(prior - d)),
                    r_n=len(corr),
                    r_outside=len(rows1) - len(corr),
                    median_r=float(np.median(corr)) if corr else "",
                )
            yield out


def write_csv(path, data):
    keys = list(dict.fromkeys(k for row in data for k in row))
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = list(compute(args.cache))
    summary = list(aggregate(rows))
    write_csv(args.out / "profiles.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    print(Counter(r["status"] for r in rows))
    for rec in summary:
        if rec["segment"] == "all" or rec["method"] == "scrollphase":
            print(rec)


if __name__ == "__main__":
    main()
