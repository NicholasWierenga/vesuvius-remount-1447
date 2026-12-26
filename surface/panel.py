"""Select interior vertices by geometry, with no CT access and no candidate transform."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce_meshes import INPUTS, FILES, source_key
from scrollphase.compare import Comparisons
from scrollphase.prior import apply_map


def unit(v):
    l = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, l, out=np.zeros_like(v), where=l > 1e-9)


def exclude():
    rows = json.loads((ROOT / "sites.json").read_bytes())
    extra = json.loads((ROOT / "extra.json").read_bytes())
    sites = json.loads((ROOT / "transferred/manifest.json").read_bytes())
    for k, expected in [
        ("sites", "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b"),
        ("extra", "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3"),
    ]:
        if hashlib.sha256((ROOT / f"{k}.json").read_bytes()).hexdigest() != expected:
            raise ValueError("Wrong transfer site list")
    if set(x["segment"] for x in sites["meshes"]) != set(INPUTS):
        raise ValueError("Unexpected mesh cohort")
    return {
        k: {tuple(row[k]) for row in rows + extra if k in row}
        for k in ("old", "sharp", "dec")
    }


def inside(p, width):
    return np.all((p % 64 >= width) & (p % 64 <= 63 - width), axis=-1)


def unobserved(p, used):
    return np.fromiter(
        (tuple(block) not in used for block in (p // 64).astype(int)),
        bool,
        count=len(p),
    )


def eligible(seg, root, comp, held, rng):
    path = root / source_key(seg)
    h = hashlib.sha256(b"".join((path / k).read_bytes() for k in FILES)).hexdigest()
    if h != INPUTS[seg]:
        raise ValueError(f"Unexpected source mesh {seg}")
    xyz = np.stack([tifffile.imread(path / f"{a}.tif") for a in "xyz"], axis=-1).astype(
        float
    )
    good = (np.isfinite(xyz) & (xyz >= 0)).all(axis=2)
    y, x = np.nonzero(
        good[1:-1, 1:-1]
        & good[2:, 1:-1]
        & good[:-2, 1:-1]
        & good[1:-1, 2:]
        & good[1:-1, :-2]
    )
    y, x = y + 1, x + 1
    p = xyz[y, x]
    t = unit(xyz[y, x + 1] - xyz[y, x - 1])
    n = unit(np.cross(t, xyz[y + 1, x] - xyz[y - 1, x]))
    u = np.cross(n, t)
    usable = np.linalg.norm(n, axis=1) > 0.99
    odd = np.sum((p // 256).astype(int), axis=1) % 2 == 1
    good = usable & odd & inside(p, 10 * np.abs(n) + 2 * (np.abs(t) + np.abs(u)))
    good &= ((p % 256 >= 16) & (p % 256 <= 239)).all(axis=1)
    good &= unobserved(p, held["old"])
    z = np.flatnonzero(good)
    P = p[z]
    b = comp.harmos(P)
    c = 0.5 * (apply_map(comp.ck, P) + apply_map(comp.rl, P, True))
    m = np.asarray(comp.ck["transformation_matrix"])[:, :3]
    ct, cu, cn = t[z] @ m.T, u[z] @ m.T, n[z] @ m.T
    direction = unit(np.cross(ct, cu))
    bound = 10 * np.abs(cn) + 2 * (np.abs(ct) + np.abs(cu)) + 4 * np.abs(direction)
    keep = inside(c, bound) & unobserved(c, held["dec"]) & unobserved(b, held["sharp"])
    for h in rng.permutation(np.flatnonzero(keep)):
        i = z[h]
        yield dict(
            segment=seg,
            row=int(y[i]),
            column=int(x[i]),
            source=p[i].tolist(),
            col=t[i].tolist(),
            ortho=u[i].tolist(),
            normal=n[i].tolist(),
            sharp=b[h].tolist(),
            origin=c[h].tolist(),
            direction=direction[h].tolist(),
        )


def select(samples, cache):
    comp = Comparisons(cache)
    rng = np.random.default_rng(1447)
    held = exclude()
    groups = {s: list(eligible(s, samples, comp, held, rng)) for s in INPUTS}
    report = {s: dict(eligible=len(v), chosen=0) for s, v in groups.items()}
    used = set()
    rows = []
    for _ in range(128):
        for name, group in groups.items():
            while group:
                row = group.pop()
                key = tuple((np.asarray(row["source"]) // 256).astype(int))
                if key in used:
                    continue
                used.add(key)
                row["id"] = len(rows)
                rows.append(row)
                report[name]["chosen"] += 1
                break
    return dict(counts=report, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run = select(args.samples, args.cache)
    print(run["counts"])
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(run, f, separators=(",", ":"), allow_nan=False)
