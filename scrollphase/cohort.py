"""Freeze spatial splits from the coarse tissue mask and known calibration geometry."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import time
import numpy as np
from scipy.spatial import cKDTree
from .prior import apply_map, get_prior
from scroll1447.volumes import Volume

FRAMES = ("old", "sharp", "dec")


def ctr(blocks):
    return np.asarray(blocks) * 64 + 31.5


def nearest(xyz):
    return np.floor((np.asarray(xyz) + 0.5) / 64).astype(int)


def plan(cache):
    old = Volume("may", 5, cache).download_level()
    new = Volume("dec", 5, cache).download_level()
    base = get_prior("relink", cache)
    ck = get_prior("ck", cache)
    sharp = get_prior("relsharp", cache)
    # All choices below precede full resolution retrieval and matching.
    blocks = np.argwhere(old[1::2, 1::2, 1::2] > 50)[:, ::-1]
    keep = (
        (blocks[:, 2] >= 28)
        & (blocks[:, 2] < 356)
        & (blocks[:, :2].min(1) > 3)
        & (blocks[:, :2].max(1) < 125)
    )
    blocks = blocks[keep]
    rng = np.random.default_rng(29051227)
    blocks = blocks[rng.permutation(len(blocks))[:36000]]
    xyz = ctr(blocks)
    guess = (apply_map(ck, xyz) + apply_map(base, xyz, True)) * 0.5
    db = nearest(guess)
    sb = nearest(apply_map(sharp, xyz, True))
    ijk = (2 * db + 1)[:, ::-1]
    inside = np.all((ijk >= 1) & (ijk + 1 < new.shape), axis=1)
    inside[inside] &= new[tuple(ijk[inside].T)] > 45
    # Calibration patches of ck span 512 samples; keep 352 voxels away in both frames.
    for a, b in [
        (xyz, ck["moving_landmarks"]),
        (ctr(db), ck["fixed_landmarks"]),
        (xyz, base["fixed_landmarks"]),
        (ctr(db), base["moving_landmarks"]),
    ]:
        inside &= cKDTree(b).query(a, p=np.inf)[0] > 352
    xyz, blocks, sb, db = xyz[inside], blocks[inside], sb[inside], db[inside]
    allblocks = np.stack([blocks, sb, db], axis=1)
    # Sample each height band evenly. Disallow adjacent blocks in every frame.
    rows = []
    used = [set() for _ in FRAMES]
    counts = {f: 0 for f in ("eval", "reserve", "dev", "train")}
    for h in range(24):
        s = np.flatnonzero(((blocks[:, 2] - 28) * 24 // 328) == h)
        labels = ["eval"] * 14 + ["reserve"] * 8 + ["dev"] * 8 + ["train"] * 40
        for i in s:
            if any(tuple(ix) in skip for ix, skip in zip(allblocks[i], used)):
                continue
            phase = labels.pop(0)
            rows.append(
                {"split": phase, "band": h, **{k: b.tolist() for k, b in zip(FRAMES, allblocks[i])}}
            )
            counts[phase] += 1
            gap = 3 if phase in ("eval", "reserve") else 1
            for ix, skip in zip(allblocks[i], used):
                x, y, z = map(int, ix)
                skip.update(
                    (xx, yy, zz)
                    for xx in range(x - gap, x + gap + 1)
                    for yy in range(y - gap, y + gap + 1)
                    for zz in range(z - gap, z + gap + 1)
                )
            if not labels:
                break
    if counts["eval"] < 280 or counts["train"] < 780:
        raise RuntimeError(f"Inadequate tissue coverage or version mismatch: {counts}")
    return rows


def read_triplet(volumes, row):
    return [v.read_block(row[name][::-1]) for name, v in zip(FRAMES, volumes)]


def download(cache, rows, workers=6):
    vs = [Volume(name, 0, cache) for name in FRAMES]
    t = time.monotonic()

    def retrieve(row):
        return all(np.any(a) for a in read_triplet(vs, row))

    ok = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, nonempty in enumerate(pool.map(retrieve, rows)):
            ok += int(nonempty)
            if i % 80 == 0 or i == len(rows) - 1:
                print(
                    f"{i + 1}/{len(rows)}, {ok} nonempty, {time.monotonic() - t:.1f}s", flush=True
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("plan", "eval", "dev", "train", "reserve"))
    cli.add_argument("--cache", default="data")
    cli.add_argument("--sites", default="sites.json")
    cli.add_argument("--workers", type=int, default=6)
    a = cli.parse_args()
    p = Path(a.sites)
    if a.split == "plan":
        rows = plan(a.cache)
        print(
            {k: sum(x["split"] == k for x in rows) for k in sorted(set(x["split"] for x in rows))}
        )
        blob = json.dumps(rows, separators=(",", ":")).encode()
        print("Sites", hashlib.sha256(blob).hexdigest())
        p.write_bytes(blob)
    else:
        rows = json.loads(p.read_bytes())
        download(a.cache, [r for r in rows if r["split"] == a.split], a.workers)
