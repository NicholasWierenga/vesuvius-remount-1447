"""Additional development correspondences sampled directly in the sharper 116 keV frame."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scroll1447.volumes import Volume
from .cohort import ctr, nearest
from .match import measure
from .prior import get_prior, apply_map, matrix_inverse


def plan_dense(cache, first):
    s = Volume("may", 5, cache).download_level()
    d = Volume("dec", 5, cache).download_level()
    rl = get_prior("relink", cache)
    ck = get_prior("ck", cache)
    sha = get_prior("relsharp", cache)
    oldblocks = np.argwhere(s[1::2, 1::2, 1::2] > 48)[:, ::-1]
    take = (
        (oldblocks[:, 2] >= 26)
        & (oldblocks[:, 2] < 357)
        & (oldblocks[:, :2].min(1) > 2)
        & (oldblocks[:, :2].max(1) < 126)
    )
    oldblocks = oldblocks[take]
    rnd = np.random.default_rng(2026122601)
    sb = nearest(apply_map(sha, ctr(oldblocks[rnd.permutation(len(oldblocks))[:64000]]), True))
    a = ctr(sb)
    legacy = apply_map(sha, a)
    guess = 0.5 * (apply_map(rl, legacy, True) + apply_map(ck, legacy))
    db = nearest(guess)
    ijk = (2 * db + 1)[:, ::-1]
    good = np.all((ijk >= 1) & (ijk + 1 < d.shape), axis=1)
    good[good] &= d[tuple(ijk[good].T)] > 46
    # Exclude entire neighborhoods near any reserved or development site.
    for name, q in [("sharp", sb), ("dec", db)]:
        for train, guard in [(False, 3), (True, 1)]:
            known = [v[name] for v in first if (v["split"] == "train") == train]
            good &= cKDTree(known).query(q, p=np.inf)[0] > guard
    order = np.nonzero(good)[0]
    plan = []
    taken1, taken2 = set(), set()
    for band in range(24):
        oldz = legacy[order, 2]
        candidates = order[
            (oldz >= (26 + 331 * band / 24) * 64) & (oldz < (26 + 331 * (band + 1) / 24) * 64)
        ]
        n_goal = 142 if band not in (10, 11, 12, 13, 14) else 204
        count = 0
        for j in candidates:
            u = tuple(sb[j])
            v = tuple(db[j])
            if u in taken1 or v in taken2:
                continue
            plan.append({"band": band, "sharp": sb[j].tolist(), "dec": db[j].tolist()})
            for q, taken in [(u, taken1), (v, taken2)]:
                x, y, z = map(int, q)
                taken.update(
                    (a, b, c)
                    for a in range(x - 1, x + 2)
                    for b in range(y - 1, y + 2)
                    for c in range(z - 1, z + 2)
                )
            count += 1
            if count == n_goal:
                break
    return plan


def measure_pairs(cache, rows, out, workers):
    s = Volume("sharp", 0, cache)
    d = Volume("dec", 0, cache)
    rl = get_prior("relink", cache)
    ck = get_prior("ck", cache)
    sha = get_prior("relsharp", cache)
    p = ctr([r["sharp"] for r in rows])
    legacy = apply_map(sha, p)
    q = 0.5 * (apply_map(rl, legacy, True) + apply_map(ck, legacy))
    mat = 0.5 * (
        matrix_inverse(rl["transformation_matrix"])[:, :3]
        + np.asarray(ck["transformation_matrix"])[:, :3]
    )
    mat = mat @ np.asarray(sha["transformation_matrix"])[:, :3]

    def work(i):
        r = rows[i]
        ia = s.read_block(r["sharp"][::-1])
        ib = d.read_block(r["dec"][::-1])
        result = measure(ia, ib, p[i], ctr(r["dec"]), p[i], q[i], mat)
        return {"row": r, "sharp_dec": result}

    done = 0
    if Path(out).exists():
        records = Path(out).read_bytes()
        if records and not records.endswith(b"\n"):
            raise ValueError("Incomplete last line. Use a fresh output path.")
        for i, ln in enumerate(records.splitlines()):
            if i >= len(rows) or json.loads(ln)["row"] != rows[i]:
                raise ValueError("Cache plan mismatch")
            done += 1
    t = time.monotonic()
    with open(out, "a", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(work, range(done, len(rows))), done + 1):
            stream.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 100 == 0 or i == len(rows):
                stream.flush()
                print(i, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default="data")
    p.add_argument("--sites", default="sites.json")
    p.add_argument("--extra", default="extra.json")
    p.add_argument("--out", default="dense.jsonl")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    plan = Path(a.extra)
    if not plan.is_file():
        more = plan_dense(a.cache, json.loads(Path(a.sites).read_bytes()))
        plan.write_bytes(json.dumps(more, separators=(",", ":")).encode())
    rows = json.loads(plan.read_bytes())
    print(
        "Extra training sites:",
        len(rows),
        hashlib.sha256(plan.read_bytes()).hexdigest(),
        flush=True,
    )
    measure_pairs(a.cache, rows, a.out, a.workers)
