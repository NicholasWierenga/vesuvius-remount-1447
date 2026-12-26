"""Check the sealed geometry and recorded block sets at model lock. No CT reads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import pair841 as q

ALLOCATION = q.HERE / "ALLOCATION.json"
SEALED = q.HERE / "evidence"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sealed_sites(role):
    if role not in ("eval", "reserve"):
        raise ValueError("Independent tests only")
    path = SEALED / f"{role}_sites.json"
    alloc = json.loads(ALLOCATION.read_bytes())
    require(digest(path) == alloc[role]["sha256"], f"{role} manifest changed")
    data = json.loads(path.read_bytes())
    require(len(data) == alloc[role]["n"], "Wrong number of rows")
    require(all(r["role"] == role and r["site"] == i for i, r in enumerate(data)), "Bad site key")
    return data


def observed(role, frame):
    """The distinct training, development and surface block indices logged at lock."""
    with (SEALED / "observed_blocks.json").open(encoding="utf8") as f:
        return np.asarray(json.load(f)[frame][role], dtype=int).reshape(-1, 3)


def access_audit():
    alloc = json.loads(ALLOCATION.read_bytes())
    lock = json.loads((SEALED / "lock.json").read_bytes())
    for name in ("PLAN.md", "SENSITIVITY.md", "CONFIRMATION.md", "PUBLIC_MEAN.md",
                 "REPORTING.md", "ALLOCATION.json", "controls841.py", "summary841.py", "support841.py"):
        require(digest(q.HERE / name) == lock[name], f"Locked input changed for {name}")
    require(alloc["plan_sha256"] == lock["PLAN.md"], "Plan differs from original allocation")
    report = {"allocation_sha256": digest(ALLOCATION), "frames": {}}
    for frame in ("D", "F"):
        shared = {s: observed(s, frame) for s in ("train", "dev", "surface")}
        reserved = {s: np.array([r[frame] for r in sealed_sites(s)]) for s in ("eval", "reserve")}
        groups = {**shared, **reserved}
        info = {}
        for role, ix in groups.items():
            require(len(np.unique(ix, axis=0)) == len(ix), f"Duplicate {frame} {role} block")
            if len(ix):
                require(np.all(q.full(frame, ix)), "Out-of-frame data")
                require(np.all(q.block_roles(frame, ix) == role), f"Wrong role for {frame} {role}")
            if role in reserved:
                require(q.neighborhood(frame, ix, role).all(), "Holdout guard failed")
            serialized = json.dumps(sorted(ix.tolist()), separators=(",", ":")).encode()
            info[role] = dict(unique_blocks=len(ix), xyz_set_sha256=hashlib.sha256(serialized).hexdigest())
        for s, ix in reserved.items():
            info[s]["minimum_block_steps"] = {}
            for t, other in groups.items():
                if t == s or not len(other):
                    continue
                d = float(cKDTree(other).query(ix, p=np.inf)[0].min())
                require(d >= 2, f"Unexpected {t} adjacency with {s}")
                info[s]["minimum_block_steps"][t] = int(d)
        report["frames"][frame] = info
    require(report == json.loads((SEALED / "access.json").read_bytes()), "Access record changed")
    return report


if __name__ == "__main__":
    print(json.dumps(access_audit(), indent=2))
