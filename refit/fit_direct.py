"""Reproduce the PHerc1447 direct scroll-relink fit or verify its local artifacts.

Preflight and verification are offline. Only --run can fit. Never publish its output.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "8f84ca91150cd7cf9eed69a6edddf4a14f742add"
SCROLL = "PHerc1447"
B, C = "20261223155235", "20261223111419"
FOLDER = f"{SCROLL}-{C}-to-{B}"
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
LONG = {
    B: B + "-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr",
    C: C + "-8.139um-1.6m-99keV-masked.zarr",
}
URLS = {
    key: f"{BUCKET}/{SCROLL}/volumes/{value[:-5]}-fast-q1-c64-v0.3.2.vcd3d.zarr"
    for key, value in LONG.items()
}
PITCH = {B: 8.64, C: 8.139}
RUNTIME = {
    "__init__": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "bend": "11763095868eb2e97d0c61b6f219400c8d55abb4ffcc037777cc501ead039f12",
    "catalog": "b52e8a798f633d60aad4bc5cefe43a4aa7cf38cd2ec0204ece804bb40ee1f785",
    "cli": "09272199b4306719ce6500b3b887c8e1402af66a37ea6ae66d2149820f91e6ed",
    "register": "17bc745f5aa17160920da0032a12c484a2becb1b87767d0ef825e2c12a4cddc5",
    "transform_file": "f38e50d3405e5dcb0ebda871dbad06d01f91bd05f9bda94bafbb0aad8f648e65",
    "volumes": "4636e5d3d2d4f7f12367cff96c925423e09f65242e0037fe0ff97b6cdd49a54b",
}
FROZEN = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"
FOOTPRINTS = "f33cddc8a9a2524e0783554b99e4aa85ddedf193cd6cfe48367abfda48678f59"
FINAL = "5840d7966f664f9c841a81e7394aee6e4af71c020084c7b4e1366eb3de668d23"
REPORT = "42c4f1eec1d4a71df1d8d0377cbccc2e8c19244e59cd1e874f350264274bbeec"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return sha(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def verify_frozen(path):
    """Check structure and report exact equality after neutral JSON formatting."""
    data = Path(path).read_bytes()
    x = json.loads(data)
    bend = x["deformation"]
    if (
        x["fixed_volume"] != LONG[B]
        or x["schema_version"] != "1.3.0"
        or bend["model"] != "thin-plate-spline"
        or bend["kernel"] != "-r"
        or not bend["inverse"]
        or not x["fixed_landmarks"]
        or len(x["fixed_landmarks"]) != len(x["moving_landmarks"])
    ):
        raise ValueError("Wrong fixed volume, landmarks or spline format")
    h = canonical(x)
    return {
        "sha256": sha(data),
        "lf_sha256": sha(data.replace(b"\r\n", b"\n")),
        "canonical_sha256": h,
        "landmarks": len(x["fixed_landmarks"]),
        "matches_reference": h == FROZEN,
    }


def verification(out):
    result = {"frozen": verify_frozen(out / "frozen.json")}
    for name, p, expected in (
        ("footprints", out / "footprints.json", FOOTPRINTS),
        ("transform", out / FOLDER / "transform.json", FINAL),
        ("report", out / FOLDER / "report.json", REPORT),
    ):
        if not p.exists():
            continue
        obj = json.loads(p.read_bytes())
        if name == "footprints":
            obj = sorted(obj)
        if name == "report":
            del obj["seconds"]
        h = canonical(obj)
        result[name] = {"canonical_sha256": h, "matches_reference": h == expected}
    return result


def check_source(source):
    source = Path(source).resolve(strict=True)

    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                "-C",
                str(source),
                *args,
            ],
            text=True,
        ).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        raise ValueError("Expected a clean pinned scroll-relink checkout")
    package = source / "scroll_relink"
    for name, expected in RUNTIME.items():
        path = package / (name + ".py")
        if (
            path.resolve().parent != package
            or sha(path.read_bytes().replace(b"\r\n", b"\n")) != expected
        ):
            raise ValueError(f"Unreviewed source {name}.py")
    return package


class DirectCache:
    """Private b/c byte-range cache. The default is strict local replay."""

    def __init__(self, path, offline=True, http=None):
        self.root = Path(path).resolve()
        self.http = None if offline else http
        if not offline and http is None:
            raise ValueError("Supply the pinned HTTP function for a new fit")
        self.locks = [threading.Lock() for _ in range(256)]
        self.lock = threading.Lock()
        self.counts = Counter(network_bytes=0)

    @staticmethod
    def key(url, start=None, end=None, suffix=None):
        for k, stem in ((B, "b"), (C, "c")):
            base = URLS[k] + "/"
            if url.startswith(base):
                part = url[len(base) :]
                break
        else:
            raise ValueError("Unexpected CT store")
        tag = ""
        if re.fullmatch(r"(?:[0135]/)?zarr\.json", part):
            if any(x is not None for x in (start, end, suffix)):
                raise ValueError("Metadata requests must be complete")
        elif re.fullmatch(r"[0135]/c/\d+/\d+/\d+", part):
            if (
                suffix is not None
                and start is None
                and end is None
                and 4 < suffix < 5_000_000
            ):
                tag = f"-s{suffix}"
            elif (
                suffix is None
                and start is not None
                and end is not None
                and start >= 0
                and 0 < end - start < 1_000_000
            ):
                tag = f"-{start}-{end}"
            else:
                raise ValueError("Unexpected shard request")
        else:
            raise ValueError("Unexpected object key")
        return stem + "-" + part.replace("/", "_") + tag

    @staticmethod
    def validate(raw, start, end, suffix):
        if suffix is not None:
            if raw is None:
                return  # Upstream treats an absent shard as sparse.
            import google_crc32c

            if len(raw) != suffix or google_crc32c.value(raw[:-4]) != int.from_bytes(
                raw[-4:], "little"
            ):
                raise ValueError("Invalid index CRC32C or size")
        elif start is not None:
            if raw is None or len(raw) != end - start:
                raise ValueError("Missing or truncated chunk frame")
        else:
            if raw is None or not isinstance(json.loads(raw), dict):
                raise ValueError("Missing or malformed Zarr metadata")

    def __call__(self, url, start=None, end=None, suffix=None):
        name = self.key(url, start, end, suffix)
        path = self.root / name[:3] / name
        with self.locks[hash(name) % len(self.locks)]:
            hit = path.is_file()
            if hit:
                raw = path.read_bytes() or None
            else:
                if self.http is None:
                    raise FileNotFoundError(f"Offline cache miss: {name}")
                if self.counts["network_bytes"] > 6_000_000_000:
                    raise OSError("Transfer crossed the 6 GB review guard")
                raw = self.http(url, start, end, suffix)
            self.validate(raw, start, end, suffix)
            if not hit:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(name + ".tmp")
                tmp.write_bytes(raw or b"")
                os.replace(tmp, path)
            with self.lock:
                self.counts[
                    "hit" if hit else "network" if raw is not None else "absent"
                ] += 1
                if not hit:
                    self.counts["network_bytes"] += len(raw or b"")
            return raw


def catalog():
    # Only the public catalog fields used by cli.link. No transform or initial guess.
    entries = {}
    for k in (B, C):
        origin = {
            "path": URLS[k][len(BUCKET) + 1 :] + "/",
            "access_roots": [{"url": "s3://vesuvius-challenge-open-data"}],
        }
        entries[k] = {
            "long_id": LONG[k],
            "properties": {"pixel_size_um": PITCH[k]},
            "data": [{"type": "ome-zarr-vcd3d", "origins": [origin]}],
        }
    return {"samples": {SCROLL: {"volumes": entries}}}


def load(package):
    """Import the checked package without exposing its repository on sys.path."""
    if any(name.split(".")[0] == "scroll_relink" for name in sys.modules):
        raise RuntimeError("Start the driver in a fresh Python process")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        "scroll_relink", package / "__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["scroll_relink"] = module
    spec.loader.exec_module(module)
    from scroll_relink import catalog as cat
    from scroll_relink import cli, transform_file, volumes

    for k, entry in catalog()["samples"][SCROLL]["volumes"].items():
        if cat.store_url(entry) != URLS[k]:
            raise ValueError("Pinned volume identification failed")
    return cli, transform_file, volumes


def run(package, out, cache_dir, offline):
    import numpy as np

    out.mkdir(exist_ok=True, parents=True)
    for name in ("frozen.json", "footprints.json", FOLDER, "fit_receipt.json"):
        if (out / name).exists():
            raise FileExistsError("Choose a fresh result directory")
    cli, tf, vol = load(package)
    cache = DirectCache(cache_dir, offline, vol.fetch)
    vol._pool.shutdown()
    vol._pool = ThreadPoolExecutor(7)
    vol.fetch = cache
    raw_read = vol.Level.read
    original = cli.register
    boxes = []
    timing = {}

    def trace(level, lo, hi):
        side = "b" if level.url.startswith(URLS[B] + "/") else "c"
        boxes.append(
            [side, level.scale, np.asarray(lo).tolist(), np.asarray(hi).tolist()]
        )
        return raw_read(level, lo, hi)

    def register(*a, **kw):
        fit = original(*a, **kw)
        vol.Level.read = raw_read
        matrix, pairs, keep, history, _ = fit
        (out / "footprints.json").write_text(json.dumps(boxes), encoding="utf8")
        landmarks = [p for p, take in zip(pairs, keep, strict=True) if take]
        fixed, moving = (
            np.stack([p[key] for p in landmarks]) for key in ("fixed", "moving")
        )
        tf.write(
            out / "frozen.json", LONG[B], matrix, fixed, moving, {"history": history}
        )
        timing.update(
            through_freeze_s=time.perf_counter() - start,
            through_freeze_io=dict(cache.counts),
        )
        return fit

    vol.Level.read = trace
    cli.register = register
    start = time.perf_counter()
    try:
        cli.link(catalog(), SCROLL, C, B, str(out), start=None, seed=0, remounted=True)
    finally:
        vol._pool.shutdown()
        vol.Level.read = raw_read
        cli.register = original
    timing["through_check_s"] = time.perf_counter() - start
    timing["through_check_io"] = dict(cache.counts)
    checks = verification(out)
    if len(checks) != 4:
        raise ValueError("Missing expected output")
    receipt = {
        "revision": REVISION,
        "seed": 0,
        "remounted": True,
        "fixed": B,
        "moving": C,
        "timing": timing,
        "checks": checks,
        "python": sys.version.split()[0],
        "packages": {
            p: importlib.metadata.version(p)
            for p in (
                "numpy",
                "scipy",
                "numcodecs",
                "requests",
                "google-crc32c",
                "vc-delta3d",
            )
        },
    }
    (out / "fit_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, help="Clean pinned scroll-relink Git checkout"
    )
    p.add_argument("--out", type=Path, help="Private fit directory")
    p.add_argument(
        "--cache", type=Path, help="Separate private cache, default OUT/cache"
    )
    p.add_argument(
        "--offline", action="store_true", help="Refuse any missing HTTP cache entry"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--run",
        action="store_true",
        help="Execute one direct fit and the upstream check",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Check an existing private fit, no upstream import",
    )
    a = p.parse_args()
    if (a.run or a.verify) and not a.out:
        p.error("Supply --out for a fit or verification")
    if a.verify:
        checks = verification(a.out)
    else:
        if not a.source:
            p.error("Supply --source or use --verify")
        package = check_source(a.source)
        if not a.run:
            print("Pinned source verified", REVISION)
            return
        checks = run(package, a.out, a.cache or a.out / "cache", a.offline)
    print(json.dumps(checks, indent=2))
    if not all(x["matches_reference"] for x in checks.values()):
        raise SystemExit(
            "Non-identical reproduction. Preserve separately and investigate."
        )


if __name__ == "__main__":
    main()
