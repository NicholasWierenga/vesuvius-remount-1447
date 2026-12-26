"""Bounded, cached reads from the public PHerc. 1447 CT pyramids.

Reads original uint8 Zarr v2 blocks or indexed, lossless VC-Delta3D shards.
Coordinates in this module follow the file axes (z, y, x).
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import struct
import threading
from uuid import uuid4
import xml.etree.ElementTree as ET

import google_crc32c
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import vc_delta3d

STORE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
ROOT = "PHerc1447/volumes/"
SCANS = {
    "may": "20250521151220-8.640um-1.2m-116keV-masked.zarr",
    "old": "20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
    "sharp": "20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
    "dec": "20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
}
_T = threading.local()
_LOCKS = [threading.RLock() for _ in range(4096)]


def session():
    if not hasattr(_T, "session"):
        s = requests.Session()
        retry = Retry(total=5, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers.update({"User-Agent": "PHerc1447-research/0.1", "Accept-Encoding": "identity"})
        _T.session = s
    return _T.session


def list_objects(prefix, *, folders=False):
    params = {"list-type": "2", "prefix": prefix}
    if folders:
        params["delimiter"] = "/"
    while True:
        r = session().get(STORE, params=params, timeout=45)
        r.raise_for_status()
        xml = ET.fromstring(r.content)
        if folders:
            for obj in xml.findall("{*}CommonPrefixes"):
                yield obj.findtext("{*}Prefix")
        else:
            for obj in xml.findall("{*}Contents"):
                yield obj.findtext("{*}Key")
        token = xml.findtext("{*}NextContinuationToken")
        if not token:
            return
        params["continuation-token"] = token


def fetch(key, payload=None, *, sparse=True):
    headers = {"Range": "bytes=" + payload} if payload else {}
    with session().get(STORE + key, headers=headers, timeout=(12, 60), stream=True) as r:
        if r.status_code == 404 and sparse:
            return b""
        r.raise_for_status()
        if payload and r.status_code != 206:
            raise OSError(f"Server did not honor byte range for {key}")
        return r.content


def cached(path, load):
    # Block requests can share a shard. Serialize writers of an index, including
    # readers on Windows where an open cache file cannot be replaced.
    if path.is_file():
        return path.read_bytes()
    if path.parent.name == "index":
        with _LOCKS[hash(path) % len(_LOCKS)]:
            return _load_or_store(path, load)
    return _load_or_store(path, load)


def _load_or_store(path, load):
    if path.is_file():
        return path.read_bytes()
    data = load()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    tmp.write_bytes(data)
    try:
        tmp.replace(path)
    except PermissionError:
        if not path.is_file() or path.read_bytes() != data:
            raise
        tmp.unlink(missing_ok=True)
    return data


def parse_index(buf, n):
    """Check the little-endian Zarr v3 index before using it for range reads."""
    if len(buf) != 16 * n**3 + 4:
        raise ValueError("Invalid shard index length")
    body = buf[:-4]
    if google_crc32c.value(body) != struct.unpack("<I", buf[-4:])[0]:
        raise ValueError("Invalid shard index CRC32C")
    return np.frombuffer(body, dtype="<u8").reshape(n, n, n, 2)


def decode(payload, side):
    if not payload:
        return np.zeros((side,) * 3, dtype=np.uint8)
    data = vc_delta3d.decompress(payload, side**3)
    return np.frombuffer(data, dtype=np.uint8).reshape((side,) * 3)


class Volume:
    def __init__(self, name, level, cache):
        self.name, self.level = name, level
        self.path = Path(cache) / name / str(level)
        self.prefix = ROOT + SCANS[name] + f"/{level}/"
        self.v3 = name != "may"
        meta = "zarr.json" if self.v3 else ".zarray"
        obj = json.loads(cached(self.path / meta, lambda: fetch(self.prefix + meta, sparse=False)))
        self.shape = tuple(obj["shape"])
        if self.v3:
            shard = obj["chunk_grid"]["configuration"]["chunk_shape"]
            codecs = obj["codecs"]
            cfg = codecs[0]["configuration"]
            inner = cfg["chunk_shape"]
            if not (
                obj["data_type"] == "uint8"
                and obj["fill_value"] == 0
                and codecs[0]["name"] == "sharding_indexed"
                and cfg["codecs"][-1]["name"] == "vc-delta3d"
                and cfg["index_location"] == "end"
                and cfg["index_codecs"][-1]["name"] == "crc32c"
            ):
                raise ValueError("Unexpected Zarr v3 format")
        else:
            if not (
                obj["dtype"] == "|u1"
                and obj["compressor"] is None
                and obj["order"] == "C"
                and not obj["filters"]
                and obj["fill_value"] == 0
            ):
                raise ValueError("Unexpected Zarr v2 format")
            shard = inner = obj["chunks"]
        if len(set(shard)) != 1 or len(set(inner)) != 1 or shard[0] % inner[0]:
            raise ValueError("Non-cubic or misaligned blocks")
        self.side, self.shard = inner[0], shard[0]
        self.n = self.shard // self.side
        self.index_len = 16 * self.n**3 + 4
        self.prefix += "c/" if self.v3 else ""

    def key(self, ijk):
        return self.prefix + "/".join(map(str, ijk))

    @lru_cache(maxsize=256)
    def get_index(self, ijk):
        key = self.key(ijk)
        data = cached(
            self.path / "index" / ("_".join(map(str, ijk)) + ".bin"),
            lambda: fetch(key, f"-{self.index_len}"),
        )
        return parse_index(data, self.n) if data else None

    def read_block(self, idx):
        idx = tuple(map(int, idx))
        if any(i < 0 or i * self.side >= s for i, s in zip(idx, self.shape, strict=True)):
            raise IndexError(f"Block {idx} outside {self.shape}")
        path = self.path / "blocks" / ("_".join(map(str, idx)) + ".bin")

        def retrieve():
            if not self.v3:
                return fetch(self.key(idx))
            outer = tuple(i // self.n for i in idx)
            index = self.get_index(outer)
            if index is None:
                return b""
            offset, size = map(int, index[tuple(i % self.n for i in idx)])
            if offset == 2**64 - 1 and size == 2**64 - 1:
                return b""
            if not 0 < size < self.side**3 * 4:
                raise ValueError("Implausible compressed frame size")
            data = fetch(self.key(outer), f"{offset}-{offset + size - 1}", sparse=False)
            if len(data) != size:
                raise OSError("Truncated block")
            return data

        data = cached(path, retrieve)
        if self.v3 or not data:
            return decode(data, self.side)
        return np.frombuffer(data, dtype=np.uint8).reshape((self.side,) * 3)

    def download_level(self, workers=6):
        """Fetch an entire coarse level. Only use this for the small preview arrays."""
        if self.level < 3:
            raise ValueError("Use individual block reads for finer levels")
        target = self.path / "level.npy"
        if target.is_file():
            return np.load(target, mmap_mode="r")
        self.path.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial.npy")
        buf = np.lib.format.open_memmap(partial, mode="w+", dtype="u1", shape=self.shape)
        keys = list(list_objects(self.prefix))
        keys = [
            key
            for key in keys
            if len(key[len(self.prefix) :].split("/")) == 3
            and all(p.isnumeric() for p in key[len(self.prefix) :].split("/"))
        ]
        if not keys:
            raise RuntimeError(f"Empty listing for {self.prefix}")

        def fill(key):
            idx = tuple(map(int, key[len(self.prefix) :].split("/")))
            raw = cached(
                self.path / "shards" / ("_".join(map(str, idx)) + ".bin"),
                lambda: fetch(key, sparse=False),
            )
            if self.v3:
                index = parse_index(raw[-self.index_len :], self.n)
            for j in product(range(self.n), repeat=3):
                pos = tuple(self.shard * k + self.side * m for k, m in zip(idx, j))
                if any(x >= s for x, s in zip(pos, self.shape)):
                    continue
                view = buf[tuple(slice(x, x + self.side) for x in pos)]
                if self.v3:
                    off, length = map(int, index[j])
                    if off == 2**64 - 1 and length == 2**64 - 1:
                        continue
                    if off + length > len(raw) - self.index_len:
                        raise ValueError("Frame beyond end of shard")
                    a = decode(raw[off : off + length], self.side)
                else:
                    a = np.frombuffer(raw, dtype="u1").reshape((self.side,) * 3)
                view[:] = a[tuple(slice(s) for s in view.shape)]

        print(f"{self.name}/{self.level}: {len(keys)} objects, shape {self.shape}", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(fill, keys):
                pass
        buf.flush()
        # Release the mmap before renaming on Windows. Workers have joined.
        buf = None
        partial.replace(target)
        return np.load(target, mmap_mode="r")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", default="data")
    cli.add_argument("--level", type=int, default=5, choices=(3, 4, 5))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    for scan in SCANS:
        v = Volume(scan, args.level, args.cache).download_level(args.workers)
        print(scan, v.shape, v.min(), v.max(), round(v.mean(), 3), flush=True)
