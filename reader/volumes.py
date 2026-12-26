"""Level-zero reads for three public PHerc1447 arrays. No credentials."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import google_crc32c
import numpy as np
import requests
import vc_delta3d

SCANS = {
    "old": ("20250521151220-8.640um-1.2m-116keV-masked.zarr", 8.64),
    "vctomo": (
        "20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
        8.64,
    ),
    "new99": (
        "20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
        8.139,
    ),
}
S3 = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/"
)
_local = threading.local()


def request(url, byte_range=None):
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    headers = {} if byte_range is None else {"Range": f"bytes={byte_range}"}
    for attempt in range(5):
        try:
            with _local.session.get(
                url, headers=headers, timeout=(10, 60), stream=True
            ) as response:
                response.raise_for_status()
                if byte_range is not None:
                    cr = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not cr.startswith("bytes "):
                        raise ValueError("Server did not support range request")
                    span, size = cr[6:].split("/")
                    expected = (
                        str(int(size) - 65540) + "-" + str(int(size) - 1)
                        if byte_range == "-65540"
                        else byte_range
                    )
                    if span != expected:
                        raise ValueError("Incorrect byte range")
                return response.content
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def put(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def need_cubes(q, n, spacing, edge):
    """Conservative bounds for all trilinear reads, accumulated by small surface blocks."""
    cells = set()
    for y in range(0, len(q), 128):
        a = q[y : y + 128, :, ::-1]
        b = np.abs(n[y : y + 128, :, ::-1]) * (13.5 * spacing)
        valid = np.isfinite(a + b)
        dims = (len(a) // 8, 8, a.shape[1] // 8, 8, 3)
        lo = np.where(valid, a - b, np.inf).reshape(dims).min((1, 3)).reshape(-1, 3)
        hi = np.where(valid, a + b, -np.inf).reshape(dims).max((1, 3)).reshape(-1, 3)
        good = np.isfinite(lo).all(1)
        limits = np.column_stack(
            (np.floor(lo[good] / edge), np.floor((hi[good] + 1) / edge))
        )
        for z, y0, x, Z, Y, X in np.unique(limits.astype(int), axis=0):
            if (Z - z + 1) * (Y - y0 + 1) * (X - x + 1) > 128:
                raise ValueError("Mesh discontinuity exceeds chunk limit")
            cells.update(
                (k, j, i)
                for k in range(z, Z + 1)
                for j in range(y0, Y + 1)
                for i in range(x, X + 1)
            )
    return sorted(cells)


class Volume:
    def __init__(self, folder, scan):
        self.path = Path(folder) / "chunks" / scan
        self.path.mkdir(parents=True, exist_ok=True)
        self.base = S3 + SCANS[scan][0] + "/0/"
        self.edge = 128 if scan == "old" else 64

    def file(self, c):
        return self.path / "_".join(map(str, c))

    def index(self, s):
        key = self.path / ("index_" + "_".join(map(str, s)))
        url = self.base + "c/" + "/".join(map(str, s))
        data = key.read_bytes() if key.exists() else request(url, "-65540")
        if len(data) != 65540 or google_crc32c.value(data[:-4]) != int.from_bytes(
            data[-4:], "little"
        ):
            raise ValueError("CRC failure in Zarr shard index")
        if not key.exists():
            put(key, data)
        return url, np.frombuffer(data[:-4], "<u8").reshape(16, 16, 16, 2)

    def raw(self, c):
        data = request(self.base + "/".join(map(str, c)))
        if len(data) != 128**3:
            raise ValueError("Unexpected raw cube size")
        put(self.file(c), data)
        return len(data)

    def group(self, job):
        url, start, entries = job
        end = entries[-1][0] + entries[-1][1]
        data = request(url, f"{start}-{end - 1}")
        if len(data) != end - start:
            raise ValueError("Truncated shard")
        for off, length, c in entries:
            chunk = data[off - start : off - start + length]
            if not chunk:
                raise ValueError("Empty compressed chunk")
            put(self.file(c), chunk)
        return len(data)

    def prepare(self, cells, workers=8):
        todo = [c for c in cells if not self.file(c).exists()]
        print(len(cells), "required cubes,", len(todo), "missing", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            if self.edge == 128:
                tasks = pool.map(self.raw, todo)
            else:
                shards = {}
                for c in todo:
                    shards.setdefault(tuple(i // 16 for i in c), []).append(c)
                jobs = []
                for group, (url, index) in zip(
                    shards.values(), pool.map(self.index, shards)
                ):
                    spans = []
                    for c in group:
                        off, length = map(int, index[tuple(i % 16 for i in c)])
                        if off == length == 2**64 - 1:
                            put(self.file(c), b"")
                        else:
                            spans.append((off, length, c))
                    end = -65537
                    for entry in sorted(spans):
                        off, length, c = entry
                        if off - end > 65536 or off + length - jobs[-1][1] > 2**22:
                            jobs.append((url, off, []))
                        jobs[-1][2].append(entry)
                        end = off + length
                tasks = pool.map(self.group, jobs)
            count = 0
            for i, size in enumerate(tasks, 1):
                count += size
                if i % 150 == 0:
                    print(i, "reads", count // 10**6, "MB", flush=True)
            print(count // 10**6, "MB fetched", flush=True)

    @lru_cache(maxsize=120)  # noqa: B019 -- one read-only volume per render, explicitly cleared
    def read(self, c):
        key = self.file(c)
        if not key.exists():
            return None
        data = key.read_bytes()
        if self.edge == 64:
            data = vc_delta3d.decompress(data, 64**3) if data else bytes(64**3)
        return np.frombuffer(data, np.uint8).reshape((self.edge,) * 3)
