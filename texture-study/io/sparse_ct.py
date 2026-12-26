"""Bounded sparse reads on three PHerc1447 level-zero grids.

No network or file writes on import, construction, planning, or sampling.
Only prefetch(..., allow_network=True) may populate the private cache.
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from uuid import uuid4

import google_crc32c
import numpy as np
import vc_delta3d
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
INK = HERE.parent.parent
BASE = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/"
)
SCANS = {
    "A": (
        "old",
        "may",
        128,
        (24297, 8343, 8343),
        8_000_000_000,
        2097152,
        "20250521151220-8.640um-1.2m-116keV-masked.zarr",
    ),
    "B": (
        "vctomo",
        "sharp",
        64,
        (24298, 8343, 8343),
        3_000_000_000,
        156529,
        "20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
    ),
    "C": (
        "new99",
        "dec",
        64,
        (23878, 8732, 8732),
        3_000_000_000,
        100210,
        "20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
    ),
}
INDEX_BYTES = 65540
NULL = 2**64 - 1
_LOCAL = threading.local()


def _relative(root, *parts):
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError("Cache component escapes its root")
    return path


def _file_name(key):
    return "_".join(map(str, key))


def _index(data):
    if len(data) != INDEX_BYTES or google_crc32c.value(data[:-4]) != int.from_bytes(
        data[-4:], "little"
    ):
        raise ValueError("Invalid Zarr index length or CRC32C")
    return np.frombuffer(data[:-4], "<u8").reshape(16, 16, 16, 2)


def _decode(data, edge):
    raw = vc_delta3d.decompress(data, edge**3) if edge == 64 else data
    if len(raw) != edge**3:
        raise ValueError("Invalid decoded block size")
    return np.frombuffer(raw, np.uint8).reshape((edge,) * 3)


def _fetch(url, expected, span=None):
    """Bounded identity transfer. span=(first,last), or (-65540,-1) for a suffix."""
    import requests

    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        headers["Range"] = "bytes=" + (
            str(span[0]) if span[0] < 0 else f"{span[0]}-{span[1]}"
        )
    for attempt in range(5):
        try:
            with _LOCAL.session.get(
                url,
                headers=headers,
                stream=True,
                timeout=(12, 60),
                allow_redirects=False,
            ) as r:
                r.raise_for_status()
                if r.status_code != (206 if span is not None else 200):
                    raise OSError("Unexpected response status")
                if r.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise OSError("Unexpected transfer encoding")
                if (
                    "Content-Length" in r.headers
                    and int(r.headers["Content-Length"]) != expected
                ):
                    raise OSError("Wrong Content-Length")
                if span is not None:
                    m = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", "")
                    )
                    if not m:
                        raise OSError("Missing Content-Range")
                    first, last, total = map(int, m.groups())
                    match = (total - expected, total - 1) if span[0] < 0 else span
                    if (
                        (first, last) != match
                        or last >= total
                        or (span[0] >= 0 and last >= total - INDEX_BYTES)
                        or last - first + 1 != expected
                    ):
                        raise OSError("Wrong Content-Range")
                buf = bytearray()
                for piece in r.iter_content(128 * 1024):
                    if len(buf) + len(piece) > expected:
                        raise OSError("Payload too large")
                    buf.extend(piece)
                if len(buf) != expected:
                    raise OSError("Truncated payload")
                return bytes(buf)
        except (requests.RequestException, ValueError, OSError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def _atomic(path, data):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _shard(key):
    return tuple(i // 16 for i in key)


class Volume:
    def __init__(
        self, scan, *, ink_chunks=None, parent_data=None, cache=None, ram_mib=48
    ):
        self.scan = scan
        name, parent, self.edge, self.shape, self.cap, self.typical, store = SCANS[scan]
        self.base = BASE + store + "/0/"
        flat = Path(ink_chunks or INK / "data" / "chunks").resolve()
        other = Path(parent_data or INK.parent / "registration" / "data").resolve()
        root = Path(cache or HERE.parent / "cache").resolve()
        if any(root.is_relative_to(p) or p.is_relative_to(root) for p in (flat, other)):
            raise ValueError("Private cache must be separate from read-only inputs")
        self.own = _relative(root, "chunks", name)
        self.flat = _relative(flat, name)
        self.parent = _relative(other, parent, "0")
        if not 2 <= ram_mib <= 96:
            raise ValueError("Use 2 to 96 MiB per volume")
        self.read_cache = lru_cache(maxsize=int(ram_mib * 2**20 // self.edge**3))(
            self._read
        )
        self.idx_cache = lru_cache(maxsize=48)(self._load_index)
        self._catalog()

    def _catalog(self):
        self.blocks = {}
        self.indexes = {}
        self.present_bytes = 0
        for folder, is_parent, in_index in (
            (self.flat, False, False),
            (_relative(self.parent, "blocks"), True, False),
            (_relative(self.parent, "index"), True, True),
            (self.own, False, False),
        ):
            if not folder.is_dir():
                continue
            regex = (
                r"(\d+)_(\d+)_(\d+)\.bin"
                if is_parent
                else r"(?:index_)?(\d+)_(\d+)_(\d+)"
            )
            with os.scandir(folder) as entries:
                for e in entries:
                    match = re.fullmatch(regex, e.name)
                    if not match or not e.is_file(follow_symlinks=False):
                        continue
                    key = tuple(map(int, match.groups()))
                    size = e.stat(follow_symlinks=False).st_size
                    idx = in_index or e.name.startswith("index_")
                    if folder == self.own:
                        self.present_bytes += size
                    dest = self.indexes if idx else self.blocks
                    if key in dest and size != dest[key][1]:
                        raise ValueError(f"Cache sizes disagree at {key}")
                    dest.setdefault(key, (Path(e.path), size))
        self.idx_cache.cache_clear()
        self.read_cache.cache_clear()

    def _key(self, key):
        key = tuple(key)
        if len(key) != 3 or not all(isinstance(i, (int, np.integer)) for i in key):
            raise ValueError("Expected integer ZYX block key")
        key = tuple(map(int, key))
        if any(
            k < 0 or k * self.edge >= s for k, s in zip(key, self.shape, strict=True)
        ):
            raise IndexError(key)
        return key

    def plan(self, centers_xyz, radius=18):
        a = np.asarray(centers_xyz, dtype=np.float64)
        if a.ndim < 1 or a.shape[-1] != 3 or not np.isfinite(a).all():
            raise ValueError("Finite native XYZ centers required")
        if not 0 <= radius <= 64:
            raise ValueError("Expected target radius in [0,64]")
        zyx = a.reshape(-1, 3)[:, ::-1]
        lo = np.floor(zyx - radius)
        hi = np.ceil(zyx + radius)
        if np.any(lo < 0) or np.any(hi >= self.shape):
            raise ValueError("Outer support crosses the grid boundary")
        low = lo.astype(np.int64) // self.edge
        high = hi.astype(np.int64) // self.edge
        cells = set()
        for l, h in zip(low.tolist(), high.tolist(), strict=True):
            cells.update(product(*(range(i, j + 1) for i, j in zip(l, h, strict=True))))
        return sorted(cells)

    def _prepare(self, plan):
        cells = sorted({self._key(c) for c in plan})
        missing = [c for c in cells if c not in self.blocks]
        indexes = (
            sorted({_shard(c) for c in cells if _shard(c) not in self.indexes})
            if self.edge == 64
            else []
        )
        return cells, missing, indexes

    def summary(self, plan):
        keys, missing, indexes = self._prepare(plan)
        return {
            "scan": self.scan,
            "cells": len(keys),
            "missing": len(missing),
            "missing_indexes": len(indexes),
            "cached_payload_bytes": sum(
                self.blocks[c][1] for c in keys if c in self.blocks
            ),
            "estimated_new_bytes": len(missing) * self.typical
            + len(indexes) * INDEX_BYTES,
            "private_bytes": self.present_bytes,
            "cap_bytes": self.cap,
        }

    def _load_index(self, s):
        if s not in self.indexes:
            raise FileNotFoundError(f"Missing {self.scan} shard index {s}")
        path, size = self.indexes[s]
        if size != INDEX_BYTES:
            raise ValueError(f"Unexpected index size at {s}")
        return _index(path.read_bytes())

    def _span(self, c):
        off, length = map(int, self.idx_cache(_shard(c))[tuple(i % 16 for i in c)])
        if off == length == NULL:
            return None
        if not 0 < length < 4 * self.edge**3 or off >= NULL - length:
            raise ValueError(f"Invalid frame bounds for {c}")
        return off, length

    def _expected(self, c):
        if self.edge == 128:
            return 128**3
        entry = self._span(c)
        return entry[1] if entry else 0

    def _read(self, c):
        if c not in self.blocks:
            raise FileNotFoundError(f"Uncached {self.scan} block {c}")
        path, size = self.blocks[c]
        if size != self._expected(c):
            raise ValueError(f"Bad frame length {self.scan} {c}")
        data = path.read_bytes()
        if len(data) != size:
            raise OSError("Cache payload changed")
        if not data:
            raise ValueError(
                f"Fill-only cube lacks observed CT support {self.scan} {c}"
            )
        return _decode(data, self.edge)

    def read(self, c):
        return self.read_cache(self._key(c))

    def _url(self, key):
        return self.base + ("c/" if self.edge == 64 else "") + "/".join(map(str, key))

    def _download_index(self, s):
        data = _fetch(self._url(s), INDEX_BYTES, (-INDEX_BYTES, -1))
        _index(data)
        _atomic(self.own / ("index_" + _file_name(s)), data)
        return len(data)

    def _download(self, job):
        outer, start, end, entries = job
        if self.edge == 128:
            raw = _fetch(self._url(outer), 128**3)
            _atomic(self.own / _file_name(outer), raw)
            return len(raw)
        buf = _fetch(self._url(outer), end - start, (start, end - 1))
        for off, n, c in entries:
            payload = buf[off - start : off - start + n]
            _decode(payload, 64)
            _atomic(self.own / _file_name(c), payload)
        return len(buf)

    def _jobs(self, missing):
        if self.edge == 128:
            return [(c, 0, 128**3, []) for c in missing]
        jobs = []
        for c in sorted(missing, key=lambda c: (_shard(c), self._span(c))):
            off, n = self._span(c)
            s = _shard(c)
            if (
                not jobs
                or jobs[-1][0] != s
                or off - jobs[-1][2] > 8192
                or off + n - jobs[-1][1] > 2**21
            ):
                jobs.append([s, off, off, []])
            if off < jobs[-1][2]:
                raise ValueError("Overlapping frames")
            jobs[-1][2] = off + n
            jobs[-1][3].append((off, n, c))
        return jobs

    def prefetch(self, plan, *, allow_network=False, workers=1):
        if not 1 <= workers <= 6:
            raise ValueError("Use 1 to 6 I/O workers")
        cells, missing, indexes = self._prepare(plan)
        if (missing or indexes) and not allow_network:
            raise FileNotFoundError(self.summary(cells))
        if self.present_bytes + len(indexes) * INDEX_BYTES > self.cap:
            raise ValueError("Index budget exceeded")
        if indexes:
            self.own.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(self._download_index, indexes))
            self._catalog()
        required = 0
        for c in cells:
            size = self._expected(c)
            if size == 0:
                raise ValueError(f"No observed CT for fill-only chunk {self.scan} {c}")
            if c in self.blocks:
                if self.blocks[c][1] != size:
                    raise ValueError(f"Cached length mismatch {c}")
            else:
                required += size
        if required + self.present_bytes > self.cap:
            raise ValueError(
                f"Data budget exceeded: {required} new bytes, {self.present_bytes} present, cap {self.cap}"
            )
        jobs = self._jobs(missing)
        fetched = 0
        if jobs:
            self.own.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(workers) as pool:
                for i, n in enumerate(pool.map(self._download, jobs), 1):
                    fetched += n
                    if i % 100 == 0:
                        print(self.scan, i, len(jobs), fetched, "received", flush=True)
            self._catalog()
        result = self.summary(cells)
        result.update(
            {
                "new_payload_bytes": required,
                "new_index_bytes": len(indexes) * INDEX_BYTES,
                "transfer_bytes": fetched + len(indexes) * INDEX_BYTES,
            }
        )
        if result["missing"] or result["missing_indexes"]:
            raise RuntimeError("Incomplete prefetch")
        return result

    def sample(self, points_xyz, *, strict=True):
        """Trilinear float64 samples. No hidden downloads and no zero padding.

        Nonfinite/out-of-grid requests and absent blocks fail in strict mode.
        Use strict=False to mark unsupported positions with NaN.
        """
        points = np.asarray(points_xyz)
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError("Expected (...,3) target grid XYZ points")
        flat = points.reshape(-1, 3)
        result = np.full(len(flat), np.nan)
        if len(flat):
            self._sample(flat, result, strict)
        return result.reshape(points.shape[:-1])

    def _sample(self, xyz, out, strict):
        if len(xyz) > 16384:
            k = len(xyz) // 2
            self._sample(xyz[:k], out[:k], strict)
            self._sample(xyz[k:], out[k:], strict)
            return
        a = np.asarray(xyz[:, ::-1], dtype=np.float64)
        valid = (
            np.isfinite(a).all(1)
            & (a >= 0).all(1)
            & (a <= np.subtract(self.shape, 1)).all(1)
        )
        if not valid.all():
            if strict:
                raise ValueError("Query outside volume or nonfinite")
            if not valid.any():
                return
            a = a[valid]
        lo = np.floor(a.min(0)).astype(np.int64)
        end = np.ceil(a.max(0)).astype(np.int64) + 1
        first = lo // self.edge
        last = (end - 1) // self.edge
        if np.any(last != first) and (
            np.prod(end - lo) > 2**21 or np.prod(last - first + 1) > 8
        ):
            k = len(xyz) // 2
            self._sample(xyz[:k], out[:k], strict)
            self._sample(xyz[k:], out[k:], strict)
            return
        if np.all(first == last):
            try:
                buf = self.read(first)
            except FileNotFoundError:
                if strict:
                    raise
                return
            origin = first * self.edge
        else:
            origin = lo
            buf = np.empty(tuple(end - lo), np.uint8)
            for key in product(
                *(range(i, j + 1) for i, j in zip(first, last, strict=True))
            ):
                start = np.multiply(key, self.edge)
                left = np.maximum(start, lo)
                stop = np.minimum(start + self.edge, end)
                dst = tuple(map(slice, left - lo, stop - lo))
                src = tuple(map(slice, left - start, stop - start))
                try:
                    buf[dst] = self.read(key)[src]
                except FileNotFoundError:
                    # A bounding-box corner may be wholly outside disconnected
                    # sample neighborhoods. Only a missing required corner fails.
                    if len(xyz) > 1:
                        del buf
                        k = len(xyz) // 2
                        self._sample(xyz[:k], out[:k], strict)
                        self._sample(xyz[k:], out[k:], strict)
                    elif strict:
                        raise
                    return
        values = map_coordinates(
            buf,
            (a - origin).T,
            order=1,
            output=np.float64,
            prefilter=False,
            mode="constant",
            cval=np.nan,
        )
        out[valid] = values
