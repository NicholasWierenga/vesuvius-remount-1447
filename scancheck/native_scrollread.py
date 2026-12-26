"""Evaluate the pinned scrollread Move on PHerc1447, original A0 to second C0.

The supplied fit digest must come from a separate trusted record. The numeric
archive contains no volume identifiers or direction. Constructing the native
field from its fixed controls needs no registration, scans, GPU or network.
"""

import argparse
import ast
import hashlib
import io
import itertools
import json
import math
import os
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np

REVISION = "f167a1db886796084370361e2ea4011c3ff731ba"
MOVE_SHA256 = "47a88de265b6a2e0e8204e1db32acdc6d377f3f48bf9d2e1b78126e02e0fa28e"
A, C = "20250521151220", "20261223111419"
OUTSIDE_LATTICE, ANY_ZEROED, ALL_ZEROED, INVALID = 1, 2, 4, 8
_MAX_ARCHIVE = 4 * 1024**2
_MAX_NODES = 131072


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _move_class(source):
    """Load just the original constructor and forward method from a pinned Git blob."""
    env = dict(
        os.environ,
        GIT_NO_LAZY_FETCH="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_ALLOW_PROTOCOL="",
    )
    path = "scrollread/move.py"
    blob = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "--no-replace-objects",
            "-C",
            str(Path(source).resolve(strict=True)),
            "cat-file",
            "blob",
            f"{REVISION}:{path}",
        ],
        env=env,
    )
    _require(hashlib.sha256(blob).hexdigest() == MOVE_SHA256, "Unexpected Move source")
    module = ast.parse(blob, filename=path)
    (cls,) = [
        n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Move"
    ]
    cls.body = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in ("__init__", "__call__")
    ]
    _require(len(cls.body) == 2, "Missing native methods")

    # These are the same numerical imports used by scrollread/move.py.
    from scipy.interpolate import RBFInterpolator
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree

    namespace = {
        "__name__": "pinned_move",
        "__builtins__": {
            "__build_class__": __build_class__,
            "len": len,
            "min": min,
            "range": range,
            "int": int,
        },
        "np": np,
        "RBFInterpolator": RBFInterpolator,
        "map_coordinates": map_coordinates,
        "cKDTree": cKDTree,
    }
    code = compile(
        ast.Module(body=[cls], type_ignores=[]), path, "exec", dont_inherit=True
    )
    exec(code, namespace)  # noqa: S102 - only two methods from the SHA-pinned blob
    return namespace["Move"]


def _arrays(fit, expected_sha256):
    _require(
        isinstance(expected_sha256, str)
        and re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256),
        "Need an independent SHA-256",
    )
    with Path(fit).open("rb") as handle:
        raw = handle.read(_MAX_ARCHIVE + 1)
    _require(len(raw) <= _MAX_ARCHIVE, "Unexpected fit size")
    _require(
        hashlib.sha256(raw).hexdigest() == expected_sha256.lower(), "Wrong fit digest"
    )
    names = {"matrix", "shift", "places", "moves", "apart"}
    values = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        files = archive.infolist()
        _require(
            len(files) == len(names)
            and {i.filename for i in files} == {name + ".npy" for name in names},
            "Expected exactly five Move arrays",
        )
        _require(
            sum(i.file_size for i in files) <= _MAX_ARCHIVE, "Fit arrays too large"
        )
        for info in files:
            _require(
                info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                "Unexpected archive codec",
            )
            name = info.filename[:-4]
            member = io.BytesIO(archive.read(info))
            _require(
                np.lib.format.read_magic(member) == (1, 0), "Unexpected NPY format"
            )
            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            if name == "apart":
                ok = shape == () and dtype.str in ("<i4", "<i8")
            elif name in ("matrix", "shift"):
                expected_shape = (3, 3) if name == "matrix" else (3,)
                ok = dtype.str == "<f8" and shape == expected_shape
            else:
                ok = (
                    dtype.str == "<f8"
                    and len(shape) == 2
                    and shape[0] > 0
                    and shape[1] == 3
                )
            _require(
                ok
                and member.tell() + math.prod(shape) * dtype.itemsize == info.file_size,
                f"Invalid {name} array header",
            )
            member.seek(0)
            value = np.load(member, allow_pickle=False)
            _require(np.isfinite(value).all(), f"Nonfinite {name}")
            values[name] = value if name != "apart" else int(value)
    p = values["places"]
    _require(
        p.shape == values["moves"].shape and (p >= 0).all(), "Invalid control pairs"
    )
    _require(values["apart"] == 256, "Unexpected native interpolation spacing")
    det = np.linalg.det(values["matrix"])
    _require(np.isfinite(det) and det > 0, "Invalid native affine")
    count = np.ceil((p.max(0) + 512 - (p.min(0) - 256)) / 256)
    _require(
        np.isfinite(count).all()
        and all(count >= 3)
        and math.prod(map(int, count)) <= _MAX_NODES,
        "Unsafe lattice size",
    )
    return values


def _support(native):
    """Recreate the native strict distance gate independently of displacement values."""
    from scipy.spatial import cKDTree

    shape = native.field.shape[:3]
    tree = cKDTree(native.places)
    supported = np.empty(math.prod(shape), dtype=bool)
    for a in range(0, len(supported), 8192):
        z = min(a + 8192, len(supported))
        indices = np.stack(np.unravel_index(np.arange(a, z), shape), axis=1)
        nodes = indices * native.apart + native.low
        supported[a:z] = tree.query(nodes)[0] < 6 * native.apart
    return supported.reshape(shape)


def _points(points, valid):
    p = np.asarray(points)
    _require(
        p.ndim >= 1 and p.shape[-1] == 3 and p.dtype.kind in "fiu",
        "Expected real coordinates with final axis length 3",
    )
    p = np.asarray(p, np.float64)
    mask = np.ones(p.shape[:-1], bool) if valid is None else np.asarray(valid)
    _require(
        mask.dtype == np.bool_ and mask.shape == p.shape[:-1],
        "Use one boolean validity flag per point",
    )
    good = np.isfinite(p).all(-1) & (p >= 0).all(-1)
    return p, mask, good


class NativeMove:
    """A0 to C0. Boundary diagnostics describe interpolation, not specimen coverage."""

    def __init__(self, native):
        self._move = native
        _require(
            native.field.dtype == np.float32 and np.isfinite(native.field).all(),
            "Invalid native displacement lattice",
        )
        self._supported = _support(native)
        _require((native.field[~self._supported] == 0).all(), "Wrong zero-node gate")

    def __call__(self, zyx, *, valid=None):
        """Map [...,3] native ZYX. Explicitly masked entries become all-NaN."""
        p, mask, good = _points(zyx, valid)
        _require(not np.any(mask & ~good), "Mask holes and invalid source coordinates")
        if mask.all():
            target = self._move(p)
        else:
            target = np.full(p.shape, np.nan, np.float64)
            if mask.any():
                target[mask] = self._move(p[mask])
        _require(np.isfinite(target[mask]).all(), "Nonfinite native response")
        return target

    def forward_xyz(self, xyz, *, valid=None):
        """Map [...,3] native XYZ without changing scale or rounding."""
        return self(np.asarray(xyz)[..., ::-1], valid=valid)[..., ::-1]

    def flags(self, zyx, *, valid=None):
        """Per-point uint8 bits. An exact boundary node has no weight on its neighbor."""
        p, mask, good = _points(zyx, valid)
        use = (mask & good).reshape(-1)
        bits = np.full(use.size, INVALID, np.uint8)
        if use.any():
            q = (p.reshape(-1, 3)[use] - self._move.low) / self._move.apart
            hi = np.asarray(self._supported.shape) - 1
            outside = ((q < 0) | (q > hi)).any(1)
            q = np.clip(q, 0, hi)
            bounds = (np.floor(q).astype(np.intp), np.ceil(q).astype(np.intp))
            some = np.zeros(len(q), bool)
            every = np.ones(len(q), bool)
            for i, j, k in itertools.product(bounds, repeat=3):
                ok = self._supported[i[:, 0], j[:, 1], k[:, 2]]
                some |= ok
                every &= ok
            bits[use] = outside.astype(np.uint8) * OUTSIDE_LATTICE
            bits[use] |= (~every).astype(np.uint8) * ANY_ZEROED
            bits[use] |= (~some).astype(np.uint8) * ALL_ZEROED
        return bits.reshape(p.shape[:-1])

    def flags_xyz(self, xyz, *, valid=None):
        return self.flags(np.asarray(xyz)[..., ::-1], valid=valid)

    def summary(self):
        return {
            "direction": [A, C],
            "order": "ZYX",
            "level": 0,
            "controls": len(self._move.places),
            "apart": self._move.apart,
            "lattice_zyx": list(self._supported.shape),
            "forced_zero_nodes": int((~self._supported).sum()),
        }


def load_native(source, fit, *, expected_sha256):
    """Require an existing local Git checkout and a separately pinned numeric fit."""
    data = _arrays(fit, expected_sha256)
    cls = _move_class(source)
    return NativeMove(cls(**data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", required=True, type=Path, help="Local scrollread Git checkout"
    )
    p.add_argument(
        "--fit", required=True, type=Path, help="Local PHerc1447 second Move NPZ"
    )
    p.add_argument(
        "--sha256", required=True, help="Independently recorded SHA-256 of the fit"
    )
    args = p.parse_args()
    model = load_native(args.source, args.fit, expected_sha256=args.sha256)
    print(json.dumps(model.summary(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
