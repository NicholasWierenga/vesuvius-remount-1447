"""Fit a continuous field to the calibrated PHerc. 1447 training pairs only."""

from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import spline_filter
from .model import (
    DETECTOR_CENTER,
    N_TERMS,
    RADIAL_SCALE,
    PITCH,
    ORIGINAL,
    RECON,
    SHAPES,
    wave_at,
    Field,
)


def validate_records(path, plan, *, dense=False):
    """Disallow stale outputs, duplicate sites and any non-training record."""
    expected = plan if dense else [r for r in plan if r.get("split") == "train"]
    names = ("sharp", "dec") if dense else ("old", "sharp", "dec")
    seen = {k: set() for k in names}
    lines = Path(path).read_bytes().splitlines()
    if not expected or len(lines) != len(expected):
        raise ValueError(f"Expected {len(expected)} records in {path}, found {len(lines)}")
    for i, (text, site) in enumerate(zip(lines, expected, strict=True)):
        record = json.loads(text)
        if record.get("row") != site or (not dense and site.get("split") != "train"):
            raise ValueError(f"Site or split mismatch at {path}, row {i}")
        for name in names:
            block = tuple(site[name])
            if block in seen[name]:
                raise ValueError(f"Duplicate {name} calibration block at row {i}")
            seen[name].add(block)
        for k in ("sharp_dec",) if dense else ("sharp_dec", "old_sharp"):
            val = record[k]
            if not val["ok"]:
                continue
            if not 0.64 <= val["cc"] <= 1.000001:
                raise ValueError(f"Invalid accepted correlation at row {i}")
            for frame, column in zip(k.split("_"), ("xyz", "target")):
                offset = np.asarray(val[column], float) - 64 * np.asarray(site[frame])
                if offset.shape != (3,) or not np.all((offset >= 0) & (offset <= 63)):
                    raise ValueError(f"Invalid correspondence in {frame} at {path}, row {i}")


def validate_training(train, dense):
    repo = Path(__file__).resolve().parents[1]
    for path, name, digest in (
        (train, "sites", "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b"),
        (dense, "extra", "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3"),
    ):
        if path is None:
            continue
        raw = (repo / f"{name}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Incorrect frozen plan {name}.json")
        validate_records(path, json.loads(raw), dense=name == "extra")


def read_pairs(paths, pair, min_cc=0.64):
    obs = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            d = row[pair]
            if d["ok"] and d["cc"] >= min_cc:
                obs.append(d)
    return tuple(np.array([d[f] for d in obs], float) for f in ("xyz", "target", "cc"))


def linear(x, y):
    return np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]


def fit_phase(xyz, target):
    """Regularized radial, azimuthal and axial harmonics in the legacy frame."""
    a = linear(xyz, target)
    d = target - (xyz @ a[:3] + a[3])
    x, y, z = xyz.T
    u = (x - DETECTOR_CENTER) + 1j * (y - DETECTOR_CENTER)
    r = np.abs(u)
    w = u * np.exp(-2j * np.pi * z / PITCH) / np.hypot(r, RADIAL_SCALE)
    R = (np.hypot(r, 300) - 1700) / 2000
    f = w[:, None] ** np.arange(1, N_TERMS + 1)
    F = np.c_[f.real, f.imag]
    F = np.c_[F, F * R[:, None]]
    v = (d[:, 0] + 1j * d[:, 1]) * np.conj(u) / np.hypot(r, 180)
    Y = np.c_[v.real, v.imag, d[:, 2]]
    weights = np.ones(len(F))
    for _ in range(5):
        ft = F.T * weights
        beta = np.linalg.solve(ft @ F + 1.4 * np.eye(F.shape[1]), ft @ Y)
        err = np.linalg.norm(Y - F @ beta, axis=1)
        weights = np.minimum(1, 0.22 / (err + 1e-9))
    return beta


def fit_smooth(x, y, cc, legacy, *, smooth=None, z_scale=None):
    """Fit in anisotropic coordinates. Keep a separate affine for stable extrapolation."""
    z_scale = z_scale if z_scale is not None else (1.0 if legacy else 2.0)
    smooth = smooth if smooth is not None else (1.4 if legacy else 0.15)
    a = linear(x, y)
    err = y - (x @ a[:3] + a[3])
    origin = x.mean(0)
    scale = np.array([1.0, 1.0, z_scale]) / 1000
    coords = (x - origin) * scale
    kernel = "linear" if legacy else "thin_plate_spline"
    weights = np.clip((0.9 / cc) ** 4, 0.8, 4.0)
    rbf = RBFInterpolator(coords, err, kernel=kernel, smoothing=smooth * weights, degree=1)

    def displacement(v):
        return rbf((v - origin) * scale)

    return a, displacement


def sample_lattice(fn, shape, step):
    """Two extra control points on either side keep mirror effects out of the field."""
    dims = np.ceil((np.array(shape[::-1]) - 1) / step).astype(int) + 5
    lattice = np.empty((3, *dims), dtype="f4")
    yz = np.indices(dims[1:], dtype=float).reshape(2, -1).T
    for i in range(int(dims[0])):
        p = np.column_stack((np.full(len(yz), i), yz))
        lattice[:, i] = fn((p - 2.0) * step).T.reshape(3, *dims[1:])
    for i in range(3):
        spline_filter(lattice[i], output=lattice[i], mode="mirror")
    return lattice


def calibrate(paths, extra, quick=False):
    if len(paths) != 1 or len(extra) > 1:
        raise ValueError("Use only the fixed calibration and optional density supplement")
    validate_training(paths[0], extra[0] if extra else None)
    params = {}
    for key, which, inputs, frame, sp in [
        ("ab", "old_sharp", paths, ORIGINAL, (272, 272, 224)),
        ("bc", "sharp_dec", paths + extra, RECON, (192, 192, 112)),
    ]:
        t = time.monotonic()
        x, y, cc = read_pairs(inputs, which)
        print(f"{key} {len(x)} accepted calibration pairs", flush=True)
        if key == "ab":
            beta = fit_phase(x, y)
            params["ab_wave"] = beta
            y = y - wave_at(x, beta)
        a, warp = fit_smooth(x, y, cc, key == "ab")
        step = np.array(sp) * (2 if quick else 1)
        coeff = sample_lattice(warp, SHAPES[frame], step)
        params.update({key + "_affine": a, key + "_step": step, key + "_coeff": coeff})
        approx = Field(params, key).forward(x)
        if key == "ab":
            approx -= wave_at(x, beta)
        exact = x @ a[:3] + a[3] + warp(x)
        e = np.linalg.norm(exact - approx, axis=1)
        print(
            f"lattice approximation error at anchors (median, p95, max): {np.quantile(e, [0.5, 0.95, 1])}, {time.monotonic() - t:.1f}s",
            flush=True,
        )
    return params


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("training")
    cli.add_argument("--dense")
    cli.add_argument("--out", required=True)
    cli.add_argument("--quick", action="store_true", help="Use a coarser lattice for a smoke test")
    args = cli.parse_args()
    if Path(args.out).exists() or Path(args.out).suffix != ".npz":
        cli.error("Choose a new .npz file. The supplied calibration should be left intact.")
    data = calibrate([args.training], [args.dense] if args.dense else [], args.quick)
    np.savez_compressed(args.out, **data)
