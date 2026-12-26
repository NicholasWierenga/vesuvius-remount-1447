"""HARMOS v2 point transfer from AndreasHad04/vctomo-align, commit a257f104. See NOTICE.md."""

import base64
import json
import zlib
from pathlib import Path

import numpy as np


class Transform:
    def __init__(self, file):
        t = json.loads(Path(file).read_text())
        self.new_to_old = np.vstack([t["transformation_matrix"], [0, 0, 0, 1]])
        self.bend = t.get("deformation")
        self.fine = t.get("fit", {}).get("fine")
        if self.fine and self.fine.get("version") != 2:
            raise SystemExit(f"{file} was made for an older align.py")

    def __call__(self, p, back=False, normal=None):
        """moves points (n, 3), x y z: old to new, with back new to old. normal: direction across the sheet at every point, for --sheet (nan where it is not known)"""
        p = np.asarray(p, float)
        if self.fine:
            n = (
                np.full(p.shape, np.nan)
                if normal is None
                else np.asarray(normal, float)
            )
            q, known = np.empty(p.shape), np.isfinite(n).all(1)
            for part, k in (
                ("sheet", np.flatnonzero(known)),
                ("point", np.flatnonzero(~known)),
            ):
                for i in np.array_split(k, len(k) // 50000 + 1):
                    q[i] = (self.to_old if back else self.to_new)(p[i], part, n[i])
            return q
        m = self.new_to_old if back else np.linalg.inv(self.new_to_old)
        q = p @ m[:3, :3].T + m[:3, 3]
        if self.bend:
            q += spline(self.bend if back else self.bend["inverse"], p)
        return q

    def to_new(self, p, part, normal):
        e, g = self.fine, self.fine[part]
        p = p.copy()
        z = p[:, 2].copy()
        for first in e["missing_slices"]:
            p[:, 2] += np.clip(z - first + 1, 0, 1)
        d, z = p[:, :2] - e["centre"], p[:, 2]
        x, y = d.T / 4000
        q = (
            p
            + np.stack([np.ones(len(p)), x, y, x * x, x * y, y * y, z / 1e4 - 1], 1)
            @ g["smooth"]
        )
        q += np.stack([np.interp(z, e["z"], a) for a in np.transpose(g["drift"])], 1)
        q += views(e, g, d, z, normal if part == "sheet" else None) + grid(g["rest"], p)
        return q + jump(e, g["jump"], d, z) if "jump" in g else q

    def to_old(self, q, part, normal):
        m = self.new_to_old[:3]
        p = q @ m[:, :3].T + m[:, 3]
        for _ in range(4):
            p -= (self.to_new(p, part, normal) - q) @ m[:, :3].T
        return p


def views(e, g, d, z, normal):
    """What the old scan got wrong belongs to its views, not to places: the view at the angle f puts what it sees off by `across` along f and by `along` in z.
    Both depend on the place a across the beam, on the height u at the detector in turns, and a little on the way t along the ray.
    A place is seen by the views all round, on one side of the axis, so its shift is their mean, and a sheet is seen best by the views along it."""
    s, n, weight = np.array(e["s"]), e["views"], facing(e["facing"], normal)
    h, left, right = (
        z / e["height"] - 0.5,
        np.zeros((3, 3, len(d))),
        np.zeros((3, len(d))),
    )
    joint, floors = (
        np.array(e["joint"]),
        np.array(e["floors"]),
    )  # the scans that were joined moved against each other
    k0, w = cell(floors, z)
    for f in np.arange(n) * 2 * np.pi / n:
        c, b = np.cos(f), np.sin(f)
        a, t, u = (
            d @ [c, b],
            d @ [-b, c] / 3000,
            (z / e["pitch"] - e["sense"] * f / (2 * np.pi)) % 1,
        )
        (i, x), (i0, x0), off = cell(s, a), cell(joint, a), []
        for part in ("across", "along"):
            v = {k: np.array(w) for k, w in g[part].items()}
            m = v["turn"].shape[1]
            j = np.floor(u * m).astype(int)
            y, j, k = u * m - j, j % m, (j + 1) % m
            r = (1 - x) * ((1 - y) * v["turn"][i, j] + y * v["turn"][i, k]) + x * (
                (1 - y) * v["turn"][i + 1, j] + y * v["turn"][i + 1, k]
            )
            r += np.interp(
                a, s, v["still"][:, :4] @ [c, b, np.cos(2 * f), np.sin(2 * f)]
            ) + h * np.interp(a, s, v["still"][:, 4:] @ [1, c, b])
            r += t * (
                np.interp(a, s, v["deep"] @ [1, 0, c, b])
                + h * np.interp(a, s, v["deep"][:, 1])
                + (1 - y) * v["late"][j]
                + y * v["late"][k]
            )
            q = v["moves"] @ [1, c, b]
            r += (1 - x0) * ((1 - w) * q[i0, k0] + w * q[i0, k0 + 1]) + x0 * (
                (1 - w) * q[i0 + 1, k0] + w * q[i0 + 1, k0 + 1]
            )
            off.append(r)
        share, (hh, hz, zz) = np.clip(0.5 - a / (2 * e["overlap"]), 0, 1), weight(c, b)
        left += share * np.array(
            np.broadcast_arrays(
                hh * c * c,
                hh * c * b,
                hz * c,
                hh * c * b,
                hh * b * b,
                hz * b,
                hz * c,
                hz * b,
                zz * np.ones(len(d)),
            )
        ).reshape(3, 3, -1)
        along_f = hh * off[0] + hz * off[1]
        right += share * np.stack([along_f * c, along_f * b, hz * off[0] + zz * off[1]])
    return np.linalg.solve(left.transpose(2, 0, 1), right.T[..., None])[..., 0]


def cell(knots, x):
    """between which knots x lies, and how far on"""
    i = np.clip(np.searchsorted(knots, x, "right") - 1, 0, len(knots) - 2)
    return i, np.clip((x - knots[i]) / (knots[i + 1] - knots[i]), 0, 1)


def facing(table, normal):
    """how much of a sheet with this normal shows in a view, in the picture across the beam, along z, and in both together. All alike without a normal"""
    if normal is None:
        return lambda c, b: (1, 0, 1)
    flat = np.hypot(normal[:, 0], normal[:, 1])
    k = np.clip(
        np.interp(np.abs(normal[:, 2]), table["slope"], np.arange(len(table["slope"]))),
        0,
        len(table["slope"]) - 1.001,
    )
    i, r = k.astype(int), np.arange(len(k))
    rows = [
        np.array(table[w])[i] * (1 - k + i)[:, None]
        + np.array(table[w])[i + 1] * (k - i)[:, None]
        for w in ("across", "mixed", "along")
    ]

    def weight(c, b):
        q = (normal[:, 0] * c + normal[:, 1] * b) / np.maximum(flat, 1e-6)
        x = np.clip(
            np.degrees(np.arccos(np.clip(np.abs(q), 0, 1))) / 10 - 0.5, 0, 7.999
        )
        j = x.astype(int)
        hh, hz, zz = (v[r, j] * (1 - x + j) + v[r, j + 1] * (x - j) for v in rows)
        return hh, hz * np.sign(q) * np.sign(normal[:, 2]), zz

    return weight


def jump(e, v, d, z):
    """once in a turn the old 8.64 um scans change from one round of the scan to the next, up to 3 voxels along z. Where the picture is made of both it takes sides,
    which no mean over views does. A table over radius and turn, in radial, tangential and z parts"""
    f, r, shift = (
        np.arctan2(d[:, 1], d[:, 0]),
        np.array(v["radius"]),
        np.array(v["shift"]),
    )
    a, m = np.hypot(d[:, 0], d[:, 1]), shift.shape[1]
    u = (z / e["pitch"] - e["sense"] * f / (2 * np.pi)) % 1 * m
    (i, x), j = cell(r, a), np.floor(u).astype(int)
    x, y, j, k = x[:, None], (u - j)[:, None], j % m, (j + 1) % m
    s = (1 - x) * ((1 - y) * shift[i, j] + y * shift[i, k]) + x * (
        (1 - y) * shift[i + 1, j] + y * shift[i + 1, k]
    )
    return np.stack(
        [
            s[:, 0] * np.cos(f) - s[:, 1] * np.sin(f),
            s[:, 0] * np.sin(f) + s[:, 1] * np.cos(f),
            s[:, 2],
        ],
        1,
    )


def grid(r, p):
    """a small smooth rest on a grid, straight lines between the nodes"""
    if isinstance(r["shift"], str):
        r["shift"] = (
            np.frombuffer(zlib.decompress(base64.b64decode(r["shift"])), "<i2").reshape(
                *r["nodes"], 3
            )
            * r["unit"]
        )
    q = np.clip((p - r["corner"]) / r["step"], 0, np.array(r["nodes"]) - 1)
    i = np.minimum(q.astype(int), np.array(r["nodes"]) - 2)
    t, out = q - i, 0
    for c in np.ndindex(2, 2, 2):
        out = (
            out
            + np.prod(np.where(c, t, 1 - t), 1)[:, None] * r["shift"][tuple((i + c).T)]
        )
    return out


def spline(d, p):
    """the smooth correction on top of the matrix, a thin plate spline"""
    centre, knots, weights, affine = (
        np.array(d[k], float) for k in ("centre", "control_points", "weights", "affine")
    )
    knots = (knots - centre) / d["scale"]
    out = np.empty_like(p)
    for i in range(0, len(p), 20000):
        u = (p[i : i + 20000] - centre) / d["scale"]
        r2 = (u * u).sum(1)[:, None] + (knots * knots).sum(1) - 2 * u @ knots.T
        out[i : i + 20000] = (
            affine[0] + u @ affine[1:] - np.sqrt(np.maximum(r2, 0)) @ weights
        )
    return out
