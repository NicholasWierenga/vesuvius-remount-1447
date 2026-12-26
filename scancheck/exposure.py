"""Geometric exposure diagnostics for the fixed PHerc1447 A-to-C study.

No image, prediction, fitted error or benchmark score is read. Keep masks are
sensitivity analyses. The full cohorts and the comparator maps remain unchanged.
"""

import csv
import hashlib
import io
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SHAPE = {"A": (8343, 8343, 24297), "B": (8343, 8343, 24298), "C": (8732, 8732, 23878)}
FRAMES = {"A": "old", "B": "sharp", "C": "dec"}
TARGETS = (
    "ck",
    "relink",
    "average",
    "scrollphase",
    "harmos_remount",
    "harmos_refit",
    "scrollread",
)
MANIFESTS = {
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "extra.json": "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3",
    "surface/sites.json": "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5",
}
REFIT_SHA = "f33cddc8a9a2524e0783554b99e4aa85ddedf193cd6cfe48367abfda48678f59"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def manifest(root, name):
    raw = (root / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == MANIFESTS[name], f"Unexpected {name}")
    return json.loads(raw)


def _boxes(pairs):
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2, 3)


def _cubes(index):
    low = 64 * np.asarray(index, dtype=np.int64)
    return np.stack((low, low + 64), axis=1)


def _window(frame, low, high, scale):
    """Clip a half-open ZYX request and convert it to native XYZ."""
    a = np.asarray([low, high])
    require(
        a.shape == (2, 3) and a.dtype.kind in "iu" and np.all(a[1] > a[0]),
        "Invalid ZYX range",
    )
    out = np.clip(a[:, ::-1].astype(np.int64) * scale, 0, SHAPE[frame])
    return out if np.all(out[1] > out[0]) else None


def _hits(shape, windows):
    """Exact intersection with either one solid block or sparse trilinear supports."""
    low, high = shape
    if low.ndim == 1:
        return bool(
            np.any(np.all((windows[:, 1] > low) & (windows[:, 0] < high), axis=1))
        )
    outer = np.all((windows[:, 1] > low.min(0)) & (windows[:, 0] < high.max(0)), axis=1)
    return any(
        np.any(np.all((low < right) & (high > left), axis=1))
        for left, right in windows[outer]
    )


def _corners(points):
    x = np.asarray(points).reshape(-1, 3)
    require(len(x) > 0 and np.isfinite(x).all(), "Missing or nonfinite native sample")
    return np.floor(x).astype(np.int64), np.ceil(x).astype(np.int64) + 1


def _physical(x, frame):
    return np.isfinite(x).all(-1) & np.all(
        (x >= 0) & (x <= np.asarray(SHAPE[frame]) - 1), axis=-1
    )


def _fit_fields(fit):
    if isinstance(fit, (str, Path)):
        with np.load(fit, allow_pickle=False) as f:
            return {
                k: f[k]
                for k in ("matrix", "shift", "apart", "places", "moves")
                if k in f
            }
    if isinstance(fit, dict):
        return fit
    return {
        k: getattr(fit, k)
        for k in ("matrix", "shift", "apart", "places", "moves")
        if hasattr(fit, k)
    }


class Lattice:
    """Independent support for the pinned Move field, which uses ZYX internally."""

    def __init__(self, fit):
        self.tree = None
        self.info = {"status": "unknown"}
        if fit is None:
            return
        fields = _fit_fields(fit)
        matrix = np.asarray(fields["matrix"], float)
        shift = np.asarray(fields["shift"], float)
        require(
            matrix.shape == (3, 3)
            and shift.shape == (3,)
            and np.isfinite(matrix).all()
            and np.isfinite(shift).all()
            and np.linalg.det(matrix) > 0,
            "Expected a finite forward affine transform",
        )
        self.info = {
            "status": "affine_only",
            "affine_scale": float(np.linalg.det(matrix) ** (1 / 3)),
        }
        if fields.get("places") is None:
            require(fields.get("moves") is None, "Missing knot locations")
            return
        p = np.asarray(fields["places"], float)
        m = np.asarray(fields["moves"], float)
        require(
            p.ndim == 2
            and p.shape[1] == 3
            and p.shape == m.shape
            and np.isfinite(p).all()
            and np.isfinite(m).all(),
            "Invalid accepted knots or displacement table",
        )
        if len(p) == 0:
            return
        self.step = float(fields["apart"])
        require(
            self.step > 0 and np.isfinite(self.step), "Invalid residual lattice spacing"
        )
        self.low = p.min(0) - self.step
        self.count = np.ceil((p.max(0) + 2 * self.step - self.low) / self.step).astype(
            int
        )
        self.tree = cKDTree(p)
        # The saved movement is a desired residual at a surviving source knot.
        # It does not reconstruct the C sampling window from either pass.
        self.desired = cKDTree(p @ matrix.T + shift + m)
        self.info.update(
            status="residual",
            accepted_places=len(p),
            lattice_spacing=self.step,
            lattice_shape_zyx=self.count.tolist(),
        )

    def diagnose(self, source, target):
        a, c = np.asarray(source, float), np.asarray(target, float)
        require(
            a.shape == c.shape and a.ndim >= 1 and a.shape[-1] == 3,
            "Expected matching native XYZ arrays",
        )
        inside_a, inside_c = _physical(a, "A"), _physical(c, "C")
        result = {
            "source_in_bounds": inside_a,
            "target_in_bounds": inside_c,
            "valid": inside_a & inside_c,
        }
        if self.tree is None:
            for key in ("outside_lattice", "zero_corner", "zero_all"):
                result[key] = np.zeros(a.shape[:-1], bool)
            return result
        zyx = a[..., ::-1].reshape(-1, 3)
        outside, zero, all_zero = [np.zeros(len(zyx), bool) for _ in range(3)]
        for i in range(0, len(zyx), 8192):
            cut = slice(i, i + 8192)
            ijk = (zyx[cut] - self.low) / self.step
            finite = np.isfinite(ijk).all(1)
            outside[cut] = ~finite | np.any((ijk < 0) | (ijk > self.count - 1), axis=1)
            safe = np.clip(np.where(np.isfinite(ijk), ijk, 0), 0, self.count - 1)
            lo, hi = np.floor(safe), np.ceil(safe)
            any_active = np.zeros(len(lo), bool)
            every_active = np.ones(len(lo), bool)
            for corner in np.ndindex(2, 2, 2):
                pos = self.low + self.step * np.where(corner, hi, lo)
                active = self.tree.query(pos, k=1, workers=1)[0] < 6 * self.step
                any_active |= active
                every_active &= active
            zero[cut] = finite & ~every_active
            all_zero[cut] = finite & ~any_active
        result.update(
            outside_lattice=outside.reshape(a.shape[:-1]),
            zero_corner=zero.reshape(a.shape[:-1]),
            zero_all=all_zero.reshape(a.shape[:-1]),
        )
        return result


def _read_trace(trace):
    if isinstance(trace, (str, Path)):
        text = Path(trace).read_text(encoding="utf-8-sig")
        try:
            trace = json.loads(text)
        except json.JSONDecodeError:
            trace = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(trace, dict):
        if trace.get("complete") is False:
            return None
        return trace.get("boxes", trace.get("requests", trace.get("entries")))
    return trace


TOUCH_SHA = "aeeacc4c53447387598c439df6b65bf250065603ebc169da45a4e5559a097d48"
TOUCH_COLUMNS = [
    "scroll",
    "source",
    "volume",
    "base_level",
    "stored_level",
    "cube_x",
    "cube_y",
    "cube_z",
    "x0",
    "y0",
    "z0",
    "x1",
    "y1",
    "z1",
    "state",
    "decoded_sha256",
    "requests",
    "decodes",
]
SOURCES = {"main": ("A", "20250521151220"), "second": ("C", "20261223111419")}
TOUCH_COUNTS = {
    ("A", 3): 2915,
    ("A", 4): 555,
    ("A", 5): 300,
    ("C", 3): 3449,
    ("C", 4): 646,
    ("C", 5): 300,
}


def _touch(row):
    """Check a *native* half-open XYZ extent against a stored 64-cube index."""
    require(
        row["source"] in SOURCES and row["scroll"] == "PHerc1447", "Unexpected scan"
    )
    frame, volume = SOURCES[row["source"]]
    level = int(row["stored_level"])
    require(
        row["volume"] == volume
        and row["base_level"] == "0"
        and (frame, level) in TOUCH_COUNTS,
        "Unexpected volume or stored scale",
    )
    cube = tuple(int(row["cube_" + k]) for k in "xyz")
    require(
        min(cube) >= 0 and int(row["requests"]) >= int(row["decodes"]) >= 1,
        "Invalid cube or multiplicity",
    )
    require(
        row["state"] in ("frame", "missing_sparse_shard", "sparse_index")
        and len(bytes.fromhex(row["decoded_sha256"])) == 32,
        "Unexpected storage state",
    )
    side = 64 * (2**level)
    actual = tuple(tuple(int(row[k + end]) for k in "xyz") for end in ("0", "1"))
    low = tuple(side * idx for idx in cube)
    high = tuple(min(n, x + side) for n, x in zip(SHAPE[frame], low))
    require(
        actual == (low, high) and all(lo < hi for lo, hi in zip(low, high)),
        "Invalid native XYZ bounds",
    )
    return (frame, level, cube), actual


def _storage_csv(path, expected=TOUCH_SHA):
    raw = Path(path).read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == expected,
        "Wrong published storage trace digest",
    )
    reader = csv.DictReader(io.StringIO(raw.decode("utf8"), newline=""))
    require(reader.fieldnames == TOUCH_COLUMNS, "Wrong touch CSV header")
    grouped = {}
    counts = Counter()
    states = Counter()
    total_requests = Counter()
    total_decodes = Counter()
    seen = set()
    for row in reader:
        key, box = _touch(row)
        require(key not in seen, "Duplicate cube")
        seen.add(key)
        frame, level, _ = key
        counts[frame, level] += 1
        name = f"{frame}_L{level}"
        states[name + "_" + row["state"]] += 1
        total_requests[name] += int(row["requests"])
        total_decodes[name] += int(row["decodes"])
        category = (
            "scrollread_whole_L5" if level == 5 else f"scrollread_local_stored_L{level}"
        )
        grouped.setdefault((category, frame), []).append(box)
    require(counts == TOUCH_COUNTS and len(seen) == 8165, "Incomplete storage coverage")
    return {k: _boxes(v) for k, v in grouped.items()}, {
        "status": "complete",
        "storage_known": True,
        "whole_previews": True,
        "trace_kind": "stored_cube_upper_bound",
        "requested_windows_known": False,
        "sha256": expected,
        "unique_cubes": len(seen),
        "native_storage_cubes": 0,
        "local_storage_levels": [3, 4],
        "whole_storage_levels": [5],
        "counts_by_level": {f"{k}_L{level}": n for (k, level), n in counts.items()},
        "states": dict(states),
        "cube_requests": dict(total_requests),
        "cube_decodes": dict(total_decodes),
        "scope": "All touched storage cubes, including sparse entries. Native XYZ extents are clipped already. No exact logical local windows inferred.",
    }


def _trace_windows(trace, storage_sha=TOUCH_SHA):
    """Record requested level and actual storage level independently."""
    if isinstance(trace, (str, Path)) and Path(trace).suffix.lower() == ".csv":
        return _storage_csv(trace, storage_sha)
    rows = _read_trace(trace)
    if not rows:
        return {}, {"status": "unknown", "storage_known": False}
    grouped = {}
    volume_counts = {}
    complete_storage = True
    attempts = Counter()
    source_windows = Counter()
    fallback = Counter()
    for r in rows:
        require(isinstance(r, dict), "Use named fields for scrollread requests")
        frame = {"old": "A", "new": "C", "a": "A", "c": "C"}.get(
            r.get("frame"), r.get("frame")
        )
        require(
            frame in ("A", "C") and r.get("base", 0) == 0,
            "Expected A or C with base level 0",
        )
        level = r["level"]
        require(isinstance(level, int) and 0 <= level <= 5, "Invalid requested level")
        phase = r.get("phase", "whole" if level == 5 else "local")
        require(
            phase == ("whole" if level == 5 else "local"),
            "Unexpected whole/local phase",
        )
        many = r.get("many")
        stored = r.get("stored_level")
        if many is not None:
            require(many in (1, 2, 4, 8), "Invalid storage factor")
            inferred = level - int(np.log2(many))
            require(stored in (None, inferred), "Conflicting storage metadata")
            stored = inferred
        if stored is None:
            complete_storage = False
        else:
            require(
                isinstance(stored, int) and max(0, level - 3) <= stored <= level,
                "Invalid storage level",
            )
        lo = r.get("lo_zyx", r.get("low"))
        hi = r.get("hi_zyx", r.get("high"))
        box = _window(frame, lo, hi, 2**level)
        if phase == "local":
            attempts[frame, level] += 1
            if frame == "A":
                require(
                    np.all(np.subtract(hi, lo) == 32),
                    "Expected default 32-cube A windows",
                )
                source_windows[level, *lo] += 1
        if stored is not None and stored < level:
            fallback[frame] += 1
        name = f"scrollread_{phase}_L{level}"
        if box is not None:
            grouped.setdefault((name, frame), []).append(box)
            if stored == 0:
                grouped.setdefault(("scrollread_stored_native", frame), []).append(box)
        key = f"{frame}_L{level}_stored_{stored}"
        volume_counts[key] = volume_counts.get(key, 0) + 1
    stages = {
        frame: {
            name
            for name, k in grouped
            if k == frame and name.startswith("scrollread_local_")
        }
        for frame in ("A", "C")
    }
    levels = {level for _, level in attempts}
    paired = all(attempts["A", level] == attempts["C", level] for level in levels)
    two_turns = all(v == 2 for v in source_windows.values())
    local = (
        stages["A"] == stages["C"]
        and bool(stages["A"])
        and levels in ({4}, {3, 4})
        and paired
        and two_turns
    )
    whole = all(("scrollread_whole_L5", key) in grouped for key in ("A", "C"))
    return {k: _boxes(v) for k, v in grouped.items()}, {
        "status": "complete" if local and whole else "incomplete",
        "storage_known": complete_storage,
        "two_turns_per_source_window": two_turns,
        "paired_request_counts": paired,
        "storage_fallback_calls": {f: fallback[f] for f in ("A", "C")}
        if complete_storage
        else None,
        "whole_previews": whole,
        "requests": len(rows),
        "request_counts": volume_counts,
    }


BOX_SHA = "95d88e33cb30a0dfd6a8fd9db151d81cab6501d0f1fd582ae8903747a8b010c3"


def _box_rows(path, touches, boxes_sha=BOX_SHA, storage_sha=TOUCH_SHA):
    """Verify the complete pinned logical ZYX window log against stored cube visits."""
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == boxes_sha, "Unexpected logical trace")
    counts = Counter()
    expanded = Counter()
    attempted = Counter()
    groups = {}
    for seq, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        require(
            set(row)
            == {"source", "level", "volume", "low0", "high0", "low", "high", "seq"}
            and row["seq"] == seq,
            "Unexpected box record",
        )
        frame, volume = SOURCES[row["source"]]
        level = row["level"]
        require(
            volume == row["volume"] and level in (3, 4, 5),
            "Unexpected box frame or scale",
        )
        shape = SHAPE[frame][::-1]
        step = 2**level
        low, high = row["low0"], row["high0"]
        for key in ("low", "high"):
            require(
                len(row[key]) == 3 and all(type(x) is int for x in row[key]),
                "Expected ZYX triples",
            )
            require(
                row[key + "0"]
                == [max(0, min(x * step, n)) for x, n in zip(row[key], shape)],
                "Bad native ZYX extent",
            )
        require(all(a < b for a, b in zip(low, high)), "Empty logical request")
        counts[frame, level] += 1
        if frame == "A" and level < 5:
            require(
                all(b - a == 32 for a, b in zip(row["low"], row["high"])),
                "Bad source window",
            )
            attempted[level, *row["low"]] += 1
        key = "request_whole_L5" if level == 5 else f"request_local_L{level}"
        # Both logged pairs use ZYX. The *0 pair is already clipped to native extent.
        groups.setdefault((key, frame), []).append((low[::-1], high[::-1]))
        edge = 64 * step
        for xyz in product(
            *(
                range(a // edge, (b - 1) // edge + 1)
                for a, b in zip(low[::-1], high[::-1])
            )
        ):
            expanded[frame, level, xyz] += 1
    require(all(v == 2 for v in attempted.values()), "Expected two source passes")
    require(
        counts
        == {(f, l): n for f in ("A", "C") for l, n in ((3, 9030), (4, 4626), (5, 24))},
        "Wrong logical trace census",
    )
    verified = False
    if touches is not None:
        data = Path(touches).read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == storage_sha,
            "Expected matching storage CSV",
        )
        visits = {
            _touch(r)[0]: int(r["requests"])
            for r in csv.DictReader(io.StringIO(data.decode("utf8")))
        }
        require(dict(expanded) == visits, "Logical and storage trace visits disagree")
        verified = True
    return {k: np.unique(_boxes(v), axis=0) for k, v in groups.items()}, {
        "status": "complete",
        "sha256": boxes_sha,
        "requests": sum(counts.values()),
        "by_level": {f"{frame}_L{level}": n for (frame, level), n in counts.items()},
        "cube_visits": sum(expanded.values()),
        "storage_reconciled": verified,
        "scope": "All logged logical boxes, including both passes. Level five is a whole preview. Coarse extents use the logged native bounds.",
    }


def _refit_windows(refit):
    if refit is None:
        return {}
    path = Path(refit)
    if path.is_dir():
        path = path / "footprints.json"
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(
        json.dumps(sorted(rows), separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    require(digest == REFIT_SHA, "Unexpected direct B-to-C access trace")
    groups = {}
    for letter, scale, low, high in rows:
        frame = letter.upper()
        key = (
            "refit_native"
            if scale == 1
            else ("refit_whole" if scale == 32 else f"refit_local_x{scale}")
        )
        box = _window(frame, low, high, scale)
        if box is not None:
            groups.setdefault((key, frame), []).append(box)
    return {k: _boxes(v) for k, v in groups.items()}


class Exposure:
    """Accumulate label-independent mask counts. All returned Booleans mean KEEP."""

    def __init__(
        self, fit, touches=None, root=ROOT, refit=None, boxes=None, *, trace=None,
        storage_sha=TOUCH_SHA, boxes_sha=BOX_SHA,
    ):
        require(touches is None or trace is None, "Use one storage trace argument")
        trace = touches if trace is None else trace
        root = Path(root)
        self.sites = manifest(root, "sites.json")
        self.profile_sites = manifest(root, "surface/sites.json")["rows"]
        train = [s for s in self.sites if s["split"] == "train"] + manifest(
            root, "extra.json"
        )
        self.table = {
            ("remount_native", frame): _cubes([t[key] for t in train if key in t])
            for frame, key in FRAMES.items()
        }
        self.refit = refit is not None
        self.table.update(_refit_windows(refit))
        sr, self.trace = _trace_windows(trace, storage_sha)
        self.table.update(sr)
        self.requests = None
        if boxes is not None:
            windows, self.requests = _box_rows(boxes, trace, boxes_sha, storage_sha)
            self.table.update(windows)
        self.lattice = Lattice(fit)
        self._cohorts = {}

    def validity(self, source_xyz, target_xyz):
        """Native physical masks and separate fitted-lattice diagnostics. No clipping."""
        return self.lattice.diagnose(source_xyz, target_xyz)

    def _capture(self, cohort, ids, shapes, centers):
        """Per-study counters use the union of exposures over the same source-row IDs."""
        ids = np.asarray(ids)
        require(
            ids.ndim == 1
            and ids.dtype.kind in "iu"
            and len(np.unique(ids)) == len(ids),
            "Expected distinct integer row IDs",
        )
        n = len(ids)
        groups = {}
        if self.lattice.tree is not None:
            for k, tree in (("A", self.lattice.tree), ("C", self.lattice.desired)):
                d = tree.query(np.asarray(centers[k])[:, ::-1], p=np.inf, workers=1)[0]
                groups["accepted_knot_proxy_within64_" + k] = d <= 64
        for (level, frame), windows in self.table.items():
            require(len(shapes[frame]) == n, "Mismatched frame rows")
            groups[level + "_" + frame] = np.array(
                [_hits(s, windows) for s in shapes[frame]], bool
            )

        def union(*names):
            return np.logical_or.reduce(
                [np.zeros(n, bool)]
                + [v for k, v in groups.items() if k.rsplit("_", 1)[0] in names]
            )

        native = union("remount_native", "refit_native")
        local_refit = union("refit_local_x2", "refit_local_x8")
        proposed = union(
            *{k for k, _ in self.table if k.startswith("scrollread_local_")}
        )
        preview = union("refit_whole", "scrollread_whole_L5")
        keep = {}
        if self.refit:
            keep["disjoint_known_native"] = ~native
            if self.trace["status"] == "complete":
                if self.trace["storage_known"]:
                    keep["disjoint_native"] = ~(
                        native | union("scrollread_stored_native")
                    )
                keep["disjoint_local"] = ~(native | local_refit | proposed)
        if self.refit and getattr(self, "requests", None) is not None:
            requested = union("request_local_L3", "request_local_L4")
            keep["disjoint_requested_native"] = ~native
            keep["disjoint_requested_local"] = ~(native | local_refit | requested)
            if "disjoint_local" in keep:
                require(
                    not np.any(
                        keep["disjoint_local"] & ~keep["disjoint_requested_local"]
                    ),
                    "A logical hit is outside its storage cover",
                )
            groups["request_local_union"] = requested
        arrays = {
            **groups,
            "any_documented_whole_preview": preview,
            "known_native_union": native,
            **{"keep_" + k: v for k, v in keep.items()},
        }
        store = self._cohorts.setdefault(cohort, {})
        for i, row in enumerate(ids):
            item = {k: bool(v[i]) for k, v in arrays.items()}
            number = int(row)
            if number in store:
                require(
                    store[number] == item, "Reused cohort row with different exposure"
                )
            store[number] = item
        return keep

    def probes(self):
        """All attempts ordered by evaluation then reserve and increasing global site_index."""
        ids = [
            i
            for split in ("eval", "reserve")
            for i, s in enumerate(self.sites)
            if s["split"] == split
        ]
        require(len(ids) == 528, "Unexpected FFT population")
        shapes = {
            f: _cubes([self.sites[i][key] for i in ids]) for f, key in FRAMES.items()
        }
        centers = {k: q[:, 0] + 31.5 for k, q in shapes.items()}
        results = []
        for split, sl in (("eval", slice(0, 336)), ("reserve", slice(336, None))):
            require(
                all(self.sites[i]["split"] == split for i in ids[sl]),
                "Split identity mismatch",
            )
            results.append(
                self._capture(
                    split,
                    ids[sl],
                    {f: v[sl] for f, v in shapes.items()},
                    {f: v[sl] for f, v in centers.items()},
                )
            )
        return {k: np.concatenate([d[k] for d in results]) for k in results[0]}

    def normals(self):
        """One full assigned block per frame, including the B center as location proxy."""
        ids = [s["id"] for s in self.profile_sites]
        require(ids == list(range(527)), "Unexpected normal ordering")
        shapes = {
            frame: _cubes(np.array([s[k] for s in self.profile_sites]) // 64)
            for frame, k in (("A", "source"), ("B", "sharp"), ("C", "origin"))
        }
        centers = {
            f: np.array([s[k] for s in self.profile_sites])
            for f, k in (("A", "source"), ("C", "origin"))
        }
        return self._capture("normals", ids, shapes, centers)

    def texture(self, rows, queries):
        """Shared screen on all 2,601 points, including every C prediction."""
        n = len(rows)

        def points(k):
            a = np.asarray(queries[k])
            require(
                a.ndim >= 2 and a.shape[-1] == 3 and a.size == n * 2601 * 3,
                f"Expected one native 9 x 17 x 17 patch per row for {k}",
            )
            return a.reshape(n, 2601, 3)

        a, b = points("A"), points("B")
        c = [points(k) for k in TARGETS]
        shapes = {
            "A": [_corners(row) for row in a],
            "B": [_corners(row) for row in b],
            "C": [
                _corners(np.concatenate([q[i] for q in c], axis=0)) for i in range(n)
            ],
        }
        centers = {"A": a[:, 1300], "C": c[TARGETS.index("scrollread")][:, 1300]}
        return self._capture("texture", rows, shapes, centers)

    def summary(self):
        cohorts = {}
        for name, values in self._cohorts.items():
            totals = {"rows": len(values)}
            for row in values.values():
                for key, v in row.items():
                    totals[key] = totals.get(key, 0) + int(v)
            cohorts[name] = totals
        return {
            "scrollread": self.trace,
            "logical_trace": self.requests,
            "lattice": self.lattice.info,
            "direct_refit_trace": self.refit,
            "window_counts": {f"{k}_{f}": len(v) for (k, f), v in self.table.items()},
            "cohorts": cohorts,
            "scope": "Sensitivity to recorded input windows only. Published priors without access traces remain unknown. Global previews are separate.",
        }
