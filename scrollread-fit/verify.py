"""Offline cross-check of pinned fit access journals. No fitting, imagery or scores."""

import argparse
import csv
import hashlib
import io as textio
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise, product
from pathlib import Path

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
HERE = Path(__file__).resolve().parent
SITE = "PHerc1447"
CATALOG = "a958a877716ad7a523a7ad7f0e31d262f553c5f4c9eb324dc32439e5f6dc28ec"
SOURCE = "f167a1db886796084370361e2ea4011c3ff731ba"
ZERO = hashlib.sha256(bytes(64**3)).hexdigest()
MAX = 2**64 - 1


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def triple(value):
    require(
        isinstance(value, list) and len(value) == 3 and all(type(n) is int and abs(n) < 2**31 for n in value),
        "Bad triple",
    )
    return tuple(value)


def ledger(path):
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            require(
                line.endswith(b"\n") and type(r["seq"]) is int and r["seq"] == n,
                f"Bad sequence {path.name} {n}",
            )
            yield r


def geometry(info, catalog):
    levels = {}
    require(info["site"] == catalog["site"], "Inventory site")
    for path, row in info["levels"].items():
        source, level = row["source"], row["level"]
        require(
            source in ("main", "second") and type(level) is int and 3 <= level <= 5,
            "Level",
        )
        index = (source, level)
        root, base, _ = info["targets"][int(source == "second")]
        prefix = row["prefix"]
        require(
            index not in levels
            and path.endswith("/" + prefix)
            and path == root.rstrip("/") + "/" + str(level) + "/"
            and base == 0
            and row["base"] == base
            and row["relative"] == level - base in (3, 4, 5),
            "Unexpected level",
        )
        require(
            prefix.startswith(info["site"] + "/volumes/" + row["volume"] + "-"),
            "Volume identity",
        )
        listing = catalog["levels"][BASE + prefix]
        require(listing["complete"] is True, "Incomplete listing")
        objects = listing["objects"]
        meta = json.loads(objects["zarr.json"]["metadata"])
        shape = triple(meta["shape"])
        native = triple(row["shape0"])
        scale = 2**level
        require(
            all(n > 0 and (n + scale - 1) // scale == s for n, s in zip(native, shape)),
            "Inconsistent native extent",
        )
        dims = triple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        require(len(set(dims)) == 1 and dims[0] in (64, 128, 256, 512, 1024), "Shard shape")
        cfg = meta["codecs"][0]["configuration"]
        require(
            cfg["chunk_shape"] == [64] * 3
            and cfg["index_location"] == "end"
            and meta["fill_value"] == 0
            and meta["data_type"] == "uint8",
            "Unexpected encoding",
        )
        levels[index] = (row, shape, native, scale, dims[0] // 64, objects)
    require(len(levels) == 6 and len(catalog["levels"]) == 6, "Expected six levels")
    for source in ("main", "second"):
        require(
            len({levels[source, k][2] for k in (3, 4, 5)}) == 1,
            "Inconsistent native shapes",
        )
    return levels


def verify(info, catalog, boxes, cubes, io):
    levels = geometry(info, catalog)
    expected = Counter()
    requested = Counter()
    fetched = Counter()
    fingerprints = {}
    required = Counter()
    io_count = Counter()
    intervals = defaultdict(list)
    status = Counter()
    nboxes = Counter()
    shape_slices = Counter()

    def bounds(r, lo, hi):
        key = r["source"], r["level"]
        row, shape, native, scale, _, _ = levels[key]
        require(row["volume"] == r["volume"], "Source identity")
        for field, p in (("low0", lo), ("high0", hi)):
            wanted = tuple(max(0, min(n, i * scale)) for i, n in zip(p, native))
            require(triple(r[field]) == wanted, "Native interval mismatch")
        return key, shape

    for r in boxes:
        lo, hi = triple(r["low"]), triple(r["high"])
        key, shape = bounds(r, lo, hi)
        require(all(a < b for a, b in zip(lo, hi)), "Degenerate box")
        nboxes[key] += 1
        axes = [range(max(0, a) // 64, (min(n, b) + 63) // 64) for a, b, n in zip(lo, hi, shape)]
        if any(a >= n or b <= 0 for a, b, n in zip(lo, hi, shape)):
            continue
        require(len(axes[0]) * len(axes[1]) * len(axes[2]) <= 1_000_000, "Oversized box")
        expected.update((key, c) for c in product(*axes))
        if levels[key][0]["relative"] == 5:
            shape_slices[(key, lo, hi)] += 1
    require(set(nboxes) == set(levels), "Missing requested level")
    coarse = Counter()
    for k, (r, shape, *_) in levels.items():
        if r["relative"] != 5:
            continue
        z, y, x = shape
        for start in range(0, z, 32):
            coarse[(k, (start, 0, 0), (min(z, start + 32), y, x))] += 1
    require(coarse == shape_slices, "Unexpected coarse whole-volume boxes")
    for r in cubes:
        cube = triple(r["cube"])
        key, shape = bounds(r, tuple(64 * k for k in cube), tuple(64 * (k + 1) for k in cube))
        token = key, cube
        require(
            token in expected and all(0 <= 64 * k < n for k, n in zip(cube, shape)),
            "Unexpected cube",
        )
        if r["kind"] == "request":
            requested[token] += 1
            continue
        require(r["kind"] == "fetch" and fetched[token] < requested[token], "Unpaired fetch")
        fetched[token] += 1
        level, _, _, _, width, objects = levels[key]
        shard = tuple(k // width for k in cube)
        require(triple(r["shard"]) == shard, "Wrong shard")
        rel = "c/" + "/".join(map(str, shard))
        url = level["prefix"] + rel
        absent = rel not in objects
        footer = 16 * width**3 + 4
        required[(url, None, footer, absent)] = 1
        kind, pair, digest = r["status"], r["frame"], r["sha256"]
        require(re.fullmatch("[0-9a-f]{64}", digest), "Decoded SHA")
        require(
            fingerprints.setdefault(token, (kind, pair, digest)) == (kind, pair, digest),
            "Nonidentical repeat",
        )
        if absent:
            require(
                kind == "missing_sparse_shard" and pair is None and digest == ZERO,
                "Unverified omitted shard",
            )
        else:
            limit = objects[rel]["size"] - footer
            require(limit >= 0, "Short shard")
            if kind == "sparse_index":
                require(
                    pair == [MAX, MAX] and digest == ZERO,
                    "Invalid sparse sentinel or data",
                )
            else:
                require(
                    kind == "frame"
                    and isinstance(pair, list)
                    and len(pair) == 2
                    and all(type(q) is int for q in pair),
                    "Bad frame",
                )
                a, n = pair
                require(0 <= a < a + n <= limit, "Frame outside payload")
                required[(url, a, n, False)] += 1
                if fetched[token] == 1:
                    intervals[url].append((a, a + n))
        status[kind] += 1
    require(expected == requested, "Box-to-request multiplicity mismatch")
    require(requested.keys() == fetched.keys(), "Incomplete decode coverage")
    for ranges in intervals.values():
        ranges.sort()
        require(
            all(x[1] <= y[0] for x, y in pairwise(ranges)),
            "Overlapping frame intervals",
        )
    for r in io:
        offset, length = r["span"]
        require(
            (offset is None or type(offset) is int)
            and type(length) is int
            and length > 0
            and type(r["absent"]) is bool
            and type(r["bytes"]) is int
            and r["bytes"] == (0 if r["absent"] else length),
            "Partial or malformed read",
        )
        io_count[(r["key"], offset, length, r["absent"])] += 1
    require(required == io_count, "IO/read multiplicity mismatch")
    unique_status = Counter(v[0] for v in fingerprints.values())
    stream = textio.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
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
        )
    )
    for token in sorted(fingerprints):
        key, cube = token
        row, _, native, scale, _, _ = levels[key]
        kind, _, digest = fingerprints[token]
        low = [64 * scale * n for n in cube]
        high = [min(n, i + 64 * scale) for i, n in zip(low, native)]
        writer.writerow(
            (
                SITE,
                key[0],
                row["volume"],
                row["base"],
                key[1],
                *cube[::-1],
                *low[::-1],
                *high[::-1],
                kind,
                digest,
                requested[token],
                fetched[token],
            )
        )
    return stream.getvalue().encode("utf8"), {
        "boxes": nboxes.total(),
        "requests": requested.total(),
        "decodes": fetched.total(),
        "unique": len(fetched),
        "repeat_requests": requested.total() - len(fetched),
        "repeat_decodes": fetched.total() - len(fetched),
        "status": dict(status),
        "unique_status": dict(unique_status),
        "maximum_requests_per_cube": max(requested.values()),
        "maximum_decodes_per_cube": max(fetched.values()),
        "distinct_frame_bytes": sum(b - a for spans in intervals.values() for a, b in spans),
        "frame_reads": sum(n for (_, a, _, _), n in io_count.items() if a is not None),
        "missing_suffixes": sum(n for (_, a, _, absent), n in io_count.items() if absent),
        "listed_suffixes": sum(n for (_, a, _, absent), n in io_count.items() if a is None and not absent),
        "per_level": [
            {
                "source": k[0],
                "level": k[1],
                "boxes": nboxes[k],
                "unique": sum(tag == k for tag, c in fetched),
                "requests": sum(n for (tag, c), n in requested.items() if tag == k),
                "decodes": sum(n for (tag, c), n in fetched.items() if tag == k),
            }
            for k in sorted(levels)
        ],
        "logical_io": io_count.total(),
        "suffix_reads": sum(n for (_, a, _, _), n in io_count.items() if a is None),
        "local_bytes": sum(n * length for (_, _, length, missing), n in io_count.items() if not missing),
    }


def source_checks(info, lock, source_root, driver):
    require(info["source"] == lock["source"] == SOURCE, "Unexpected ScrollRead revision")
    require(
        info["plan_sha256"] == lock["settings"] and re.fullmatch("[0-9a-f]{64}", lock["settings"]),
        "Settings digest differs",
    )
    require(info["catalog"] == CATALOG, "Wrong inventory binding")
    if driver.is_file():
        require(sha(driver) == info["driver_sha256"], "Driver digest differs")
    checked = 0
    absent = []
    for name, digest in info["source_files"].items():
        require(
            name
            and not Path(name).is_absolute()
            and ".." not in name.split("/")
            and "\\" not in name
            and ":" not in name
            and re.fullmatch("[0-9a-f]{64}", digest),
            "Invalid source binding",
        )
        if source_root is None or not (source_root / name).is_file():
            absent.append(name)
            continue
        require(sha(source_root / name) == digest, "Source changed: " + name)
        checked += 1
    settings = source_root / "preflight.json" if source_root else None
    if settings is not None and settings.is_file():
        require(sha(settings) == lock["settings"], "Packaged preflight differs")
    return {
        "driver_checked": driver.is_file(),
        "preflight_checked": bool(settings and settings.is_file()),
        "checked_source_files": checked,
        "unavailable_source_files": len(absent),
    }


def run(work, lock_sha256=None, *, source_root=HERE, driver=None):
    folder = work / "fit" / SITE
    lockfile = folder / "lock.json"
    seal = sha(lockfile)
    require(lock_sha256 is None or seal == lock_sha256.lower(), "Wrong lock digest")
    lock = json.loads(lockfile.read_bytes())
    require(lock["site"] == SITE and lock.get("completed"), "Fit is not sealed")
    names = (
        "input.json",
        "receipt.json",
        "second.npz",
        "boxes.jsonl",
        "cubes.jsonl",
        "io.jsonl",
        "stages.jsonl",
    )
    for name in names:
        require(sha(folder / name) == lock["files"][name], "Seal mismatch: " + name)
    path = work / "inventory" / SITE / "catalog.json"
    require(sha(path) == CATALOG, "Catalog changed")
    info = json.loads((folder / "input.json").read_bytes())
    receipt = json.loads((folder / "receipt.json").read_bytes())
    require(
        info["site"] == receipt["site"] == SITE and receipt["sha256"] == lock["files"]["second.npz"],
        "Wrong site or model digest",
    )
    checks = source_checks(info, lock, source_root, driver or source_root / "fit.py")
    raw, result = verify(
        info,
        json.loads(path.read_bytes()),
        *(ledger(folder / name) for name in names[3:6]),
    )
    with (folder / "stages.jsonl").open("rb") as f:
        stages = sum(1 for line in f if line.endswith(b"\n"))
    counts = {
        "boxes": result["boxes"],
        "cubes": result["requests"] + result["decodes"],
        "io": result["logical_io"],
        "stages": stages,
        **result["status"],
    }
    require(
        receipt["unique_cubes"] == result["unique"] and Counter(counts) == Counter(receipt["counts"]),
        "Receipt counts disagree",
    )
    require(
        sha(lockfile) == seal
        and sha(path) == CATALOG
        and all(sha(folder / name) == lock["files"][name] for name in names if name != "second.npz"),
        "Logs changed during audit",
    )
    return raw, {
        "site": SITE,
        "source": SOURCE,
        "lock_sha256": seal,
        "catalog_sha256": CATALOG,
        "settings_sha256": lock["settings"],
        "second_sha256": receipt["sha256"],
        "touches_sha256": hashlib.sha256(raw).hexdigest(),
        **checks,
        **result,
    }


def write(work, raw, report):
    table, summary = work / (SITE + "-touches.csv"), work / (SITE + "-verified.json")
    if table.exists() or summary.exists():
        raise FileExistsError("Choose a work folder without prior verification outputs")
    with table.open("xb") as out:
        out.write(raw)
    with summary.open("x", encoding="utf8", newline="\n") as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--lock-sha256")
    args = cli.parse_args()
    data, audit = run(args.work, args.lock_sha256)
    write(args.work, data, audit)
    print(json.dumps(audit, sort_keys=True))
