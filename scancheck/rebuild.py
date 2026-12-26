"""Bind the offline benchmark to a new execution of the published fit recipe.

Study identity is immutable. A new receipt has a fresh timestamp, and the
worker pool can reorder reads or change the number of cache hits. Verify all
events against the fit ledger before comparing the scientific inputs.
"""
import csv
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CUBES = "4cc6887f1701a189c9f4aa58cb9a2089f200c9bc43d81e7288866f0d1003dec0"
WINDOWS = "974554432756640a3900ed6a2a6f17bc2ad8569880f01d42d8b7a3c3dc8df9f2"
PARAMETERS = "9564af213d0276b3f28e065a0d857bf435bc991e0e5817ec290940b60c785e2c"
PREFLIGHT = "ca02b7bcb3ce369fc6fe0d3f9fe264e0c59738e3fb307475b42eda0b8ef7c4c9"


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def multiset(rows):
    report = hashlib.sha256()
    for row in sorted(rows):
        report.update(row + b"\n")
    return report.hexdigest()


def windows(blob):
    requests = []
    for i, line in enumerate(blob.splitlines(), 1):
        row = json.loads(line)
        if row.pop("seq", None) != i:
            raise ValueError("Unexpected request ordering")
        requests.append(packed(row))
    return multiset(requests)


def cubes(blob):
    rows = csv.reader(io.StringIO(blob.decode("utf8"), newline=""))
    header = next(rows)
    if header[-2:] != ["requests", "decodes"]:
        raise ValueError("Unexpected storage table")
    records = []
    for row in rows:
        if len(row) != len(header) or not 1 <= int(row[-1]) <= int(row[-2]):
            raise ValueError("Invalid number of reads or decodes")
        records.append(packed(row[:-1]))
    return multiset(records)


def parameters(path):
    result = hashlib.sha256()
    with np.load(path, allow_pickle=False) as table:
        for name in sorted(table.files):
            x = table[name]
            result.update(packed([name, x.dtype.str, x.shape]) + b"\n")
            result.update(x.tobytes(order="C"))
    return result.hexdigest()


def check_settings(info, plan):
    for key, want in (
        ("options", plan["options"]),
        ("source_files", plan["files"]),
        ("source", plan["source"]),
        ("site", plan["site"]),
        ("driver_sha256", plan["files"]["fit.py"]),
        ("index_audit_sha256", plan["files"]["fetch.py"]),
        ("catalog", plan["catalogs"][plan["site"]]),
    ):
        if packed(info.get(key)) != packed(want):
            raise ValueError("Wrong producer setting: " + key)


def audit(work, seal):
    if not seal or not re.fullmatch(r"[0-9a-fA-F]{64}", seal):
        raise ValueError("Supply the SHA-256 printed by the completed fit")
    script = HERE.parent / "scrollread-fit" / "verify.py"
    raw_plan = script.with_name("preflight.json").read_bytes()
    if hashlib.sha256(raw_plan).hexdigest() != PREFLIGHT:
        raise ValueError("Unexpected producer preflight")
    plan = json.loads(raw_plan)
    if hashlib.sha256(script.read_bytes()).hexdigest() != plan["files"]["verify.py"]:
        raise ValueError("Unexpected fit verification source")
    work = Path(work).resolve(strict=True)
    directory = work / "fit" / "PHerc1447"
    check_settings(json.loads((directory / "input.json").read_bytes()), plan)
    spec = importlib.util.spec_from_file_location("_verify_1447_fit", script)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    trace, report = verifier.run(work, seal)
    if not report["driver_checked"] or not report["preflight_checked"]:
        raise ValueError("The fit does not match the installed driver and settings")
    fit = directory / "second.npz"
    storage = work / "PHerc1447-touches.csv"
    boxes = directory / "boxes.jsonl"
    if storage.read_bytes() != trace or cubes(trace) != CUBES:
        raise ValueError("Rebuilt storage requests differ from the study")
    if windows(boxes.read_bytes()) != WINDOWS:
        raise ValueError("Rebuilt logical request windows differ from the study")
    if parameters(fit) != PARAMETERS:
        raise ValueError("Different numeric fit. Do not describe this run as an exact reproduction.")
    manifest = json.loads((directory / "lock.json").read_bytes())
    identity = {
        "sha256": report["second_sha256"],
        "storage_sha256": report["touches_sha256"],
        "boxes_sha256": manifest["files"]["boxes.jsonl"],
        "lock_sha256": seal.lower(),
    }
    if verifier.sha(directory / "lock.json") != identity["lock_sha256"]:
        raise ValueError("Manifest changed during verification")
    return fit, storage, boxes, identity


def configure(args, parser):
    if not args.rebuild_work:
        if args.lock_sha256:
            parser.error("--lock-sha256 requires --rebuild-work")
        return
    if args.controls_only or any((args.fit, args.touches, args.boxes, args.lock)):
        parser.error("Use the rebuilt workspace alone, without historical files or --controls-only")
    if not args.source or not args.lock_sha256:
        parser.error("A rebuilt fit also requires --source and --lock-sha256")
    args.fit, args.touches, args.boxes, ident = audit(args.rebuild_work, args.lock_sha256)
    args.sha256 = ident["sha256"]
    args.rebuilt_identity = ident
