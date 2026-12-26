"""Score native reference matches and fixed-grid CT correlation on identical support."""

from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from scipy.ndimage import map_coordinates
import requests

from .prior import apply_map, get_prior, PRIOR
from .model import load_model
from .cohort import ctr
from scroll1447.volumes import Volume

HAR = "https://raw.githubusercontent.com/AndreasHad04/vctomo-align/a257f104a8124a20679e09ee5203cf07704103d5/"
CAR = "https://raw.githubusercontent.com/vidigoat/carryover/51ed521c466ce2a9386875439148a03a86cfe690/carryover/"
PAIR = "PHerc1447_20261223155235-to-20250521151220"
EXTERNAL = {
    "ck.json": (PRIOR["ck"], "6f2be695c0bb6040f78a21cc8375caaf8f03fde798e24f059a5f96cf36b5b3b1"),
    "relink.json": (
        PRIOR["relink"],
        "61508ec3c0fcfc0e8135ed880f6bfd79240de1cce47598251270d8fe87f8c7e4",
    ),
    "relsharp.json": (
        PRIOR["relsharp"],
        "0c1e5cfb413e819a5002851e073715855adb2bbb974a5bf007be1e885d78f893",
    ),
    "harmalign.py": (
        HAR + "align.py",
        "48972b17aeedac803744a433245c0e727c7f237ed5904912e283b671e79dd81a",
    ),
    "harm1447.json": (
        HAR + "transforms/PHerc1447/20261223155235-to-20250521151220/transform.json",
        "b95155b115e8734f158dc632a8ae637c946c3c74211edc85487aeed587b72e38",
    ),
    "carrybase/link.py": (
        CAR + "link.py",
        "6e607c24d9b0fe58d03a61aef42db49f8081df193398ac5af08076ee1766803c",
    ),
    "carrybase/helix.py": (
        CAR + "helix.py",
        "3736e87e0300a0a7d93698af1a99c2456cf1ac2fb44a22aaaa277b0aba21aafa",
    ),
    f"carrybase/{PAIR}.json": (
        CAR + f"links/{PAIR}.json",
        "f7e0b02f2b60be71c17385b9127c0a7411a5354f555be2c849fad88079c993d2",
    ),
    f"carrybase/{PAIR}.info.json": (
        CAR + f"links/{PAIR}.info.json",
        "ae188028227930d4d0379fb35caa63ac19275155e888dd9f762d51c6e776d743",
    ),
}


def check_artifacts(folder, fetch=False):
    """Pin comparison code and data. Never download in an ordinary scoring call."""
    folder = Path(folder)
    for k, (url, sha) in EXTERNAL.items():
        dest = folder / k
        if not dest.exists() and fetch:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != sha:
                raise RuntimeError(f"Checksum mismatch for {url}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(response.content)
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            raise ValueError(
                f"Missing or changed reference file: {dest}. See the comparison protocol."
            )


def import_pinned(name, path):
    """Import only verified external comparator modules for the optional benchmark."""
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() not in {
        v[1] for k, v in EXTERNAL.items() if k.endswith(".py")
    }:
        raise ValueError("Unrecognized comparison implementation")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(b, str(path), "exec"), mod.__dict__)
    return mod


class Comparisons:
    def __init__(self, cache):
        cache = Path(cache)
        check_artifacts(cache)
        self.ck = get_prior("ck", cache)
        self.rl = get_prior("relink", cache)
        self.sa = get_prior("relsharp", cache)
        h = import_pinned("_p1447_harmos", cache / "harmalign.py")
        self.harmos = h.Transform(cache / "harm1447.json")
        module = ModuleType("_p1447_carryover")
        module.__path__ = []
        sys.modules[module.__name__] = module
        module.helix = import_pinned("_p1447_carryover.helix", cache / "carrybase/helix.py")
        link = import_pinned("_p1447_carryover.link", cache / "carrybase/link.py")
        self.carry = link.Link.read(str(cache / "carrybase" / (PAIR + ".json")))

    def predict(self, x, source):
        key = "PHerc1447" if source == "old" else "PHerc1447-sharp"
        result = {"scrollphase": load_model(key).old_to_new(x)}
        if source == "old":
            legacy = {"": x}
        elif source == "sharp":
            legacy = {
                "harmos_": self.harmos(x, back=True),
                "carryover_": self.carry(x),
                "affine_": apply_map(self.sa, x),
            }
        else:
            raise ValueError("Use old or sharp")
        for prefix, coords in legacy.items():
            result[prefix + "ck"] = apply_map(self.ck, coords)
            result[prefix + "relink"] = apply_map(self.rl, coords, True)
            # Additional baseline suggested during development review. Preserve
            # the six-composition and two-map results as originally specified.
            result[prefix + "average"] = 0.5 * (result[prefix + "ck"] + result[prefix + "relink"])
        return result


def records(file):
    return [json.loads(line) for line in Path(file).read_text().splitlines()]


def save(rows, name):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(name, "w", encoding="utf-8", newline="") as f:
        csv_out = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        csv_out.writeheader()
        csv_out.writerows(rows)


def score_matches(comp, reference):
    output = []
    for source in ("old", "sharp"):
        subset = [r for r in reference if r["source"] == source]
        refs = [r for r in subset if r["status"] == "ok"]
        if not refs:
            raise ValueError(
                f"No accepted FFT references in {source}. Check the cache and failure log."
            )
        X = np.array([r["source_xyz"] for r in refs])
        Y = np.array([r["target_xyz"] for r in refs])
        pred = comp.predict(X, source)
        errors = {k: np.linalg.norm(pos - Y, axis=1) for k, pos in pred.items()}
        errors["best_prior"] = np.min(
            [e for k, e in errors.items() if k != "scrollphase" and not k.endswith("average")],
            axis=0,
        )
        errors["best_with_average"] = np.min(
            [e for k, e in errors.items() if k != "scrollphase"], axis=0
        )
        print(
            source,
            len(refs),
            "/",
            len(subset),
            "matched",
            dict(Counter(r["status"] for r in subset)),
        )
        for k, err in errors.items():
            print(
                k,
                np.round(np.percentile(err, [50, 90, 100]), 4),
                int(np.sum(err > 1)),
                int(np.sum(err > 2)),
                int(np.sum(err > errors["scrollphase"])),
            )
        j = 0
        for r in subset:
            row = {k: r[k] for k in ["site_index", "band", "source", "split", "status"]}
            if r["status"] == "ok":
                row.update({key: float(e[j]) for key, e in errors.items()})
                j += 1
            output.append(row)
    return output


def grid_for_site(row, source, old, comp):
    """Regular grid in the overlap predicted by the original published maps."""
    a = ctr(row[source])
    c = ctr(row["dec"])
    g = apply_map(comp.sa, a[None, :])[0] if source == "sharp" else a
    m = np.asarray(comp.ck["transformation_matrix"])[:, :3]
    if source == "sharp":
        m = m @ np.asarray(comp.sa["transformation_matrix"])[:, :3]
    y = 0.5 * (apply_map(comp.ck, g[None, :])[0] + apply_map(comp.rl, g[None, :], True)[0])
    mid = np.rint(a + np.linalg.solve(m, c - y) * 0.5)
    axis = np.arange(-12, 13, 3)
    p = mid + np.array(np.meshgrid(axis, axis, axis, indexing="ij")).reshape(3, -1).T
    q = p - np.array(row[source]) * 64
    inside = np.all((q >= 0) & (q <= 63), axis=1)
    p = p[inside]
    values = old[tuple(q[inside, ::-1].astype(int).T)]
    return p[values > 0], values[values > 0].astype("f8")


def score_grid(comp, cache, sites, split):
    arrays = {name: Volume(name, 0, cache) for name in ("old", "sharp", "dec")}
    items = [(i, row) for i, row in enumerate(sites) if row["split"] == split]
    scores = []
    for source in ("old", "sharp"):
        for j in range(0, len(items), 10):
            bins = []
            for i, row in items[j : j + 10]:
                a = arrays[source].read_block(row[source][::-1])
                c = arrays["dec"].read_block(row["dec"][::-1])
                p, v = grid_for_site(row, source, a, comp)
                bins.append((i, row, c, p, v))
            points = np.concatenate([b[3] for b in bins])
            all_pred = comp.predict(points, source) if len(points) else {}
            start = 0
            for i, row, c, p, v in bins:
                record = dict(
                    site_index=i,
                    band=row["band"],
                    source=source,
                    split=split,
                    n_source=len(v),
                    n_shared=0,
                    status="too_few",
                )
                scores.append(record)
                if not len(v):
                    continue
                mapped = {
                    k: q[start : start + len(v)] - np.array(row["dec"]) * 64
                    for k, q in all_pred.items()
                }
                start += len(v)
                good = np.logical_and.reduce(
                    [np.all((q >= 0) & (q <= 63), axis=1) for q in mapped.values()]
                )
                record["n_shared"] = int(good.sum())
                if good.sum() < 100:
                    continue
                ref = v[good]
                # Keep zeros inside the destination. Dropping them per method
                # would let a bad map hide its misses at the edge of a mask.
                signals = {
                    k: map_coordinates(c.astype("f4"), q[good, ::-1].T, order=1, prefilter=False)
                    for k, q in mapped.items()
                }
                if ref.std() < 2 or any(a.std() < 2 for a in signals.values()):
                    record["status"] = "low_contrast"
                    continue
                cc = {k: float(np.corrcoef(ref, a)[0, 1]) for k, a in signals.items()}
                record["status"] = "ok"
                record.update(cc)
                record["best_prior"] = max(
                    v for k, v in cc.items() if k != "scrollphase" and not k.endswith("average")
                )
                record["best_with_average"] = max(v for k, v in cc.items() if k != "scrollphase")
        usable = [s for s in scores if s["source"] == source and s["status"] == "ok"]
        if usable:
            print(
                "grid",
                source,
                len(usable),
                "/",
                len(items),
                "median correlations",
                {
                    k: round(float(np.median([v[k] for v in usable])), 5)
                    for k in list(usable[0])[7:]
                },
                flush=True,
            )
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--sites", type=Path, default=Path("sites.json"))
    ap.add_argument(
        "--fetch-references", action="store_true", help="Fetch and check code/data only, then exit"
    )
    ap.add_argument("--split", choices=["dev", "eval", "reserve"], default="eval")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.fetch_references:
        check_artifacts(args.cache, fetch=True)
        print(
            "References checked. Inspect the external modules before running the optional comparison."
        )
        raise SystemExit
    comp = Comparisons(args.cache)
    sites = json.loads(args.sites.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reference:
        data = records(args.reference)
        expected = {
            (i, src)
            for i, r in enumerate(sites)
            if r["split"] == args.split
            for src in ("old", "sharp")
        }
        if len(data) != len(expected) or {(r["site_index"], r["source"]) for r in data} != expected:
            raise ValueError("Each selected site must have both source records")
        for r in data:
            entry = sites[r["site_index"]]
            if (
                r["band"] != entry["band"]
                or r["split"] != args.split
                or r["source_block_xyz"] != entry[r["source"]]
                or r["target"] != "dec"
                or r["target_block_xyz"] != entry["dec"]
            ):
                raise ValueError("Reference record disagrees with frozen cohort")
        save(score_matches(comp, data), args.out / f"{args.split}_errors.csv")
    if args.grid:
        save(score_grid(comp, args.cache, sites, args.split), args.out / f"{args.split}_grid.csv")
