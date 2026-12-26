"""Exercise the unmodified scroll-relink consumer on its published B and C traces."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import tifffile
from scroll_relink import segments, check, bend, transform_file, catalog, register, volumes
from scrollphase.model import Transfer
from scroll1447.volumes import Volume
from relink import for_carry, carry_metadata, B, C, MODEL_HASH


REV = "8f84ca91150cd7cf9eed69a6edddf4a14f742add"
ZIP_SHA = {B: "c282c4cf58a33abe1325ce39fb423d5cd392e74603068db96ad95bf26b744da3",
           C: "4f825d8844be525b64c38007a868f46b194654459868462f69cd1a3aa9c98f54"}
API_SHA = {
    "segments.py": "52a268692cd293629968fbc277fa0f06c40b83b3d9d269918427b7dfb9ddf9b9",
    "check.py": "b29d1f2592fb1aa4b708d5dd9235f3d27268ff63a114a1c112db98ae1cd3f410",
    "bend.py": "11763095868eb2e97d0c61b6f219400c8d55abb4ffcc037777cc501ead039f12",
    "transform_file.py": "f38e50d3405e5dcb0ebda871dbad06d01f91bd05f9bda94bafbb0aad8f648e65",
    "catalog.py": "b52e8a798f633d60aad4bc5cefe43a4aa7cf38cd2ec0204ece804bb40ee1f785",
    "register.py": "17bc745f5aa17160920da0032a12c484a2becb1b87767d0ef825e2c12a4cddc5",
    "volumes.py": "4636e5d3d2d4f7f12367cff96c925423e09f65242e0037fe0ff97b6cdd49a54b",
}
TRACES = ("20250702235910", "20250703025628", "20250703034159",
          "20260928183143", "20260928183144", "20260928183145")
SUFFIX = {B: "8.64um", C: "8.139um"}


def require(ok, text):
    if not ok:
        raise ValueError(text)


def measure(delta):
    err = np.linalg.norm(delta, axis=-1)
    return dict(median=float(np.median(err)), p90=float(np.quantile(err, .9)), maximum=float(err.max()))


def archive(root, volume_id, fetch):
    name = f"PHerc1447-on-{volume_id}-part1.zip"
    path = root / name
    if not path.is_file() and fetch:
        url = f"https://raw.githubusercontent.com/milosontheGIT/scroll-relink/{REV}/segments/{name}"
        with urlopen(url, timeout=60) as stream:
            raw = stream.read(6_000_001)
        require(sha256(raw).hexdigest() == ZIP_SHA[volume_id], "Unexpected trace archive")
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(raw)
    require(sha256(path.read_bytes()).hexdigest() == ZIP_SHA[volume_id], "Wrong trace archive")
    return ZipFile(path)


def published(z, stamp, volume_id):
    prefix = f"{stamp}-on-{volume_id}-{SUFFIX[volume_id]}.tifxyz/"
    meta = json.loads(z.read(prefix + "meta.json"))
    # Match the public consumer's documented mesh convention (ZYX, NaN holes).
    xyz = np.stack([tifffile.imread(io.BytesIO(z.read(prefix + k + ".tif")), maxworkers=1)
                    for k in "xyz"], axis=-1)
    require(np.all((xyz > 0).all(axis=-1) | (xyz == -1).all(axis=-1)), "Unexpected hole convention")
    zyx = xyz[..., ::-1].astype(float)
    zyx[xyz[..., 0] < 0] = np.nan
    return zyx, meta


class NativeBlocks:
    """A level.read(lo_zyx, hi_zyx) provider backed by the public block cache."""
    def __init__(self, root, frame, fetch):
        self.name = "sharp" if frame == B else "dec"
        self.base = root / self.name / "0"
        self.fetch = fetch
        if not fetch:
            require((self.base / "zarr.json").is_file(), f"Missing {self.name} header in offline cache")
        self.volume = Volume(self.name, 0, root)
        self.hashes = {}

    def read(self, lo, hi):
        lo, hi = np.array(lo, int), np.array(hi, int)
        require(np.all(lo >= 0) and np.all(hi <= self.volume.shape) and
                np.all((hi - lo > 0) & (hi - lo < 160)), "Unexpected CT window")
        result = np.empty(hi - lo, dtype=np.uint8)
        for idx in product(*(range(a // 64, (b - 1) // 64 + 1) for a, b in zip(lo, hi))):
            key = "_".join(str(n) for n in idx) + ".bin"
            if not self.fetch:
                require((self.base / "blocks" / key).is_file(), f"Missing cached block {key}")
            block = self.volume.read_block(idx)
            self.hashes[key] = sha256(block).hexdigest()
            anchor = np.asarray(idx) * 64
            a, b = np.maximum(lo, anchor), np.minimum(hi, anchor + 64)
            result[tuple(map(slice, a - lo, b - lo))] = block[tuple(map(slice, a - anchor, b - anchor))]
        return result


def three_views(reader, target, points, tr):
    # The upstream consumer chooses the center window and calls its own
    # upsample, carry, normal, render and agreement routines unchanged.
    original, unchanged, carried = check.three_views(reader, target, points, tr, pixels=64)
    result = dict(shape=list(original.shape))
    for name, im in (("unchanged", unchanged), ("carried", carried)):
        value = check.agreement(original, im)
        result[name + "_positive_overlap"] = int(((original > 0) & (im > 0)).sum())
        result[name + "_r"] = float(value) if np.isfinite(value) else None
    result["display_sha256"] = {k: sha256(v).hexdigest() for k, v in
                                (("source", original), ("unchanged", unchanged), ("carried", carried))}
    return result


def test_grid(stamp, src, dst, tr, reverse, pts, meta, out):
    good = np.isfinite(pts).all(axis=-1)
    metadata = carry_metadata(meta, tr)
    start = perf_counter()
    placed = segments.carry(pts, tr)
    elapsed = perf_counter() - start
    require(np.array_equal(np.isfinite(placed).all(axis=-1), good), "Source holes changed")
    query = pts[good][:, ::-1]
    reference = Transfer(B)
    independent = reference.old_to_new(query) if src == B else reference.new_to_old(query)
    xyz = placed[good][:, ::-1]
    deviation = measure(xyz - independent)
    require(deviation["maximum"] < 1e-9, "Consumer changed direct field")
    alternate = reverse.forward(pts[good])
    np.testing.assert_allclose(alternate, placed[good], rtol=0, atol=1e-9)
    rt = measure(segments.carry(placed, reverse)[good] - pts[good])
    require(rt["maximum"] < .0001, "Floating-point round trip failed")
    folder = out / f"{stamp}-on-{dst}-{SUFFIX[dst]}.tifxyz"
    require(not folder.exists(), "Output already exists")
    segments.write(folder, placed, metadata)
    written = np.stack([tifffile.imread(folder / (k + ".tif"), maxworkers=1) for k in "xyz"], axis=-1)
    written_meta = json.loads((folder / "meta.json").read_bytes())
    require(written_meta["volume_id"] == dst and written_meta["uuid"] == folder.name and
            written_meta["scale"] == meta["scale"], "Wrong output metadata")
    np.testing.assert_array_equal(written[~good], -1)
    np.testing.assert_array_equal(written[good], independent.astype("f4"))
    np.testing.assert_array_equal(written_meta["bbox"], [written[good].min(axis=0), written[good].max(axis=0)])
    saved = written[..., ::-1].astype(float)
    saved[~good] = np.nan
    returned = segments.carry(saved, reverse)
    error = measure(returned[good] - pts[good])
    require(error["maximum"] < .002, "Written mesh round-trip check failed")
    return dict(segment=stamp, source=src, destination=dst, valid=int(good.sum()), holes=int((~good).sum()),
                map_seconds=elapsed, consumer_vs_direct=deviation, round_trip=rt,
                written_round_trip=error, xyz_sha256=sha256(written.astype("<f4").tobytes()).hexdigest())


def test_sites(repo, bc, cb):
    reference = Transfer(B)
    rows = []
    for split in ("eval", "reserve"):
        with (repo / "results" / f"{split}_errors.csv").open(encoding="utf8", newline="") as file:
            scores = {int(r["site_index"]): float(r["scrollphase"]) for r in csv.DictReader(file)
                      if r["source"] == "sharp" and r["status"] == "ok"}
        refs = [json.loads(line) for line in (repo / "results" / f"{split}.jsonl").read_bytes().splitlines()]
        refs = [r for r in refs if r["source"] == "sharp" and r["status"] == "ok"]
        require({r["site_index"] for r in refs} == set(scores), "Reference identity mismatch")
        b = np.array([r["source_xyz"] for r in refs])
        c = np.array([r["target_xyz"] for r in refs])
        b_pred = segments.carry(c[:, ::-1], cb)[:, ::-1]
        c_pred = segments.carry(b[:, ::-1], bc)[:, ::-1]
        np.testing.assert_allclose(b_pred, reference.new_to_old(c), atol=1e-9, rtol=0)
        np.testing.assert_allclose(c_pred, reference.old_to_new(b), atol=1e-9, rtol=0)
        diff = np.linalg.norm(c_pred - c, axis=1)
        recorded = np.array([scores[r["site_index"]] for r in refs])
        np.testing.assert_allclose(diff, recorded, atol=1e-9, rtol=0)
        rows.append(dict(split=split, accepted=len(refs), C_discrepancy=measure(c_pred - c),
                         maximum_change_in_recorded_C_discrepancy=float(np.max(abs(diff - recorded))),
                         reverse_vs_direct_B=measure(b_pred - reference.new_to_old(c))))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "archives", "cache", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--fetch", action="store_true", help="Allow missing public archives and CT blocks to be fetched")
    args = cli.parse_args()
    for module in (segments, check, bend, transform_file, catalog, register, volumes):
        path = Path(module.__file__)
        require(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == API_SHA[path.name],
                f"Unexpected upstream module {path.name}, use the pinned checkout")
    args.out.mkdir(parents=True, exist_ok=False)
    transforms = {s: for_carry(s, t, calibration=args.repo / "calibration") for s, t in ((B, C), (C, B))}
    levels = {k: NativeBlocks(args.cache, k, args.fetch) for k in (B, C)}
    meshes, views = [], {}
    for src, dst in ((B, C), (C, B)):
        with archive(args.archives, src, args.fetch) as z:
            for stamp in TRACES:
                points, meta = published(z, stamp, src)
                rec = test_grid(stamp, src, dst, transforms[src], transforms[dst], points, meta, args.out)
                meshes.append(rec)
                print(stamp, src, rec["valid"], "vertices, max adapter delta",
                      rec["consumer_vs_direct"]["maximum"], flush=True)
                if stamp == "20260928183143":
                    views[src] = three_views(levels[src], levels[dst], points, transforms[src])
                    print("w058 views", views[src], flush=True)
    report = dict(upstream_revision=REV, upstream_module_sha256=API_SHA, archive_sha256=ZIP_SHA,
                  model_sha256=MODEL_HASH, meshes=meshes, views=views,
                  fit_round_trip={k: t.round_trip() for k, t in transforms.items()},
                  sites=test_sites(args.repo, transforms[B], transforms[C]),
                  blocks={k: v.hashes for k, v in levels.items()})
    (args.out / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                          encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
