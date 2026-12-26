"""Independent audit of the generated PHerc. 1447 tables, figures and intervals.

Uses literal resampling of site rows, independent of summarize.py. If present
alongside the CSVs, the FFT JSONL and frozen sites manifest are checked too.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent


def read(path):
    with path.open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def equal(row, **expected):
    for k, value in expected.items():
        if isinstance(value, str):
            same = row[k] == value
        else:
            same = abs(float(row[k]) - value) < 1e-12
        if not same:
            raise ValueError(f"Verification failed for {k}: expected {value}, received {row[k]}")


def percentile(values, p):
    return quantiles(values, n=100, method="inclusive")[p - 1]


def literal_intervals(scores, band_ids):
    # Build a sampled list of row indices per replicate, including repeated
    # bands. Group draws of equal total size and use rectangular NumPy arrays.
    draws = np.random.default_rng(1447).integers(0, 24, size=(10_000, 24))
    groups = [np.flatnonzero(band_ids == k) for k in range(24)]
    sizes = np.array(list(map(len, groups)))[draws].sum(axis=1)
    results = np.empty((2, len(draws), scores.shape[1]), dtype=float)
    for size in np.unique(sizes):
        where = np.flatnonzero(sizes == size)
        for start in range(0, len(where), 200):
            sub = where[start:start + 200]
            indices = np.stack([np.concatenate([groups[k] for k in draws[i]]) for i in sub])
            results[:, sub, :] = np.quantile(scores[indices], [.5, .9], axis=1, method="linear")
    return np.quantile(results, [.025, .975], axis=1, method="linear")


def validate_methods(rows, output, distance):
    accepted = [r for r in rows if r["status"] == "ok"]
    metadata = {"site_index", "band", "source", "split", "status", "n_source", "n_shared"}
    keys = [k for k, v in accepted[0].items() if k not in metadata and v]
    if keys[0] != "scrollphase" or sorted(keys) != sorted(r["method"] for r in output):
        raise ValueError("Unexpected method set")
    bands = np.array([int(r["band"]) for r in accepted])
    x = np.array([[float(r[k]) for k in keys] for r in accepted])
    changes = (x[:, 1:] - x[:, :1]) * (1 if distance else -1)
    intervals = literal_intervals(np.column_stack([x, changes]), bands)
    for row in output:
        i = keys.index(row["method"])
        values = x[:, i].tolist()
        equal(row, attempted=len(rows), scored=len(accepted), missing_predictions=0,
              median=median(values), median_lo=intervals[0, 0, i], median_hi=intervals[1, 0, i])
        if distance:
            equal(row, p90=percentile(values, 90), p95=percentile(values, 95), maximum=max(values),
                  p90_lo=intervals[0, 1, i], p90_hi=intervals[1, 1, i],
                  gt1=sum(v > 1 for v in values), gt2=sum(v > 2 for v in values),
                  gt4=sum(v > 4 for v in values))
        if i > 0:
            paired = changes[:, i - 1].tolist()
            omitted = [median(v for b, v in zip(bands, paired) if b not in range(j, j + 3)) for j in range(22)]
            equal(row, candidate_wins=sum(v > 0 for v in paired), ties=paired.count(0),
                  candidate_losses=sum(v < 0 for v in paired), paired_gain=median(paired),
                  paired_gain_lo=intervals[0, 0, len(keys) + i - 1],
                  paired_gain_hi=intervals[1, 0, len(keys) + i - 1],
                  drop3_gain_min=min(omitted), drop3_gain_max=max(omitted))


def validate_coverage(row, fft, grid, baseline):
    ef, gf = Counter(r["status"] for r in fft), Counter(r["status"] for r in grid)
    ns, ng = (sum(int(r[k]) for r in grid) for k in ("n_source", "n_shared"))
    rejected = {r["site_index"] for r in fft if r["status"] != "ok"}
    eligible = [r for r in grid if r["site_index"] in rejected and r["status"] == "ok"]
    equal(row, attempted=len(fft), fft_ok=ef["ok"], grid_ok=gf["ok"], n_shared=ng, n_source=ns,
          shared_fraction=ng/ns, too_few=gf["too_few"], low_contrast=gf["low_contrast"],
          boundary_peak=ef["boundary_peak"], weak_peak=ef["weak_peak"], ambiguous=ef["ambiguous"],
          local_disagreement=ef["local_disagreement"], grid_ok_fft_rejected=len(eligible),
          candidate_grid_wins_on_fft_rejections_vs_mean=sum(
              float(g["scrollphase"]) > float(g[baseline]) for g in eligible))
    if "band" in row:
        for name, rows, sign in (("fft", fft, 1), ("grid", grid, -1)):
            a, b = ([float(r[key]) for r in rows if r["status"] == "ok"] for key in ("scrollphase", baseline))
            equal(row, **{name + "_candidate_median": median(a), name + "_baseline_median": median(b),
                          name + "_paired_gain": median(sign * (v - u) for u, v in zip(a, b))})
            if name == "fft":
                equal(row, fft_candidate_max=max(a), fft_candidate_p90=percentile(a, 90),
                      fft_candidate_gt1=sum(v > 1 for v in a), fft_candidate_gt2=sum(v > 2 for v in a))


def audit(folder, out, sites):
    stats, cover, height, excluded = [read(out / (k + ".csv")) for k in
                                      ("benchmark", "coverage", "height_bands", "exclusions")]
    if tuple(map(len, (stats, cover, height, excluded))) != (72, 4, 96, 44):
        raise ValueError("Unexpected number of result rows")
    manifest = None
    if sites.exists():
        data = sites.read_bytes()
        if sha256(data).hexdigest() != "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b":
            raise ValueError("Unexpected sites manifest")
        manifest = json.loads(data)
        print("Site manifest hash verified.")
    for split in ("eval", "reserve"):
        refs = folder / (split + ".jsonl")
        raw = [json.loads(r) for r in refs.read_text().splitlines()] if refs.exists() else []
        for source, base in (("sharp", "affine_average"), ("old", "average")):
            def subset(rows):
                return [r for r in rows if r["source"] == source and r["split"] == split]
            fft, grid = (subset(read(folder / f"{split}_{ep}.csv")) for ep in ("errors", "grid"))
            indices = {int(r["site_index"]) for r in fft}
            if manifest and indices != {i for i, r in enumerate(manifest) if r["split"] == split}:
                raise ValueError("Site IDs differ from manifest")
            if raw:
                reference = {str(r["site_index"]): r for r in subset(raw)}
                if len(reference) != len(fft) or len(subset(raw)) != len(fft):
                    raise ValueError("Unexpected number of raw local references")
                for r in fft:
                    d = reference[r["site_index"]]
                    equal(r, status=d["status"], band=d["band"])
                    if manifest:
                        site = manifest[d["site_index"]]
                        if (d["source_block_xyz"] != site[source] or d["target_block_xyz"] != site["dec"]
                                or site["band"] != d["band"]):
                            raise ValueError("Raw reference block mismatch")
            validate_coverage(subset(cover)[0], fft, grid, base)
            bands = {int(r["band"]): r for r in subset(height)}
            for b in range(24):
                e, g = ([r for r in seq if int(r["band"]) == b] for seq in (fft, grid))
                validate_coverage(bands[b], e, g, base)
            exclusions = {r["site_index"]: r for r in subset(excluded)}
            for e, g in zip(fft, grid, strict=True):
                if e["status"] != "ok" or g["status"] != "ok":
                    equal(exclusions.pop(e["site_index"]), fft_status=e["status"], grid_status=g["status"],
                          band=e["band"], n_source=g["n_source"], n_shared=g["n_shared"],
                          grid_candidate=g["scrollphase"], grid_baseline=g[base])
            if exclusions:
                raise ValueError("Unmatched exclusion")
            for ep, rows in (("errors", fft), ("grid", grid)):
                validate_methods(rows, [r for r in subset(stats) if r["endpoint"] == ep], ep == "errors")
            print(f"{source} {split}: counts, quantiles, paired changes, exclusions and 10,000 draws verified.")
    for stem, height_pt in (("registration", 795), ("height", 827), ("paired", 675)):
        with Image.open(out / (stem + ".png")) as im:
            expected_size = (4000, int(300 * height_pt / 72))
            if im.format != "PNG" or im.size != expected_size:
                raise ValueError(f"Unexpected image format or resolution for {stem}, {im.size}")
            im.verify()
    print("All 72 method rows, 96 height rows, 44 exclusion rows and three PNG files passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=HERE.parent / "results")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--sites", type=Path, help="Optional frozen sites.json")
    args = ap.parse_args()
    audit(args.input, args.out, args.sites or args.input.parent / "sites.json")
