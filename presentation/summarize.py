"""Offline, fixed-cohort analysis of the four PHerc. 1447 score tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEED, N_DRAW, N_BAND = 1447, 10_000, 24
SPLITS = {"eval": (0, 14), "reserve": (14, 8)}
SOURCES = ("sharp", "old")
CANDIDATE = "scrollphase"
MEAN = {"sharp": "affine_average", "old": "average"}
BRIDGES = ("affine_", "harmos_", "carryover_")
BASE = {"old": ("ck", "relink"),
        "sharp": tuple(pre + end for pre in BRIDGES for end in ("ck", "relink"))}
EXTRA = {"old": ("average",), "sharp": tuple(pre + "average" for pre in BRIDGES)}
ORACLES = ("best_prior", "best_with_average")
METHODS = {s: (CANDIDATE,) + BASE[s] + EXTRA[s] + ORACLES for s in SOURCES}
ALL_METHODS = set().union(*METHODS.values())
HASHES = {
    "eval_errors.csv": "0c4cda95395cb80f9497e5e2cee5ab890154b691368ed5cc008c7240ab138312",
    "eval_grid.csv": "fd04970d003cbacaf0fbb399f66369156eb1d35e021e68008446857127ed49e3",
    "reserve_errors.csv": "e7c7c01eda84e64f12ec71bb817eb9b5372ed96817c895c975a449dc54b8fab6",
    "reserve_grid.csv": "f12e4f1fb2e6ed844f1714f1781677d8d4c2e93b3118fa664838c509f6a10c5f"
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_scores(folder):
    """Refuse drift in cohort, coverage, endpoint direction or comparator composition."""
    groups = {}
    for split, (offset, n) in SPLITS.items():
        # Frozen sites.json lists 70 triples per band, evaluation then reserve first.
        expected = {(s, 70 * b + i) for s in SOURCES for b in range(N_BAND)
                    for i in range(offset, offset + n)}
        for endpoint in ("errors", "grid"):
            name = f"{split}_{endpoint}.csv"
            raw = (folder / name).read_bytes().replace(b"\r\n", b"\n")
            require(hashlib.sha256(raw).hexdigest() == HASHES[name],
                    f"{name} differs from the frozen release input")
            rows = list(csv.DictReader(raw.decode("utf8").splitlines()))
            keys = [(r["source"], int(r["site_index"])) for r in rows]
            require(set(keys) == expected and len(keys) == len(expected), f"Cohort mismatch in {name}")
            for r, (source, idx) in zip(rows, keys):
                msg = f"Unexpected value in {name}, {source}, site {idx}"
                require(r["split"] == split and int(r["band"]) == idx // 70, msg)
                ok = r["status"] == "ok"
                active = set(METHODS[source]) if ok else set()
                require({k for k in ALL_METHODS if r[k] != ""} == active, msg)
                if endpoint == "grid":
                    ns, ng = int(r["n_source"]), int(r["n_shared"])
                    require(0 <= ng <= ns <= 729 and (ng < 100) == (r["status"] == "too_few"), msg)
                if ok:
                    scores = {k: float(r[k]) for k in active}
                    require(all(np.isfinite(v) and (v >= 0 if endpoint == "errors" else abs(v) <= 1)
                                for v in scores.values()), msg)
                    best = min if endpoint == "errors" else max
                    for key, methods in zip(ORACLES, (BASE[source], BASE[source] + EXTRA[source])):
                        require(scores[key] == best(scores[k] for k in methods), msg)
            for source in SOURCES:
                sub = sorted((r for r in rows if r["source"] == source), key=lambda r: int(r["site_index"]))
                groups[source, split, endpoint] = sub
    return groups


def draws():
    # Keep identical band draws across methods, metrics, splits and sources.
    chosen = np.random.default_rng(SEED).integers(0, N_BAND, size=(N_DRAW, N_BAND))
    counts = np.zeros((N_DRAW, N_BAND), dtype=np.int16)
    np.add.at(counts, (np.arange(N_DRAW)[:, None], chosen), 1)
    return counts


def boot_quantiles(values, bands, counts, probs):
    """Type-7 quantiles of pooled sites in each draw of whole bands.

    Sort once, then look up the two ranks bracketing each quantile using the
    cumulative multiplicity of each site. This preserves variable band sizes.
    """
    order = np.argsort(values)
    xs = values[order]
    cumulative = np.cumsum(counts[:, bands[order]], axis=1, dtype=np.int16)
    ns = cumulative[:, -1]
    require(np.all(ns > 0), "A resample contains no accepted scores")
    result = []
    for p in probs:
        rank = (ns - 1) * p
        lo = np.floor(rank).astype(int)
        hi = np.ceil(rank).astype(int)
        left = xs[(cumulative <= lo[:, None]).sum(axis=1)]
        right = xs[(cumulative <= hi[:, None]).sum(axis=1)]
        result.append(left + (rank - lo) * (right - left))
    return np.asarray(result)


def record_metric(row, key, value, distribution):
    lo, hi = np.quantile(distribution, [.025, .975], method="linear")
    row.update({key: value, key + "_lo": lo, key + "_hi": hi})


def score_rows(source, split, endpoint, rows, counts):
    distance = endpoint == "errors"
    valid = [r for r in rows if r["status"] == "ok"]
    bands = np.array([int(r["band"]) for r in valid])
    require(len(set(bands)) == N_BAND, "At least one height band is unrepresented")
    candidate = np.array([float(r[CANDIDATE]) for r in valid])
    for key in METHODS[source]:
        x = np.array([float(r[key]) for r in valid])
        gain = x - candidate if distance else candidate - x
        row = dict(source=source, split=split, endpoint=endpoint, method=key,
                   attempted=len(rows), scored=len(valid), missing_predictions=int((~np.isfinite(x)).sum()))
        quantiles = [.5, .9] if distance else [.5]
        bs = boot_quantiles(x, bands, counts, quantiles)
        record_metric(row, "median", np.median(x), bs[0])
        if distance:
            record_metric(row, "p90", np.quantile(x, .9), bs[1])
            row.update(p95=np.quantile(x, .95), maximum=x.max(),
                       gt1=int(sum(x > 1)), gt2=int(sum(x > 2)), gt4=int(sum(x > 4)))
        if key != CANDIDATE:
            row.update(candidate_wins=int(sum(gain > 0)), ties=int(sum(gain == 0)),
                       candidate_losses=int(sum(gain < 0)))
            record_metric(row, "paired_gain", np.median(gain), boot_quantiles(gain, bands, counts, [.5])[0])
            # Omit every contiguous three-band window in turn, without wrapping.
            sensitivity = [np.median(gain[(bands < i) | (bands >= i + 3)]) for i in range(N_BAND - 2)]
            row.update(drop3_gain_min=min(sensitivity), drop3_gain_max=max(sensitivity))
        yield row


def coverage(source, split, errors, grid):
    flags, grid_flags = (Counter(r["status"] for r in rows) for rows in (errors, grid))
    statuses = ("boundary_peak", "weak_peak", "ambiguous", "local_disagreement")
    require(set(flags) <= {"ok", *statuses} and set(grid_flags) <= {"ok", "too_few", "low_contrast"},
            "Unreported status in supplied score tables")
    row = dict(source=source, split=split, attempted=len(errors), fft_ok=flags["ok"],
               **{k: flags[k] for k in statuses}, grid_ok=grid_flags["ok"],
               too_few=grid_flags["too_few"], low_contrast=grid_flags["low_contrast"])
    for key in ("n_source", "n_shared"):
        row[key] = sum(int(r[key]) for r in grid)
    row["shared_fraction"] = row["n_shared"] / row["n_source"]
    extra = [g for e, g in zip(errors, grid, strict=True) if e["status"] != "ok" and g["status"] == "ok"]
    row["grid_ok_fft_rejected"] = len(extra)
    row["candidate_grid_wins_on_fft_rejections_vs_mean"] = sum(
        float(g[CANDIDATE]) > float(g[MEAN[source]]) for g in extra)
    return row


def band_rows(source, split, errors, grid):
    for band in range(N_BAND):
        e, g = ([r for r in sub if int(r["band"]) == band] for sub in (errors, grid))
        row = coverage(source, split, e, g)
        row["band"] = band
        for endpoint, rows in (("fft", e), ("grid", g)):
            valid = [r for r in rows if r["status"] == "ok"]
            a, b = (np.array([float(r[k]) for r in valid]) for k in (CANDIDATE, MEAN[source]))
            row[endpoint + "_candidate_median"] = np.median(a)
            row[endpoint + "_baseline_median"] = np.median(b)
            row[endpoint + "_paired_gain"] = np.median(b - a if endpoint == "fft" else a - b)
            if endpoint == "fft":
                row.update(fft_candidate_p90=np.quantile(a, .9), fft_candidate_max=max(a),
                           fft_candidate_gt1=int(sum(a > 1)), fft_candidate_gt2=int(sum(a > 2)))
        yield row


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(groups, out):
    counts = draws()
    stats, support, bands, exclusions = [], [], [], []
    for source in SOURCES:
        for split in SPLITS:
            e, g = (groups[source, split, ep] for ep in ("errors", "grid"))
            support.append(coverage(source, split, e, g))
            bands.extend(band_rows(source, split, e, g))
            for r, q in zip(e, g, strict=True):
                if r["status"] != "ok" or q["status"] != "ok":
                    exclusions.append(dict(source=source, split=split, band=r["band"],
                                           site_index=r["site_index"], fft_status=r["status"],
                                           grid_status=q["status"], n_source=q["n_source"],
                                           n_shared=q["n_shared"], grid_candidate=q[CANDIDATE],
                                           grid_baseline=q[MEAN[source]]))
            for ep, rows in (("errors", e), ("grid", g)):
                stats.extend(score_rows(source, split, ep, rows, counts))
    out.mkdir(exist_ok=True, parents=True)
    for filename, rows in (("benchmark", stats), ("coverage", support),
                           ("height_bands", bands), ("exclusions", exclusions)):
        write_csv(out / (filename + ".csv"), rows)
    return {(r["source"], r["split"], r["endpoint"], r["method"]): r for r in stats}


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=HERE.parent / "results",
                    help="Directory containing eval_errors.csv, eval_grid.csv and both reserve CSVs")
    ap.add_argument("--out", type=Path, default=HERE, help="Directory for derived reports")
    return ap.parse_args()


if __name__ == "__main__":
    args = arguments()
    summarize(load_scores(args.input), args.out)
