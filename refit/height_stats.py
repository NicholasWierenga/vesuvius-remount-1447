"""Paired, height-blocked summaries of the PHerc1447 direct-fit audit.

No fit, CT reads or networking. Input correspondence and grid CSVs stay private.
Outputs contain counts, statistical summaries and reference digests only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

SITE_HASH = "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b"
SPLITS = {"eval": 14, "reserve": 8}
N_BANDS = 24
DRAWS = 10000
SEED = 1447
FFT = ("relink_refit", "A5", "A5data_local_spline", "prior_mean")
GRID = (
    "refit",
    "scrollphase",
    "affine_average",
    "harmos_ck",
    "harmos_relink",
    "harmos_average",
    "carryover_ck",
    "carryover_relink",
    "carryover_average",
    "affine_ck",
    "affine_relink",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def overlap_flags(sites, footprints, scales):
    """Conservative nominal half-open cube intersections, native XYZ coordinates."""
    flags = np.zeros(len(sites), bool)
    for letter, key in (("b", "sharp"), ("c", "dec")):
        starts = 64 * np.asarray([s[key] for s in sites], dtype=np.int64)
        for scan, scale, lo, hi in footprints:
            if letter == scan and scale in scales:
                low = scale * np.asarray(lo[::-1])
                high = scale * np.asarray(hi[::-1])
                require(
                    low.shape == (3,) and np.all(high > low), "Malformed read extent"
                )
                flags |= ((starts < high) & (starts + 64 > low)).all(axis=1)
    return flags


def boolean(row):
    s = str(row["direct_native_overlap"]).strip().lower()
    require(s in ("0", "1", "true", "false"), "Missing native-overlap flag")
    return s in ("1", "true")


def parse(replay, sites_path, footprints_path):
    data = sites_path.read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(data).hexdigest() == SITE_HASH, "Different PHerc1447 site roster"
    )
    sites = json.loads(data)
    expected = {i: s for i, s in enumerate(sites) if s["split"] in SPLITS}
    for split, per_band in SPLITS.items():
        counts = Counter(s["band"] for s in expected.values() if s["split"] == split)
        require(
            counts == {i: per_band for i in range(N_BANDS)}, "Incomplete height roster"
        )

    def checked(name):
        rows = read_rows(replay / name)
        by_id = {}
        for r in rows:
            i = int(r["site"])
            require(i in expected and i not in by_id, "Unexpected or duplicate site")
            site = expected[i]
            require(
                r["split"] == site["split"] and int(r["band"]) == site["band"],
                "Site key mismatch",
            )
            by_id[i] = r
        return by_id

    grids = checked("grids.csv")
    fft = checked("matched.csv")
    require(set(grids) == set(expected), "Missing attempted grid records")
    require(
        set(fft) == {i for i, row in grids.items() if row["match"] == "ok"},
        "FFT accepted set differs",
    )
    require(all(r["match"] for r in grids.values()), "Missing match status")
    footprints = None
    if footprints_path:
        footprints = json.loads(footprints_path.read_bytes())
        require(
            {(s, n) for s, n, _, _ in footprints}
            == {(s, n) for s in ("b", "c") for n in (1, 2, 8, 32)},
            "Unexpected read levels",
        )
        native = overlap_flags(sites, footprints, (1,))
        local = overlap_flags(sites, footprints, (1, 2, 8))
        preview = overlap_flags(sites, footprints, (32,))
    result = {}
    for split in SPLITS:
        rows = []
        for i, site in expected.items():
            if site["split"] != split:
                continue
            g = grids[i]
            item = {"band": site["band"], "match": g["match"]}
            if footprints is None:
                item["native"] = boolean(g)
            else:
                item.update(
                    native=bool(native[i]),
                    local=bool(local[i]),
                    preview=bool(preview[i]),
                )
                if g.get("direct_native_overlap", "") != "":
                    require(item["native"] == boolean(g), "Grid overlap mismatch")
            if i in fft:
                require(boolean(fft[i]) == item["native"], "FFT overlap mismatch")
                item["fft"] = {k: float(fft[i][k]) for k in FFT}
                require(
                    all(np.isfinite(x) and x >= 0 for x in item["fft"].values()),
                    "Invalid displacement",
                )
            size, old, new = (int(g[k]) for k in ("n_source", "old_shared", "shared"))
            require(0 <= new <= old <= size, "Invalid common-grid support")
            item.update(n_source=size, old_shared=old, shared=new)
            present = [g[k] != "" for k in GRID]
            require(all(present) or not any(present), "Partial method support")
            if "status" in g:
                require(
                    g["status"]
                    == (
                        "ok"
                        if all(present)
                        else "too_few"
                        if new < 100
                        else "low_contrast"
                    ),
                    "Grid outcome and status differ",
                )
            if all(present):
                item["grid"] = {k: float(g[k]) for k in GRID}
                require(
                    new >= 100
                    and all(abs(x) <= 1.000001 for x in item["grid"].values()),
                    "Invalid grid correlation",
                )
            rows.append(item)
        result[split] = rows
    return result


def sampled_medians(delta, band, span=1):
    """Reweight sorted pairs by the shared multiplicity of each resampled band.

    Equivalent to concatenating all rows of each drawn band, then taking a
    median. Unequal usable counts and the average of two central ranks matter.
    """
    require(span in (1, 2), "Only the fixed height grids are defined")
    n = N_BANDS // span
    rank = np.argsort(delta, kind="stable")
    x = np.asarray(delta)[rank]
    group = np.asarray(band, dtype=int)[rank] // span
    require(
        np.isfinite(x).all() and np.array_equal(np.unique(group), np.arange(n)),
        "Every group must be represented",
    )
    ids = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    ids += np.arange(DRAWS)[:, None] * n
    weights = np.bincount(ids.ravel(), minlength=DRAWS * n).reshape(DRAWS, n)
    medians = np.empty(DRAWS)
    for lo in range(0, DRAWS, 256):
        sl = slice(lo, lo + 256)
        cum = weights[sl][:, group].cumsum(axis=1)
        twice = cum * 2
        left = (twice >= cum[:, -1, None]).argmax(axis=1)
        right = (twice > cum[:, -1, None]).argmax(axis=1)
        medians[sl] = (x[left] + x[right]) / 2
    return medians


def paired(delta, band):
    change = np.asarray(delta, dtype=float)
    band = np.asarray(band)
    require(
        change.ndim == 1
        and change.size > 0
        and change.shape == band.shape
        and np.isfinite(change).all(),
        "Invalid paired effects",
    )
    require(
        band.dtype.kind in "iu" and np.all((band >= 0) & (band < N_BANDS)),
        "Unexpected band labels",
    )
    result = {
        "median": float(np.median(change)),
        "mean": float(change.mean()),
        "p10": float(np.quantile(change, 0.1)),
        "p90": float(np.quantile(change, 0.9)),
        "worst": float(change.min()),
        "best": float(change.max()),
        "wins": int((change > 0).sum()),
        "ties": int((change == 0).sum()),
        "losses": int((change < 0).sum()),
    }
    levels = np.unique(band)
    summary = np.array([np.median(change[band == b]) for b in levels])
    result.update(
        bands_present=len(levels),
        bands_positive=int((summary > 0).sum()),
        bands_negative=int((summary < 0).sum()),
        bands_tied=int((summary == 0).sum()),
        median_of_band_medians=float(np.median(summary)),
    )
    if len(levels) == N_BANDS:
        loo = [np.median(change[band != i]) for i in levels]
        result["omit_one_band_range"] = [float(min(loo)), float(max(loo))]
        for span in (1, 2):
            d = sampled_medians(change, band, span)
            result[f"ci{N_BANDS // span}"] = np.quantile(
                d, [0.025, 0.975], method="linear"
            ).tolist()
    else:
        result.update(omit_one_band_range=None, ci24=None, ci12=None)
    return result


def scalar_summary(x, kind):
    if kind == "fft":
        return {
            "median": float(np.median(x)),
            "p90": float(np.quantile(x, 0.9)),
            "maximum": float(x.max()),
            "above_one": int((x > 1).sum()),
            "above_two": int((x > 2).sum()),
        }
    return {
        "median": float(np.median(x)),
        "p10": float(np.quantile(x, 0.1)),
        "minimum": float(x.min()),
        "mean": float(x.mean()),
    }


def endpoint(rows, kind, extended=False):
    ok = [r for r in rows if kind in r]
    out = {"attempted": len(rows), "usable": len(ok), "unusable": len(rows) - len(ok)}
    if not ok:
        return out
    keys = FFT if kind == "fft" else GRID
    band = np.array([r["band"] for r in ok])
    x = {k: np.array([r[kind][k] for r in ok]) for k in keys}
    direct, remount = keys[:2]
    sign = 1 if kind == "fft" else -1
    d = sign * (x[direct] - x[remount])
    out["methods"] = {
        k: scalar_summary(x[k], kind) for k in (keys if extended else keys[:2])
    }
    out["paired"] = paired(d, band)
    if kind == "fft":
        for t in (1, 2):
            old = x[direct] > t
            now = x[remount] > t
            out[f"above_{t}_transitions"] = {
                "recovered": int((old & ~now).sum()),
                "introduced": int((~old & now).sum()),
                "both_above": int((old & now).sum()),
            }
    else:
        out["scored_coordinates"] = sum(r["shared"] for r in ok)
    if extended:
        out["other_comparisons"] = {}
        for k in keys[2:] if kind == "fft" else ("affine_average",):
            out["other_comparisons"][k] = paired(sign * (x[k] - x[remount]), band)
        out["usable_per_band"] = np.bincount(band, minlength=24).tolist()
        out["median_effect_per_band"] = [
            float(np.median(d[band == b])) if (band == b).any() else None
            for b in range(24)
        ]
    return out


def analyze(rows):
    report = {
        "fft_status": dict(sorted(Counter(r["match"] for r in rows).items())),
        "grid_support": {
            "source": sum(r["n_source"] for r in rows),
            "earlier_common": sum(r["old_shared"] for r in rows),
            "current_common": sum(r["shared"] for r in rows),
            "changed_site_count": sum(r["shared"] != r["old_shared"] for r in rows),
            "below_100": sum(r["shared"] < 100 for r in rows),
            "other_unusable": sum("grid" not in r and r["shared"] >= 100 for r in rows),
        },
        "fft": endpoint(rows, "fft", True),
        "grid": endpoint(rows, "grid", True),
        "grid_among_unaccepted_fft": endpoint(
            [r for r in rows if "fft" not in r], "grid"
        ),
    }
    for key in ("native", "local"):
        if key not in rows[0]:
            continue
        subset = [r for r in rows if not r[key]]
        report["exclude_" + key] = {
            "removed": len(rows) - len(subset),
            "fft": endpoint(subset, "fft"),
            "grid": endpoint(subset, "grid"),
        }
    if "preview" in rows[0]:
        report["scale32_nominal_overlap"] = sum(r["preview"] for r in rows)
    return report


def run(replay, sites, footprints=None):
    rows = parse(Path(replay), Path(sites), Path(footprints) if footprints else None)
    return {
        "study": "PHerc1447",
        "site_roster_sha256": SITE_HASH,
        "draws": DRAWS,
        "seed": SEED,
        "positive_favors": "Remount",
        "fft_effect": "reference distance minus Remount distance, in 99 keV voxels",
        "grid_effect": "Remount raw correlation minus reference raw correlation",
        "primary_reference": "direct scroll-relink refit",
        "effect_statistic": "median of paired site differences",
        "uncertainty": "Marginal descriptive percentile limits. 24 bands and 12 adjacent pairs of bands.",
        "splits": {k: analyze(r) for k, r in rows.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--replay",
        type=Path,
        required=True,
        help="Private input directory with matched.csv and grids.csv",
    )
    cli.add_argument(
        "--sites", type=Path, required=True, help="Frozen PHerc1447 sites.json"
    )
    cli.add_argument(
        "--footprints", type=Path, help="Private recorded read boxes for overlap checks"
    )
    cli.add_argument(
        "--output", type=Path, required=True, help="New aggregate JSON output"
    )
    args = cli.parse_args()
    result = run(args.replay, args.sites, args.footprints)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for split, record in result["splits"].items():
        for name in ("fft", "grid"):
            data = record[name]
            print(
                split,
                name,
                data["usable"],
                data["paired"]["median"],
                data["paired"]["ci24"],
            )
