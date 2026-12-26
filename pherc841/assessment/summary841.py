"""Paired performance summaries on the original and frozen sensitivity populations."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np
from reference841 import write_csv


BASELINES = ("official", "atlas", "official_affine", "yuichi_affine", "hagh_affine")
METHODS = BASELINES + ("candidate",)
FINE_UM = 2.403
F0_TOL = 1e-8
R_TOL = 1e-12


def subsets(row):
    ref = row["status"] == "ok"
    grid = row["grid_status"] == "ok"
    clean = row.get("reference_complete", False)
    all_grid = row.get("grid_complete", False)
    confirmed = row.get("confirmed", False)
    atlas_far = row.get("atlas_far", False)
    return dict(primary=(ref, grid), common_primary=(ref and grid,) * 2,
                full_support=(clean, all_grid), common_full_support=(clean and all_grid,) * 2,
                confirmed_reference=(confirmed, False),
                confirmed_and_complete_grid=(confirmed and all_grid,) * 2,
                atlas_clearance=(ref and atlas_far, grid and atlas_far))


def bootstrap_counts():
    chosen = np.random.default_rng(841).integers(0, 12, size=(10_000, 12))
    weights = np.zeros((len(chosen), 12), dtype=np.int16)
    np.add.at(weights, (np.arange(len(chosen))[:, None], chosen), 1)
    return weights


def paired_interval(gains, labels, counts):
    """Exactly replicate all rows of every selected height band, including ties."""
    ordered = np.argsort(gains)
    mat = np.cumsum(counts[:, labels[ordered]], axis=1, dtype=np.int16)
    n = mat[:, -1]
    occupied = n != 0
    if len(gains) < 10 or len(set(labels)) < 4:
        return {"empty_draws": int((~occupied).sum())}
    n = n[occupied, None]
    matrix = mat[occupied]
    lower = np.sum(matrix <= (n - 1) // 2, axis=1)
    upper = np.sum(matrix <= n // 2, axis=1)
    x = gains[ordered]
    medians = .5 * (x[lower] + x[upper])
    lo, hi = np.quantile(medians, [.025, .975])
    return dict(gain_lo=float(lo), gain_hi=float(hi), empty_draws=int((~occupied).sum()))


def endpoint(split, population, endpoint_name, rows, counts):
    is_ref = endpoint_name == "distance"
    suffix = "_F0" if is_ref else "_r"
    tol = F0_TOL if is_ref else R_TOL
    b = np.array([r["band"] for r in rows], dtype=int)
    stable = dict(split=split, population=population, endpoint=endpoint_name,
                  n=len(rows), occupied_bands=len(set(b)))
    methods = (*METHODS, "public_mean") if is_ref else METHODS
    if not rows:
        return [{**stable, "method": k} for k in methods]
    result = []
    cand = np.asarray([r["candidate" + suffix] for r in rows])
    for key in methods:
        val = np.asarray([r[key + suffix] for r in rows], dtype=float)
        if not np.isfinite(val).all():
            raise ValueError(f"Missing prediction for {key}")
        info = {**stable, "method": key, "median": float(np.median(val))}
        if is_ref:
            p90 = float(np.quantile(val, .9))
            info.update(median_um=info["median"] * FINE_UM, p90=p90, p90_um=p90 * FINE_UM,
                        maximum=float(val.max()), worst_site=rows[int(val.argmax())]["site"],
                        gt1=int(sum(val > 1)), gt2=int(sum(val > 2)), gt4=int(sum(val > 4)))
        else:
            info.update(p10=float(np.quantile(val, .1)), minimum=float(val.min()),
                        worst_site=rows[int(val.argmin())]["site"])
        if key != "candidate":
            gains = (val - cand) if is_ref else (cand - val)
            info.update(paired_gain=float(np.median(gains)), candidate_wins=int(sum(gains > tol)),
                        ties=int(sum(abs(gains) <= tol)), candidate_losses=int(sum(gains < -tol)),
                        **paired_interval(gains, b, counts))
        result.append(info)
    return result


def tables(split, rows, weights):
    stats = []
    for name in subsets(rows[0]):
        for j, endpoint_name in enumerate(("distance", "grid")):
            if name == "confirmed_reference" and j == 1:
                continue
            subset = [r for r in rows if subsets(r)[name][j]]
            stats += endpoint(split, name, endpoint_name, subset, weights)
    reasons = {}
    for key in ("status", "grid_status", "D_storage", "F_storage", "D_support", "F2_support", "grid_D_all",
                "confirmation_status", *(k + "_all" for k in METHODS)):
        reasons[key] = dict(Counter(str(r.get(key, "unavailable")) for r in rows))
    categories = [r for r in stats if r["endpoint"] == "distance" and r["population"] == "primary"]
    primary = {r["method"]: r for r in categories}
    decisions = {}
    for key in ("official", "atlas"):
        comp, new = primary[key], primary["candidate"]
        decisions[key] = bool(comp["n"] > 0 and comp["median"] - new["median"] > F0_TOL
                              and comp["p90"] - new["p90"] > F0_TOL and comp["paired_gain"] > F0_TOL)
    total_source, total_shared = [sum(int(r.get(k, 0)) for r in rows) for k in ("n_source", "n_shared")]
    coverage = dict(attempted=len(rows), reasons=reasons, source_grid_samples=total_source,
                    common_grid_samples=total_shared, atlas_far=sum(r.get("atlas_far", False) for r in rows),
                    directional_checks=decisions)
    by_band = []
    for band in range(12):
        sub = [r for r in rows if r["band"] == band]
        if not sub:
            continue
        rec = dict(split=split, band=band, attempted=len(sub))
        for suffix, flag in (("_F0", "status"), ("_r", "grid_status")):
            x = [r for r in sub if r[flag] == "ok"]
            rec["n" + suffix] = len(x)
            if x:
                for k in ("official", "atlas", "candidate"):
                    v = np.array([r[k + suffix] for r in x])
                    rec[k + suffix + "_median"] = float(np.median(v))
                    if suffix == "_F0":
                        rec[k + "_F0_p90"] = float(np.quantile(v, .90))
                        rec[k + "_F0_max"] = float(max(v))
        by_band.append(rec)
    return stats, coverage, by_band


def save(out, by_split):
    weights = bootstrap_counts()
    stats, report, bands = [], {}, []
    for split, rows in by_split.items():
        per_method, coverage, heights = tables(split, rows, weights)
        stats.extend(per_method)
        report[split] = coverage
        bands.extend(heights)
        write_csv(out / (split + "_scores.csv"), rows)
    write_csv(out / "results.csv", stats)
    write_csv(out / "height_bands.csv", bands)
    (out / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                       encoding="utf8", newline="\n")
    return report
