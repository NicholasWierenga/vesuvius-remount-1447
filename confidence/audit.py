"""Retrospective audit of the frozen point support rule. No CT or fitting."""
from __future__ import annotations

from support import (HERE, SOURCE, COMPARE, SELECTED, Screen, read_csv, write_csv,
                     read_pinned, PIN)
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr


PIN.update({
    "eval_errors.csv": "0c4cda95395cb80f9497e5e2cee5ab890154b691368ed5cc008c7240ab138312",
    "eval_grid.csv": "fd04970d003cbacaf0fbb399f66369156eb1d35e021e68008446857127ed49e3",
    "reserve_errors.csv": "e7c7c01eda84e64f12ec71bb817eb9b5372ed96817c895c975a449dc54b8fab6",
    "reserve_grid.csv": "f12e4f1fb2e6ed844f1714f1781677d8d4c2e93b3118fa664838c509f6a10c5f",
    "eval.jsonl": "a2b1f95a6c73626112c12afd2d0f370c106b9d4c12b51504342ee584e7aec92a",
    "reserve.jsonl": "cc6274fd01193dd72906404801f690ea88e4b508bcef6e0d9ae81f838c3136d8",
    "FREEZE.md": "1a29194a5039bbd3354bc80d97dfeea82131c26f4dbadfb867c9cb0fe7cf9fd3",
})


def validate_release():
    frozen = read_pinned(HERE / "FREEZE.md").decode("utf8")
    for line in frozen.splitlines():
        if line.startswith("| ") and (".py |" in line or ".csv |" in line):
            name, digest = [part.strip() for part in line.split("|")[1:3]]
            data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Frozen file changed: {name}")


def load_group(folder, split, source):
    def index(data):
        return {int(r["site_index"]): r for r in data if r["source"] == source}
    refs = index(json.loads(row) for row in read_pinned(folder / (split + ".jsonl")).splitlines())
    fft, grid = [index(read_csv(folder / (split + k + ".csv"), pinned=True)) for k in ("_errors", "_grid")]
    expected = 336 if split == "eval" else 192
    if len(refs) != expected or not refs.keys() == fft.keys() == grid.keys():
        raise ValueError("Site identity mismatch")
    full = []
    for i in sorted(refs):
        r, f, g = refs[i], fft[i], grid[i]
        if (not r["split"] == g["split"] == f["split"] == split or r["status"] != f["status"]
                or not int(g["band"]) == int(f["band"]) == r["band"]):
            raise ValueError("Site metadata mismatch")
        full.append(dict(source=source, split=split, band=r["band"], site_index=i,
                         fft_status=f["status"], grid_status=g["status"], discrepancy=f["scrollphase"],
                         grid_r=g["scrollphase"]))
    centers = np.asarray([refs[r["site_index"]]["source_block_xyz"] for r in full]) * 64 + 31.5
    exact = np.asarray([refs[r["site_index"]]["source_xyz"] for r in full if r["fft_status"] == "ok"])
    return full, centers, exact


def bootstrap(values, score, band, group):
    """Resample whole bands and assign average ranks to all bootstrap ties."""
    pools = [np.flatnonzero(band == k) for k in range(24)]
    picks = np.random.default_rng(1447).integers(0, 24, size=(2000, 24))
    values_boot = []
    for sample in picks:
        q = np.concatenate([pools[k] for k in sample])
        ranked = rankdata(np.stack([values[q], score[q]]), axis=1)
        a, b = ranked - ranked.mean(axis=1, keepdims=True)
        rho = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
        up, low = [values[q[group[q] == name]] for name in ("review", "ordinary")]
        if len(up) and len(low):
            values_boot.append((rho, np.quantile(up, .9) - np.quantile(low, .9)))
    if len(values_boot) != len(picks):
        raise ValueError("Missing tier in a bootstrap replicate")
    return np.quantile(values_boot, [.025, .975], axis=0)


def mask_stat(group, values, ok, key):
    t = values[(group == key) & ok]
    if not len(t):
        return dict(n=0)
    return dict(n=len(t), median=np.median(t), p90=np.quantile(t, .90), maximum=max(t),
                gt_half=int(np.sum(t > .5)), gt_one=int(np.sum(t > 1)), gt_two=int(np.sum(t > 2)),
                rate_half=np.mean(t > .5), rate_one=np.mean(t > 1))


def summarize_group(screen, source, split, rows, centers, exact):
    f = screen.describe(source, centers)
    y = np.asarray([float(r["discrepancy"] or "nan") for r in rows])
    g = np.asarray([float(r["grid_r"] or "nan") for r in rows])
    b = np.asarray([r["band"] for r in rows])
    ok = np.isfinite(y)
    secondary = screen.describe(source, exact)
    group = f["tier"]
    result = []
    for key in COMPARE:
        levels = screen.assign(source, f, key)
        d = dict(source=source, split=split, descriptor=key, attempts=len(rows),
                 accepted=int(ok.sum()), spearman=spearmanr(f[key][ok], y[ok]).statistic,
                 review_or_outside=int(np.sum(levels != "ordinary")),
                 burden=np.mean(levels != "ordinary"))
        for name in ("ordinary", "review", "outside"):
            d.update({name + "_" + k: v for k, v in mask_stat(levels, y, ok, name).items()})
        if key == SELECTED:
            intervals = bootstrap(y[ok], f[key][ok], b[ok], levels[ok])
            d.update(rho_lo=intervals[0, 0], rho_hi=intervals[1, 0],
                     p90_difference=d["review_p90"] - d["ordinary_p90"],
                     diff_lo=intervals[0, 1], diff_hi=intervals[1, 1],
                     exact_spearman=spearmanr(secondary[key], y[ok]).statistic,
                     exact_tier_changes=int(np.sum(secondary["tier"] != levels[ok])),
                     max_center_offset=float(np.max(np.linalg.norm(centers[ok] - exact, axis=1))))
        result.append(d)
    tiers = []
    for tier in ("ordinary", "review", "outside"):
        sel = group == tier
        t = y[sel & ok]
        grid = g[sel & np.isfinite(g)]
        causes = Counter(r["fft_status"] for r, keep in zip(rows, sel) if keep)
        grid_causes = Counter(r["grid_status"] for r, keep in zip(rows, sel) if keep)
        row = dict(source=source, split=split, tier=tier, attempts=int(sel.sum()),
                   fft_failed=int(sel.sum() - len(t)), grid_failed=int(sel.sum() - len(grid)),
                   **mask_stat(group, y, ok, tier))
        for k in ("boundary_peak", "weak_peak", "ambiguous", "local_disagreement"):
            row[k] = causes[k]
        for k in ("too_few", "low_contrast"):
            row[k] = grid_causes[k]
        if len(grid):
            row.update(grid_n=len(grid), grid_median_r=np.median(grid), grid_min_r=np.min(grid))
        if len(t):
            at = np.flatnonzero(sel & ok)[np.argmax(t)]
            row["worst_site"] = rows[at]["site_index"]
        if tier != "outside":
            reference = screen.strata[source][tier]
            row.update(dev_n=reference["n"], dev_p90=reference["p90"],
                       dev_rate_half=reference["rate_half"], dev_rate_one=reference["rate_one"],
                       dev_p90_coverage=np.mean(t <= reference["p90"]),
                       rate_half_gap=np.mean(t > .5) - reference["rate_half"])
        tiers.append(row)
    j = 0
    for i, (r, center) in enumerate(zip(rows, centers)):
        r.update(dict(zip("xyz", center)))
        for k in (*COMPARE, "d1_A", "d1_B", "d24_A", "d24_B", "radius_A", "radius_B", "envelope", "tier"):
            if k in f:
                r[k] = f[k][i]
        if ok[i]:
            r.update(exact_tier=secondary["tier"][j], exact_score=secondary[SELECTED][j])
            j += 1
    chosen = result[-1]
    tests = {
        "rho": chosen["spearman"] >= .2,
        "n": min(chosen["ordinary_n"], chosen["review_n"]) >= 20,
        "tail": chosen["review_p90"] >= 1.2 * chosen["ordinary_p90"],
        "frequency": chosen["review_rate_half"] > chosen["ordinary_rate_half"],
        "burden": .10 <= chosen["burden"] <= .45,
        "coverage": all(.8 <= r["dev_p90_coverage"] <= .975 for r in tiers[:2]),
        "calibration": all(abs(r["rate_half_gap"]) <= .10 for r in tiers[:2]),
    }
    return rows, result, tiers, {k: bool(v) for k, v in tests.items()}


def audit(folder, out):
    validate_release()
    screen = Screen()
    rows, comp, tiers, decision = [], [], [], {}
    for s in SOURCE:
        tests = {}
        for sp in ("eval", "reserve"):
            point, summary, group, tests[sp] = summarize_group(screen, s, sp, *load_group(folder, sp, s))
            rows.extend(point)
            comp.extend(summary)
            tiers.extend(group)
            print(s, sp, "rho", round(summary[-1]["spearman"], 3), "checks", tests[sp])
        cue = all(v for d in tests.values() for k, v in d.items() if k not in {"coverage", "calibration"})
        reference = all(v for d in tests.values() for v in d.values())
        decision[s] = dict(review_cue=cue, display_dev_ranges=reference, checks=tests)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("audit_sites", rows), ("comparison", comp), ("strata", tiers)):
        write_csv(out / (name + ".csv"), table)
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--results", type=Path, required=True)
    arg.add_argument("--out", type=Path, default=HERE)
    a = arg.parse_args()
    audit(a.results, a.out)
