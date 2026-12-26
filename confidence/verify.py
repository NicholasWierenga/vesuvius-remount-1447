"""Independent checks of released support scores, thresholds and summary counts."""
from __future__ import annotations

from support import HERE, SOURCE, SELECTED, read_csv
from query import release, report
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def require(ok, text):
    if not ok:
        raise ValueError(text)


def fvalues(rows, key):
    return np.asarray([float(r[key] or "nan") for r in rows])


def brute_stage(p, anchors, source):
    """No spatial index. Compute all pairwise distances in small batches."""
    rows = [r for r in anchors if r["source"] == source]
    x = np.column_stack([fvalues(rows, k) for k in "xyz"])
    err = fvalues(rows, "heldout_distance")
    weights = [1., 1., 2. if source == "sharp" else 1.]
    reference = []
    for lo in range(0, len(x), 128):
        d = cdist(x[lo:lo + 128] * weights, x * weights)
        reference.extend(np.partition(d, 24, axis=1)[:, 24])
    den = np.median(reference)
    scores, closest = [], []
    for lo in range(0, len(p), 128):
        q = p[lo:lo + 128]
        d = cdist(q * weights, x * weights)
        idx = np.argpartition(d, 23, axis=1)[:, :24]
        d24 = np.take_along_axis(d, idx, axis=1).max(axis=1)
        for i in np.flatnonzero((d <= d24[:, None]).sum(axis=1) > 24):
            # A single exact tie occurs at B evaluation site 980. Preserve
            # the original SciPy tie choice, while independently testing both.
            tied = np.flatnonzero(d[i] == d24[i])
            closer = np.flatnonzero(d[i] < d24[i])
            require(source == "sharp" and np.array_equal(tied, [3083, 3149])
                    and len(closer) == 23, "Unexpected neighbor tie")
            possibilities = [np.median(err[np.r_[closer, j]]) * np.sqrt(d24[i] / den) for j in tied]
            np.testing.assert_allclose(possibilities, [.20768977486088283, .20088493868563742], atol=1e-12)
            require(max(possibilities) < .25248590087507483, "Neighbor tie affects review priority")
            idx[i] = np.r_[closer, 3149]
            print("Verified both exact distance ties at B site 980. Priority stays ordinary.")
        scores.extend(np.median(err[idx], axis=1) * np.sqrt(d24 / den))
        closest.extend(cdist(q, x).min(axis=1))
    return np.array(scores), np.array(closest)


def verify():
    screen, decision = release()
    cases = read_csv(HERE / "audit_sites.csv")
    anchors = read_csv(HERE / "anchors.csv")
    strata = read_csv(HERE / "strata.csv")
    comp = read_csv(HERE / "comparison.csv")
    require(tuple(map(len, (cases, anchors, strata, comp))) == (1056, 5382, 12, 20), "Wrong cohort size")
    for source in SOURCE:
        rows = [r for r in cases if r["source"] == source]
        xyz = np.column_stack([fvalues(rows, k) for k in "xyz"])
        b = xyz if source == "sharp" else screen.features.model.recon.forward(xyz)
        score, nearest = brute_stage(b, anchors, "sharp")
        np.testing.assert_allclose(nearest, fvalues(rows, "d1_B"), atol=1e-10, rtol=0)
        if source == "old":
            a, nearest = brute_stage(xyz, anchors, "old")
            np.testing.assert_allclose(nearest, fvalues(rows, "d1_A"), atol=1e-10, rtol=0)
            score = np.sqrt(score**2 + (a * 8.640 / 8.139)**2)
        np.testing.assert_allclose(score, fvalues(rows, SELECTED), atol=1e-10, rtol=0)
        for split in ("eval", "reserve"):
            t = [r for r in rows if r["split"] == split]
            v = fvalues(t, "discrepancy")
            ok = np.isfinite(v)
            for entry in comp:
                if (entry["source"], entry["split"]) == (source, split):
                    rho = spearmanr(v[ok], fvalues(t, entry["descriptor"])[ok]).statistic
                    require(abs(rho - float(entry["spearman"])) < 1e-12, "Rank correlation differs")
            for label in ("ordinary", "review", "outside"):
                table = next(r for r in strata if r["source"] == source and r["split"] == split
                             and r["tier"] == label)
                sub = [r for r in t if r["tier"] == label]
                e = fvalues(sub, "discrepancy")
                g = fvalues(sub, "grid_r")
                require(int(table["attempts"]) == len(sub), "Stratum size differs")
                require(int(table["fft_failed"]) == np.isnan(e).sum(), "FFT failures differ")
                require(int(table["grid_failed"]) == np.isnan(g).sum(), "Grid failures differ")
                require(int(table["gt_one"]) == (e > 1).sum(), "One-voxel count differs")
                require(int(table["gt_half"]) == (e > .5).sum(), "Half-voxel count differs")
                require(int(table["gt_two"]) == (e > 2).sum(), "Two-voxel count differs")
                np.testing.assert_allclose([float(table[k]) for k in ("median", "p90", "maximum")],
                                           np.nanquantile(e, [.5, .9, 1]), atol=1e-12, rtol=0)
                if label != "outside":
                    cov = np.mean(e[np.isfinite(e)] <= float(table["dev_p90"]))
                    require(abs(cov - float(table["dev_p90_coverage"])) < 1e-12, "Coverage differs")
        print(source, "passed all-pairs distance, score, rank, count and coverage checks")
    require(not decision["sharp"]["display_dev_ranges"] and decision["old"]["display_dev_ranges"],
            "Incorrect range display policy")
    for name, point in (("20261223155235", [[6236, 3627, 10018], [1, 1, 1]]),
                        ("20250521151220", [[4171, 4171, 10000], [1, 1, 1]])):
        inside, outside = report(name, point)["points"]
        require(("development_group_only" in inside) == (name == "20250521151220"),
                "A withheld range escaped into query output")
        require(outside["screen"] == "outside" and outside["outside_reasons"]
                and "development_group_only" not in outside
                and "score_over_review_threshold" not in outside, "Outside guard failed")
    for bad in ([[1, 2, -1]], [[1, 2, np.nan]], [[8343, 1, 1]], [[1, 2]]):
        try:
            screen.describe("sharp", bad)
        except ValueError:
            continue
        raise ValueError("Invalid XYZ point was accepted")
    mesh = read_csv(HERE / "mesh_priority.csv")
    expected = [291464, 117360, 268853, 22522, 89]
    require([sum(int(r[k]) for r in mesh) for k in ("vertices", "holes", "ordinary", "review", "outside")]
            == expected, "Mesh totals changed")
    require(not any(int(r["tier_changes"]) for r in read_csv(HERE / "mesh_sensitivity.csv")),
            "Source and recovered coordinates gave different mesh tiers")
    print("Input and output guards and six-mesh totals passed.")


if __name__ == "__main__":
    verify()
