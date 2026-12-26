"""Check aggregate profile tables from the surface benchmark without opening scans."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(summary, point):
    """Check denominators, equal-grid weighting, matched support and physical units."""
    tables = summary["contrasts"]
    attempted = point["attempted"]
    primary = summary["main"]
    reasons = summary["reference_reasons"]
    require(sum(reasons.values()) == attempted, "Reference attempt count differs")
    require(reasons["ok"] == point["eligible"], "Reference acceptance count differs")
    require(0 <= summary["positive_reference_grid"] <= attempted, "Invalid positive grid count")

    for name in primary:
        reasons_for_map = summary["profile_reasons"][name]
        require(sum(reasons_for_map.values()) == attempted, "Profile attempt count differs")
        require(reasons_for_map["ok"] == tables["main_rays"]["coverage"][name],
                "Map coverage differs from its zero-shift eligibility")

    for suffix, scope in (("", "all"), ("_positive", "strict")):
        fixed = tables["main_rays"+suffix]
        lag = tables["main_lag"+suffix]
        canonical = tables["canonical_intersection_rays"+suffix]
        shifted = tables["F0/4_rays"+suffix]
        require(canonical["n_by_segment"] == shifted["n_by_segment"],
                "Origin sensitivity must use equal grid counts")
        require(canonical["n"] == shifted["n"] <= fixed["n"],
                "Origin sensitivity must use joint support")
        require(lag["n"] <= point["eligible"], "Too many lag references")
        if suffix:
            require(lag["n"] <= summary["positive_reference_grid"],
                    "Lag count exceeds positive grid coverage")
        else:
            require(lag["n"] == reasons["ok"], "An accepted reference has been omitted")

        for table in (fixed, lag, canonical, shifted):
            n = table["n"]
            require(table["attempted"] == attempted, "Attempt counts differ")
            require(sum(table["n_by_segment"].values()) == n, "Inconsistent grid counts")
            for name in primary:
                result = table["methods"][name]
                require(n <= table["coverage"][name] <= attempted, "Invalid coverage")
                require(sum(result[k] for k in ("wins", "losses", "ties")) == n,
                        "Paired outcomes fail to add up")
                require(math.isclose(result["equal_mesh_mean"], mean(result["segment_means"].values()),
                                     abs_tol=1e-12, rel_tol=1e-12), "Grid averages differ")

        for name in primary:
            values = lag["methods"][name]
            actual = point[scope][name]
            require(lag["n"] == actual["n"], "Point comparison size differs")
            for metric in ("median", "p90"):
                require(math.isclose(values[metric] * 9.612, actual[metric],
                                     abs_tol=1e-10, rel_tol=1e-10), "F2 unit conversion differs")
        require(point[scope]["midpoint"]["n"] == lag["n"], "Different midpoint cohort")

    for metric in ("rays", "lag"):
        require(tables["main_"+metric+"_positive"]["n"] <= tables["main_"+metric]["n"],
                "Positive support grew the cohort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("mean_point", type=Path)
    args = parser.parse_args()
    verify(json.loads(args.summary.read_bytes()), json.loads(args.mean_point.read_bytes()))
    print("Profile counts, means, paired totals and unit conversions agree.")


if __name__ == "__main__":
    main()
