"""Check the aggregate fairfit tables offline, optionally against a new local replay."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"
KEYS = {
    "fit_settings": ("group",),
    "performance": ("group", "split", "population", "method"),
    "paired": ("group", "split", "population", "baseline", "comparison"),
    "geometry": ("group", "split", "population"),
    "draw_summary": ("split", "quantity"),
}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def tables(folder):
    result = {}
    for name, fields in KEYS.items():
        with (folder / (name + ".csv")).open(newline="", encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        lookup = {tuple(row[k] for k in fields): row for row in rows}
        check(len(lookup) == len(rows), f"Duplicate {name} record")
        result[name] = lookup
    return result


def audit(folder=EVIDENCE):
    data = tables(folder)
    info = json.loads((folder / "accounting.json").read_bytes())
    check((info["attempted"], info["accepted"]) == (528, 494), "Wrong reference counts")
    check(
        info["direct_inputs"] and info["available_exclusions"], "Missing direct control"
    )
    check(len(data["fit_settings"]) == 26, "Missing fits")
    for rec in data["fit_settings"].values():
        n = 4429 if rec["group"] == "dense4429" else 216
        check(
            int(rec["supplied"]) == int(rec["retained"]) == n,
            "Different retained landmarks",
        )
        check(0 < float(rec["stiffness"]) <= 1000, "Invalid stiffness")
    check(
        len({r["input_sha256"] for r in data["fit_settings"].values()}) == 26,
        "Repeated calibration draw",
    )
    check(
        len(data["performance"]) == 192 and len(data["paired"]) == 96,
        "Incorrect summary counts",
    )
    check(
        len(data["geometry"]) == 60 and len(data["draw_summary"]) == 10,
        "Missing comparisons",
    )
    for name in ("performance", "paired", "geometry"):
        for row in data[name].values():
            lost = {"all": (0, 0), "exclude_native": (5, 1), "exclude_1_2_8": (82, 40)}[
                row["population"]
            ]
            accepted = {
                "all": (319, 175),
                "exclude_native": (314, 174),
                "exclude_1_2_8": (240, 139),
            }[row["population"]]
            j = ("eval", "reserve").index(row["split"])
            n = int(row["n"])
            check(
                n == accepted[j] and int(row["attempts"]) + lost[j] == (336, 192)[j],
                "Unexpected sample size",
            )
            if name == "performance":
                check(
                    0
                    <= float(row["median"])
                    <= float(row["p90"])
                    <= float(row["maximum"]),
                    "Invalid quantiles",
                )
                check(
                    0 <= int(row["gt2"]) <= int(row["gt1"]) <= n,
                    "Threshold order failed",
                )
            if name == "paired":
                check(
                    sum(int(row[k]) for k in ("wins", "ties", "losses")) == n,
                    "Win/loss counts differ",
                )
                check(
                    int(row["positive_bands"]) <= int(row["occupied_bands"]) == 24,
                    "Wrong band count",
                )
                if not row["group"].startswith("draw"):
                    check(
                        float(row["low"]) <= float(row["high"]),
                        "Reversed percentile interval",
                    )
    for split in ("eval", "reserve"):
        for q in ("bend", "uniform", "affine", "nearest_B", "paired_gain"):
            z = []
            for j in range(24):
                idx = (f"draw{j:02d}", split, "all")
                if q == "nearest_B":
                    v = data["geometry"][idx]["median_B"]
                elif q == "paired_gain":
                    v = data["paired"][(*idx, "bend", "uniform")]["median_gain"]
                else:
                    v = data["performance"][(*idx, q)]["median"]
                z.append(float(v))
            expected = [
                min(z),
                *statistics.quantiles(z, n=4, method="inclusive"),
                max(z),
            ]
            summary = data["draw_summary"][split, q]
            check(int(summary["draws"]) == 24, "Missing random subsets")
            for field, val in zip(
                ("minimum", "q25", "median", "q75", "maximum"), expected, strict=True
            ):
                check(
                    abs(float(summary[field]) - val) < 1e-10,
                    "Subsampling summary changed",
                )
    return data


def compare(folder, evidence=EVIDENCE):
    expected = audit(evidence)
    replay = tables(folder)
    results = json.loads((folder / "accounting.json").read_bytes())
    full = results["direct_inputs"]
    check((results["attempted"], results["accepted"]) == (528, 494), "Incorrect total")
    check(results["groups"] == (26 if full else 25), "Unexpected replay scope")
    check(
        results["reasons"]
        == json.loads((evidence / "accounting.json").read_bytes())["reasons"],
        "Rejections changed",
    )
    for name, d in expected.items():
        if not full:
            d = {
                k: r
                for k, r in d.items()
                if r.get("population", "all") == "all"
                and r.get("group", "")
                not in ("direct216", "change_bend", "change_uniform")
            }
        check(set(d) == set(replay[name]), f"Missing or extra {name} rows")
        for k, row in d.items():
            observed = replay[name][k]
            check(set(row) == set(observed), f"Different {name} columns")
            for key, cell in row.items():
                if cell == observed[key]:
                    continue
                try:
                    matches = math.isclose(
                        float(cell), float(observed[key]), rel_tol=0.0, abs_tol=1.0e-7
                    )
                except ValueError:
                    matches = False
                check(matches, f"Difference in {name}{k} {key}")
    return "all 26 fits" if full else "25 fits using public inputs"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--scores", type=Path, help="Optional output directory from score_fairfit.py"
    )
    args = ap.parse_args()
    if args.scores:
        print("Replay matched the aggregate evidence for", compare(args.scores))
    else:
        audit()
        print(
            "Verified aggregate counts and quantiles for all 26 fits and both original splits."
        )
