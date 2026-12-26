"""Extract or verify a compact numeric receipt. No per-site data are exported."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def select(d, keys):
    return {k: d[k] for k in keys.split() if k in d}


def endpoint(row, full):
    out = select(row, "attempted usable statuses")
    if full:
        out["methods"] = {
            k: select(v, "median p90 p10 above_one above_two")
            for k, v in row["methods"].items()
        }
    out["comparisons"] = {
        k: select(
            v,
            "median wins ties losses worst bands_present bands_positive ci24 ci12 above_1 above_2",
        )
        for k, v in row["comparisons"].items()
        if full or k == "scrollphase"
    }
    return out


def receipt(work):
    def f(k):
        return load(work / (k + ".json"))

    r = {k: f(k) for k in ("api", "oracle")}
    p = f("paired")
    for key in ("fft", "grid"):
        result = {}
        for name, group in [("all", p["splits"]), *p["sensitivity"].items()]:
            if name in (
                "disjoint_known_native",
                "disjoint_requested_native",
            ) and group == p["sensitivity"].get("disjoint_native"):
                continue
            result[name] = {
                k: endpoint(x[key], name == "all") for k, x in group.items()
            }
        r[key] = result
    r["support"] = {s: g["support"] for s, g in p["splits"].items()}
    normals = f("normals")
    r["normal"] = normals["populations"]["all"]
    r["normal"]["query_checks"] = normals["query_checks"]
    e = f("exposure")
    r["exposure"] = {
        k: {
            name: n
            for name, n in v.items()
            if name.startswith("keep_")
            or name == "rows"
            or name == "any_documented_whole_preview"
        }
        for k, v in e["cohorts"].items()
    }
    r["exposure"]["requested"] = select(
        e["logical_trace"], "status storage_reconciled requests cube_visits"
    )
    geo = f("geometry")
    r["geometry"] = {
        name: select(
            v["all"],
            "sites sites_any_nonpositive_det sites_any_undefined_axis sites_any_gt10deg sites_any_outside10pct sites_any_outside20pct median_site_median_signed_spacing_um p95_site_max_angle_deg p95_site_max_abs_spacing_error_pct",
        )
        for name, v in geo["routes"].items()
    }
    tx = f("texture")
    r["texture"] = select(tx, "attempted patches_with_any_flag support")
    for metric, subsets in tx["endpoints"].items():
        dest = r["texture"][metric] = {}
        for cohort, v in subsets.items():
            if cohort in (
                "disjoint_known_native",
                "disjoint_requested_native",
            ) and v == subsets.get("disjoint_native"):
                continue
            if metric != "V" and cohort != "all":
                continue
            out = dest[cohort] = select(v, "attempts paired means unavailable")
            out["comparisons"] = {
                key: x
                for key, x in v.get("comparisons", {}).items()
                if cohort == "all" or key == "scrollphase"
            }
    return r


def check(a, b, field="root"):
    if type(a) is not type(b):
        raise ValueError("Type mismatch at " + field)
    if isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError("Missing or extra keys at " + field)
        return sum(check(a[k], v, field + "." + k) for k, v in b.items())
    if isinstance(b, list):
        if len(a) != len(b):
            raise ValueError("Different lengths at " + field)
        return sum(
            check(x, y, field + f"[{i}]")
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        )
    if isinstance(b, float):
        if not (math.isfinite(a) and math.isclose(a, b, rel_tol=0, abs_tol=1e-7)):
            raise ValueError("Numeric mismatch at " + field)
    elif a != b:
        raise ValueError("Mismatch at " + field)
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--rebuild-work", type=Path, help="Verify against a fresh, audited fit")
    p.add_argument("--lock-sha256", help="SHA-256 printed by that fit")
    args = p.parse_args()
    if bool(args.rebuild_work) != bool(args.lock_sha256):
        p.error("Supply both --rebuild-work and --lock-sha256, or neither")
    actual = receipt(args.work)
    expected = load(HERE / "validation.json")
    if args.rebuild_work:
        from rebuild import audit
        _, _, _, identity = audit(args.rebuild_work, args.lock_sha256)
        # The fitted arrays, logical window multiset and decoded blocks must
        # match the study first. Bind the four file receipts to this execution.
        expected["api"].update(identity)
        print("Verified rebuilt fit, windows and block requests", identity)
    print("Fields verified", check(actual, expected))
