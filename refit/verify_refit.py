"""Check aggregate evidence or compare it against a complete private replay."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "replay_summary.json": "replay/replay.json",
    "height_summary.json": "heights.json",
    "profile_summary.json": "profiles.json",
    "overlap_summary.json": "exposure/summary.json",
    "texture_summary.json": "texture_summary.json",
    "external48_summary.json": "external48.json",
    "opponent_summary.json": "opponent.json",
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def compare(actual, reference, path="value"):
    require(type(actual) is type(reference), f"Different type at {path}")
    if isinstance(reference, dict):
        require(set(actual) == set(reference), f"Different keys at {path}")
        return sum(compare(actual[k], v, path + "." + k) for k, v in reference.items())
    if isinstance(reference, list):
        require(len(actual) == len(reference), f"Different list length at {path}")
        return sum(
            compare(a, b, f"{path}[{i}]")
            for i, (a, b) in enumerate(zip(actual, reference))
        )
    if isinstance(reference, float):
        require(
            math.isfinite(reference)
            and math.isfinite(actual)
            and math.isclose(actual, reference, rel_tol=0, abs_tol=1e-8),
            f"Different number at {path}",
        )
    else:
        require(reference == actual, f"Different value at {path}")
    return 1


def checks():
    refs = {file: json.loads((HERE / file).read_bytes()) for file in FILES}
    score = refs["replay_summary.json"]
    texture = refs["texture_summary.json"]
    overlap = refs["overlap_summary.json"]
    upstream = refs["opponent_summary.json"]
    height = refs["height_summary.json"]
    require(
        score["exact_fit"] and score["exact_read_boxes"],
        "Reference fit or native boxes changed",
    )
    require(
        score["canonical_fit_sha256"]
        == texture["canonical_frozen_json"]
        == upstream["frozen_canonical_sha256"]
        == overlap["fit_sha256"],
        "Different fitted maps",
    )
    require(
        score["sorted_footprints_sha256"] == overlap["trace_sha256"],
        "Different fit reads",
    )
    for split, total, n, g in (("eval", 336, 319, 334), ("reserve", 192, 175, 190)):
        row = score["splits"][split]
        require(
            row["attempts"] == total
            and row["fft_usable"] == n
            and row["grid_usable"] == g,
            split,
        )
        require(sum(row["fft"].values()) == total == sum(row["grid"].values()), split)
        for k, count in (("fft", n), ("grid", g)):
            stat = height["splits"][split][k]
            p = stat["paired"]
            require(
                stat["usable"] == count == p["wins"] + p["ties"] + p["losses"],
                split + k,
            )
    require(
        refs["profile_summary.json"]["all"]["usable"] == score["profile_usable"] == 513,
        "Profile checks",
    )
    require(
        refs["external48_summary.json"]["subsets"]["all"]["n"] == 48, "External matches"
    )
    require(
        upstream["all"]["attempted"] == 80
        and upstream["all"]["shift_B_voxels"]["n"] == 77,
        "Opponent coverage",
    )
    for metric in ("V", "T", "raw"):
        for population, n in (
            ("all", 1536),
            ("strict", 1208),
            ("eligible_disjoint", 1534),
            ("strict_disjoint", 1206),
        ):
            group = texture["metrics"][metric][population]
            for name, row in group["comparisons"].items():
                left, right = name.split(" minus ")
                require(
                    group["kept"] == n == row["wins"] + row["ties"] + row["losses"],
                    population,
                )
                require(
                    abs(group["means"][left] - group["means"][right] - row["delta"])
                    < 1e-12,
                    "Invalid texture contrast",
                )
    return refs


def verify(work=None):
    refs = checks()
    if work is None:
        print(
            "Internal checks passed on seven aggregate reports. No local replay supplied."
        )
        return
    for file, name in FILES.items():
        raw = json.loads((work / name).read_bytes())
        if file == "replay_summary.json":
            # Thread scheduling can change the order of equivalent read requests.
            # Require the exact sorted multiset digest, including all duplicates.
            raw.pop("canonical_footprints_sha256")
            refs[file].pop("canonical_footprints_sha256")
        print(file, compare(raw, refs[file], file), "fields verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path)
    verify(cli.parse_args().work)
