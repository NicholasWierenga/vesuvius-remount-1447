"""Report experimental inspection priority for one or more PHerc. 1447 source XYZ points."""
from __future__ import annotations

from support import HERE, SOURCE, VOLUME, SELECTED, Screen
from audit import validate_release
import argparse
from hashlib import sha256
import json

import numpy as np


DECISION_SHA = "49092522e4f76442e8ca62ea88e675eb5ec78ec38ba9ad754c32960be88902f0"


def release():
    validate_release()
    b = (HERE / "decision.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(b).hexdigest() != DECISION_SHA:
        raise ValueError("The retrospective utility decision differs from the frozen release")
    return Screen(), json.loads(b)


def explain(screen, source, p, f, j):
    why = []
    if not f["destination_in_bounds"][j]:
        why.append("target_out_of_bounds")
    places = {"sharp": p} if source == "sharp" else {
        "old": p, "sharp": screen.features.model.recon.forward(p[None, :])[0]}
    for name, q in places.items():
        s = screen.features.stages[name]
        frame = "B" if name == "sharp" else "A"
        if np.any((q[:2] < 256) | (q[:2] > 7999)):
            why.append(f"{frame}_outside_xy_guard")
        if not s.zlo <= q[2] <= s.zhi:
            why.append(f"{frame}_outside_z_guard")
        if f["radius_" + frame][j] > s.rmax:
            why.append(f"{frame}_outside_training_radius")
    for k, maxval in screen.limits[source]["maximum"].items():
        if f[k][j] > maxval:
            why.append(f"{k}_above_development_maximum")
    return why


def report(source_id, points):
    source = {VOLUME[k]: k for k in SOURCE}.get(source_id)
    if source is None:
        raise ValueError("Only original and sharper source IDs are supported")
    screen, decision = release()
    pts = np.asarray(points, dtype=float)
    if not len(pts) or len(pts) > 4096:
        raise ValueError("Supply 1 to 4096 source points per call")
    f = screen.describe(source, pts)
    d = decision[source]
    results = []
    for j, p in enumerate(pts):
        tier = str(f["tier"][j])
        record = dict(xyz=p.tolist(), screen=tier if d["review_cue"] else "geometry_only",
                      outside_reasons=explain(screen, source, p, f, j))
        for frame in ("A", "B") if source == "old" else ("B",):
            dist = float(f[f"d1_{frame}"][j])
            record[f"nearest_{frame}_anchor_source_voxels"] = round(dist, 3)
            record[f"nearest_{frame}_anchor_um"] = round(dist * 8.640, 2)
        if tier != "outside" and d["review_cue"]:
            record["score_over_review_threshold"] = round(
                float(f[SELECTED][j]) / screen.limits[source]["threshold"][SELECTED], 6)
            if d["display_dev_ranges"]:
                ref = screen.strata[source][tier]
                record["development_group_only"] = dict(n=ref["n"],
                    median_discrepancy_C_voxels=round(ref["median"], 3),
                    p90_discrepancy_C_voxels=round(ref["p90"], 3))
        results.append(record)
    return dict(source_id=source_id, coordinate_level=0,
                interpretation="Experimental inspection order. Ordinary sites can still miss. "
                "These descriptors cannot verify CT support or sheet identity.",
                numerical_context=("Group summaries describe development sites only."
                                   if d["display_dev_ranges"] else
                                   "Development ranges withheld after the calibration check."),
                points=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", choices=list(VOLUME.values()), required=True)
    parser.add_argument("--xyz", type=float, action="append", nargs=3, required=True,
                        metavar=("X", "Y", "Z"), help="A level-zero point, repeatable")
    args = parser.parse_args()
    print(json.dumps(report(args.source_id, args.xyz), indent=2, allow_nan=False))
