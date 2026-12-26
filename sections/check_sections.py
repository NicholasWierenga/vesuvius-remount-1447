"""Optional offline cross-check using the original benchmark grid and all maps.

Requires the complete pinned comparator cache, which includes upstream code.
The ordinary figure replay requires only three comparator JSON files.
"""
from sections import (METHODS, PLANES, Maps, arguments, check, corr,
                      decode_block, pinned, points, rows)
from hashlib import sha256
import json

import numpy as np
from scipy.ndimage import map_coordinates

from scrollphase.compare import Comparisons, grid_for_site


def audit(args):
    data = json.loads((args.out / "ct_sections.json").read_bytes())
    for fig in data["figures"]:
        check(sha256((args.out / fig["filename"]).read_bytes()).hexdigest() == fig["sha256"],
              "Figure differs from the generated manifest")
    sites = json.loads(pinned(args.sites))
    refs = rows(args.scores / "eval.jsonl")
    benchmark, demo = Comparisons(args.cache), Maps(args.cache)
    check([r["site_index"] for r in data["records"]] == [631, 635, 991, 915], "Site selection changed")
    for rec in data["records"]:
        i = rec["site_index"]
        s, ref = sites[i], refs[i]
        b = decode_block(args.cache, "sharp", s["sharp"], ref["source_sha256"])
        c = decode_block(args.cache, "dec", s["dec"], ref["target_sha256"])
        orig, _ = grid_for_site(s, "sharp", b, benchmark)
        mid = np.asarray(rec["center_B_xyz"])
        check(np.array_equal(orig, points(mid, "grid")), "The benchmark grid center differs")
        for name in (*PLANES, "grid"):
            q = points(mid, name)
            pred = benchmark.predict(q, "sharp")
            for ours, key in zip(demo.predict(q), METHODS):
                check(np.allclose(ours, pred[key], rtol=0, atol=1e-9), "Coordinate prediction changed")
            shifted = {k: xyz - np.asarray(s["dec"]) * 64 for k, xyz in pred.items()}
            check(all(np.all((xyz >= 0) & (xyz <= 63)) for xyz in shifted.values()),
                  "Sample falls outside the common support of the benchmark maps")
            source = b[tuple((q - np.asarray(s["sharp"]) * 64)[:, ::-1].T)]
            for key, metric in zip(METHODS, ("baseline_r", "direct_r")):
                target = map_coordinates(c.astype("f4"), shifted[key][:, ::-1].T, order=1, prefilter=False)
                check(abs(corr(source, target) - rec[name][metric]) < 1e-10, "Section correlation changed")
        print(f"Site {i} passed the grid, common support, coordinate and intensity checks.")


if __name__ == "__main__":
    audit(arguments())
