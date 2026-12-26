"""Score fixed Reader v3 mirror outputs on the original four mask crops."""

import argparse
import json
from pathlib import Path

import numpy as np
from metrics import bootstrap, histograms, labels, measures, quantize
from render import PANELS, TARGETS

# The first comparison is the original 99 keV check. Others are descriptive.
PAIRS = (
    ("phase", "new99"),
    ("hybrid", "new99"),
    ("phase", "hybrid"),
    ("harmos", "vctomo"),
    ("harmos", "old"),
    ("vctomo", "old"),
    ("hybrid", "harmos"),
    ("phase", "vctomo"),
)


def vector(x):
    return np.round(np.asarray(x, dtype=float), 9).tolist()


def paired(d):
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return [vector(lo), vector(hi)]


def evaluate(data, maps):
    result = {
        "metrics": [
            "AUROC",
            "average_precision",
            "false_positive_fraction_at_80pct_recall",
        ],
        "draws": 2000,
        "block": 256,
        "panels": {},
        "means": {},
    }
    scores = {}
    boot = {}
    for i, p in enumerate(PANELS):
        ink, mask = labels(data, p)
        record = result["panels"][p] = {
            "reviewed": int(mask.sum()),
            "positive": int(ink[mask].sum()),
            "negative": int((~ink & mask).sum()),
            "scores": {},
            "all_zero": {},
        }
        scores[p], boot[p] = {}, {}
        for method in TARGETS:
            raw = np.load(
                maps / f"{p}-{method}-384-0.npy", mmap_mode="r", allow_pickle=False
            )
            if raw.dtype != np.float32 or raw.shape != (4, *ink.shape):
                raise ValueError(
                    f"{p} {method}: need four native, inverse-flipped views"
                )
            q = quantize(raw.mean(0))
            h = histograms(ink, mask, q)
            scores[p][method] = measures(h.sum(0))
            record["scores"][method] = vector(scores[p][method])
            record["occupied_blocks"] = len(h)
            boot[p][method] = bootstrap(h, seed=i)
            ct = np.load(data / f"{p}-{method}.npy", mmap_mode="r", allow_pickle=False)
            if ct.shape != (28, *ink.shape) or ct.dtype != np.uint8:
                raise ValueError(f"{p} {method}: unexpected surface stack")
            record["all_zero"][method] = int(np.sum(mask & (ct.max(0) == 0)))
        print(p, "AUROC", {k: round(v[0], 6) for k, v in scores[p].items()}, flush=True)
    ids = list(PANELS)
    for label, group in (("all", ids), ("w058", ids[:2]), ("w060", ids[2:])):
        avg = {k: np.mean([scores[p][k] for p in group], axis=0) for k in TARGETS}
        summary = result["means"][label] = {
            "scores": {k: vector(v) for k, v in avg.items()},
            "comparisons": {},
        }
        for a, b in PAIRS:
            delta = np.mean([boot[p][a] - boot[p][b] for p in group], axis=0)
            summary["comparisons"][a + " minus " + b] = {
                "delta": vector(avg[a] - avg[b]),
                "paired_95pct": paired(delta),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("maps", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.data, args.maps)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(report["means"]["all"]["comparisons"]["phase minus new99"])
