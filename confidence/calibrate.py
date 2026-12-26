"""Rebuild the PHerc. 1447 support descriptors using only training and development data."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "2"

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from scrollphase.fit import fit_phase, fit_smooth, read_pairs
from scrollphase.model import wave_at, PARAMETERS, Transfer, ORIGINAL

from support import (CANDIDATES, SOURCE, STAGES, VOLUME, Features, read_csv,
                     write_csv, read_pinned, CANDIDATE_SHA, B_TO_C, K, PIN)


def crossfit(source, x, y, cc):
    """Five-fold out-of-fold disagreement before sampling the cubic lattice."""
    # Assign rows via a seeded shuffled repeating sequence to balance folds.
    folds = np.random.default_rng(1447).permutation(np.arange(len(x)) % 5)
    distances = np.full(len(x), np.nan)
    for j in range(5):
        fit, test = folds != j, folds == j
        a, b = x[fit], y[fit].copy()
        if source == "old":
            phase = fit_phase(a, b)
            b -= wave_at(a, phase)
        lin, residual = fit_smooth(a, b, cc[fit], source == "old")
        q = x[test]
        predicted = q @ lin[:3] + lin[3] + residual(q)
        if source == "old":
            predicted += wave_at(q, phase)
        distances[test] = np.linalg.norm(predicted - y[test], axis=1)
    if not np.all(np.isfinite(distances)):
        raise ValueError("Nonfinite cross-validation distances")
    return folds, distances


def anchors(training, out):
    for name in ("train.jsonl", "dense.jsonl"):
        read_pinned(training / name)
    tables = []
    for source in SOURCE:
        inputs = [training / "train.jsonl"]
        if source == "sharp":
            inputs.append(training / "dense.jsonl")
        x, y, cc = read_pairs(inputs, STAGES[source])
        if len(x) != {"sharp": 4429, "old": 953}[source]:
            raise ValueError("Unexpected accepted training size")
        folds, d = crossfit(source, x, y, cc)
        print(source, "training cross-fit median / p90 / maximum", np.quantile(d, [.5, .9, 1]), flush=True)
        for p, fold, miss in zip(x, folds, d):
            tables.append(dict(source=source, x=p[0], y=p[1], z=p[2], fold=fold,
                               heldout_distance=f"{miss:.10f}"))
    write_csv(out / "anchors.csv", tables)


def dev_rows(dev_file, archive, out):
    metadata = [json.loads(line) for line in read_pinned(dev_file).splitlines()]
    scores = {(d["source"], int(d["site_index"])): d for d in read_csv(archive, pinned=True)}
    data = []
    for r in metadata:
        src = r["source"]
        idx = r["site_index"]
        if r["split"] != "dev" or src not in SOURCE:
            raise ValueError("Only the development split may be used")
        row = scores[src, idx]
        if row["split"] != "dev" or row["status"] != r["status"] or int(row["band"]) != r["band"]:
            raise ValueError("Mismatched development observation")
        p = np.asarray(r["source_block_xyz"]) * 64 + 31.5
        data.append(dict(source=src, site_index=idx, band=r["band"], x=p[0], y=p[1], z=p[2],
                         status=r["status"], discrepancy=row["scrollphase"]))
    write_csv(out / "development.csv", data)


def develop(out):
    fields = Features(out)
    development = read_csv(out / "development.csv")
    metrics = []
    for source in SOURCE:
        rows = [r for r in development if r["source"] == source]
        x = np.array([[float(r[k]) for k in "xyz"] for r in rows])
        y = np.array([float(r["discrepancy"] or "nan") for r in rows])
        ok = np.isfinite(y)
        if len(rows) != 192 or ok.sum() != {"sharp": 181, "old": 192}[source]:
            raise ValueError("Development coverage changed")
        descript = fields.describe(source, x)
        for key in CANDIDATES:
            score = descript[key]
            cutoff = float(np.quantile(score, .75))
            caution = score >= cutoff
            low, high = y[ok & ~caution], y[ok & caution]
            metrics.append(dict(source=source, feature=key, dev_threshold=cutoff,
                                spearman=float(spearmanr(y[ok], score[ok]).statistic),
                                lower_n=len(low), upper_n=len(high), lower_median=np.median(low),
                                upper_median=np.median(high), lower_p90=np.quantile(low, .9),
                                upper_p90=np.quantile(high, .9), high_gt1=int(sum(high > 1)),
                                all_gt1=int(sum(y > 1))))
            print(source, key, "rho %.4f" % metrics[-1]["spearman"], "p90 %.3f / %.3f" %
                  (metrics[-1]["lower_p90"], metrics[-1]["upper_p90"]), flush=True)
    write_csv(out / "development_screen.csv", metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training", type=Path, required=True)
    ap.add_argument("--dev-reference", type=Path)
    ap.add_argument("--dev-scores", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    anchors(a.training, a.out)
    if a.dev_reference or a.dev_scores:
        if not (a.dev_reference and a.dev_scores):
            ap.error("Provide both development inputs or use the supplied development.csv")
        dev_rows(a.dev_reference, a.dev_scores, a.out)
    develop(a.out)
