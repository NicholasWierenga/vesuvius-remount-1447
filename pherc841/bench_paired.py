"""Synthetic paired-label benchmark. Supply the offline release and paired helper via PYTHONPATH."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from model841 import load_model
from nonlinear_labels import pull_labels
from paired_labels841 import D0_SHAPE, F0_SHAPE, pull_pair


class Markers:
    """One-based unique address IDs, generated lazily for bounded read rectangles."""
    dtype = np.dtype("int64")
    shape = D0_SHAPE

    def __init__(self, ignored):
        self.ignored = ignored
        self.boxes = []

    def __getitem__(self, box):
        lo = np.array([s.start for s in box])
        hi = np.array([s.stop for s in box])
        if (lo < 0).any() or (hi > self.shape).any() or np.prod(hi-lo) > 2**21:
            raise ValueError("Unexpected source request")
        self.boxes.append(np.stack((lo, hi)))
        z, y, x = [np.arange(s.start, s.stop, dtype="i8") for s in box]
        value = (z[:,None,None]*self.shape[1] + y[None,:,None])*self.shape[2] + x + 1
        if self.ignored:
            # Keep actual zero markers distinct from ignored ones.
            value = np.where(value % 13 == 0, -1, np.where(value % 17 == 0, 0, value))
        return value


def trial(model, start, shape, level, method, ignored):
    labels = Markers(ignored)
    options = dict(level=level, ignore_value=-1 if ignored else None)
    fallback = {}
    t, u = perf_counter_ns(), process_time_ns()
    if method.startswith("separate"):
        fitted = model if method == "separate" else SimpleNamespace(inverse=model.inverse)
        a, b = [pull_labels(labels, m, start, shape, image_shape0_zyx=F0_SHAPE, **options)
                for m in (model.prior, fitted)]
        result = (a.labels, b.labels, a.valid, b.valid)
        reads, cells = a.source_reads + b.source_reads, a.source_voxels + b.source_voxels
    else:
        direct = method == "pair_direct"
        pair = pull_pair(labels, model, start, shape, direct=direct, **options)
        result = (pair.official, pair.candidate, pair.official_valid, pair.candidate_valid)
        reads, cells = pair.stats["source_reads"], pair.stats["source_voxels"]
        if not direct:
            fallback = {k:int(pair.stats[k]) for k in ("official_fallback", "candidate_fallback")}
    cpu, wall = (process_time_ns()-u)/1e6, (perf_counter_ns()-t)/1e6
    boxes = np.array(labels.boxes)
    if reads != len(boxes) or cells != np.prod(boxes[:,1]-boxes[:,0],axis=1).sum():
        raise ValueError("Read counter mismatch")
    if not method.startswith("separate"):
        if not (np.array_equal(pair.common, result[2]&result[3]) and
                np.array_equal(pair.changed, pair.common & (result[0] != result[1]))):
            raise ValueError("Paired change mask mismatch")
    return result, boxes, dict(reads=reads, voxels=cells, **fallback), wall, cpu


def check(level, model, side, repeats):
    shape = (side,)*3
    start = np.array(F0_SHAPE) // (2*(1 << level)) - side//2
    names = ["separate","separate_no_taper","pair_direct","pair_bounded"]
    samples = {key:[] for key in names}
    work = {}
    for key in names:
        data, boxes, work[key], _, _ = trial(model,start,shape,level,key,False)
        if key=="separate":
            raw = data
            original = boxes
            if len(boxes)!=2 or not raw[2].all() or not raw[3].all():
                raise ValueError("Expected in-bounds reference and two reads")
            envelope = np.stack((boxes[:,0].min(0),boxes[:,1].max(0)))[None]
        for v, expected in zip(data,raw,strict=True):
            np.testing.assert_array_equal(v,expected)
        np.testing.assert_array_equal(boxes, original if key.startswith("separate") else envelope)
    # Independent expected validity and values from the unhidden integer addresses.
    valid = [v%13 != 0 for v in raw[:2]]
    wanted = [np.where(ok & (v%17 != 0),v,0) for v,ok in zip(raw[:2],valid)] + valid
    for rep in range(repeats):
        for key in names[rep%4:] + names[:rep%4]:
            data, boxes, stats, wall, cpu = trial(model,start,shape,level,key,True)
            for v,expected in zip(data,wanted,strict=True):
                np.testing.assert_array_equal(v,expected)
            np.testing.assert_array_equal(boxes, original if key.startswith("separate") else envelope)
            if stats != work[key]:
                raise RuntimeError("Unexpected change in read pattern")
            samples[key].append((wall,cpu))
    for key in names:
        wall, cpu = zip(*samples[key])
        work[key].update(wall_ms=round(median(wall),3), wall_range_ms=[round(min(wall),3),round(max(wall),3)],
                         cpu_ms=round(median(cpu),3), marker_bytes=work[key]["voxels"]*8)
    common = valid[0] & valid[1]
    return dict(level=level, sites=side**3, verified_address_slots=2*side**3, address_mismatches=0,
                ignored_pass_mismatches=0, source_envelope_exact=True,
                different_addresses=int((raw[0]!=raw[1]).sum()),
                ignored_official=int((~valid[0]).sum()), ignored_fitted=int((~valid[1]).sum()),
                valid_zero_official=int((valid[0] & (wanted[0]==0)).sum()),
                valid_zero_fitted=int((valid[1] & (wanted[1]==0)).sum()),
                shared_valid=int(common.sum()), unequal_validity=int((valid[0]!=valid[1]).sum()),
                changed_on_common=int((common & (wanted[0]!=wanted[1])).sum()), methods=work)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--side", type=int, default=32, choices=(32,48))
    cli.add_argument("--repeats", type=int, default=3, choices=range(1,8))
    opts = cli.parse_args()
    if opts.out.exists():
        cli.error("Choose a new output JSON")
    model = load_model(opts.model, opts.prior)
    reports = []
    for level in (0,2):
        row = check(level,model,opts.side,opts.repeats)
        print(json.dumps(row,allow_nan=False),flush=True)
        reports.append(row)
    with opts.out.open("x",encoding="utf-8") as f:
        json.dump(dict(side=opts.side,repeats=opts.repeats,levels=reports),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
