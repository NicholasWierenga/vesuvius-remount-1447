"""Descriptive overlap checks added after acquisition. No fitting or score changes."""
from pathlib import Path
import json

import numpy as np
from panel import pair
from provenance.proximity import gaps_by_map
from summarize import summary


def make(path):
    path = Path(path)
    data=json.loads((path/"rows.json").read_bytes())
    rows=data["rows"]
    d=np.asarray([s["d_xyz"] for s in rows])
    f=pair.f2(pair.prior(d))
    close=gaps_by_map(d,f)
    near1=close["official"]<=160
    near2=close["atlas"]<=160
    if not np.array_equal(near1, np.array([s["fit_gap"]<=160 for s in rows])):
        raise ValueError("Original sensitivity set differs")
    subset=[s for s,mask in zip(rows,~(near1|near2)) if mask]
    names=["official","atlas"]+(["candidate"] if data["model_sha"] else [])
    out=dict(note="Supplementary sensitivity requested after acquisition. No claim of independence.",
             official=int(near1.sum()),atlas=int(near2.sum()),both=int((near1 & near2).sum()),
             outside_both=len(subset),contrasts={})
    for metric in ("texture","raw","rays","lag"):
        for strict in (False,True):
            tag=metric+("_positive" if strict else "")
            out["contrasts"][tag]=summary(subset,names,metric,strict,
                                         bootstrap=metric=="texture" and not strict)
    with (path/"extra_overlap.json").open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False,indent=2)
    return out

if __name__=="__main__":
    import sys
    make(sys.argv[1])
