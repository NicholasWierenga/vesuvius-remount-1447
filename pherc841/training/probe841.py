"""Role-limited PHerc.841 local alignment against full R2, positive contrast."""
import argparse, json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter
from official.grid import d0_to_f2_grid
from official.r2 import load
from model841 import PARAMETERS
from acquire841 import read, journal, PLAN


def corners_only(array, xyz):
    """Require positive intensity at every nonzero-weight trilinear corner."""
    coords=np.moveaxis(xyz[...,::-1],-1,0)
    bad=(~np.isfinite(array)) | (array<=0)
    missing=map_coordinates(np.asarray(bad,dtype="f4"),coords,order=1,
                            output=np.float64,mode="constant",cval=1.)
    values=map_coordinates(np.where(bad,0,array).astype("f4"),coords,order=1,
                           mode="constant",cval=0.)
    return values,missing==0


def resample(prior,d,f,a,b):
    origin=d*64
    coords,info=d0_to_f2_grid(prior,origin)
    f0=coords-64*f
    moving,valid=corners_only(b,f0)
    fixed=a.astype("f4")
    fixed_valid=a>0
    # Exclude a one-voxel shell around holes to suppress mask-edge cues.
    vf=minimum_filter(fixed_valid,3,mode="constant",cval=0)
    vm=minimum_filter(valid,3,mode="constant",cval=0)
    return fixed,moving,vf,vm,info


def probe(prior,d,f,a,b):
    from match.trial2_impl import match_translation
    fixed,moving,va,vb,info=resample(prior,d,f,a,b)
    overlap=va&vb
    report=dict(overlap=int(overlap.sum()),bound=info["bound_d"])
    if overlap.sum()<14000:
        return dict(**report,accepted=False,reason="low_support")
    if min(fixed[overlap].std(),moving[overlap].std())<2.:
        return dict(**report,accepted=False,reason="flat")
    ans=match_translation(fixed,moving,va,vb,radius=6,min_support=.53)
    middle=np.mean(np.argwhere(overlap),axis=0)[::-1]+64*d
    return dict(**report,**asdict(ans),xyz=middle.tolist())


def run(src,out,method=probe):
    prior=load(PARAMETERS)
    manifest=json.loads((src/"selection.json").read_text())
    if manifest["plan"]!=PLAN:
        raise ValueError("Wrong science plan")
    role=manifest["role"]
    out.mkdir(exist_ok=False,parents=True)
    rows=sorted(map(json.loads,(src/"outcomes.jsonl").read_text().splitlines()),key=lambda r:r["id"])
    if len(rows)!=len(manifest["pairs"]):
        raise ValueError("Incomplete or duplicated selection")
    for expected,row in enumerate(rows,manifest["start"]):
        if role!=row["role"] or row["id"]!=expected or [row["d"],row["f"]]!=manifest["pairs"][expected-manifest["start"]]:
            raise ValueError("Inconsistent manifest")
    counts=Counter()
    shifts=[]
    for row in rows:
        t=row["id"]
        d,f=np.array(row["d"]),np.array(row["f"])
        if row["status"]=="pair":
            a,b=[read(role,tag,i,out/"blocks.jsonl",t) for tag,i in (("D",d),("F",f))]
            result=method(prior,d,f,a,b)
        else:
            result=dict(accepted=False,reason=row["status"])
        counts[result["reason"]]+=1
        if result["accepted"]:
            shifts.append(result["shift_xyz"])
        journal(out/"matches.jsonl",dict(role=role,id=t,d=d.tolist(),f=f.tolist(),**result))
    print(role,counts,flush=True)
    if shifts:
        print("shift D0",np.percentile(np.linalg.norm(shifts,axis=1),[10,50,90]),flush=True)


def main(method=probe):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.src,args.out,method)


if __name__=="__main__":
    main()
