"""Check local PHerc1447 A0→C0 distances on supplied paired native XYZ points."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_fit import load

HEADER=["id","ax","ay","az","cx","cy","cz"]


def score(model,source):
    with source.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f,strict=True)
        if next(reader,None)!=HEADER:
            raise ValueError("Expected "+",".join(HEADER))
        pairs=[]
        for n,row in enumerate(reader,2):
            if len(row)!=7 or not row[0]:
                raise ValueError(f"Malformed row {n}")
            xyz=np.asarray(row[1:],dtype=np.float64)
            if not np.isfinite(xyz).all():
                raise ValueError(f"Nonfinite row {n}")
            pairs.append(xyz)
    if not pairs:raise ValueError("No paired points")
    points=np.stack(pairs)
    mapped=model.forward(points[:,:3])
    e=np.linalg.norm(mapped-points[:,3:],axis=1)
    if not np.isfinite(e).all():
        raise ValueError("Invalid forward output")
    result=dict(method="ScrollRead PHerc1447 second",archive_sha256=model.sha256,
                paired_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                rows=len(e),metric="Euclidean distance to supplied C0 points",
                c0_voxel_um=8.139,weights="one per CSV row including duplicates")
    for unit,v in (("C0",e),("um",e*8.139)):
        result[unit]=dict(median=float(np.median(v)),p90=float(np.quantile(v,.90)),
                          mean=float(np.mean(v)),maximum=float(v.max()))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock",type=Path)
    group.add_argument("--parameters",type=Path)
    cli.add_argument("--sha256",required=True,help="Expected digest of the selected lock or NPZ")
    cli.add_argument("--points",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    if args.out.exists() or args.out.is_symlink():
        cli.error("Choose a fresh output path")
    model=(load(lock=args.lock,lock_sha256=args.sha256) if args.lock is not None else
           load(args.parameters,expected_sha256=args.sha256))
    report=score(model,args.points)
    with args.out.open("x",encoding="utf8") as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write("\n")
    print(json.dumps(report,allow_nan=False))
