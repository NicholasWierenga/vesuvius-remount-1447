"""Replay the locked fit from role-checked public data or previously saved private training matches."""
import argparse
from pathlib import Path
from collections import Counter
import csv
import json
import os
import sys
from hashlib import sha256

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"assessment"),str(ROOT)]
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

from run841 import setup,check_order,deny_network

GROUPS={"train":[(0,96),(96,576),(576,1200),(1200,1700),(1700,2268)],
        "dev":[(0,72),(72,192)]}


def batches(work,role):
    for i,(start,stop) in enumerate(GROUPS[role],1):
        tag=role+str(i)
        yield work/tag,work/("final-"+tag),start,stop


def check_log(work,role):
    """Fail closed on changed ordering or missing pairs, even for cached replay."""
    records=[]
    for source,matched,start,stop in batches(work,role):
        rows=list(map(json.loads,(matched/"matches.jsonl").read_text().splitlines()))
        if len(rows)!=stop-start:
            raise ValueError("Incomplete match group "+str(matched))
        for i,row in enumerate(rows,start):
            if row["role"]!=role or row["id"]!=i:
                raise ValueError("Wrong role, order or ID")
        records.extend(rows)
    return records


def log_attempts(work,out):
    """Save counts and quality diagnostics without CT, positions or fitted directions."""
    with out.open("x",newline="",encoding="utf8") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["role","attempt","accepted","reason","positive_sites","ncc","last_positive_fraction"])
        for role in GROUPS:
            rows=check_log(work,role)
            for r in rows:
                writer.writerow([role,r["id"],int(r["accepted"]),r["reason"],r.get("valid_count",""),
                             round(r["score"],8) if "score" in r else "",
                             round(r["support"],8) if "support" in r else ""])
            print(role,dict(Counter(r["reason"] for r in rows)))


def acquire(work,role,workers):
    driver,api=setup()
    print(check_order(driver,api))
    import local841,probe841
    for source,matches,start,stop in batches(work,role):
        if not source.exists():
            driver.acquire(source,role,start,stop,workers)
        else:
            meta=json.loads((source/"selection.json").read_text())
            if (meta["role"],meta["start"],meta["stop"])!=(role,start,stop):
                raise ValueError("Existing selection does not match this run")
            if meta["pairs"]!=driver.select(role)[start:stop].tolist():
                raise ValueError("Existing selection changed")
        if not matches.exists():
            probe841.run(source,matches,local841.align)
    check_log(work,role)


def refit(work,out):
    import numpy as np
    from fit841 import build
    from model841 import PARAMETERS
    from pack841 import pack
    check_log(work,"train")
    out.mkdir(parents=True,exist_ok=False)
    model=build([g[1]for g in batches(work,"train")],"iso",out/"calibration.json",PARAMETERS)
    index=pack(model,out/"deployment")
    report={"byte_identical":True,"grids":{}}
    for key in ("coeff-x","coeff-y","coeff-z","support"):
        name=key+".json"
        a=(index.parent/name).read_bytes()
        b=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        x,y=np.asarray(json.loads(a)),np.asarray(json.loads(b))
        if x.shape!=y.shape:raise ValueError("Shape changed")
        report["grids"][key]={"sha256":sha256(a).hexdigest(),"max_error":float(abs(x-y).max())}
        report["byte_identical"] &= a==b
    report["byte_identical"] &= index.read_bytes()==(ROOT/"model.json").read_bytes().replace(b"\r\n",b"\n")
    (out/"comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not report["byte_identical"]:
        raise SystemExit("Regeneration differs. Inspect floating-point deltas before using the result.")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["train","dev","logs","fit","grid"])
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    cli.add_argument("--fetch",action="store_true")
    args=cli.parse_args()
    if args.action in ("logs","fit","grid") and not args.out:
        cli.error("Choose a new --out path")
    if args.fetch and args.action not in GROUPS:cli.error("Fetch only for train or dev")
    if not args.fetch:
        os.environ["PHERC841_OFFLINE"]="1"
        sys.addaudithook(deny_network)
    if args.action in GROUPS:acquire(args.work,args.action,args.workers)
    elif args.action=="logs":log_attempts(args.work,args.out)
    elif args.action=="fit":refit(args.work,args.out)
    else:
        import griddev841
        from alternatives.compare841 import runtime,panel
        from alternatives.records841 import records_dir
        import fit841
        modules=runtime()
        paths=[g[1]for g in batches(args.work,"train")]
        train=modules[0].read_rows(paths,"train")
        models=panel(modules,records_dir(),train,fit841.training(paths))
        griddev841.measure({k:models[k]for k in ("r2","atlas","iso","long")},
                           [g[0]for g in batches(args.work,"dev")],args.out)

if __name__=="__main__":
    main()
