"""Fixed Matérn fit, deployment projection and checked support state. Reads train matches only."""
from pathlib import Path
import json, argparse, hashlib
import numpy as np
from model841 import save_model,load_model
from kernel841 import discretize,krige

BASE=dict(kind="matern",length=768.,zscale=1.,power=4,nugget=.5)
CANDIDATES={"iso":BASE,"long":dict(BASE,zscale=.5,power=8)}
GRID=dict(step=160.,radius=1280.,cap=3.)
EXPECTED=[(0,96),(96,576),(576,1200),(1200,1700),(1700,2268)]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def training(paths):
    rows=[]
    if len(paths)!=len(EXPECTED):raise ValueError("Need five training groups")
    for path,(a,b) in zip(paths,EXPECTED,strict=True):
        group=list(map(json.loads,(path/"matches.jsonl").read_text().splitlines()))
        if len(group)!=b-a:raise ValueError("Wrong group size")
        for i,r in enumerate(group,a):
            if not (r["role"]=="train" and r["id"]==i):
                raise ValueError("Inputs must be training only and in order")
            if r["accepted"] != (r["reason"]=="ok"):
                raise ValueError("Missing rejection information")
            if r["accepted"]:
                if (r["score"]<.55 or r["support"]<.62 or r["valid_count"]<1500 or
                        np.linalg.norm(r["shift_xyz"])>3.5):
                    raise ValueError("Invalid admitted record")
                rows.append(r)
    if len({tuple(r["d"])for r in rows})!=len(rows):
        raise ValueError("Repeated training location")
    return tuple(np.array([r[k]for r in rows],float) for k in ("xyz","shift_xyz","score"))


def build(train,method,out,prior_path):
    x,d,cc=training(train)
    params=CANDIDATES[method]
    field=discretize(x,d,cc,**GRID,**params)
    save_model(out,field,prior_path)
    m=load_model(out)
    disp,s=m.field.predict(x,return_support=True)
    continuous=krige(x,d,cc,**params)(x)
    if not np.array_equal(disp,field.predict(x)):
        raise RuntimeError("Field reloading changes the correction")
    inverse_error=np.linalg.norm(m.field.inverse(x+disp)-x,axis=1)
    report=dict(method=method,rigid_base="Full public R2 forward and inverse",kernel=params,
                grid=GRID,diagnostics=m.field.diagnostics,model_sha256=sha(out),
                matches_sha256=[sha(p/"matches.jsonl") for p in train],
                n_attempted=2268,n_accepted=len(x),
                support_p10_p50_p90=np.percentile(s,[10,50,90]).tolist(),
                projection_vs_tapered_continuous_p50_p90_max=np.percentile(
                    np.linalg.norm(disp-continuous*s[:,None],axis=1),[50,90,100]).tolist(),
                residual_inverse_max=float(inverse_error.max()))
    with out.with_suffix(".fit.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(method,len(x),report["model_sha256"],report["projection_vs_tapered_continuous_p50_p90_max"],flush=True)
    return m


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,nargs=5,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior-path",type=Path,required=True)
    parser.add_argument("--method",choices=CANDIDATES,required=True)
    build(**vars(parser.parse_args()))
