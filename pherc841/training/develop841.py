"""Matched calibration and development checks. No independent evaluation inputs."""
import argparse
import hashlib,json
from pathlib import Path
import numpy as np
from model841 import PARAMETERS, load_prior, save_model, Registered
from field.field841 import fit
from alternatives.eric841 import load_model as atlas
from alternatives.yuichi841 import load_model as yuichi
from alternatives.hagh841 import load_model as hagh


def read_rows(paths,role):
    if role not in ("train","dev"):raise ValueError("Development only")
    rows=[]
    for path in paths:
        local=list(map(json.loads,(path/"matches.jsonl").read_text(encoding="utf8").splitlines()))
        if not all(r["role"]==role for r in local):
            raise ValueError("Wrong split")
        rows+=local
    if len(rows)!=len({r["id"] for r in rows}): raise ValueError("Duplicate attempts")
    return [r for r in rows if r["accepted"]]


def pilot(path):
    if path.name!="dev_matches.jsonl":raise ValueError("Only the shared developmental pilot")
    d=list(map(json.loads,path.read_text().splitlines()))
    if len(d)!=24 or any(x["role"]!="dev" for x in d):
        raise ValueError("Expected 24 dev attempts")
    d=[x for x in d if x["status"]=="ok"]
    return np.array([x["D0_xyz"]for x in d]),np.array([x["F0_xyz"]for x in d])


def arrays(rows):
    return tuple(np.array([r[k]for r in rows],float) for k in ("xyz","shift_xyz","score"))


def summarize(expected,pred,base,prior):
    error=np.linalg.norm(pred-expected,axis=1)
    diff=base-error
    rel=prior-error
    return dict(n=len(error),median=float(np.median(error)),p90=float(np.percentile(error,90)),
                mean=float(np.mean(error)),max=float(error.max()),above4=int((error>4).sum()),
                gain_r2=float(np.median(diff)),gain_atlas=float(np.median(rel)),
                wins_r2=int((diff>1e-7).sum()),wins_atlas=int((rel>1e-7).sum()))


def metric(x,y,predict,inv):
    e=np.linalg.norm(predict["r2"](x)-y,axis=1)
    b=np.linalg.norm(predict["atlas"](x)-y,axis=1)
    return {k:summarize(y,f(x),e,b) for k,f in predict.items()}


def panel(train):
    x,y,c=arrays(train)
    weights=np.clip((c/.9)**4,.1,1.4)
    prior=load_prior(PARAMETERS)
    def fitted(**settings):
        return Registered(prior,fit(x,y,weights,**settings))
    models=dict(r2=prior,atlas=atlas(),yuichi=yuichi(),hagh=hagh())
    options=dict(radius=1500.,max_shift=3.,huber=.38)
    for method in ["translation","affine","kernel"]:
        models[method]=fitted(method=method,**options)
    for h,l in [(640,.2),(448,.2),(320,.08),(224,.04)]:
        models[f"spline{h}"]=fitted(method="spline",spacing=h,regularization=l,**options)
    return models


def score(models,x,y):
    forward={k:m.forward for k,m in models.items()}
    inverse={k:m.inverse for k,m in models.items()}
    forward.update(r2_linear=models["r2"].affine,blend=lambda q:(models["r2"].forward(q)+models["atlas"].forward(q))*.5)
    inverse.update(r2_linear=lambda q:models["r2"].affine(q,inverse=True),
                   blend=lambda q:(models["r2"].inverse(q)+models["atlas"].inverse(q))*.5)
    f=metric(x,y,forward,False)
    rev=metric(y,x,inverse,True)
    print("method    medF   p90F meanF  >4  winR2  med paired R2/Atlas  median reverse",flush=True)
    for k,row in f.items():
        print(f"{k:<11s} {row['median']:.3f} {row['p90']:.3f} {row['mean']:.3f} {row['above4']:3d} {row['wins_r2']:3d} {row['gain_r2']:+.3f} {row['gain_atlas']:+.3f} {rev[k]['median']:.4f}",flush=True)
    return dict(forward=f,reverse=rev)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--train",type=Path,nargs="+",required=True)
    cli.add_argument("--dev",type=Path,nargs="+",required=True)
    cli.add_argument("--pilot",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--rbf",action="store_true")
    args=cli.parse_args()
    train,dev=read_rows(args.train,"train"),read_rows(args.dev,"dev")
    print("accepted",len(train),len(dev),flush=True)
    M=panel(train)
    if args.rbf:
        from field.rbf841 import fit as rbf
        x,d,c=arrays(train)
        for z,r in [(2,.15),(1,.03),(1,.15)]:
            M[f"rbf{z}_{r}"]=Registered(M["r2"],rbf(x,d,cc=c,zscale=z,smoothing=r,radius=1500.,max_shift=3.))
    x,d,c=arrays(dev)
    y=M["r2"].forward(x+d)
    stats=dict(ntrain=len(train),ndev=len(dev),dev=score(M,x,y),pilot=score(M,*pilot(args.pilot)))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(stats,f,indent=2)

if __name__=="__main__":
    main()
