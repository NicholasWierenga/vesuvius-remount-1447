"""Stationary residual covariance options, training labels and development scores only."""
import argparse
from pathlib import Path
import numpy as np
import json
from develop841 import arrays,read_rows,pilot
from model841 import load_prior,PARAMETERS
from alternatives.eric841 import load_model as atlas
from kernel841 import krige

def target(prior,x,displacement,other,alpha):
    if alpha==0:return displacement
    y0=prior.forward(x)
    exact=prior.forward(x+displacement)
    out=(1-alpha)*y0+alpha*other.forward(x)
    jac=(1-alpha)*prior.jacobian(x)+alpha*other.jacobian(x)
    return np.linalg.solve(jac,(exact-out)[...,None])[...,0]


def scores(x,y,q,y_r2,y_atlas):
    err=np.linalg.norm(y-q,axis=1)
    a=np.linalg.norm(y_r2-y,axis=1)-err
    b=np.linalg.norm(y_atlas-y,axis=1)-err
    return dict(median=float(np.median(err)),p90=float(np.quantile(err,.9)),mean=float(err.mean()),
                paired_r2=float(np.median(a)),paired_atlas=float(np.median(b)),
                wins_r2=int((a>0).sum()),wins_atlas=int((b>0).sum()))


def candidates():
    for length,z,power in [(768.,.5,8),(768.,.5,4),(512.,.5,8),(1024.,.5,8)]:
        yield dict(kind="matern",zscale=z,length=length,nugget=.5,power=power)
    for kind,z,length,nugget in [
        ("matern",1.,320.,.1),("matern",1.,512.,.15),("matern",1.,768.,.5),
        ("matern",1.,320.,.5),("gauss",1.,512.,.25),("exp",1.,448.,.1),
        ("wendland",1.,320.,.15),("matern",1.5,512.,.15)]:
        yield dict(kind=kind,zscale=z,length=length,nugget=nugget)


def screen(train,dev,science):
    x,d,c=arrays(train)
    u,r,_=arrays(dev)
    prior,other=load_prior(PARAMETERS),atlas()
    tests=[(u,prior.forward(u+r)),pilot(science)]
    answer=[]
    for a in (0.,.5,1.):
        target_d=target(prior,x,d,other,a)
        for opts in candidates():
            predict=krige(x,target_d,c,**opts)
            row=dict(alpha=a,options=opts)
            for name,(p,t) in zip(("dev","pilot"),tests):
                pts=p+predict(p)
                pred=(1-a)*prior.forward(pts)+a*other.forward(pts)
                row[name]=scores(p,t,pred,prior.forward(p),other.forward(p))
            answer.append(row)
            print(a,opts["kind"],opts["zscale"],opts["length"],opts["nugget"],
                  *[round(row[k][v],3)for k in ("dev","pilot") for v in ("median","p90","mean")],flush=True)
    return answer


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("train","dev"):
        parser.add_argument("--"+name,nargs="+",type=Path,required=True)
    parser.add_argument("--pilot",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    train=read_rows(args.train,"train")
    dev=read_rows(args.dev,"dev")
    rows=screen(train,dev,args.pilot)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(n_train=len(train),n_dev=len(dev),variants=rows),f,indent=2)
