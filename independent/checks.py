"""Local development-only controls for independent_fft; never reads another split."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from independent_fft import (HERE,BASE,AXES,linear_parts,local_block,measure,fft_ncc,
                             slices,normalize,oriented,bandpass)


def summary(a):
    if not len(a):
        return None
    return dict(zip(["min","p10","median","p90","p95","max"],np.percentile(a,[0,10,50,90,95,100]).tolist()))


def synthetic(a,L,t,rng):
    # Construct separately with inverse affine and linear interpolation,
    # mild nonlinearity/noise, reflected background outside the available source.
    zyx=np.indices(a.shape,dtype=np.float64).reshape(3,-1)
    s=np.linalg.solve(L,(zyx[::-1]-31.5)-np.asarray(t)[:,None])+31.5
    y=ndi.map_coordinates(a.astype(np.float32),s[::-1],order=1,mode="reflect").reshape(a.shape)
    y=18+160*np.power(y/180,1.15)+rng.normal(0,3,size=y.shape)
    return np.clip(y,0,255).astype(np.uint8)


def main():
    rows=[(i,r) for i,r in enumerate(json.loads((BASE/"sites.json").read_bytes())) if r["split"]=="dev"]
    cache=BASE/"data"
    maps=linear_parts(cache)
    rng=np.random.default_rng(701044)
    points=[]
    ncc_errors=[]
    for t,ix in enumerate(range(0,len(rows),8)):
        site,row=rows[ix]
        other,wrong=rows[(ix+91)%len(rows)]
        name="old" if t%2==0 else "sharp"
        a=local_block(cache,row,name)
        L=maps[name]
        offset=rng.uniform([-25.,-25.,-32.],[25.,25.,32.])
        origin=np.asarray(row[name])*64.
        target_origin=np.asarray(row["dec"])*64.
        for kind in ("injected_shift","wrong_site"):
            if kind=="injected_shift":
                b=synthetic(a,L,offset,rng)
            else:
                b=local_block(cache,wrong,"dec")
            result=measure(a,b,origin,target_origin,L)
            out=dict(kind=kind,site=site,source=name,**result)
            if kind=="injected_shift":
                out["truth_lag_xyz"]=offset.tolist()
                if "target_xyz" in result:
                    pred=target_origin+31.5+L@(np.array(result["source_xyz"])-origin-31.5)+offset
                    out["error"]=float(np.linalg.norm(np.array(result["target_xyz"])-pred))
            else:
                out["other_site"]=other
            points.append(out)
        if t==0:
            # Independently re-evaluate a few nonperiodic Pearson coefficients.
            x=bandpass(oriented(a,L)); y=bandpass(b)
            cc=fft_ncc(x,y)
            for lag in [(0,0,0),(-19,24,-26),(8,-12,4),(-28,-9,17),(36,4,15)]:
                l=np.asarray(lag)
                sel=tuple(int(v-ax[0]) for v,ax in zip(l,AXES))
                p,q=slices(l)
                corr=float((normalize(x[p])*normalize(y[q])).mean())
                ncc_errors.append(abs(cc[sel]-corr))
            assert max(ncc_errors)<1.e-5, ncc_errors
        if t%6==5:
            print(t+1,"sites",flush=True)
    for k in ["injected_shift","wrong_site"]:
        grp=[r for r in points if r["kind"]==k]
        print(k,Counter(r["status"] for r in grp),"peak",summary([r["peak"] for r in grp if "peak" in r]),
              "error",summary([r["error"] for r in grp if "error" in r]))
    with (HERE/"checks.json").open('x',encoding="utf8") as f:
        json.dump({"direct_NCC_errors":ncc_errors,"controls":points},f,indent=1,allow_nan=False)


if __name__=="__main__":
    main()
