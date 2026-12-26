"""Deterministic role-only paired sampling."""
import argparse, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import numpy as np
from reader.reader841 import check_pairs
PLAN="c56861f7d5cbd47ee98fb0c4be5c4ede2a27725cec2d2148b3349c64fcea5227"
ROLES={"train":841101,"dev":841102}
LOCK=Lock()

def check(role):
    if role not in ROLES: raise ValueError("Training/development only")
    import pair841
    if hashlib.sha256(Path(pair841.__file__).with_name("PLAN.md").read_bytes()).hexdigest()!=PLAN:
        raise RuntimeError("Check protocol")
    return pair841

def select(role):
    p=check(role)
    pool=p.pool(role)
    rng=np.random.default_rng(ROLES[role])
    d,f=pool[:,0],pool[:,1]
    x=d*64.+31.5
    delta=p.f2(p.prior(x))-(f*64.+31.5)
    score=np.prod(1-abs(delta)/64,axis=1)+rng.uniform(0,.08,len(d))
    order=np.argsort(-score,kind="stable")
    _,ix=np.unique(p.cubes("D",d)[order],axis=0,return_index=True)
    indices=order[ix]
    bins=((x[indices,2]-12800)//320).astype(int)
    buckets=[list(rng.permutation(indices[bins==b])) for b in range(12)]
    chosen=[]
    while any(buckets):
        for b in rng.permutation(12):
            if buckets[b]:chosen.append(buckets[b].pop())
    return check_pairs(p,role,pool[chosen],pool=pool)

def journal(path,record):
    with LOCK,path.open("a",encoding="utf8") as f:
        f.write(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")

def read(role,frame,block,log,ticket):
    pair=check(role)
    loc=np.asarray(block)
    if frame not in ("D","F") or loc.shape!=(3,) or loc.dtype.kind not in "iu":
        raise ValueError("Invalid block request")
    if not pair.full(frame,loc) or pair.block_roles(frame,loc)!=role:
        raise ValueError("Role violation")
    row=dict(role=role,id=int(ticket),frame=frame,xyz=loc.tolist())
    journal(log,dict(**row,event="attempt"))
    try:
        a=pair.read(frame,loc,role)
        if a.shape!=(64,64,64) or a.dtype!=np.uint8:
            raise ValueError("Incorrect block")
    except Exception as e:
        journal(log,dict(**row,event="error",message=type(e).__name__))
        raise
    journal(log,dict(**row,event="read",sha256=hashlib.sha256(a.tobytes()).hexdigest()))
    return a

def acquire(out,role,start,stop,workers=2):
    if not 0<=start<stop or workers not in (1,2,3):
        raise ValueError("Invalid acquisition interval")
    pool=select(role)
    if stop>len(pool): raise ValueError(f"Available {len(pool)}")
    out.mkdir(parents=True,exist_ok=False)
    job=dict(plan=PLAN,role=role,start=start,stop=stop,total=len(pool),pairs=pool[start:stop].tolist())
    (out/"selection.json").write_text(json.dumps(job,indent=1),encoding="utf8")
    log=out/"blocks.jsonl"
    print(role,start,stop,"of",len(pool),flush=True)
    def one(t):
        d,f=pool[t]
        row=dict(id=t,role=role,d=d.tolist(),f=f.tolist())
        for tag,ix in (("D",d),("F",f)):
            a=read(role,tag,ix,log,t)
            u=a[a>0]
            row[tag]=dict(positive=len(u),std=float(np.std(u)) if len(u) else 0.)
            if len(u)<4096:
                row["status"]="no_"+tag
                break
        else:
            row["status"]="pair"
        journal(out/"outcomes.jsonl",row)
        return row["status"]
    results={}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k,status in enumerate(ex.map(one,range(start,stop)),1):
            results[status]=results.get(status,0)+1
            if k%16==0:print(k,results,flush=True)
    print("done",results,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=ROLES)
    cli.add_argument("start",type=int)
    cli.add_argument("stop",type=int)
    cli.add_argument("out",type=Path)
    cli.add_argument("--workers",type=int,default=2)
    acquire(**vars(cli.parse_args()))
