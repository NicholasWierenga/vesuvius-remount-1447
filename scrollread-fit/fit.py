"""Reproduce ScrollRead's PHerc1447 second fit with checked local data only."""
from __future__ import annotations
import argparse, json, sys, os, time, hashlib, threading
from pathlib import Path
from collections import Counter

for k in ("MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"

def pin():
    if os.name=="nt":
        import ctypes as c
        dll=c.WinDLL("kernel32",use_last_error=True)
        dll.GetCurrentProcess.restype=c.c_void_p
        h=c.c_void_p(dll.GetCurrentProcess())
        a,b=c.c_size_t(),c.c_size_t()
        if not dll.GetProcessAffinityMask(h,c.byref(a),c.byref(b)): raise OSError("Affinity get")
        chosen=[i for i in range(a.value.bit_length()) if a.value & (1<<i)][:3]
        if not chosen or not dll.SetProcessAffinityMask(h,c.c_size_t(sum(1<<i for i in chosen))):
            raise OSError("Affinity set")
        return chosen
    if hasattr(os,"sched_getaffinity"):
        chosen=sorted(os.sched_getaffinity(0))[:3]
        os.sched_setaffinity(0,chosen)
        return chosen
    raise OSError("Need a three-core process cap")


def deny_network(event,args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        raise PermissionError("Local-only fitting")


def dump(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


HERE=Path(__file__).resolve().parent
SITE="PHerc1447"
REV="f167a1db886796084370361e2ea4011c3ff731ba"

def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def run(work,checkout,fit=False):
    site=SITE
    cores=pin()
    sys.addaudithook(deny_network)
    work=work.resolve(strict=True)
    checkout=checkout.resolve(strict=True)
    if (work.is_relative_to(HERE) or work.is_relative_to(checkout)
            or checkout.is_relative_to(work) or HERE.is_relative_to(work)):
        raise ValueError("Use separate locations for code, work and external checkout")
    plan_file=HERE/"preflight.json"
    plan_sha=digest(plan_file)
    plan=json.loads(plan_file.read_bytes())
    if plan["source"]!=REV or plan["site"]!=site:
        raise ValueError("Unexpected revision")
    for k,v in plan["files"].items():
        if k.startswith("upstream/"):
            path=checkout/k[len("upstream/"):]
        else:
            path=HERE/k
        if path.is_symlink() or digest(path)!=v:
            raise ValueError("Source digest mismatch. Use a clean LF checkout: "+k)
    sys.path.insert(0,str(HERE))
    import numpy as np
    import torch,scipy,vc_delta3d
    from trusted import import_pinned
    from prepare import prepare,BASE
    from fetch import check_mirror
    move,scan=import_pinned(checkout)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if (torch.cuda.is_available() or not torch.__version__.startswith("2.16.0+cpu")
            or np.__version__!="2.5.5" or scipy.__version__!="1.18.1"):
        raise RuntimeError("Use the pinned CPU environment")
    path=prepare(work)
    if digest(path)!=plan["catalogs"][site]:raise ValueError("Inventory changed")
    receipt=check_mirror(work)
    catalog=json.loads(path.read_bytes())["levels"]
    verified=dict(result="checked",objects=len(receipt),bytes=sum(r["size"] for r in receipt.values()))
    filespec=json.loads((checkout/"scrollread"/"scrolls.json").read_bytes())[site]
    os.chdir(work)
    inventory=Path("inventory")/site
    pairs=[]
    levels={}
    for role,spec in (("main",filespec),("second",filespec["more"]["second"])):
        folder=spec.get("packed",spec["scan"])
        if not folder.startswith(site+"/volumes/") or not folder.endswith("vcd3d.zarr"):
            raise ValueError("Unexpected source")
        pairs.append(((Path("mirror")/folder).as_posix(),int(spec["level"]),float(spec["um"])))
        shape=json.loads(Path(f"sourceaudit/{site}-{role}-0.json").read_bytes())["shape"]
        for k in (5,4,3):
            lv=k+spec["level"]
            root=(Path("mirror")/folder/str(lv)).as_posix()+"/"
            key=BASE+folder+f"/{lv}/"
            if key not in catalog:raise RuntimeError("Unexpected level fallback")
            levels[root]=dict(source=role,volume=folder.split("/")[-1].split("-")[0],
                    level=lv,base=spec["level"],relative=k,shape0=shape,
                    prefix=key[len(BASE):])
    if not fit:
        print("Preflight passed",verified)
        return
    dest=Path("fit")/site
    dest.mkdir(exist_ok=False,parents=True)
    info=dict(site=site,plan_sha256=plan_sha,source=plan["source"],source_files=plan["files"],
        driver_sha256=digest(HERE/"fit.py"),index_audit_sha256=digest(HERE/"fetch.py"),
        torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,cores=cores,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        options=plan["options"],catalog=plan["catalogs"][site],targets=pairs,
        scale=pairs[0][2]/pairs[1][2],levels=levels,receipts_sha256=digest(inventory/"receipts.jsonl"))
    dump(dest/"input.json",info)
    dump(dest/"index-audit.json",verified)
    begin=time.monotonic()
    lock=threading.Lock()
    physical=set()
    logical=set()
    kinds=Counter()
    events=[]
    original_volume,original_line,original_finer=move.Volume,move.Line,move.finer
    logs={k:(dest/(k+".jsonl")).open("x",encoding="utf8",newline="\n") for k in ("cubes","boxes","io","stages")}
    def emit(name,record):
        with lock:
            kinds[name]+=1
            record["seq"]=kinds[name]
            logs[name].write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
            if name=="stages" or kinds[name]%256==0:logs[name].flush()
    def bounds(f,lo,hi):
        a=np.asarray(lo,dtype=np.int64)
        b=np.asarray(hi,dtype=np.int64)
        source=levels[f.root]
        size=2**source["level"]
        return dict(source=source["source"],level=source["level"],volume=source["volume"],
                    low0=np.clip(a*size,0,source["shape0"]).tolist(),
                    high0=np.clip(b*size,0,source["shape0"]).tolist())
    class LocalLine(original_line):
        def get(self,name,span=None):
            key=levels[self.root]["prefix"]+name
            data=super().get(name,span)
            if (data is None)!=(key not in receipt):raise RuntimeError("Lost or extra object")
            if data is not None and span is not None and len(data)!=span[1]:
                raise OSError("Short mirrored range")
            emit("io",dict(key=key,span=span,bytes=len(data) if data is not None else 0,absent=data is None))
            return data
    class ObservedVolume(original_volume):
        def __init__(self,root,level,pool,*args,**kwargs):
            super().__init__(root,level,pool,*args,**kwargs)
            if self.files.root not in levels or self.many!=1 or self.files.edge!=64:
                raise RuntimeError("Wrong level or chunk geometry")
        def box(self,low,high):
            emit("boxes",dict(**bounds(self.files,low,high),low=np.asarray(low).tolist(),
                              high=np.asarray(high).tolist()))
            return super().box(low,high)
        def _cube(self,cube):
            with lock:logical.add((self.files.root,*cube))
            emit("cubes",dict(kind="request",cube=cube,**bounds(self.files,np.array(cube)*64,(np.array(cube)+1)*64)))
            return super()._cube(cube)
        def _fetched(self,cube):
            v=super()._fetched(cube)
            f=self.files
            shard=tuple(c//f.across for c in cube)
            index=f.indexes[shard]
            loc=tuple(c%f.across for c in cube)
            pair=None if index is None else list(map(int,index[loc]))
            status="missing_sparse_shard" if pair is None else "sparse_index" if pair[0]==2**64-1 else "frame"
            with lock:
                physical.add((f.root,*cube))
                kinds[status]+=1
            emit("cubes",dict(kind="fetch",cube=cube,**bounds(f,np.array(cube)*64,(np.array(cube)+1)*64),
                 shard=shard,frame=pair,status=status,sha256=hashlib.sha256(v.tobytes()).hexdigest()))
            return v

    def observed_finer(old,new,initial,places,*args,**kwargs):
        result,share,moved=original_finer(old,new,initial,places,*args,**kwargs)
        entry=dict(level=int(old.level),nodes=int(len(places)),share=float(share),
                   clear_pre_filter=int(round(share*len(places))),
                   last_subpixel_step=np.asarray(moved).tolist(),
                   post_filter=len(result.places) if result.places is not None else 0,
                   field_apart=float(result.apart))
        emit("stages",entry)
        events.append(entry)
        return result,share,moved
    def say(text,**kwargs):
        emit("stages",dict(upstream=text))
        print(text,flush=True)
    move.Volume,move.Line,move.finer=ObservedVolume,LocalLine,observed_finer
    try:
        old,new=pairs
        result=move.fit(old[:2],new[:2],old[2]/new[2],finest=3,apart=(500,400),device="cpu",say=say)
        result.save(dest/"second.npz")
        if physical!=logical:raise ValueError("Decoded and requested sets differ")
        clone=move.Move.load(dest/"second.npz")
        for key in ("matrix","shift","places","moves","apart","field"):
            a,b=getattr(result,key),getattr(clone,key)
            if a is None and b is None:continue
            if not np.isfinite(a).all() or not np.array_equal(a,b):
                raise RuntimeError("Archive round-trip failure for "+key)
        latest=int(events[-1]["level"]) if events[-1]["share"]>=.7 else int(events[-2]["level"])
        report=dict(site=site,events=events,kept_relative_level=latest,wall_s=time.monotonic()-begin,
            field_present=result.field is not None,retained=0 if result.places is None else len(result.places),
            unique_cubes=len(physical),counts=dict(kinds),sha256=digest(dest/"second.npz"))
        dump(dest/"receipt.json",report)
    except Exception as error:
        dump(dest/"failed.json",dict(error=type(error).__name__,message=str(error),events=events,
            wall_s=time.monotonic()-begin,counts=dict(kinds)))
        raise
    finally:
        move.Volume,move.Line,move.finer=original_volume,original_line,original_finer
        for f in logs.values():f.close()
    if digest(HERE/"fit.py")!=info["driver_sha256"]:
        raise RuntimeError("Driver changed during fitting")
    files={f.name:digest(f) for f in sorted(dest.iterdir()) if f.is_file()}
    dump(dest/"lock.json",dict(files=files,completed=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                                site=site,source=plan["source"],settings=plan_sha))
    print("SEALED",site,digest(dest/"lock.json"),flush=True)

if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--work",type=Path,required=True)
    cmd.add_argument("--checkout",type=Path,required=True)
    cmd.add_argument("--fit",action="store_true",help="Fit once into a new output directory. The default only validates.")
    run(**vars(cmd.parse_args()))
