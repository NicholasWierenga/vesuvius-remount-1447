"""Matched scores. No images, fitting or adjustment of thresholds."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from .grids.grid841 import SEGMENTS
    from .qa.paired_stats import summarize
else:
    from grids.grid841 import SEGMENTS
    from qa.paired_stats import summarize

PRIMARY=("official","atlas")


def avg(x):
    return float(np.mean(x)) if len(x) else None


def endpoint(s, name, metric, positive=False, shifted=False):
    m=s["methods"][name]
    key="shifted_" if shifted else ""
    if metric in ("texture","raw"):
        valid = m["shifted_tex_positive"] if shifted else m["positive_texture"]
        if positive and not valid:
            return None
        x=m[key+"texture"]
        if x["status"]=="ok":
            return x["r" if metric=="texture" else "raw"]
    elif metric=="rays":
        valid = m["shifted_ray_positive"] if shifted else m["positive_rays"]
        if positive and not valid:
            return None
        return m[key+"rays"]["center_r"]
    elif metric=="lag":
        if positive and not (s["positive_lag"] and m["positive_rays"] and m["rays"]["center_status"]=="ok"):
            return None
        return m["residual_f2"]
    else:
        raise ValueError(metric)
    return None


def summary(rows,names,metric,positive=False,origin="canonical",bootstrap=False):
    samples=[]
    coverage=Counter({name:0 for name in names})
    change=origin=="F0/4"
    for s in rows:
        scores=[]
        for name in names:
            a=endpoint(s,name,metric,positive)
            b=endpoint(s,name,metric,positive,True) if origin!="canonical" else a
            if a is not None and b is not None:
                coverage[name]+=1
                scores.append(b if change else a)
        if len(scores)==len(names):
            samples.append((s,scores))
    result=dict(n=len(samples),attempted=len(rows),coverage={k:coverage[k] for k in names},
                methods={},metric=metric,positive=positive,origin=origin)
    if not samples:
        return result
    sites, scores=zip(*samples)
    mesh=np.asarray([s["segment"] for s in sites])
    x=np.asarray(scores)
    result["n_by_segment"]={g:int((mesh==g).sum()) for g in SEGMENTS}
    result["cubes"]=len({tuple(s["cube"]) for s in sites})
    candidate="candidate" if "candidate" in names else "atlas"
    better= -1 if metric=="lag" else 1
    base=x[:,names.index(candidate)]
    for k, name in enumerate(names):
        values=x[:,k]
        delta=better*(base-values)
        segment={g:avg(values[mesh==g]) for g in SEGMENTS}
        overall=avg(list(segment.values())) if None not in segment.values() else None
        r=dict(equal_mesh_mean=overall,segment_means=segment,median=float(np.median(values)),
               p90=float(np.percentile(values,90)),delta_for=candidate,
               wins=int((delta>1e-10).sum()),losses=int((delta< -1e-10).sum()),
               ties=int((np.abs(delta)<=1e-10).sum()))
        if metric=="lag":
            r.update(median_um=9.612*r["median"],p90_um=9.612*r["p90"])
        result["methods"][name]=r
    if bootstrap and min(result["n_by_segment"].values()):
        result["inference"]=summarize(mesh,[s["d_xyz"] for s in sites],x,names,candidate=candidate,
                      expected_meshes=SEGMENTS,primary=[k for k in PRIMARY if k!=candidate],
                      higher_is_better=metric!="lag")
    return result


def assess(raw):
    rows=raw["rows"]
    tag=raw["model_sha"]
    if tag is not None and (not isinstance(tag,str) or len(tag)!=64 or
                            any(ch not in "0123456789abcdef" for ch in tag)):
        raise ValueError("Invalid model SHA-256")
    methods=list(rows[0]["methods"])
    names=[*PRIMARY] + (["candidate"] if raw["model_sha"] else [])
    if not (len(rows)==len(set(s["id"] for s in rows))==97
            and all(set(names)<=set(s["methods"])==set(methods) for s in rows)):
        raise ValueError("Incomplete panel")
    def reasons(key,sub):
        return {name:dict(Counter(s["methods"][name][key][sub] for s in rows)) for name in methods}
    strict=[s for s in rows if s["published_gap"]>160 and s["block_gap"]>160]
    out=dict(model_sha=raw["model_sha"],sites=raw["sites"],blocks=raw["blocks"],
             methods=methods,main=names,texture_reasons=reasons("texture","status"),
             profile_reasons=reasons("rays","center_status"),
             reference_reasons=dict(Counter(s["lag"]["status"] for s in rows)),
             positive_reference_grid=sum(s["positive_lag"] for s in rows),
             crest_reasons=reasons("crest","status"),contrasts={})
    c=out["contrasts"]
    groups={"main":rows,"without_calibration":[s for s in rows if s["fit_gap"]>160],
            "without_published":[s for s in rows if s["published_gap"]>160],
            "exterior":strict}
    for metric in ("texture","raw","rays","lag"):
        for suffix,positive in (("",False),("_positive",True)):
            key=metric+suffix
            for label,group in groups.items():
                c[label+"_"+key]=summary(group,names,metric,positive,
                                          bootstrap=metric=="texture" and not positive)
            c["all_"+key]=summary(rows,methods,metric,positive)
            if metric!="lag":
                for origin in ("canonical_intersection","F0/4"):
                    c[origin+"_"+key]=summary(rows,names,metric,positive,origin)
    if "candidate" in names:
        block=c["main_texture"]
        complete=all(block["coverage"]["candidate"]>=block["coverage"][k] for k in PRIMARY)
        paired=all(not any(endpoint(s,k,"texture") is not None and
                           endpoint(s,"candidate","texture") is None for s in rows) for k in PRIMARY)
        intervals=block.get("inference",{}).get("256",{}).get("contrasts",{})
        lower=[(intervals.get(k,{}).get("equal_mesh_mean",{}).get("simultaneous95") or [None])[0]
               for k in PRIMARY]
        out["criterion"]=dict(equal_or_more=complete,no_lost_sites=paired,
                              simultaneous_lower=lower,
                              passed=bool(paired and all(a is not None and a>0 for a in lower)))
    return out


def save(folder):
    path=Path(folder)
    raw=json.loads((path/"rows.json").read_bytes())
    report=assess(raw)
    with (path/"summary.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    with (path/"summary.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["analysis","method","attempted","eligible","common","cubes","mean_by_grid",
                    "median","p90","wins_for","wins","ties","losses"])
        for k,t in report["contrasts"].items():
            if not t["methods"]:
                for m,n in t["coverage"].items():
                    w.writerow([k,m,t["attempted"],n,0,0,None,None,None,None,0,0,0])
            for m,d in t["methods"].items():
                w.writerow([k,m,t["attempted"],t["coverage"][m],t["n"],t["cubes"],d["equal_mesh_mean"],
                            d["median"],d["p90"],d["delta_for"],d["wins"],d["ties"],d["losses"]])
    return report


if __name__=="__main__":
    save(Path(sys.argv[1]))
