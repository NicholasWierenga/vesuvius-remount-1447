"""Exploratory development-only common coordinates, distinct from the fitting residuals."""
from pathlib import Path
import argparse
import json
from collections import Counter
import numpy as np
from acquire841 import PLAN,read,check,journal
from deploy.grid_score841 import score_pair,summarize_pairs


def measure(models,batches,folder):
    p=check("dev")
    folder.mkdir(parents=True,exist_ok=False)
    records=[]
    seen=set()
    coverage=Counter()
    for batch in batches:
        manifest=json.loads((batch/"selection.json").read_text())
        if manifest["plan"]!=PLAN or manifest["role"]!="dev": raise ValueError("Expected dev manifest")
        rows=sorted(map(json.loads,(batch/"outcomes.jsonl").read_text().splitlines()),key=lambda r:r["id"])
        if len(rows)!=len(manifest["pairs"]):raise ValueError("Selection changed")
        for row,wanted in zip(rows,manifest["pairs"],strict=True):
            i=row["id"]
            if row["role"]!="dev" or [row["d"],row["f"]]!=wanted or i in seen:
                raise ValueError("Wrong manifest, role or duplicate")
            seen.add(i)
            coverage[row["status"]]+=1
            # The acquisition prefilter may have stopped before obtaining F.
            # Do not silently replace the sparse or missing reads with anatomy.
            if row["status"]!="pair":
                a=b=None
            else:
                a,b=(read("dev",tag,ix,folder/"blocks.jsonl",i) for tag,ix in zip("DF",wanted))
            rec=score_pair(*wanted,a,b,models,linear_d_to_f2=p.LINEAR_D_TO_F2)
            journal(folder/"scores.jsonl",dict(role="dev",id=i,status0=row["status"],grid=rec))
            records.append(rec)
    result=summarize_pairs(records)
    result["acquisition"]=dict(coverage)
    (folder/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for method in ("primary","positive_corners"):
        print(method,result[method]["eligible"])
        for name,v in result[method]["scores"].items():
            print(name,round(v["median_r"],5),round(v["median_delta_vs_r2"],5),v["wins"])
    return result


if __name__=="__main__":
    from model841 import load_model,load_prior,PARAMETERS
    from alternatives.eric841 import load_model as atlas
    cli=argparse.ArgumentParser()
    cli.add_argument("--dev",nargs="+",type=Path,required=True)
    cli.add_argument("--models",nargs="+",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    q=cli.parse_args()
    models={"r2":load_prior(PARAMETERS),"atlas":atlas()}
    for f in q.models:
        if f.stem in models:raise ValueError("Duplicate model")
        models[f.stem]=load_model(f)
    measure(models,q.dev,q.out)
