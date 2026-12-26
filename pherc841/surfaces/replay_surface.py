"""Rebuild fixed survey sites, recompute signal scores and check against numerical evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import csv
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from grids.grid841 import DEFAULT_CACHE, fetch_meshes
import audit
import summarize
from diagnostics import calculate


HERE=Path(__file__).resolve().parent


def payload_reader(pair):
    with (HERE/"evidence"/"blocks.csv").open() as f:
        expected={(r["id"],r["frame"]):r for r in csv.DictReader(f)}
    if len(expected)!=194:
        raise ValueError("Unexpected inventory")
    def fetch(site):
        result=dict(site)
        for frame in ("D","F"):
            ijk=np.array(site[frame],dtype=np.int64)
            if (not pair.full(frame,ijk) or pair.block_roles(frame,ijk).item()!="surface"):
                raise ValueError("Not an approved surface block")
            a=pair.read(frame,ijk,"surface")
            pin=expected[site["id"],frame]
            if (a.dtype!=np.uint8 or a.shape!=(64,64,64)
                    or sha256(a.tobytes()).hexdigest()!=pin["decoded_sha256"]
                    or np.count_nonzero(a)!=int(pin["n_positive"])):
                raise ValueError("Unexpected surface block, refusing to replace the site")
            result[frame.lower()+"_block"]=a
        return result
    return fetch


def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,indent=2,
                  default=lambda z:z.item() if isinstance(z,np.generic) else str(z))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path,help="Fresh output directory outside this checkout")
    ap.add_argument("--meshes",type=Path,default=DEFAULT_CACHE)
    ap.add_argument("--fetch-meshes",action="store_true",help="Fetch missing public mesh files")
    ap.add_argument("--model-dir",type=Path,default=HERE.parent,help="Trusted model package root")
    ap.add_argument("--parameters",type=Path,help="Default: model.json under the model root")
    ap.add_argument("--jobs",type=int,default=1,choices=(1,2))
    ap.add_argument("--geometry-only",action="store_true",help="Seal the draw without reading any CT")
    ap.add_argument("--plots",action="store_true",help="Generate attributed sections in local output")
    args=ap.parse_args()
    if args.out.resolve().is_relative_to(HERE):
        ap.error("Please use an external output directory")
    if not __debug__:
        ap.error("Run without Python optimization")
    os.environ.setdefault("PHERC841_CACHE",str(Path.cwd()/"cache"/"pherc841"))
    if args.meshes is None:
        args.meshes=Path(os.environ["PHERC841_CACHE"])/"meshes"
    import panel
    if args.fetch_meshes:
        fetch_meshes(args.meshes)
    sites=panel.sealed_panel(args.meshes)
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/"sites.json",sites)
    print("Verified all 97 surface sites and all 194 roles.",flush=True)
    if args.geometry_only:
        return
    import evaluate
    import supplement
    from provenance.proximity import gaps
    sys.path.insert(1,str(args.model_dir.resolve()))
    import model841
    if Path(model841.__file__).resolve()!=(args.model_dir/"model841.py").resolve():
        raise ValueError("Loaded a different model module")
    parameters=args.parameters or args.model_dir/"model.json"
    model=model841.load_model(parameters)
    records=[]
    blocks={}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for site in pool.map(payload_reader(panel.pair),sites["sites"]):
            records.append(evaluate.measure_site(site,model))
            if args.plots:
                blocks[site["id"]]=site
            if len(records)%20==0:
                print("Scored",len(records),flush=True)
    d=np.asarray([r["d_xyz"] for r in records])
    both_gap=gaps(d,panel.pair.f2(panel.pair.prior(d)))
    for row,gap in zip(records,both_gap):
        row["outside_both_public_fits"]=bool(gap>160)
    raw=dict(sites=panel.SITE_KEY_SHA,blocks=panel.digest(HERE/"evidence"/"blocks.csv"),
             model_sha=panel.digest(parameters),rows=records)
    write(args.out/"rows.json",raw)
    audit.check_measurements(raw)
    result=summarize.save(args.out)
    audit.compare_csv(args.out/"summary.csv")
    supplement.make(args.out)
    write(args.out/"mean_point.json",calculate(args.out/"rows.json"))
    audit.report(result)
    if args.plots:
        from figures import show
        show(args.out,blocks,model)


if __name__=="__main__":
    main()
