"""Offline numerical replay. No imagery, transform or model is needed."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import math
from tempfile import TemporaryDirectory
if __package__:
    from . import summarize
    from .diagnostics import calculate
else:
    import summarize
    from diagnostics import calculate

HERE = Path(__file__).resolve().parent
SOURCE = HERE/"evidence"/"scores.json"
SCORES = "49d3a9ad98dfcbd07a7acd20a543ef5290b47ffb8f5e4b4a54612cf0ca863f1d"


def evidence():
    text=SOURCE.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest()!=SCORES:
        raise ValueError("Score record checksum differs")
    raw=json.loads(text)
    for site in raw["rows"]:
        # Only the containing 256 and 512 survey cells enter the bootstrap.
        # Use a cell representative, never for volume sampling or localization.
        site["d_xyz"]=[256*n+127.5 for n in site["cube"]]
        for key in ("fit_gap","published_gap","block_gap"):
            site[key]=161 if site[key+"_gt160"] else 160
    return raw


def compare_csv(path):
    with (HERE/"evidence"/"summary.csv").open() as f:
        wanted=list(csv.reader(f))
    with Path(path).open() as f:
        actual=list(csv.reader(f))
    if len(actual)!=len(wanted):
        raise ValueError("Different number of summary rows")
    for i,(a,b) in enumerate(zip(wanted,actual)):
        if len(a)!=len(b):
            raise ValueError("Different number of columns")
        for field,(x,y) in enumerate(zip(a,b)):
            if x==y:
                continue
            if not math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-8):
                raise ValueError(f"Summary mismatch at row {i}, field {field}")


def check_measurements(raw, atol=1e-7):
    """Check every retained measurement and eligibility flag against frozen results."""
    pinned=json.loads(SOURCE.read_bytes())["rows"]
    def compare(a,b,key):
        if isinstance(a,dict):
            for name,value in a.items():
                compare(value,b[name],key+"/"+name)
        elif isinstance(a,float):
            if b is None or not math.isclose(a,b,rel_tol=0,abs_tol=atol):
                raise ValueError(f"Numeric mismatch at {key}")
        elif a!=b:
            raise ValueError(f"Field mismatch at {key}")
    if len(raw["rows"])!=len(pinned):
        raise ValueError("Site count changed")
    for saved,current in zip(pinned,raw["rows"]):
        named=dict(current)
        for k in ("fit_gap","published_gap","block_gap"):
            named[k+"_gt160"]=current[k]>160
        compare(saved,named,saved["id"])


def report(result):
    primary=result["contrasts"]["main_texture"]
    print("Matched",primary["n"],"of",primary["attempted"],"sites over",primary["cubes"],"cubes")
    for name,m in primary["methods"].items():
        print(name,round(m["equal_mesh_mean"],6))
    for name,c in primary["inference"]["256"]["contrasts"].items():
        print("Candidate minus",name,c["equal_mesh_mean"]["estimate"],
              "simultaneous 95%",c["equal_mesh_mean"]["simultaneous95"])
    print("Prespecified improvement criterion passed:",result["criterion"]["passed"])


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    raw=evidence()
    # Do not save synthetic cell representatives as measured XYZ positions.
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        (work/"rows.json").write_text(json.dumps(raw),encoding="utf8")
        result=summarize.save(work)
        compare_csv(work/"summary.csv")
        for name in ("summary.json","summary.csv"):
            (out/name).write_bytes((work/name).read_bytes())
    (out/"mean_point.json").write_text(json.dumps(calculate(SOURCE),indent=2),encoding="utf8")
    subset=[r for r in raw["rows"] if r["outside_both_public_fits"]]
    extra={tag+("_positive" if positive else ""):summarize.summary(
              subset,result["main"],tag,positive,bootstrap=tag=="texture" and not positive)
           for tag in ("texture","raw","rays","lag") for positive in (False,True)}
    (out/"extra_overlap.json").write_text(json.dumps(dict(outside_both=len(subset),
              contrasts=extra),indent=2),encoding="utf8")
    report(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path,help="New output directory")
    run(p.parse_args().output)
