"""Redraw the three evidence PNGs from an existing local trial directory.

No block loader, coordinate model, network client or fitting code is invoked.
Only PNGs are written. Retain the original sample tables outside the release.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .registration_plot import GRID_NAMES, _signed, render_plot
from .section_view import D_PITCH, F0_PITCH, F2_PITCH, R2_SHA256, Section
from .section_view import _check, _paint, _validate, d_grid, f2


def _load(path):
    return json.loads(path.read_bytes())


def selection(raw):
    """All 97 replayed sites have both blocks. Never skip a grid's first site."""
    paired = []
    for record in raw["rows"]:
        scores = [record["methods"][m]["texture"] for m in ("candidate","official","atlas")]
        if all(s["status"] == "ok" and s.get("r") is not None for s in scores):
            delta = scores[0]["r"]-scores[1]["r"]
            paired.append((str(record["id"]),GRID_NAMES[record["segment"]],delta))
    by_id = {site[0]:site for site in paired}
    first = []
    for grid in GRID_NAMES:
        ident = next((str(r["id"]) for r in raw["rows"] if r["segment"]==grid),None)
        _check(ident in by_id, "First available site missing or lacks a paired measurement")
        first.append(by_id[ident])
    extremes = [op(paired,key=lambda record:record[2]) for op in (min,max)]
    return {"first": first, "extremes": extremes}


def _read_site(records, meta, site, label, shape):
    def values(key):
        return np.array([float(r[key] or "nan") for r in records]).reshape(shape)

    def xyz(prefix):
        return np.stack([values(prefix+"_"+a) for a in "xyz"],axis=-1)

    def mask(key):
        a = values(key)
        _check(((a==0)|(a==1)).all(),"Malformed validity flag")
        return a.astype(bool)

    ident,trace,delta = label
    _check(ident == site["id"] == meta["name"], "Site selection differs from expected order")
    _check(all(r["row"]==meta["row"] for r in records),"CSV rows out of order")
    d = xyz("d0")
    expected = d_grid(site["d_xyz"],site["u"],site["n"],shape)
    _check(np.allclose(d,expected,rtol=0,atol=1e-8),"Unexpected D0 sampling plane")
    for key,axis,length in [("normal_um",0,shape[0]),("tangent_um",1,shape[1])]:
        offsets = (np.arange(length)-length//2)*D_PITCH
        ticks = offsets[:,None] if axis==0 else offsets[None,:]
        _check(np.allclose(values(key),ticks,rtol=0,atol=1e-9),"Wrong physical spacing")
    for method in ("r2","candidate"):
        _check(np.allclose(f2(xyz(method+"_f0")),xyz(method+"_f2"),
                           equal_nan=True,atol=1e-10,rtol=0),"F0/F2 disagreement")
    section = Section(ident, f"{trace}   ·   ΔNCC vs full R2   {_signed(delta)}",
                      values("d"),values("r2"),values("candidate"),
                      xyz("r2_f0"),xyz("candidate_f0"),d,mask("d_valid"),
                      mask("r2_valid"),mask("candidate_valid"))
    arrays,valid,common,points = _validate(section,shape,site_panel=True)
    for i,(image,support,coords) in enumerate(zip(arrays,valid,points)):
        block = site["D"] if i==0 else site["F"]
        relative = (coords if i==0 else f2(coords))-64*np.asarray(block)
        _check(np.array_equal(np.isfinite(image),support),"Inconsistent sample mask")
        _check(np.array_equal(((relative>=0)&(relative<=63)).all(axis=2),support),
               "Block support mismatch")
    _check(np.array_equal(common,mask("shared")) and
           int(common.sum())==meta["common"]==site["shared"] and
           int(common[:,shape[1]//2].sum())==meta["profile_common"]==site["shared_centerline"] and
           [int(m.sum()) for m in valid]==meta["valid_d_r2_candidate"],"Coverage mismatch")
    return section,(arrays,valid,common,points)


def render_saved(folder, target, labels, heading):
    """Write a single new PNG from a panel.json and samples.csv pair."""
    folder,target=Path(folder),Path(target)
    doc=_load(folder/"panel.json")
    shape=(33,41)
    _check(doc["source"]=="full_r2" and doc["reference_sha256"]==R2_SHA256 and
           doc["candidate_name"].lower()=="candidate" and doc["window"]==[0,255] and
           doc["coordinate_order"]=="XYZ" and doc["shape_normal_tangent"]==list(shape) and
           (doc["sample_step_um"],doc["f0_um"],doc["f2_um"])==(D_PITCH,F0_PITCH,F2_PITCH),
           "Wrong frame or comparator")
    with (folder/"samples.csv").open(encoding="utf8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    n=shape[0]*shape[1]
    _check(len(labels)==len(doc["rows"])==len(doc["sites"]) and len(rows)==n*len(labels),
           "Incomplete panel")
    parts=[_read_site(rows[i*n:(i+1)*n],doc["rows"][i],doc["sites"][i],label,shape)
           for i,label in enumerate(labels)]
    sections,checked=zip(*parts)
    fig=_paint(sections,checked,shape,False,candidate_name="Candidate",site_panel=True,heading=heading)
    with target.open("xb") as f:
        fig.savefig(f,format="png",dpi=fig.dpi)
    fig.clear()


def build(trial, out):
    """Read completed results, then write only the three release figures."""
    trial,out=Path(trial),Path(out)
    raw,report=_load(trial/"rows.json"),_load(trial/"summary.json")
    selected=selection(raw)
    out.mkdir(parents=True,exist_ok=False)
    render_plot(raw,report,out/"change.png")
    render_saved(trial/"first",out/"first.png",selected["first"],"First available site on each survey grid")
    render_saved(trial/"extremes",out/"extremes.png",selected["extremes"],
                 "Largest paired loss and gain against full R2")
    return selected


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    print(build(args.trial,args.out))
