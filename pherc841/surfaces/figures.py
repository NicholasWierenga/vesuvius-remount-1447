"""Matched evidence sections for first listed vertices and labeled extremes."""
import json
from pathlib import Path

from panel import digest, SHARED, pair
from grids.grid841 import SEGMENTS
from sections.render_panel import render_panel
import controls841


def show(folder, blocks, model=None):
    folder=Path(folder)
    raw=json.loads((folder/"rows.json").read_bytes())
    if (model is None)!=(raw["model_sha"] is None):
        raise ValueError("Different panel or model")
    which="atlas" if model is None else "candidate"
    forward=(lambda d:controls841.evaluate(controls841.ATLAS,d)) if model is None else model.forward
    def one(row,why):
        return dict(blocks[row["id"]],role=why)
    picks=[]
    for g in SEGMENTS:
        for s in raw["rows"]:
            if s["segment"]==g:
                b=blocks[s["id"]]
                if b["f_block"] is not None and b["d_block"] is not None:
                    picks.append(one(s,g.split("-")[0][-6:]+" first available"))
                    break
    def draw(rows,tag):
        return render_panel(rows,folder/tag,name=which,fn=forward,official=pair.prior,
                            reference_sha256=pair.MAP_SHA)
    draw(picks,"first")
    def delta(r):
        return r["methods"][which]["texture"]["r"]-r["methods"]["official"]["texture"]["r"]
    names=["official","atlas"]+([] if model is None else ["candidate"])
    usable=[s for s in raw["rows"] if all(s["methods"][n]["texture"]["status"]=="ok" for n in names)]
    if len(usable)>=2:
        draw([one(min(usable,key=delta),"Selected lowest change"),
              one(max(usable,key=delta),"Selected highest change")],"extremes")
    if model is not None:
        from sections.registration_plot import render_plot
        report=json.loads((folder/"summary.json").read_bytes())
        labels = dict(zip(SEGMENTS,["w00","214732","022814"]))
        render_plot(raw,report,folder/"change.png",grid_names=labels)


