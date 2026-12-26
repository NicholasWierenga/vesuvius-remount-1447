"""Exercise the evidence replay on synthetic inputs only."""
import csv
import json

import numpy as np
import pytest

from .block_phantom import alternative, native_records, reference
from .build_figures import _read_site, render_saved, selection
from .registration_plot import GRID_NAMES
from .render_panel import render_panel


def test_site_order_and_common_support():
    segments=list(GRID_NAMES)
    def item(tag,grid,delta,missing=False):
        result={key:dict(texture=dict(status="ok",r=val))
                for key,val in (("candidate",delta),("official",0.),("atlas",.12))}
        if missing:
            result["atlas"]["texture"]={"status":"missing"}
        return dict(id=tag,segment=segments[grid],methods=result)
    raw={"rows":[item("a",0,-.09),item("invalid",0,-.8,True),item("b",1,-.03),
                 item("c",2,.04),item("low",0,-.2),item("high",0,.06)]}
    selected=selection(raw)
    assert selected["first"]==[("a","w00",-.09),("b","214732",-.03),("c","022814",.04)]
    assert [s[0] for s in selected["extremes"]]==["low","high"]
    with pytest.raises(ValueError,match="First available"):
        selection({"rows":raw["rows"][1:]})


def test_csv_replay_rejects_changed_support(tmp_path):
    source=tmp_path/"scratch"
    render_panel(native_records()[:1],source,name="candidate",
                 fn=alternative,official=reference,source="phantom")
    manifest=json.loads((source/"panel.json").read_bytes())
    row,site=manifest["rows"][0],manifest["sites"][0]
    with (source/"samples.csv").open(encoding="utf8") as stream:
        records=list(csv.DictReader(stream))
    args=(row,site,(site["id"],"synthetic",0.),(33,41))
    restored,(_,_,common,_)=_read_site(records,*args)
    assert common.sum()==site["shared"] and restored.survey.shape==(33,41)
    assert np.isnan(restored.r2[~restored.r2_valid]).all()
    records[0]["shared"]=str(1-int(records[0]["shared"]))
    with pytest.raises(ValueError,match="Coverage"):
        _read_site(records,*args)
    with pytest.raises(ValueError,match="frame"):
        render_saved(source,tmp_path/"not-real.png",[args[2]],"Synthetic")
    assert not (tmp_path/"not-real.png").exists()
