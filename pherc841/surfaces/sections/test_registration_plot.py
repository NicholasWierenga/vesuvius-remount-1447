"""Artificial data only. Run as a script with a new folder for two example figures."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from .registration_plot import COMPS, _extract, _plot, _signed, render_plot


def fixture(zero=False):
    rng=np.random.default_rng(841)
    grids=["Synthetic grid A","Synthetic grid B","Synthetic grid C"]
    keys=["official","atlas","candidate"]
    meta=dict(sites="artificial-sites",blocks="artificial-blocks",model_sha="artificial-model")
    raw=dict(meta,rows=[])
    cells={g:[] for g in grids}
    for gidx,grid in enumerate(grids):
        for i in range(33 if gidx==0 else 32):
            base=.58+.03*rng.normal()
            dr,da=rng.normal((.004*(1-gidx),.001*(gidx-1)),(.008,.003))
            if i%5==1:
                dr,da=0.,.000003
            if zero:
                dr=da=0.
            values=[base-dr,base-da,base]
            methods={k:dict(positive_texture=False,texture=dict(status="ok",r=v,raw=.2))
                     for k,v in zip(keys,values)}
            valid=i!=31
            if not valid:
                methods[keys[gidx]]["texture"]={"status":"missing"}
            cube=[i if i<27 else i-27,0,gidx]
            if i==0:
                cube=[0,0,0]  # shared on all three grids
            raw["rows"].append(dict(segment=grid,id=f"test-{gidx}-{i}",cube=cube,methods=methods))
            if valid:
                cells[grid].append(values)
    methods={}
    for j,name in enumerate(keys):
        means={g:float(np.mean(np.array(cells[g])[:,j])) for g in grids}
        methods[name]=dict(segment_means=means,equal_mesh_mean=float(np.mean(list(means.values()))))
    # Fixed illustrative endpoints. This test does not estimate intervals.
    intervals = [[0.,0.],[0.,0.]] if zero else [[-.0061,.0072],[-.0018,.0014]]
    pairs={c:dict(equal_mesh_mean=dict(simultaneous95=ci)) for c,ci in zip(COMPS,intervals)}
    cubes=len({tuple(row["cube"]) for row in raw["rows"] if
               all(entry["texture"]["status"]=="ok" for entry in row["methods"].values())})
    group=dict(n=94,attempted=97,n_by_segment={g:len(cells[g]) for g in grids},
               origin="canonical",metric="texture",positive=False,cubes=cubes,
               methods=methods,inference={"256":{"contrasts":pairs}})
    return raw,dict(meta,main=keys,contrasts={"main_texture":group})


@pytest.mark.parametrize("zero",[False,True])
def test_dot_identity_shared_scale_and_legibility(tmp_path,zero):
    raw,report=fixture(zero)
    block=report["contrasts"]["main_texture"]
    data=_extract(raw,report)
    assert data["sites"]==[32,31,31] and data["common"]==94
    assert [len(v) for v in data["dots"]]==[27,28,28]
    paired = [s for s in raw["rows"] if s["segment"]=="Synthetic grid A" and s["cube"]==[0,0,0]]
    assert len(paired)==2
    expected_official=np.mean([s["methods"]["candidate"]["texture"]["r"]-
                               s["methods"]["official"]["texture"]["r"] for s in paired])
    assert data["dots"][0][0,0]==pytest.approx(expected_official)
    fig=_plot(data,True,{})
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    assert len(set(ax.get_xlim() for ax in fig.axes))==1
    assert fig.axes[0].get_xlim()[0]==-fig.axes[0].get_xlim()[1]
    assert fig.axes[0].get_xlim()[1] >= .02
    assert len({ax.collections[0].get_sizes()[0] for ax in fig.axes[:6]})==1
    for i,ax in enumerate(fig.axes[:6]):
        scatter=ax.collections[0]
        xy=scatter.get_offsets()
        assert len(xy)==[27,28,28][i//2]
        np.testing.assert_allclose(xy[:,0],data["dots"][i//2][:,i%2])
        pixels=ax.transData.transform(xy)
        diff=pixels[None,:,:]-pixels[:,None,:]
        distances=np.linalg.norm(diff,axis=-1)
        np.fill_diagonal(distances,np.inf)
        diameter=np.sqrt(scatter.get_sizes()[0])*fig.dpi/72
        assert distances.min()>diameter
    for i,item in enumerate(fig.texts):
        bbox=item.get_window_extent(renderer)
        assert bbox.x0>=0 and bbox.x1<=fig.bbox.width and bbox.y0>=0 and bbox.y1<=fig.bbox.height
        assert not any(bbox.overlaps(other.get_window_extent(renderer)) for other in fig.texts[i+1:])
    fig.clear()
    target=tmp_path/"plot.png"
    manifest=render_plot(raw,report,target,synthetic=True)
    assert manifest["simultaneous95"]==[block["inference"]["256"]["contrasts"][k]
                                        ["equal_mesh_mean"]["simultaneous95"] for k in COMPS]
    assert manifest["equal_grid_delta"]==data["overall"].tolist()
    if zero:
        assert manifest["near_zero"]==[[27,27],[28,28],[28,28]]
        assert manifest["equal_grid_delta"]==[0.,0.]
    with Image.open(target) as im:
        im.verify()
    with pytest.raises(FileExistsError):
        render_plot(raw,report,target,synthetic=True)


def test_diagnostic_refusals(tmp_path):
    assert _signed(0.)=="0.0000" and _signed(-.0000006)!="0.0000"
    raw,report=fixture()
    raw["rows"][0]["methods"]["atlas"]["texture"]["r"]+=.001
    with pytest.raises(ValueError,match="Site means"):
        render_plot(raw,report,tmp_path/"stale.png",synthetic=True)
    raw,report=fixture()
    report["contrasts"]["main_texture"]["inference"]["256"]["contrasts"]["atlas"]["equal_mesh_mean"]["simultaneous95"]=[.2,-.2]
    with pytest.raises(ValueError,match="interval"):
        render_plot(raw,report,tmp_path/"bad.png",synthetic=True)
    assert not list(tmp_path.iterdir())


if __name__=="__main__":
    folder=Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=False)
    for zero,name in [(False,"mixed"),(True,"zero")]:
        print(name,render_plot(*fixture(zero),folder/(name+".png"),synthetic=True))
