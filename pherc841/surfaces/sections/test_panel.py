"""Native-block adapter QA. Every volume and mapping is synthetic."""
import csv
import json

import numpy as np
import pytest

from .block_phantom import alternative, native_records, reference
from .render_panel import _prepare, _sample, render_panel
from .section_view import D_SHAPE, d_grid, f2


def test_interpolation_at_edges_and_fractional_xyz():
    z,y,x=np.indices((64,)*3,dtype=np.uint8)
    block=np.array([2,7,5])
    local=np.array([[[0,0,0],[43.875,31.5,6.125],[63,63,63],[63.01,2,2],[-.01,3,30],
                     [25,33,np.nan]]])
    for k,axis in enumerate([x,y,z]):
        got,valid=_sample(axis,block,block*64+local,D_SHAPE)
        assert valid.tolist()==[[True,True,True,False,False,False]]
        assert np.array_equal(got[valid],local[valid][:,k])
        assert np.isnan(got[~valid]).all()
    # A fractional sample combines all eight distinct neighbors without uint8 rounding.
    data=np.zeros_like(x)
    data[7:9,12:14,19:21]=np.array([[[0,1],[4,18]],[[9,21],[89,255]]])
    q=np.array([[[19.125,12.375,7.25]]])
    got,_=_sample(data,block,block*64+q,D_SHAPE)
    expected=sum(data[7+i,12+j,19+k]*zi*yj*xk
                 for i,zi in enumerate([.75,.25]) for j,yj in enumerate([.625,.375])
                 for k,xk in enumerate([.875,.125]))
    assert got[0,0]==pytest.approx(expected,abs=1e-10)


def test_equal_inputs_and_missing_support_without_clamping():
    rec=native_records()[1]
    rec["d_xyz"][0]=rec["D"][0]*64+.25
    xyz=d_grid(rec["d_xyz"],rec["u"],rec["n"])
    calls=[]

    def transform(p):
        calls.append(p.copy())
        p[:]=4*(np.array(rec["F"])*64+np.array([20,25,30]))+1.5
        p[0]=np.nan
        return p

    def shifted(p):
        q=transform(p)
        q[:,0]+=4*64
        return q

    row,meta=_prepare(rec,shifted,transform)
    assert len(calls)==2
    for p in calls:
        assert p.shape==(1353,3) and np.array_equal(xyz.reshape(-1,3),p)
    assert row.survey_valid.sum()==33*21
    assert row.r2_valid.sum()==1352
    assert not row.candidate_valid.any() and np.isnan(row.candidate).all()
    assert meta["shared"]==meta["shared_centerline"]==0 and not meta["center_supported"]
    assert np.array_equal(row.d_xyz,xyz)


def test_two_mappings_and_native_panel(tmp_path):
    records=native_records()
    out=tmp_path/"preview"
    original=[(r["d_block"].copy(),r["f_block"].copy()) for r in records]
    panel=render_panel(records,out,fn=alternative,official=reference,source="phantom",name="atlas")
    assert json.loads((out/"panel.json").read_text())==panel
    assert [s["shared"] for s in panel["sites"]]==[1188,1353,965]
    assert [s["shared_centerline"] for s in panel["sites"]]==[33,33,23]
    assert [s["id"] for s in panel["sites"]]==[r["id"] for r in records]
    assert [s["role"] for s in panel["sites"]]==[r["role"] for r in records]
    assert panel["candidate_name"]=="atlas"
    with (out/"samples.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==3*1353
    for i,rec in enumerate(records):
        assert np.array_equal(rec["d_block"],original[i][0])
        assert np.array_equal(rec["f_block"],original[i][1])
        got=rows[i*1353:(i+1)*1353]
        center=got[16*41+20]
        assert float(center["normal_um"])==float(center["tangent_um"])==0
        for key,func in [("r2",reference),("candidate",alternative)]:
            d0=rec["d_xyz"].reshape(1,3)
            f0=func(d0)[0]
            for j,axis in enumerate("xyz"):
                assert float(center[f"{key}_f0_{axis}"])==f0[j]
                assert float(center[f"{key}_f2_{axis}"])==f2(f0)[j]
        pairs=np.array([[float(r["d"]),float(r["candidate"])] for r in got if r["shared"]=="1"])
        corr=np.corrcoef(pairs.T)[0,1]
        assert corr<-.8 if i==2 else corr>.7
    with pytest.raises(FileExistsError):
        render_panel(records,out,fn=alternative,official=reference,source="phantom")


def test_bad_record_and_missing_provenance(tmp_path):
    rec=native_records()[0]
    for k,v in [("D",[0.,1.,2.]),("F",[-1,0,1]),("f_block",np.zeros((63,64,64),np.uint8))]:
        with pytest.raises(ValueError):
            _prepare(dict(rec,**{k:v}),alternative,reference)
    with pytest.raises(ValueError,match="N×3"):
        _prepare(rec,lambda p: p[:100],reference)
    with pytest.raises(ValueError,match="digest"):
        render_panel([rec],tmp_path/"bad",fn=alternative,official=reference)
    assert not (tmp_path/"bad").exists()
