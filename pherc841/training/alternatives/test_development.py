"""No CT, saved parameters, network, or scientific test split required."""
import io
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import compare841 as cli
from . import eric841, hagh841, records841 as records, yuichi841


def fake_records(monkeypatch):
    a = np.diag([.25,.5,1.])
    t = np.array([1.,2.,3.])
    fwd = np.column_stack((a,t)).tolist()
    back = np.column_stack((np.linalg.inv(a),-np.linalg.solve(a,t))).tolist()
    def field(scale, weight):
        return dict(centre=[0.,0.,0.],scale=scale,control_points=[[0.,0.,0.]],
                    weights=[weight],affine=np.zeros((4,3)).tolist())
    bend = field(2, [2.,0.,0.])
    bend.update(model="thin-plate-spline",kernel="-r",inverse=field(4,[0.,4.,0.]))
    D,F=hagh841.D,hagh841.F
    data = dict(r2={}, atlas=dict(transformation_matrix=fwd,deformation=bend),
                yuichi=dict(transformation_matrix=fwd),
                hagh=[dict(from_volume_id=i, transforms=[dict(to_volume_id=j,matrix=m)])
                      for i,j,m in ((D,F,back),(F,D,fwd))])
    fake = {}
    payload = {}
    for k,v in data.items():
        name,url,_ = records.FILES[k]
        payload[url] = json.dumps(v).encode()
        fake[k] = name,url,sha256(payload[url]).hexdigest()
    monkeypatch.setattr(records,"FILES",fake)
    calls=[]
    def fetch(url,timeout):
        calls.append(url)
        return io.BytesIO(payload[url])
    monkeypatch.setattr(records,"urlopen",fetch)
    return calls


def test_pins_and_cache(monkeypatch, tmp_path):
    assert set(records.FILES) == {"r2","atlas","yuichi","hagh"}
    assert len({v[2] for v in records.FILES.values()})==4
    assert all(len(h)==64 and url.startswith("https://") and "holdout" not in url
               for _,url,h in records.FILES.values())
    calls=fake_records(monkeypatch)
    directory=tmp_path/"records"
    with pytest.raises(FileNotFoundError):
        records.prepare(directory)
    assert not calls
    records.prepare(directory,True)
    records.prepare(directory,True)
    assert len(calls)==4
    first = directory/records.FILES["atlas"][0]
    first.write_bytes(b"malformed")
    with pytest.raises(ValueError,match="SHA-256"):
        records.prepare(directory,True)
    assert first.read_bytes()==b"malformed" and len(calls)==4


def test_fixed_maps_on_synthetic_inputs(monkeypatch,tmp_path):
    fake_records(monkeypatch)
    monkeypatch.setenv("PHERC841_CACHE",str(tmp_path))
    records.prepare(None,True)
    x=np.array([[3.,4.,0.]])
    for source in (yuichi841,hagh841):
        model=source.load_model()
        np.testing.assert_allclose(model.inverse(x), [[1.75,4,3]])
        np.testing.assert_allclose(model.forward(x), [[8,4,-3]])
    atlas=eric841.load_model()
    np.testing.assert_allclose(atlas.inverse(x), [[-3.25,4,3]])
    np.testing.assert_allclose(atlas.forward(x), [[8,-1,-3]])


def test_manifest_exclusions_and_wrong_role(tmp_path):
    row=dict(role="dev",id=72,accepted=True,reason="ok",
             score=.8,xyz=[1,2,3],shift_xyz=[.2,.1,.1])
    other=dict(role="dev",id=73,accepted=False,reason="no_D")
    def run(record):
        (tmp_path/"matches.jsonl").write_text(
            json.dumps(record)+"\n"+json.dumps(other)+"\n",encoding="utf-8")
        return cli.checked_rows([tmp_path],"dev",[(72,74)],1)
    approved,summary=run(row)
    assert approved==[row] and summary[0]["excluded"]=={"no_D":1}
    for bad in (dict(role="train"),dict(role="reserve"),dict(id=73),
                dict(reason="flat"),dict(score=float("nan"))):
        with pytest.raises(ValueError):
            run(dict(row,**bad))


def test_replay_reuses_settings_and_restores_paths(tmp_path):
    a = np.arange(12).reshape(-1,3)
    shift = np.zeros_like(a)
    cc = np.full(len(a),.73)
    prior=object()
    dev=SimpleNamespace(PARAMETERS="untouched", Registered=lambda obj,field:(obj,field))
    def panel(rows):
        assert dev.PARAMETERS==tmp_path/"map_transform.json"
        assert records.records_dir()==tmp_path and rows==[1]
        return {"r2":prior}
    dev.panel=panel
    def fit(x,y,cc,**kw):
        assert x is a and y is shift
        np.testing.assert_array_equal(cc,np.full(len(a),.73))
        return kw
    source=SimpleNamespace(discretize=fit, GRID={"step":160.,"cap":3.,"radius":1280.},
                           CANDIDATES={"iso":{"power":4},"long":{"power":8}})
    models=cli.panel((dev,source,records,fit),tmp_path,[1],(a,shift,cc))
    assert list(models)==["r2","rbf2_0.15","rbf1_0.03","rbf1_0.15","iso","long"]
    assert models["rbf2_0.15"]==(prior,dict(zscale=2,smoothing=.15,radius=1500.,max_shift=3.))
    assert models["iso"]==(prior,dict(power=4,**source.GRID))
    assert models["long"]==(prior,dict(power=8,**source.GRID))
    assert records.ACTIVE.get() is None and dev.PARAMETERS=="untouched"

def _synthetic_comparison():
    """Use the shipped numerical fits, with a synthetic prior and fake record bytes."""
    dev, fit, rec, rbf = cli.runtime()
    assert rec is records

    class Identity:
        def forward(self,x): return x.copy()
        def inverse(self,x): return x.copy()
        def affine(self,x,inverse=False): return x.copy()

    with pytest.MonkeyPatch.context() as m:
        fake_records(m)
        folder=records.prepare(Path("synthetic-records"),fetch=True)
        m.setattr(dev,"load_prior",lambda path:Identity())
        rng=np.random.default_rng(17)
        x=rng.uniform(2800,3200,(14,3))
        shift=rng.uniform(-.03,.03,(14,3))
        cc=rng.uniform(.58,.95,14)
        rows=[dict(xyz=a,shift_xyz=b,score=c) for a,b,c in zip(x,shift,cc,strict=True)]
        models=cli.panel((dev,fit,rec,rbf),folder,rows,(x,shift,cc))
        a=rng.uniform(2800,3200,(20,3))
        b=a+rng.uniform(-.1,.1,(20,3))
        scored=dev.score(models,a,b)
        for direction in ("forward","reverse"):
            result=scored[direction]
            assert set(result)==set(cli.METHODS)
            assert all(v["n"]==20 and np.isfinite(v["mean"]) for v in result.values())


def test_frozen_training_runtime(tmp_path):
    """Use a fresh interpreter so the training and compact model modules cannot collide."""
    import os
    import subprocess
    import sys

    training = Path(__file__).resolve().parent.parent
    if not (training/"develop841.py").is_file():
        pytest.skip("Install this optional folder under training/ to run refit integration")
    env = dict(os.environ, PYTHONPATH=str(training), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    call = "from alternatives.test_development import _synthetic_comparison as run; run()"
    subprocess.run([sys.executable, "-B", "-c", call], env=env, cwd=tmp_path, check=True)
