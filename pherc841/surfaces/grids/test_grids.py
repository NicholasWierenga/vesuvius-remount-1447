"""Synthetic and mesh-only tests, no downloads or external model imports."""
import json
from types import SimpleNamespace
import numpy as np
import pytest

if __package__:
    from . import grid841 as grid
    from .transfer841 import transfer, write_transfer, read_tifxyz, SCALE_F
else:
    import grid841 as grid
    from transfer841 import transfer, write_transfer, read_tifxyz, SCALE_F


def fake_pair():
    segment = grid.SEGMENTS[0]
    d = np.full((*grid.GRID_SHAPES[segment],3), -1, np.float32)
    d[0,:6]=np.array([[100+q,200+q,300+q] for q in range(6)])
    d[0,6]=[8000,200,300]
    return SimpleNamespace(segment=segment,d0=d,d_valid=grid.valid_xyz(d),
                           d_in_bounds=grid.in_bounds(d,grid.D0_SHAPE_ZYX))


class Example:
    """Deliberately produce points below Z=0 and near the F2 boundary."""
    def __init__(self):
        self.calls=[]

    def forward(self, points):
        assert points.ndim==2 and points.shape[1]==3 and points.dtype==np.float64
        assert np.all((points[:,0]>=100)&(points[:,0]<105))
        self.calls.append(len(points))
        result=points.copy()
        result[:,2]=np.array([-1.,1.49,1.5,2.,1.5-1.e-8])[points[:,0].astype(int)-100]
        return result


def test_manifest():
    obj=grid.manifest()
    assert len(obj)==27
    assert sum(int(a["bytes"]) for a in obj.values())==3630936
    assert all("/segments/" in r["url"] or r["url"].endswith("/.zarray") for r in obj.values())
    assert all("-t2.tifxyz/" in r["url"] for k,r in obj.items() if "/F0/" in k)


def test_xyz_bounds():
    x=np.array([[1,2,-1],[-1,-1,-1],[1,2,0],[8,5,3],[9,5,3],[8,5,np.nan]],float)
    assert grid.valid_xyz(x).tolist()==[True,False,True,True,True,False]
    assert grid.in_bounds(x,(4,6,9)).tolist()==[False,False,True,True,False,False]
    assert not grid.in_bounds(x,(4,6,9),1).any()
    assert np.array_equal(grid.fine_level2(x)[1],[-1,-1,-1])
    assert np.array_equal(grid.fine_level2(np.array([1.5,5.5,9.5])),[0,1,2])


def test_optional_source_domain_and_representation(tmp_path):
    pair=fake_pair()
    policy=np.ones_like(pair.d_valid)
    policy[0,5]=False
    m=Example()
    result=transfer(pair,m,batch=2,source_domain=policy)
    assert m.calls==[2,2,1]
    assert result.mapped.sum()==5
    assert result.reason[0,:8].tolist()==[24,16,0,0,48,4,2,1]
    assert result.support.sum()==2
    assert result.f0[0,0,2]==-1 and result.mapped[0,0]
    assert np.array_equal(pair.d0,result.d0)
    path=tmp_path/"export"
    info=write_transfer(result,path,transform_id="synthetic",support_copy=True)
    assert info["negative_z"]==1
    raw,meta=read_tifxyz(path/"raw.tifxyz")
    clean,_=read_tifxyz(path/"supported.tifxyz")
    assert meta["bbox"][0][2]==-1
    assert np.allclose(meta["scale"],[SCALE_F]*2)
    assert raw.tobytes()==result.f0.tobytes()
    assert np.array_equal(clean[result.support],result.f0[result.support])
    assert (clean[~result.support]==-1).all()
    with np.load(path/"support.npz",allow_pickle=False) as state:
        assert state["d0"].tobytes()==pair.d0.tobytes()
        assert state["mapped"][0,0] and not state["support"][0,0]
    with pytest.raises(FileExistsError):
        write_transfer(result,path,transform_id="must-fail")


@pytest.mark.parametrize("model", [
    lambda p: np.full_like(p,-1),
    lambda p: np.full_like(p,np.nan),
    lambda p: np.full_like(p,1.e45),
    lambda p: p[:,0],
])
def test_model_failures_are_not_holes(model):
    with pytest.raises(ValueError):
        transfer(fake_pair(),model)


def test_raw_only(tmp_path):
    result=transfer(fake_pair(),lambda x:x)
    path=tmp_path/"raw-only"
    write_transfer(result,path,transform_id="synthetic")
    assert not (path/"supported.tifxyz").exists()
    assert (path/"raw.tifxyz"/"meta.json").exists()
    assert json.loads((path/"transfer.json").read_text())["mapped"]==6


@pytest.mark.skipif(grid.DEFAULT_CACHE is None or not (grid.DEFAULT_CACHE/"D0.zarray").is_file(),reason="Optional geometry cache absent")
def test_published_grids_offline():
    results=[grid.describe(grid.load_pair(s)) for s in grid.SEGMENTS]
    assert [r["mesh_nodes"] for r in results]==[36829,37027,34875]
    assert [r["holes"] for r in results]==[13389,17725,11185]
    assert [r["f0_outside"] for r in results]==[536,568,0]
    assert [r["f2_outside"] for r in results]==[540,572,0]
    assert sum(r["supported_centers"] for r in results)==107619

