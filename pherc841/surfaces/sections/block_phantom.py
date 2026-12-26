"""Test-only native-block phantoms. No file inputs or transform data."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .phantom import paper
    from .render_panel import render_panel
    from .section_view import D_PITCH,F2_PITCH
else:
    from phantom import paper
    from render_panel import render_panel
    from section_view import D_PITCH,F2_PITCH


# The target has a deliberate curved XY shear; all distances below are synthetic.
D_LOC = np.array([30.25,31.5,32.25])
F_LOCS = np.array([[12.25,30.,33.],[31.5,32.,32.],[20.25,30.,6.5]])
RATIO = D_PITCH/F2_PITCH
TANGENT = np.array([.8,.6,0.])
NORMAL = np.array([0.,0.,1.])


def _warp(points, shifts):
    k = (points[:,2]//64).astype(int)-3
    survey = np.column_stack([np.ones(len(k)),2*np.ones(len(k)),3+k])*64 + D_LOC
    fine = np.column_stack([6*np.ones(len(k)),8*np.ones(len(k)),10+k])*64 + F_LOCS[k]
    delta = points-survey
    tangent = delta@TANGENT
    fine += RATIO*delta
    fine[:,2] += RATIO*(.003*tangent**2 + np.asarray(shifts)[k])
    return 4*fine+1.5


def reference(points):
    return _warp(points,[1.6,.10,.08])


def alternative(points):
    return _warp(points,[.02,6.75,.38])


def native_records():
    z,y,x = np.indices((64,)*3,dtype=np.float64)
    d_t = (x-D_LOC[0])*.8 + (y-D_LOC[1])*.6
    d = np.rint(paper(d_t,z-D_LOC[2])).astype(np.uint8)
    records=[]
    for i,title in enumerate(("Reference offset","One-layer displacement","Inverted contrast and edge loss")):
        cx,cy,cz=F_LOCS[i]
        t=((x-cx)*.8+(y-cy)*.6)/RATIO
        n=(z-cz)/RATIO-.003*t**2
        f=paper(t,n)
        if i==2:
            f=255-f
        D = np.array([1,2,3+i])
        records.append(dict(id=f"Phantom {i+1}",role=title,D=D,F=[6,8,10+i],
                            d_xyz=D*64+D_LOC,u=TANGENT,n=NORMAL,d_block=d.copy(),
                            f_block=np.rint(f).astype(np.uint8)))
    return records


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    summary=render_panel(native_records(),p.parse_args().target,name="atlas",fn=alternative,
                         official=reference,source="phantom")
    print([(s["id"],s["shared"],s["shared_centerline"]) for s in summary["sites"]])
