"""Generated mask-only stress case with constant tissue in each scan."""
import json
import numpy as np
from . import profile_check as pc
from . import positive as ps


def summarize(volume, positions):
    codes = ps.tap_status(volume,positions)
    return dict(samples=int(codes.size), passing=ps.all_positive(volume,positions),
                nonpositive=int((codes==ps.NONPOSITIVE).sum()),
                nonfinite=int((codes==ps.NONFINITE).sum()),
                outside=int((codes==ps.OUTSIDE).sum()))


def run():
    center=np.array([31.5,31.5,31.5])
    def d_to_f0(a):
        return 4*(center+(a-center)*pc.D_UM/pc.F2_UM)+1.5
    d,f,_=pc.grids(center,*np.eye(3),d_to_f0)
    a=np.zeros((64,)*3,np.uint8)
    b=np.zeros_like(a)
    a[32:]=120
    b[32:]=155
    x=pc.sample(a,d)
    y=pc.sample(b,f)
    result=dict(mask_edge=pc.score(x,y), D=summarize(a,d),
                F_center=summarize(b,f[pc.CENTER]),F_search=summarize(b,f))
    # Remove the boundary by filling each grid with a single constant.
    a.fill(120)
    b.fill(155)
    result["constant_unmasked"]=pc.score(pc.sample(a,d),pc.sample(b,f))
    result["positive_unmasked"]=bool(ps.all_positive(a,d) and ps.all_positive(b,f))
    return result


if __name__=="__main__":
    data=run()
    text=json.dumps(data,indent=2,allow_nan=False)
    print(text)
