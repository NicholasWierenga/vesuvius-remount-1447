"""Artificial multilayer controls. Never reads external files, images or transforms."""
from pathlib import Path
import argparse

import numpy as np

if __package__:
    from .section_view import D_PITCH, F2_PITCH, Section, d_grid, render
else:
    from section_view import D_PITCH, F2_PITCH, Section, d_grid, render


def paper(t, n):
    # Analytic density in survey voxel units. Five similar but distinct layers.
    bend = 1.20*np.sin(t/6.8) + .14*np.cos(t/3)
    distance = n - bend
    value = 15 + 2.5*np.cos(.59*t + .43*n)
    for k, strength in enumerate((132,191,218,172,144)):
        offset = (k-2)*6.75 + .16*np.sin(t/4+k)
        sigma = .82+.12*np.cos(.33*t+k)
        value += strength*(.9+.08*np.sin(.5*t+k))*np.exp(-.5*((distance-offset)/sigma)**2)
    return value


def phantoms(shape=(33,41)):
    h,w = shape
    y,x = np.indices(shape,dtype=float)
    n,t = y-h//2,x-w//2
    ratio = D_PITCH/F2_PITCH
    survey = paper(t,n)
    rows = []
    for r,(name,ref_shift,alt_shift) in enumerate([
        ("Bent layers with a known reference offset", 1.9, .17),
        ("Candidate shifted by one layer", .09, 6.75),
        ("Reversed F contrast and missing samples", .12, .42)]):
        d = d_grid((230.25,300.75,500.5+64*r),(.8,.6,0.),(0.,0.,1.),shape)
        u0 = 18.75 if r==0 else 120.
        v0 = 130.
        def target(shift):
            # This is a synthetic nonlinear coordinate field, never an official warp.
            u = u0 + t*ratio
            v = v0 + (n+.0025*t*t+shift+.07*np.sin(.17*t))*ratio
            z = 210.+r*40+.11*np.sin(.2*t)+.05*n
            xyz = np.stack((u,v,z),axis=-1)
            # Analytic inverse of the ideal field gives the sampling point in the phantom.
            tx = (u-u0)/ratio
            nx = (v-v0)/ratio-.0025*tx*tx
            value = paper(tx,nx)
            if r==2:
                value = 255-value  # a negative control in the input, never a display flip
            valid = (u>=0)&(v>=0)&(z>=0)
            if r==2:
                valid &= ~((n>7) & (t>-.50*n))
                if shift == alt_shift:
                    valid &= ~((t < -9) & (n < -3))
            return np.where(valid,value,np.nan),4*xyz+1.5,valid

        a,ax,am = target(ref_shift)
        b,bx,bm = target(alt_shift)
        rows.append(Section(name, "region" if r==0 else "control", survey.copy(),a,b,ax,bx,d,
                            np.ones(shape,bool),am,bm))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="New private output folder")
    args=parser.parse_args()
    result=render(phantoms(),args.out,source="phantom")
    print(result["rows"])
