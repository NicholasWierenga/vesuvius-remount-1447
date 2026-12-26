"""Side-by-side normal sections on a shared, centered D0 lattice.

This module consumes prewarped arrays only. It neither accesses volumes nor fits
or evaluates a transform. All point coordinates are absolute voxel-center XYZ.
"""
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


D_PITCH, F0_PITCH, F2_PITCH = 9.366, 2.403, 9.612
D_SHAPE = (7703, 7703, 19400)  # XYZ, not array order
F0_SHAPE, F2_SHAPE = (30469, 30469, 15121), (7618, 7618, 3781)
R2_SHA256 = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
INK, FAINT, LINE = "#162e40", "#476174", "#cedce2"
MISSING, CENTER = "#d7b1df", "#24d8bc"
COLORS = ("#152c40", "#db681b", "#146ab2")


@dataclass(frozen=True)
class Section:
    name: str
    role: str  # region or control
    survey: np.ndarray
    r2: np.ndarray
    candidate: np.ndarray
    r2_xyz: np.ndarray         # F0 positions, shape (H,W,3)
    candidate_xyz: np.ndarray  # F0 positions
    d_xyz: np.ndarray          # survey plane in D0
    survey_valid: np.ndarray
    r2_valid: np.ndarray
    candidate_valid: np.ndarray


def f2(xyz):
    return (np.asarray(xyz, dtype=np.float64) + .5)/4 - .5


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def d_grid(center_xyz, tangent_xyz, normal_xyz, shape=(33, 41)):
    """Return an H×W×3 plane. Rows increase along +normal, columns along +tangent."""
    c, t, n = (np.asarray(p, dtype=np.float64) for p in (center_xyz, tangent_xyz, normal_xyz))
    _check(all(q.shape == (3,) and np.isfinite(q).all() for q in (c, t, n)), "Expected finite XYZ")
    basis = np.stack((n, t))
    _check(np.allclose(basis @ basis.T, np.eye(2), rtol=0, atol=1e-6),
           "Provide unit, orthogonal tangent and normal in D0 XYZ")
    _check(len(shape) == 2 and all(s >= 3 and s % 2 == 1 for s in shape),
           "Use odd heights and widths for one central sample")
    h, w = shape
    return c + (np.arange(w)-w//2)[None,:,None]*t + (np.arange(h)-h//2)[:,None,None]*n


def _inside(p, shape):
    return (np.isfinite(p) & (p >= 0) & (p <= np.asarray(shape)-1)).all(axis=-1)


def _validate(row, shape, site_panel=False):
    _check(isinstance(row.role,str) and row.role.strip() and row.role.isprintable()
           and (site_panel or row.role in ("region","control")) and isinstance(row.name,str) and
           row.name.strip() and len(row.name) <= 54 and row.name.isprintable(),
           "Use region or control and a printable short name")
    h,w = shape
    survey_xyz = np.asarray(row.d_xyz, dtype=float)
    points = [survey_xyz,np.asarray(row.r2_xyz,dtype=float),np.asarray(row.candidate_xyz,dtype=float)]
    _check(all(p.shape == (h,w,3) for p in points), "Need aligned H×W×3 XYZ grids")
    center = survey_xyz[h//2,w//2]
    tangent = survey_xyz[h//2,w//2+1]-center
    normal = survey_xyz[h//2+1,w//2]-center
    expected = d_grid(center,tangent,normal,shape)
    _check(np.allclose(expected,survey_xyz,atol=1e-5,rtol=0), "Nonuniform D0 grid or swapped axes")
    arrays = [np.asarray(a,dtype=np.float64) for a in (row.survey,row.r2,row.candidate)]
    valid = [np.asarray(m) for m in (row.survey_valid,row.r2_valid,row.candidate_valid)]
    for i,(a,m,p) in enumerate(zip(arrays,valid,points)):
        _check(a.shape == m.shape == shape and m.dtype == bool,"Expected matching arrays and bool masks")
        support = _inside(p,D_SHAPE) if i==0 else _inside(p,F0_SHAPE) & _inside(f2(p),F2_SHAPE)
        _check(not (m & ~support).any(),"Out-of-field coordinate marked valid")
        _check(np.isfinite(a[m]).all() and ((a[m] >= 0) & (a[m] <= 255)).all(),
               "Valid samples must be finite in [0,255]. No clipping.")
    common = valid[0] & valid[1] & valid[2]
    return arrays,valid,common,points


def _ticks(n):
    top = (n//2)*D_PITCH
    ticks = MaxNLocator(nbins=5,steps=[1,2,2.5,5,10],symmetric=True).tick_values(-top,top)
    return ticks[np.abs(ticks) <= top]


def _axes(ax, h, w, profile=False):
    ax.set_ylim(-h*D_PITCH/2,h*D_PITCH/2)
    ax.set_yticks(_ticks(h))
    if profile:
        ax.set_xlim(-4,259)
        ax.set_xticks([0,64,128,192,255])
        ax.grid(color="#d5dfe4",lw=.5)
    else:
        ax.set_xlim(-w*D_PITCH/2,w*D_PITCH/2)
        ax.set_xticks(_ticks(w))
        ax.axvline(0,color="#f9fafb",lw=.7,ls=(0,(2,4)),alpha=.85)
    ax.axhline(0,color="#098676" if profile else CENTER,lw=.9,ls=(0,(4,3)),zorder=4)
    ax.tick_params(length=2.8,pad=3,colors=FAINT,labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#8da1ad")
        spine.set_linewidth(.6)


def _paint(rows, checked, shape, phantom, candidate_name="Candidate", site_panel=False,
           heading="Normal sections in the survey frame"):
    h,w = shape
    plot_w, gap, left = 3.34,.37,.81
    plot_h = min(4.7,plot_w*h/w)
    fig_w = left + 4*plot_w + 3*gap + .36
    row_h = plot_h + 1.0
    fig_h = 1.37 + len(rows)*row_h + .78
    fig = Figure(figsize=(fig_w,fig_h),dpi=128,facecolor="white")
    FigureCanvasAgg(fig)

    def text(x,y,label,size=10,color=INK,weight="normal",align="left"):
        return fig.text(x/fig_w,1-y/fig_h,label,ha=align,va="center",fontsize=size,
                        color=color,fontweight=weight,fontfamily="DejaVu Sans",parse_math=False)

    def line(x0,x1,y,color=LINE,width=1,style="-"):
        fig.add_artist(Line2D([x0/fig_w,x1/fig_w],[1-y/fig_h]*2,transform=fig.transFigure,
                              color=color,lw=width,ls=style))

    cols = [left+j*(plot_w+gap) for j in range(4)]
    text(.29,.29,heading,19,weight="bold")
    text(fig_w-.35,.29,"SYNTHETIC PHANTOMS ONLY" if phantom else "PHerc. 841   /   NORMAL SECTIONS",
         11,color="#a44b10",weight="bold",align="right")
    text(.31,.66,"D0 grid  9.366 µm/step     •     F2 source  9.612 µm/voxel     •     "
         "Raw intensity  0–255     •     Positive contrast expected",11,FAINT)
    line(.3,fig_w-.3,.92)
    names = ("Survey D0", "F2 · synthetic reference" if phantom else "F2 · full nonlinear R2",
             "F2 · "+candidate_name,"Profiles at tangent zero")
    for x,name in zip(cols,names):
        text(x+plot_w/2,1.15,name,11.5,weight="bold",align="center")

    cmap = LinearSegmentedColormap.from_list("gray255",["#000000","#ffffff"],N=256)
    cmap = cmap.with_extremes(bad=MISSING)
    extent = (-w*D_PITCH/2,w*D_PITCH/2,-h*D_PITCH/2,h*D_PITCH/2)
    head_pairs = []
    for i,(row,(arrays,valid,common,points)) in enumerate(zip(rows,checked)):
        top=1.37+i*row_h
        line(.3,fig_w-.3,top)
        badge = chr(ord('A')+i)+"   "+("SITE" if site_panel else row.role.upper())
        text(.31,top+.22,badge,9,color="#087667",weight="bold")
        title = text(1.60,top+.22,row.name+" · "+row.role if site_panel else row.name,
                     10.8,weight="bold")
        counts = [int(m.sum()) for m in valid]
        support = text(fig_w-.35,top+.22, f"Valid samples    D {counts[0]:,}    Reference {counts[1]:,}    "
                       f"{candidate_name} {counts[2]:,}    Shared {common.sum():,} / {h*w:,}",9.2,FAINT,align="right")
        head_pairs.append((title,support))
        bottom = 1-(top+.46+plot_h)/fig_h
        for j, x in enumerate(cols):
            ax = fig.add_axes([x/fig_w,bottom,plot_w/fig_w,plot_h/fig_h])
            if j < 3:
                ax.imshow(np.ma.array(arrays[j],mask=~valid[j]),origin="lower",extent=extent,
                          cmap=cmap,vmin=0,vmax=255,interpolation="nearest",aspect="equal")
                if j == 0:
                    ax.set_ylabel("Normal (µm)",fontsize=9,color=INK)
            else:
                y = (np.arange(h)-h//2)*D_PITCH
                keep = common[:,w//2]
                for n in np.flatnonzero(~keep):
                    ax.axhspan(y[n]-D_PITCH/2,y[n]+D_PITCH/2,color=MISSING,lw=0)
                for a,color,style in zip(arrays,COLORS,("-","--",":")):
                    ax.plot(np.where(keep,a[:,w//2],np.nan),y,ls=style,lw=1.65,color=color,
                            marker=".",markersize=2.9,zorder=3)
                if not keep.any():
                    ax.text(.5,.64,"No shared profile",ha="center",transform=ax.transAxes,color=INK)
            _axes(ax,h,w,j==3)
            if j:
                ax.tick_params(labelleft=False)
            if i == len(rows)-1:
                ax.set_xlabel("Intensity (0–255)" if j==3 else "Tangent (µm)",fontsize=9,color=INK)

    base=fig_h-.72
    line(.30,fig_w-.30,base)
    for x,col,style,desc in [(.35,COLORS[0],"-","Survey"),(1.74,COLORS[1],"--","Reference"),
                            (3.42,COLORS[2],":",candidate_name),(5.12,"#098676","--","Normal zero"),
                            (7.,MISSING,"-","No support")]:
        line(x,x+.36,base+.23,col,6 if col==MISSING else 2,style)
        text(x+.44,base+.23,desc,9.6)
    text(fig_w-.36,base+.23,"White guide at tangent zero   •   Profiles use shared support only",
         9.6,FAINT,align="right")
    text(.35,base+.51,("Synthetic nonlinear warps illustrate display behavior only. No scan data or official "
         "transform were used." if phantom else "Resampled CT sections   •   Vesuvius Challenge, ESRF, Biblioteca "
         "Nazionale di Napoli   •   CC BY-NC 4.0   •   See sections/README.md"),9.5,FAINT)
    renderer = fig.canvas.get_renderer()
    for title,support in head_pairs:
        limit = support.get_window_extent(renderer).x0 - 12
        while title.get_window_extent(renderer).x1 > limit and title.get_fontsize() > 8.5:
            title.set_fontsize(title.get_fontsize()-.5)
        _check(title.get_window_extent(renderer).x1 <= limit, "Shorten the row name")
    return fig


def _csv(path, checked, shape):
    h,w = shape
    xyz_cols = [prefix+"_"+axis for prefix in ("d0","r2_f0","candidate_f0","r2_f2","candidate_f2")
                for axis in "xyz"]
    with path.open("x",encoding="ascii",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row","normal_um","tangent_um",*xyz_cols,"d","r2","candidate",
                         "d_valid","r2_valid","candidate_valid","shared"])
        for r,(arrays,valid,common,points) in enumerate(checked):
            xyz = [*points,f2(points[1]),f2(points[2])]
            for i,j in np.ndindex(shape):
                p = [float(v) if np.isfinite(v) else "" for grid in xyz for v in grid[i,j]]
                samples = [float(a[i,j]) if m[i,j] else "" for a,m in zip(arrays,valid)]
                writer.writerow([chr(65+r),(i-h//2)*D_PITCH,(j-w//2)*D_PITCH,*p,*samples,
                                 *(int(m[i,j]) for m in valid),int(common[i,j])])


def render(sections, out, *, source, reference_sha256=None, candidate_name="Candidate", site_panel=False):
    """Write a fixed-scale PNG, per-point CSV and JSON manifest to a new folder."""
    rows = list(sections)
    _check(source in ("phantom","full_r2"),"Explicit source required")
    if source == "full_r2":
        _check(reference_sha256 == R2_SHA256,"Confirm the full nonlinear R2 source digest")
    else:
        _check(reference_sha256 is None,"No official provenance for phantoms")
    _check(isinstance(candidate_name,str) and candidate_name.strip() and candidate_name.isprintable()
           and len(candidate_name) <= 12, "Use a short comparator name")
    if site_panel:
        _check(1 <= len(rows) <= 5, "Use one to five site rows per page")
    else:
        _check(2 <= len(rows) <= 5 and {s.role for s in rows} == {"region","control"},
               "Include a region and at least one matched control, up to five rows")
    shape = np.shape(rows[0].survey)
    _check(len(shape)==2 and all(n>=3 and n%2==1 for n in shape),"Expected odd 2D sections")
    checked = [_validate(row,shape,site_panel) for row in rows]
    records = []
    for i,(row,(_,valid,common,xyz)) in enumerate(zip(rows,checked)):
        center = (shape[0]//2,shape[1]//2)
        records.append(dict(row=chr(65+i),role=row.role,name=row.name,
                            d0_center_xyz=xyz[0][center].tolist(),
                            valid_d_r2_candidate=[int(m.sum()) for m in valid],
                            common=int(common.sum()),profile_common=int(common[:,center[1]].sum())))
    manifest = dict(schema=1,source=source,reference_sha256=reference_sha256,
                    shape_normal_tangent=list(shape),sample_step_um=D_PITCH,
                    f0_um=F0_PITCH,f2_um=F2_PITCH,coordinate_order="XYZ",
                    f2_from_f0="(F0 + 0.5)/4 - 0.5",window=[0,255],rows=records,
                    candidate_name=candidate_name)
    fig=_paint(rows,checked,shape,source=="phantom",candidate_name,site_panel)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    fig.savefig(out/"sections.png",dpi=fig.dpi)
    fig.clear()
    _csv(out/"samples.csv",checked,shape)
    with (out/"sections.json").open("x",encoding="utf8") as f:
        json.dump(manifest,f,indent=2,allow_nan=False)
    return manifest
