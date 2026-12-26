"""Descriptive PHerc. 841 surface comparison from in-memory, matched results.

Use render_plot(raw, report, new_png_path). No volume reads or model inference.
The statistic, grid weights and simultaneous intervals come from the existing
main_texture report. Dot packing changes only the unlabeled vertical offset.
"""
from collections import defaultdict
from pathlib import Path
import math

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


COMPS = ("official", "atlas")
NAMES = ("Full R2", "Atlas")
COLORS = ("#00699e", "#b7470a")
DARK, MUTED, GRID = "#172f42", "#4c6271", "#cad7df"
NEAR = .001
GRID_NAMES = {
    "20260220213127-w00": "w00",
    "20260220214732-auto_grown_20260220144552896": "214732",
    "20260221022814-auto_grown_20260220174252405": "022814",
}


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _signed(x):
    if x == 0:
        return "0.0000"
    return (f"{x:+.4f}" if abs(x)>=.0001 else f"{x:+.2g}").replace("-", "−")


def _extract(raw, report):
    """Match summarize.summary: all three endpoints present, no positivity filter."""
    for key in ("sites","blocks","model_sha"):
        _check(raw.get(key) and raw[key]==report.get(key), "Mismatched "+key)
    block = report["contrasts"]["main_texture"]
    _check(block["metric"] == "texture" and block["origin"] == "canonical"
           and block["positive"] is False, "Require canonical main texture results")
    names = ["candidate",*COMPS]
    _check(set(report["main"]) == set(names), "Require candidate, full R2 and atlas")
    counts = {str(k):int(v) for k,v in block["n_by_segment"].items()}
    _check(len(counts)==3 and min(counts.values())>0,"Three grids with paired sites required")
    grids = sorted(counts)
    rows = raw["rows"]
    _check(len(rows)==block["attempted"]==len({r["id"] for r in rows}),"Incomplete site list")
    cube_values = {g:defaultdict(list) for g in grids}
    site_values = {g:[] for g in grids}
    for row in rows:
        g = str(row["segment"])
        _check(g in counts, "Unknown grid")
        textures = [row["methods"][name]["texture"] for name in names]
        if not all(t["status"]=="ok" and t.get("r") is not None for t in textures):
            continue
        scores = np.asarray([t["r"] for t in textures],float)
        _check(np.isfinite(scores).all() and (np.abs(scores)<=1+1e-12).all(),"Invalid NCC")
        key = tuple(row["cube"])
        _check(len(key)==3, "Expected survey cube XYZ")
        cube_values[g][key].append(scores[0]-scores[1:])
        site_values[g].append(scores)
    _check(sum(counts.values())==block["n"] and
           len(set().union(*cube_values.values()))==block["cubes"],"Mismatched cube or site count")
    _check(all(len(site_values[g])==counts[g] for g in grids),"Grid counts differ")

    means = np.asarray([[block["methods"][m]["segment_means"][g] for m in names]
                        for g in grids],dtype=float)
    overall = np.asarray([block["methods"][m]["equal_mesh_mean"] for m in names],dtype=float)
    _check(np.allclose(means,[np.mean(site_values[g],axis=0) for g in grids],
                       rtol=0,atol=1e-12),"Site means differ from report")
    _check(np.allclose(overall,means.mean(axis=0),rtol=0,atol=1e-12),"Equal-grid mean differs")
    summary = block["inference"]["256"]["contrasts"]
    for i,key in enumerate(COMPS):
        estimate = summary[key]["equal_mesh_mean"].get("estimate")
        if estimate is not None:
            _check(abs(estimate-(overall[0]-overall[i+1]))<1e-12,"Reported contrast mismatch")
    limits = np.asarray([summary[c]["equal_mesh_mean"]["simultaneous95"] for c in COMPS],float)
    _check(limits.shape==(2,2) and np.isfinite(limits).all()
           and (limits[:,0]<=limits[:,1]).all(),"Missing or invalid simultaneous interval")
    dots = [np.array([np.mean(v[k],axis=0) for k in sorted(v)]) for v in
            (cube_values[g] for g in grids)]
    return dict(grids=grids,sites=[counts[g] for g in grids],dots=dots,
                grid_mean=means[:,[0]]-means[:,1:],overall=overall[0]-overall[1:],
                limits=limits,attempted=block["attempted"],common=block["n"])


def _radius(data):
    # A fixed minimum range avoids expanding round-off to fill a panel.
    maximum = max(np.max(np.abs(a)) for a in
                  [data["limits"],data["overall"],data["grid_mean"],*data["dots"]])
    lower = max(.02,1.1*maximum)
    base = 10**math.floor(math.log10(lower))
    return next(k*base for k in (1,1.25,1.5,2,2.5,3,4,5,6,8,10) if k*base>=lower)


def _lanes(values, radius, span_pt, diameter):
    """Pack coincident dots into separate lanes without changing their x positions."""
    ends = []
    result = np.empty(len(values),dtype=int)
    pitch = diameter+1.2
    for i in np.argsort(values,kind="stable"):
        x = values[i]*span_pt/(2*radius)
        lane = next((k for k,last in enumerate(ends) if x-last>=pitch),len(ends))
        if lane == len(ends):
            ends.append(x)
        else:
            ends[lane] = x
        result[i] = lane
    center=(len(ends)-1)/2
    order=np.asarray(sorted(range(len(ends)),key=lambda k:abs(k-center)))
    return (order[result]-center)*pitch, len(ends)*pitch


def _plot(data, synthetic, grid_names):
    fig_w, chart_w, start, gap = 15.1,4.88,2.26,1.64
    radius = _radius(data)
    lefts = (start,start+chart_w+gap)
    packed=[]
    heights=[]
    # Keep a common dot size across all grids and both comparators.
    for diameter in (6.3,5.2,4.2,3.25,2.8):
        layout=[[_lanes(v[:,k],radius,chart_w*72,diameter) for k in range(2)] for v in data["dots"]]
        if max(lane[1] for pair in layout for lane in pair)<=80:
            break
    for lanes in layout:
        needed=max(pair[1] for pair in lanes)
        packed.append([p[0] for p in lanes])
        heights.append(max(1.01,needed/72+.38))
    fig_h = 1.52+sum(heights)+2.02
    fig = Figure(figsize=(fig_w,fig_h),dpi=132,facecolor="white")
    FigureCanvasAgg(fig)

    def text(x,y,label,size=10,color=DARK,bold=False,align="left"):
        return fig.text(x/fig_w,1-y/fig_h,label,ha=align,va="center",fontsize=size,
                        color=color,fontweight="bold" if bold else "normal",
                        fontfamily="DejaVu Sans",parse_math=False)

    def line(y):
        fig.add_artist(Line2D([.23/fig_w,1-.24/fig_w],[1-y/fig_h]*2,
                             transform=fig.transFigure,color=GRID,lw=.8))

    text(.24,.30,"Change in bandpass correlation at zero shift",18.5,bold=True)
    text(fig_w-.24,.30,"SYNTHETIC FIXTURE" if synthetic else "PHerc. 841   /   PAIRED SURFACE GRIDS",
         10.5,"#9b480b",True,"right")
    text(.25,.70,"Candidate minus comparator, in unitless NCC. Positive differences favor the candidate.",
         10.7,MUTED)
    text(fig_w-.24,.70,f"{data['common']:,} of {data['attempted']:,} sites paired across all three maps",
         10.4,MUTED,align="right")
    line(.94)
    text(.25,1.22,"Surface grid",11,DARK,True)
    for x,title,color in zip(lefts,NAMES,COLORS):
        text(x,1.22,"Candidate − "+title,12,color,True)
        text(x+chart_w+.14,1.22,"Grid mean",9,MUTED,True)
    y=1.52
    for i,(g,h) in enumerate(zip(data["grids"],heights)):
        line(y)
        values=data["dots"][i]
        label = str(grid_names.get(g,g))
        _check(label.isprintable() and label.strip(), "Provide a printable grid label")
        heading=text(.25,y+h/2-.12,label,10.5,DARK,True)
        width=(start-.37)*fig.dpi
        renderer=fig.canvas.get_renderer()
        while heading.get_window_extent(renderer).width>width and heading.get_fontsize()>8.5:
            heading.set_fontsize(heading.get_fontsize()-.5)
        _check(heading.get_window_extent(renderer).width<=width,"Use a shorter grid_names label")
        text(.25,y+h/2+.13,f"{data['sites'][i]} sites  ·  {len(values)} cubes",9.3,MUTED)
        lanes = packed[i]
        for k,(x,color) in enumerate(zip(lefts,COLORS)):
            ax=fig.add_axes([x/fig_w,1-(y+h)/fig_h,chart_w/fig_w,h/fig_h])
            ax.set_xlim(-radius,radius)
            ax.set_ylim(-h*36,h*36)
            ax.set_yticks([])
            for border in ax.spines.values():
                border.set_visible(False)
            ticks=np.linspace(-radius,radius,5)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{v:+.5g}".replace("-","−") if v!=0 else "0" for v in ticks])
            ax.tick_params(labelbottom=i==2,length=0,labelsize=9,colors=MUTED,pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="x",color="#e0e6eb",lw=.65)
            ax.axvspan(-NEAR,NEAR,facecolor="#e3e9ee",zorder=0)
            ax.axvline(0,color="#536675",lw=.9,zorder=1)
            ax.scatter(values[:,k],lanes[k],s=diameter**2,color=color,
                       edgecolors="white",linewidths=.35,zorder=2)
            mean = data["grid_mean"][i,k]
            ax.scatter([mean],[h*36-7],s=34,marker="v",color=DARK,zorder=3)
            text(x+chart_w+.14,y+h/2-.12,_signed(mean),11,color,True)
            small=int(np.sum(np.abs(values[:,k])<=NEAR))
            text(x+chart_w+.14,y+h/2+.13,f"{small}/{len(values)} near 0",9,MUTED)
        y+=h
    line(y+.33)
    fig.add_artist(Rectangle((.22/fig_w,1-(y+1.05)/fig_h),1-.44/fig_w,.70/fig_h,
                             facecolor="#f2f6f8",transform=fig.transFigure,zorder=-2))
    text(.33,y+.59,"Equal-grid mean",10.6,DARK,True)
    text(.33,y+.83,"Simultaneous 95% interval",8.8,MUTED)
    for k,(x,color) in enumerate(zip(lefts,COLORS)):
        lo,hi=data["limits"][k]
        mid=data["overall"][k]
        summary=fig.add_axes([x/fig_w,1-(y+.79)/fig_h,chart_w/fig_w,.32/fig_h])
        summary.set_xlim(-radius,radius)
        summary.set_ylim(-1,1)
        summary.axis("off")
        summary.axvline(0,lw=.9,color="#536675")
        summary.plot([lo,hi],[0,0],marker="|",ms=9,lw=2.1,color=color)
        summary.scatter([mid],[0],marker="D",s=41,color=color,edgecolor="white",lw=.6,zorder=3)
        text(x+chart_w+.14,y+.63,_signed(mid),11,color,True)
        text(x+chart_w/2,y+.91,f"[{_signed(lo)},  {_signed(hi)}]",9.6,MUTED,align="center")
    text(.25,y+1.31,"Each dot averages paired site differences in one 256³ survey cube within a grid. "
         "Triangles show grid means across sites. Diamonds average the three grid means.",9.7,DARK)
    text(.25,y+1.59,"The gray band (±0.001 NCC) defines near zero for display. "
         "Intervals come from the paired report. A cube can appear on multiple grids.",9.5,MUTED)
    text(.25,y+1.83,"Descriptive local texture agreement cannot establish winding identity or anatomical accuracy.",
         9.5,MUTED)
    return fig


def render_plot(raw, report, target, *, synthetic=False, grid_names=None):
    """Write a PNG to a new file. Pass the complete dictionaries from assess."""
    path=Path(target)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    _check(path.suffix.lower()==".png","Use a .png path")
    data=_extract(raw,report)
    fig=_plot(data,synthetic,{**GRID_NAMES, **(grid_names or {})})
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        fig.savefig(f,format="png",dpi=fig.dpi)
    fig.clear()
    return dict(grids=data["grids"],sites=data["sites"],dot_counts=[len(v) for v in data["dots"]],
                near_zero=[(np.abs(v)<=NEAR).sum(0).tolist() for v in data["dots"]],
                comparators=list(COMPS),equal_grid_delta=data["overall"].tolist(),
                simultaneous95=data["limits"].tolist(),axis=[-_radius(data),_radius(data)])
