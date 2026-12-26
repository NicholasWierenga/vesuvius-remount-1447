"""Render a paired follow-up from the published scores and four cached blocks."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from scoring import HERE, LAGS, sample, match, inputs, Volume

BASE = "#AD5333"
FIELD = "#00796E"
HYBRID = "#6653A3"
TEXT = "#132B40"
SMALL = "#445C6B"
FAINT = "#D8E2E6"


def setup(ax):
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.tick_params(length=0, pad=6, colors=SMALL, labelsize=9)
    ax.grid(axis="y", color=FAINT, lw=0.7)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()
    with (HERE / "scores/profiles.csv").open() as f:
        scores = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    if len(scores) != 513:
        raise ValueError("Different panel")
    rows = inputs()
    err = {
        k: np.array([float(r[k + "_error"]) for r in scores])
        for k in ["average", "scrollphase", "harmos_direct"]
    }
    change = err["average"] - err["scrollphase"]
    ids = np.array([int(r["id"]) for r in scores])
    # One median overall and a median within losses. Lower site ID breaks ties.
    targets = [np.median(change), np.median(change[change < 0])]
    chosen = [
        min(
            range(len(scores)),
            key=lambda i: (round(abs(change[i] - t), 12), int(ids[i])),
        )
        for t in targets
    ]
    ct = [Volume(k, 0, args.cache) for k in ["old", "dec"]]
    from scrollphase.prior import get_prior

    m = np.array(get_prior("ck", args.cache)["transformation_matrix"])[:, :3]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.labelcolor": SMALL,
            "axes.titlecolor": TEXT,
            "axes.titleweight": "bold",
            "font.size": 10.5,
        }
    )
    fig = plt.figure(figsize=(12.2, 8.8), facecolor="white")
    fig.text(
        0.066,
        0.949,
        "How far is the transferred surface from the local CT match?",
        fontweight="bold",
        size=19,
    )
    fig.text(
        0.066,
        0.911,
        "PHerc. 1447   /   Original 116 keV → 99 keV remount    ·    513 usable vertices across six grids    ·    14 excluded",
        color=SMALL,
        size=11,
    )
    gs = fig.add_gridspec(
        2,
        2,
        left=0.074,
        right=0.964,
        top=0.81,
        bottom=0.133,
        wspace=0.265,
        hspace=0.64,
        height_ratios=[1.09, 1],
    )
    a = fig.add_subplot(gs[0, 0])
    setup(a)
    a.set_title("Fraction above each discrepancy", loc="left", pad=31, size=12)
    for name, label, color in [
        ("average", "Prior mean", BASE),
        ("scrollphase", "Two-stage", FIELD),
        ("harmos_direct", "HARMOS + direct", HYBRID),
    ]:
        e = np.sort(err[name])
        a.step(
            np.r_[0, e],
            np.arange(len(e), -1, -1) / len(e),
            where="post",
            label=label,
            color=color,
            lw=2 if name != "harmos_direct" else 1.3,
            ls="--" if name == "harmos_direct" else "-",
        )
    a.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.00),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
        fontsize=8.7,
        borderaxespad=0,
    )
    a.set(
        xlim=(0, 2),
        ylim=(0, 1.03),
        xticks=[0, 0.5, 1, 1.5, 2],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.axvline(0.5, color=SMALL, lw=0.9, ls=":")
    a.set_xlabel("Absolute normal discrepancy (C voxels)", labelpad=7)
    a.text(0.63, 0.73, "Above half a voxel", fontweight="bold")
    for k, (s, col) in enumerate(
        [
            ("132   prior mean", BASE),
            ("  60   two-stage", FIELD),
            ("  56   HARMOS + direct", HYBRID),
        ]
    ):
        a.text(0.65, 0.606 - 0.108 * k, s, color=col, size=10)
    a = fig.add_subplot(gs[0, 1])
    setup(a)
    a.set_title("Where the two-stage transfer helped", loc="left", pad=31, size=12)
    a.text(
        0,
        1.045,
        "Share above half a voxel   ·   prior mean → two-stage",
        transform=a.transAxes,
        color=SMALL,
        size=9.6,
    )
    segs = sorted(set(r["segment"] for r in scores))
    labs = []
    for i, s in enumerate(segs):
        take = np.array([r["segment"] == s for r in scores])
        v, u = [float(np.mean(err[k][take] > 0.5)) for k in ["average", "scrollphase"]]
        y = 5 - i
        a.plot([u, v], [y, y], color="#B8C7CC", lw=2.8, zorder=2)
        a.scatter([v, u], [y, y], c=[BASE, FIELD], s=61, zorder=3, edgecolors="white")
        a.text(v + 0.017, y, f"{v:.0%}  →  {u:.0%}", va="center", size=9.2)
        key = f"Grid {i + 1}" if i < 3 else s.split("-")[-1]
        labs.append(key + f"  ({take.sum()})")
    a.set(
        xlim=(0, 0.55),
        ylim=(-0.6, 5.6),
        xticks=np.arange(0, 0.51, 0.1),
        yticks=range(6),
        yticklabels=labs[::-1],
    )
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xlabel("Share within grid", labelpad=7)
    for j, idx in enumerate(chosen):
        site = rows[ids[idx]]
        ref, curve = match(*sample(ct, site, m))
        r = scores[idx]
        np.testing.assert_allclose(
            ref["reference"], float(r["reference"]), atol=1e-7, rtol=0
        )
        x = fig.add_subplot(gs[1, j])
        setup(x)
        x.set_title(
            ["Median change", "A reversal"][j] + f"   ·   vertex {ids[idx]}",
            loc="left",
            pad=26,
            size=12,
        )
        x.text(
            0,
            1.045,
            f"Normal discrepancy    {err['average'][idx]:.3f}  →  {err['scrollphase'][idx]:.3f}   C voxels",
            transform=x.transAxes,
            color=SMALL,
            size=9.8,
        )
        x.plot(LAGS, curve, color=TEXT, ls="-", lw=1.6, marker=".", ms=3.6)
        x.set(xlim=(-1.5, 1.5), xticks=np.arange(-1.5, 1.6, 0.5))
        vis = curve[abs(LAGS) <= 1.5]
        x.set_ylim(
            vis.min() - 0.045 * (vis.max() - vis.min()),
            vis.max() + 0.20 * (vis.max() - vis.min()),
        )
        for where, color, style in [
            (0, BASE, "-"),
            (float(r["scrollphase_shift"]), FIELD, "-"),
            (ref["reference"], TEXT, "--"),
        ]:
            x.axvline(where, color=color, lw=1.55, ls=style)
        x.set_xlabel("Signed shift along the normal (C voxels)", labelpad=7)
        x.set_ylabel("Profile correlation", labelpad=7, size=9.8)
    fig.text(0.066, 0.044, "Lower plots", weight="bold", size=9.3)
    fig.text(
        0.153,
        0.044,
        "Shift zero is the prior mean (orange). Teal marks the two-stage prediction. The dashed peak line is the fitted reference.",
        color=SMALL,
        size=9.2,
    )
    fig.text(
        0.066,
        0.018,
        "One C voxel = 8.139 µm. Signal agreement along one axis cannot establish 3D sheet identity. Source data © Vesuvius Challenge, CC BY-NC 4.0.",
        color=SMALL,
        size=8.7,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        fig.savefig(f, dpi=args.dpi, format="png")
    print("Illustrated site IDs", ids[chosen])


if __name__ == "__main__":
    main()
