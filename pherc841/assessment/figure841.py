"""Plot all paired discrepancies without reading any CT or candidate parameters."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import os
import math

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


INK, MUTED, RULE = "#142F40", "#445F70", "#CFDDE3"
TEAL, RUST, BLUE = "#006C64", "#AE471F", "#244985"
W, H = 972, 786
NAMES = {"candidate": "Candidate", "official": "Official R2", "atlas": "Atlas",
         "public_mean": "R2 / atlas mean", "official_affine": "R2 affine",
         "yuichi_affine": "Yuichi affine", "hagh_affine": "Hagh affine"}


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def label(ax, x, y, text, size=10.2, color=INK, bold=False, align="left"):
    ax.text(x, y, text, color=color, fontsize=size, weight="bold" if bold else "normal",
            ha=align, va="center", fontfamily="DejaVu Sans")


def rule(ax, x1, x2, y, color=RULE, width=.7):
    ax.plot([x1, x2], [y, y], lw=width, color=color, solid_capstyle="butt")


def number(x, places=2, signed=False):
    return (f"{x:+.{places}f}" if signed else f"{x:.{places}f}").replace("-", "−")


def discrepancy(ax, xy, limit, step):
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
    ax.set_xticks(np.arange(0, limit + .01, step))
    ax.set_yticks(np.arange(0, limit + .01, step))
    ax.grid(True, color=RULE, linewidth=.6, zorder=0)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color(MUTED)
    ax.tick_params(length=0, pad=5, labelsize=9.4, labelcolor=MUTED)
    ax.plot([0, limit], [0, limit], color=MUTED, ls=(0, (4, 3)), lw=1., zorder=1)
    for condition, color, marker in ((xy[:, 1] < xy[:, 0] - 1e-8, TEAL, "o"),
                                     (xy[:, 1] > xy[:, 0] + 1e-8, RUST, "^"),
                                     (np.abs(xy[:, 1] - xy[:, 0]) <= 1e-8, BLUE, "s")):
        ax.scatter(*xy[condition].T, s=22, c=color, marker=marker, alpha=.76, edgecolors="white", lw=.45, zorder=3)
    ax.set_xlabel("Official R2 distance (F0 voxels)", fontsize=10.1, color=INK)
    ax.set_ylabel("Candidate distance (F0 voxels)", fontsize=10.1, color=INK)


def render(source, out, dpi=300, *, fixture=False):
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=90)
    page = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    page.axis("off")
    rows = table(source / "results.csv")
    splits = ("dev", "dev") if fixture else ("eval", "reserve")
    raw = [table(source / (s + "_scores.csv")) for s in splits]
    pairs = [np.array([[float(r["official_F0"]), float(r["candidate_F0"])]
                        for r in rs if r["status"] == "ok"]) for rs in raw]
    if any(len(a) == 0 for a in pairs):
        raise ValueError("No accepted references in an entire split")
    high = max(a.max() for a in pairs)
    step = next(k for k in (.25, .5, 1, 2, 3, 4, 5, 10, 20, 25, 50, 100, 200, 500) if 6 * k >= high * 1.04)
    limit = math.ceil(high * 1.04 / step) * step
    title = "Development fixture only" if fixture else "PHerc. 841    /    CROSS-ACQUISITION REGISTRATION"
    label(page, 26, 22, title, 10.5, TEAL, True)
    label(page, 26, 49, "Local agreement between the survey and the partial zoom", 21.5, INK, True)
    label(page, 26, 76, "Each marker compares two predictions at one accepted match. Below the diagonal, the candidate lands closer to the reference.", 11.1, MUTED)
    for x, color, marker, words in ((600, TEAL, "o", "Candidate closer"), (739, RUST, "^", "Official R2 closer"),
                                    (890, BLUE, "s", "Tie")):
        page.plot(x, 22, marker=marker, ms=6, color=color)
        label(page, x + 10, 22, words, 10.2, color, True)
    for j, (sp, rs, points) in enumerate(zip(splits, raw, pairs)):
        top = 96 + 297*j
        rule(page, 26, 946, top, INK, 1.)
        name = ("Evaluation", "Reserve")[j] if not fixture else "Development fixture"
        label(page, 27, top+21, name, 13, bold=True)
        label(page, 346, top+21, f"{len(points)} / {len(rs)} accepted     ·     {len(rs)-len(points)} failed references", 11.5, BLUE, True)
        label(page, 945, top+21, "Lower distance is better", 10.5, MUTED, False, "right")
        ax = fig.add_axes([81/W, (H-top-250)/H, 209/W, 209/H])
        discrepancy(ax, points, limit, step)
        right = (520, 578, 634, 836, 944)
        heads = ("Median", "P90", "> 2", "Paired gain [95% interval]", "Wins / losses")
        label(page, 346, top+49, "Method", 10.1, MUTED, True)
        for x, text in zip(right, heads):
            label(page, x, top+49, text, 10.1, MUTED, True, "right")
        rule(page, 345, 945, top+62)
        data = {r["method"]: r for r in rows if (r["split"], r["population"], r["endpoint"]) ==
                (sp, "primary", "distance")}
        for i, (key, caption) in enumerate(NAMES.items()):
            row = data[key]
            y = top + 75 + 21*i
            if key == "candidate":
                page.add_patch(Rectangle((341, y-10), 608, 20, color="#E8F5F2", zorder=0, lw=0))
            if i == 4:
                rule(page, 345, 945, y-10.5)
            highlight = key == "candidate"
            label(page, 346, y, caption, 10.6, TEAL if highlight else INK, highlight)
            gain = "—"
            wins = "—"
            if not highlight:
                gain = number(float(row["paired_gain"]), 3, True)
                if row["gain_lo"]:
                    gain += " [" + number(float(row["gain_lo"]), 3) + ", " + number(float(row["gain_hi"]), 3) + "]"
                wins = f"{row['candidate_wins']} / {row['candidate_losses']}"
            for col, cell in zip(right, (number(float(row["median"]), 3), number(float(row["p90"]), 3),
                                          row["gt2"], gain, wins)):
                label(page, col, y, cell, 10.4, TEAL if highlight else INK, highlight, "right")
        rule(page, 345, 945, top+214)
        for i, (pop, caption) in enumerate((("full_support", "Both full blocks positive"),
                                            ("confirmed_and_complete_grid", "Confirmed match and complete grid"))):
            sub = {r["method"]: r for r in rows if r["split"] == sp and r["population"] == pop and
                   r["endpoint"] == "distance"}
            count = int(sub["candidate"]["n"])
            label(page, 346, top+234+i*22, caption, 10.2, MUTED)
            if count >= 10:
                pair = "Median  " + " → ".join(number(float(sub[k]["median"]), 3) for k in ("official", "candidate"))
            else:
                pair = "Too few for a stable summary"
            label(page, 635, top+234+i*22, f"n = {count}", 10.1, INK, True, "right")
            label(page, 944, top+234+i*22, pair, 10.2, MUTED, False, "right")
    rule(page, 26, 946, 691, INK, 1.)
    for i, sentence in enumerate((
        "Distances use native zoom coordinates (F0, 2.403 µm). Matching uses the survey at 9.366 µm and the zoom at 9.612 µm. The reference is automated.",
        "Gains are median within-site distance reductions. Positive values and wins favor the candidate. Numerical ties are excluded from the win and loss counts.",
        "Intervals resample 12 whole height bands 10,000 times. The two lower lines of each table show sensitivity to masks, with official R2 followed by the candidate.",
        "CT data  ·  Giorgio Angelotti et al., Vesuvius Challenge (2026)  /  CC BY-NC 4.0   ·   Local agreement cannot authenticate the same sheet.")):
        label(page, 27, 711 + 18*i, sentence, 9.75, MUTED)
    fig.canvas.draw()
    for item in page.texts:
        rect = item.get_window_extent()
        if not (fig.bbox.contains(*rect.min) and fig.bbox.contains(*rect.max)):
            raise ValueError(f"Clipped label {item.get_text()}")
    fig.savefig(out, dpi=dpi, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render(args.scores, args.out)
