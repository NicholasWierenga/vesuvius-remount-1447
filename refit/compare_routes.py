"""Rebuild the PHerc. 1447 README graphic from local aggregate results only.

After copying into refit/, run python refit/compare_routes.py in the repository
environment. The chart is derived from Vesuvius Challenge data, CC BY-NC 4.0.
See refit/NOTICE.md and refit/PROVENANCE.md for credits and source terms.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
W, H = 900, 495
INK, MUTED, GRID = "#112D40", "#40596C", "#D8E1E6"
BLUE, OCHRE, TEAL = "#355980", "#985616", "#006F68"
ORDER = ("prior_mean", "relink_refit", "A5")


def evidence(folder):
    def load(stem):
        return json.loads((folder / (stem + "_summary.json")).read_bytes())

    height = load("height")
    splits = [height["splits"][label]["fft"] for label in ("eval", "reserve")]
    texture = load("texture")["metrics"]["V"]["all"]
    compare = texture["comparisons"]["hybrid minus direct"]
    landmarks = load("overlap")["landmarks"]
    notes = (folder / "PROVENANCE.md").read_text(encoding="utf-8")
    match = re.search(r"([\d,]+) B → C pairs", notes)
    if not match:
        raise ValueError("Missing calibration count in PROVENANCE.md")
    pairs = int(match.group(1).replace(",", ""))
    if (height["study"], landmarks, pairs) != ("PHerc1447", 216, 4429):
        raise ValueError("Expected the PHerc. 1447 direct comparison")
    for section, (usable, planned) in zip(
        splits, [(319, 336), (175, 192)], strict=True
    ):
        if (section["usable"], section["attempted"]) != (usable, planned):
            raise ValueError("Unexpected site support")
        for key in ORDER:
            row = section["methods"][key]
            if not 0 <= row["median"] < row["p90"] <= 1.2:
                raise ValueError("Data outside the common axis")
        methods = section["methods"]
        if (
            abs(methods["A5"]["median"] - methods["A5data_local_spline"]["median"])
            >= 0.002
        ):
            raise ValueError("Revisit the equal-calibration comparison")
    grids = list(texture["per_mesh"].values())
    if len(grids) != 6 or sum(g["kept"] for g in grids) != texture["kept"]:
        raise ValueError("Unexpected mesh support")
    for key in ("direct", "hybrid"):
        mean = sum(g["means"][key] for g in grids) / len(grids)
        if not math.isclose(mean, texture["means"][key], abs_tol=1e-12):
            raise ValueError("Expected equal surface weights")
    if compare["wins"] + compare["losses"] != texture["kept"] or compare["ties"]:
        raise ValueError("Unexpected surface counts")
    return splits, texture, compare, landmarks, pairs


def render(folder, output, scale=3):
    splits, texture, compare, landmarks, pairs = evidence(folder)
    fig = Figure(figsize=(W / 72, H / 72), dpi=72 * scale, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    texts = []

    def label(x, y, s, size=14, color=INK, bold=False, align="left", white=False):
        texts.append(
            ax.text(
                x,
                y,
                s,
                ha=align,
                va="center",
                fontsize=size,
                weight="bold" if bold else "normal",
                color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4}
                if white
                else None,
            )
        )

    def line(x, y, xx, yy, color=GRID, width=1):
        ax.plot([x, xx], [y, yy], color=color, lw=width, solid_capstyle="butt")

    def box(x, y, w, h, color, zorder=2.5):
        ax.add_patch(Rectangle((x, y), w, h, color=color, lw=0, zorder=zorder))

    label(
        22,
        24,
        "PHerc. 1447   /   B · Sharper 116 keV reconstruction  →  C · 99 keV remount",
        14,
        MUTED,
        True,
    )
    label(22, 58, "Distance to automated CT matches", 26, INK, True)
    label(878, 60, "Lower distance is better", 16, TEAL, True, "right")
    line(22, 83, 878, 83)
    label(22, 108, "Transfer route", 16, INK, True)
    label(22, 132, "C voxels · 8.139 µm each", 13, MUTED)
    names = [
        ("Via original frame A", "Mean of two maps", BLUE),
        ("scroll-relink refit", f"Direct · {landmarks:,} landmarks", OCHRE),
        ("Remount 1447", f"Direct · {pairs:,} pairs", TEAL),
    ]
    rows = [180, 242, 304]
    for (name, sub, color), y in zip(names, rows, strict=True):
        label(22, y - 15, name, 16, color, True)
        label(22, y + 6, sub, 14, MUTED)
    line(542, 99, 542, 347)
    for title, x0, split in zip(
        ("Evaluation", "Reserve"), (228, 584), splits, strict=True
    ):
        width = 270
        label(x0, 108, title, 18, INK, True)
        label(
            x0 + width + 20,
            109,
            f"{split['usable']} of {split['attempted']} matched",
            14,
            MUTED,
            False,
            "right",
        )
        for tick in (0, 0.3, 0.6, 0.9, 1.2):
            x = x0 + width * tick / 1.2
            line(
                x,
                148,
                x,
                319,
                "#AABDC8" if tick == 0 else GRID,
                1.25 if tick == 0 else 0.75,
            )
            label(x, 335, f"{tick:g}", 13, MUTED, False, "center")
        for key, (_, _, color), y in zip(ORDER, names, rows, strict=True):
            scores = split["methods"][key]
            median, p90 = scores["median"], scores["p90"]
            xm = x0 + width * median / 1.2
            xp = x0 + width * p90 / 1.2
            line(x0, y, xp, y, "#94A9B5", 1.6)
            box(x0, y - 5, xm - x0, 10, color)
            ax.plot([xp], [y], "o", ms=8, mfc="white", mec=INK, mew=1.8)
            label(xm, y - 18, f"{median:.3f}", 15, color, True, "center", True)
            label(xp, y - 18, f"{p90:.3f}", 14, INK, False, "center", True)
        box(x0, 128, 20, 8, MUTED)
        label(x0 + 27, 132, "Median", 13, MUTED, True)
        ax.plot([x0 + 124], [132], "o", ms=8, mfc="white", mec=INK, mew=1.8)
        label(x0 + 136, 132, "90th percentile", 13, MUTED)

    line(22, 355, 878, 355)
    label(
        22,
        376,
        f"A local spline fitted to the same {pairs:,} pairs gave similar medians on both sets.",
        14,
        MUTED,
    )
    box(0, 399, W, 96, "#EDF5F5")
    label(22, 420, "Six surfaces", 16, INK, True)
    label(
        152,
        420,
        "HARMOS supplied the same starting points in B for both direct routes.",
        14,
        MUTED,
    )
    label(22, 448, "Mean CT texture correlation", 14, INK, True)
    label(
        273,
        448,
        f"scroll-relink refit   {texture['means']['direct']:.4f}",
        15,
        OCHRE,
        True,
    )
    label(543, 448, f"Remount 1447   {texture['means']['hybrid']:.4f}", 15, TEAL, True)
    label(
        22,
        475,
        f"Across {texture['kept']:,} sites, Remount had higher correlation at {compare['wins']:,} and lower correlation at {compare['losses']:,}.",
        14,
        MUTED,
    )
    canvas.draw()
    ext = [t.get_window_extent(canvas.get_renderer()) for t in texts]
    for i, b in enumerate(ext):
        if not fig.bbox.contains(*b.min) or not fig.bbox.contains(*b.max):
            raise ValueError(f"Text clipped: {texts[i].get_text()}")
        for j, other in enumerate(ext[:i]):
            if b.overlaps(other):
                raise ValueError(
                    f"Text collision: {texts[j].get_text()} / {texts[i].get_text()}"
                )
    canvas.print_png(
        output,
        metadata={
            "Title": "PHerc. 1447 registration comparison",
            "Source": "Remount 1447 refit. Vesuvius Challenge, ESRF and Biblioteca Nazionale di Napoli. See refit/PROVENANCE.md.",
            "Copyright": "Derived numerical results, CC BY-NC 4.0",
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=HERE)
    args = cli.parse_args()
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        render(args.evidence, HERE / "compare_routes.png")


if __name__ == "__main__":
    main()
