"""Show the original fit, balanced subsamples and dense calibration without CT or private files."""

import argparse
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from audit_fairfit import audit

NAVY, TEXT, RULE = "#142F40", "#445F70", "#C9D9E1"
TEAL, RUST, BLUE = "#006C64", "#A5441B", "#29558B"
W, H = 924, 472


def label(ax, x, y, s, size=10, color=NAVY, bold=False, align="left"):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        fontfamily="DejaVu Sans",
        weight="bold" if bold else "normal",
    )


def rule(ax, y, color=RULE):
    ax.plot([26, W - 26], [y, y], lw=0.7, color=color)


def stack(values, scale):
    # Greedy, deterministic offsets prevent ties on the horizontal scale from hiding points.
    used = []
    for v in sorted(values):
        for offset in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6):
            shifted = offset * 4.45
            if all(np.hypot((v - old) * scale, shifted - y) >= 4.35 for old, y in used):
                used.append((v, shifted))
                break
        else:
            raise ValueError("Insufficient space for subsample marks")
    return np.asarray(used).T


def plot(out, dpi=240):
    tables = audit()
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=90)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    label(ax, 26, 21, "PHerc. 1447    /    LANDMARK REUSE", 10, TEAL, True)
    label(
        ax, W - 26, 21, "Retrospective comparison   ·   B → C", 10, TEXT, False, "right"
    )
    label(ax, 26, 46, "Both fitters improved with denser calibration", 21, NAVY, True)
    label(
        ax,
        26,
        71,
        "Each mark is one fit’s median distance from the same automated CT matches. Lower values indicate closer agreement.",
        11,
        TEXT,
    )
    for x, color, marker, name in (
        (31, TEAL, "D", "All 4,429 public pairs"),
        (240, RUST, "s", "216 original direct pairs"),
        (466, BLUE, "o", "24 subsets of 216 public pairs, balanced by height"),
    ):
        ax.plot(x, 96, marker=marker, c=color, ms=7 if marker != "o" else 5)
        label(ax, x + 12, 96, name, 10.5, color, True)
    rule(ax, 111, NAVY)
    for i, (name, method) in enumerate(
        (("Upstream Bend", "bend"), ("Remount", "uniform"))
    ):
        y = 204 + i * 94
        label(ax, 26, y - 7, name, 11.2, NAVY, True)
        label(ax, 26, y + 9, "Native settings" if i == 0 else "Equal weight", 9.8, TEXT)
    left, width, scale = 153, 346, 346 / 0.36
    for j, (sp, name) in enumerate((("eval", "Evaluation"), ("reserve", "Reserve"))):
        offset = left + 395 * j
        first = tables["performance"]["dense4429", sp, "all", "bend"]
        label(ax, offset, 131, name, 12.4, NAVY, True)
        label(
            ax,
            offset + width,
            131,
            f"{first['n']} / {first['attempts']} accepted",
            10.5,
            TEXT,
            False,
            "right",
        )

        def x(val, origin=offset):
            return origin + (val - 0.16) * scale

        for tick in np.arange(0.2, 0.501, 0.05):
            ax.plot([x(tick)] * 2, [149, 344], c=RULE, lw=0.65, zorder=0)
            label(ax, x(tick), 358, f"{tick:.2f}", 9.5, TEXT, False, "center")
        for i, method in enumerate(("bend", "uniform")):
            y = 204 + i * 94

            def get(group, sp=sp, method=method):
                return float(tables["performance"][group, sp, "all", method]["median"])

            a, b = get("dense4429"), get("direct216")
            ax.plot([x(a), x(b)], [y - 20, y - 20], lw=1.25, c=RULE, zorder=1)
            for val, color, marker in ((a, TEAL, "D"), (b, RUST, "s")):
                ax.plot(x(val), y - 20, marker=marker, ms=7, c=color, zorder=2)
                label(ax, x(val), y - 33, f"{val:.3f}", 10.5, color, True, "center")
            points = np.array([get(f"draw{k:02d}") for k in range(24)])
            v, dy = stack(points, scale)
            if max(abs(dy)) > 19:
                raise ValueError("Subsample cloud exceeds its row")
            ax.scatter(x(v), y + 10 + dy, s=15, c=BLUE, edgecolors="white", lw=0.25)
            label(
                ax,
                x(0.17),
                y + 10,
                f"Subset median   {np.median(points):.3f}",
                9.8,
                BLUE,
            )
    rule(ax, 244)
    label(
        ax,
        (left + W - 28) / 2,
        380,
        "Median distance in 99 keV voxels   ·   8.139 µm per voxel",
        10.5,
        NAVY,
        True,
        "center",
    )
    rule(ax, 396, NAVY)
    label(
        ax,
        26,
        413,
        "The tails differed. With 4,429 pairs, evaluation P90 favored Bend (0.615 vs 0.645). Reserve P90 favored Remount (0.484 vs 0.505).",
        10,
        TEXT,
    )
    label(
        ax,
        26,
        431,
        "Subsets share landmarks and test sites. Their spread describes sensitivity to sampling. No new blind observations were collected.",
        10,
        TEXT,
    )
    label(
        ax,
        26,
        450,
        "Derived from Giorgio Angelotti et al., Vesuvius Challenge (2026)   /   CC BY-NC 4.0",
        9.5,
        TEXT,
    )
    fig.canvas.draw()
    for item in ax.texts:
        bounds = item.get_window_extent()
        if not (fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max)):
            raise ValueError(f"Label clipped: {item.get_text()}")
    fig.savefig(out, dpi=dpi, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dpi", type=int, default=240)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a fresh output file")
    plot(args.out, args.dpi)
