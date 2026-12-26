"""Render six preselected U–N cross sections without modifying their sampling.

The data exporter supplies the first eligible site in each fixed selection list.
Pass --synthetic to check layout without using actual data. Inputs are not rendered
sheets, projections or ink predictions. Requires NumPy and Matplotlib.
"""

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

FIELDS = ("source", "average", "phase")
PITCH_UM = 3.456
MAG = 8
SAMPLE_H, SAMPLE_W = 33, 65
H, W = SAMPLE_H * MAG, SAMPLE_W * MAG
MARGIN, GUTTER, GAP = 38, 239, 34
FIRST = MARGIN + GUTTER
WIDTH = FIRST + 3 * W + 2 * GAP + MARGIN
STRIP_GAP = 12
TRIPLET = 3 * H + 2 * STRIP_GAP
HEADER = 184
CAPTION = 69
GROUP_GAP = 40
FOOT = 116
HEIGHT = HEADER + 2 * (CAPTION + TRIPLET) + GROUP_GAP + FOOT
DPI = 100
BG, BLACK, GRAY, ACCENT = "#fbfaf7", "#202b2a", "#43534f", "#246458"
TICK, HAIR = "#9e6236", "#b4beb8"


def rect(panel, row):
    """Top-left display-pixel corner of a strip. The sample order is unchanged."""
    block, col = divmod(panel, 3)
    return (
        FIRST + col * (W + GAP),
        HEADER
        + CAPTION
        + block * (CAPTION + TRIPLET + GROUP_GAP)
        + row * (H + STRIP_GAP),
    )


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(FIELDS + ("mesh_ids", "ids")):
            raise ValueError(
                "Expected three CT arrays and the two site identifier vectors only"
            )
        images = [z[k] for k in FIELDS]
        meshes, ids = z["mesh_ids"], z["ids"]
    if (
        meshes.shape != (6,)
        or meshes.dtype.kind not in "US"
        or ids.shape != (6,)
        or ids.dtype.kind not in "iu"
    ):
        raise ValueError(
            "Require six Unicode or byte-string mesh IDs and six integer IDs"
        )
    names = [i.decode("ascii") if isinstance(i, bytes) else str(i) for i in meshes]
    if len(set(names)) != 6 or any(
        not re.fullmatch(r"[A-Za-z0-9_.-]+", i) for i in names
    ):
        raise ValueError("Require six distinct, non-empty canonical mesh IDs")
    for field, a in zip(FIELDS, images):
        if (
            a.shape != (6, SAMPLE_H, SAMPLE_W)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 255
        ):
            raise ValueError(
                f"{field} must be finite float32 [6,33,65] with values in [0,255]"
            )
    return images, names, ids


def synthetic():
    """No test effects. Each stack repeats the same mathematical phantom three times."""
    y, x = np.mgrid[-16:17, -32:33]
    blocks = []
    for i in range(6):
        a = (
            y
            + (i - 2.5) * 0.053 * x
            + 1.95 * np.sin(0.087 * x + i)
            + 0.53 * np.cos(0.25 * x + i)
        )
        a += 0.5 * np.sin(0.19 * y + 0.13 * x)
        profile = (
            47 + 25 * np.cos(0.90 * a) + 116 * np.exp(-2 * (np.sin(0.45 * a)) ** 2)
        )
        profile += 10 * np.sin(0.4 * x + 0.76 * y) + 9 * np.cos(0.6 * y - 0.72 * x)
        blocks.append(profile)
    x = np.array(blocks, dtype=np.float32)
    return (
        [x, x, x],
        [f"Demo mesh {i + 1:02d}" for i in range(6)],
        np.arange(101, 107),
    )


def draw(images, names, ids, *, demo=False):
    """Return the native PNG figure, with display values quantized only at the last step."""
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
    canvas = FigureCanvasAgg(fig)

    def label(x, y, text, size=16, *, bold=False, color=BLACK, ha="left", max_w=None):
        obj = fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            text,
            transform=fig.transFigure,
            family="DejaVu Sans",
            fontsize=size,
            va="center",
            ha=ha,
            color=color,
            fontweight="bold" if bold else "normal",
            parse_math=False,
        )
        if max_w:
            width = obj.get_window_extent(canvas.get_renderer()).width
            if width > max_w:
                obj.set_fontsize(size * max_w / width)
        return obj

    def line(x, y, x2, y2, color=HAIR, lw=1):
        fig.add_artist(
            Line2D(
                [x / WIDTH, x2 / WIDTH],
                [1 - y / HEIGHT, 1 - y2 / HEIGHT],
                color=color,
                lw=lw,
                solid_capstyle="butt",
                transform=fig.transFigure,
            )
        )

    if demo:
        label(
            MARGIN,
            35,
            "SYNTHETIC LAYOUT   /   IDENTICAL INPUTS   /   NO CT DATA",
            14,
            bold=True,
            color=TICK,
        )
        title = "Cross-sections through six synthetic surfaces"
    else:
        label(
            MARGIN,
            35,
            "PHerc1447    /    PAIRED CT SECTIONS",
            14,
            bold=True,
            color=ACCENT,
        )
        title = "The same section through each registered volume"
    label(MARGIN, 87, title, 30, bold=True, max_w=WIDTH - 480)
    label(
        MARGIN,
        139,
        "U runs horizontally along the sheet. N runs vertically through its depth. Each section is sampled at V = 0.",
        16,
        color=GRAY,
        max_w=WIDTH - 450,
    )
    length = MAG * 50 / PITCH_UM
    cx = WIDTH - MARGIN - 121
    label(cx, 70, "50 µm", 18, bold=True, ha="center")
    line(cx - length / 2, 99, cx + length / 2, 99, BLACK, 3)
    for side in (-1, 1):
        x = cx + side * length / 2
        line(x, 91, x, 107, BLACK, 2)
    label(cx, 134, "All sections", 13, color=GRAY, ha="center")
    line(MARGIN, HEADER, WIDTH - MARGIN, HEADER)

    rows = (
        ("Source A", "116 keV", "8.640 µm voxels"),
        ("Public mean", "99 keV  ·  C", "ck + scroll-relink"),
        ("ScrollPhase", "99 keV  ·  C", "Full transfer"),
    )
    for k in range(6):
        x, y = rect(k, 0)
        shown = names[k]
        if len(shown) > 29:
            shown = shown[:14] + "…" + shown[-10:]
        label(x, y - 34, shown, 17, bold=True, max_w=W - 147)
        label(
            x + W, y - 34, f"Site {int(ids[k])}", 14, color=GRAY, ha="right", max_w=130
        )
        for i, (name, sub, info) in enumerate(rows):
            x, y = rect(k, i)
            if k % 3 == 0:
                label(
                    MARGIN,
                    y + H / 2 - 35,
                    name,
                    18,
                    bold=True,
                    color=BLACK,
                    max_w=GUTTER - 25,
                )
                label(MARGIN, y + H / 2 + 4, sub, 15, color=GRAY)
                label(MARGIN, y + H / 2 + 37, info, 14, color=GRAY, max_w=GUTTER - 24)
            # Round to the nearest byte, then repeat without interpolation or gamma remapping.
            gray = np.repeat(
                np.repeat(np.rint(images[i][k]).astype(np.uint8), MAG, axis=0),
                MAG,
                axis=1,
            )
            rgb = np.repeat(gray[..., None], 3, axis=2)
            fig.figimage(rgb, xo=x, yo=HEIGHT - y - H, origin="upper", resize=False)
            for dx in (-11, W + 2):
                line(x + dx, y + H / 2, x + dx + 9, y + H / 2, TICK, 1.7)
            for dy in (-5, H + 1):
                line(x + W / 2, y + dy, x + W / 2, y + dy + 4, TICK, 1.7)
    line(
        MARGIN,
        HEADER + CAPTION + TRIPLET + 23,
        WIDTH - MARGIN,
        HEADER + CAPTION + TRIPLET + 23,
    )
    label(
        MARGIN,
        HEIGHT - 72,
        "Interpolated grid 3.456 µm per sample   ·   Native CT voxels 8.640 µm (A) and 8.139 µm (C)   ·   Common grayscale 0–255",
        15,
        color=GRAY,
        max_w=WIDTH - 2 * MARGIN,
    )
    label(
        MARGIN,
        HEIGHT - 32,
        (
            "Synthetic illustration only. The three strips within each group are identical."
            if demo
            else "The public mean averages the two coordinate estimates before sampling CT. Marginal ticks mark the chosen center."
        ),
        14,
        color=TICK if demo else GRAY,
        max_w=WIDTH - 2 * MARGIN,
    )
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input", type=Path, help="NPZ with six approved CT-only sections"
    )
    src.add_argument(
        "--synthetic", action="store_true", help="Identical illustrative strips, no CT"
    )
    ap.add_argument("output", type=Path, help="New .png file")
    args = ap.parse_args()
    if args.output.suffix.lower() != ".png":
        ap.error("Specify a PNG path")
    data = synthetic() if args.synthetic else load(args.input)
    with mpl.rc_context({"image.composite_image": False, "savefig.bbox": None}):
        fig = draw(*data, demo=args.synthetic)
        with args.output.open("xb") as fp:
            fig.canvas.print_png(fp, metadata={"Software": "PHerc1447 section figure"})
        fig.clear()


if __name__ == "__main__":
    main()
