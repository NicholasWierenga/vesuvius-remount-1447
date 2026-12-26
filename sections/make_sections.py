"""Render CT sections and verify every displayed pixel against its source arrays."""
from __future__ import annotations

from sections import (SIDE, R, PITCH_B, PITCH_C, RECON, REMOUNT, PINS,
                      arguments, select, check)
from hashlib import sha256
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


W, DPI = 960, 300
INK, MUTED, RULE, TEAL = "#142F40", "#445F70", "#C2CED5", "#006F6B"
RED, CYAN = "#AE3441", "#006B85"
BASELINE, DIRECT = "#A64D15", "#006F6B"
mpl.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white",
                     "text.color": INK, "axes.facecolor": "white", "image.composite_image": False})


def text(ax, x, y, content, size=10.5, color=INK, bold=False, align="left"):
    return ax.text(x, y, content, fontsize=size, fontweight="bold" if bold else "normal",
                   va="center", ha=align, color=color)


def rule(ax, x1, x2, y, color=RULE, lw=.7):
    ax.plot([x1, x2], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=3)


def page(height, name, title, subtitle):
    fig = plt.figure(figsize=(W / 72, height / 72), dpi=96)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(height, 0))
    ax.axis("off")
    text(ax, 24, 22, "PHerc. 1447    /    " + name, 10.7, TEAL, True)
    text(ax, 24, 50, title, 22, bold=True)
    text(ax, 24, 77, subtitle, 11.3, MUTED)
    rule(ax, 24, 936, 95, INK, 1)
    text(ax, 517, 22, "Overlay", 10.1, MUTED, True)
    for x, color, label in ((575, CYAN, "B brighter"), (681, RED, "C brighter"), (786, "#626C72", "Similar intensities")):
        ax.plot(x, 22, "s", ms=7, mec="none", mfc=color)
        text(ax, x + 9, 22, label, 10.1, color)
    return fig, ax, [], []


def bar(ax, log, x, y, width, length=50):
    d = length * width / (SIDE * PITCH_B)
    rule(ax, x, x + d, y, INK, 2.8)
    text(ax, x + d + 8, y, f"{length} µm", 10.7, INK, True)
    log.append((x, y, d, width, length))


def channels(section):
    """No windowing or local contrast changes. Nearest rounding for display only."""
    b, fixed, direct = np.rint(section).astype(np.uint8)
    return [np.stack([a] * 3, axis=2) for a in (b, fixed, direct)] + [
        np.stack([a, b, b], axis=2) for a in (fixed, direct)]


def tile(ax, log, x, y, width, rgb):
    ax.imshow(rgb, origin="upper", extent=(x, x + width, y + width, y),
              aspect="auto", interpolation="nearest", resample=False, zorder=2)
    log.append((x, y, width, rgb))


def credit(ax, y):
    text(ax, 24, y, "CT  ·  G. Angelotti et al., Vesuvius Challenge (2026)  /  Biblioteca Nazionale di Napoli  /  ESRF     ·     CC BY-NC 4.0     ·     Cropped, resampled and overlaid", 9.5, MUTED)


def save(page_info, out, stem):
    fig, ax, log, bars = page_info
    fig.canvas.draw()
    for label in ax.texts:
        box = label.get_window_extent()
        check(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), f"Label clipped: {label.get_text()}")
    path = out / (stem + ".png")
    fig.savefig(path, dpi=DPI, metadata={"Title": stem, "Software": "Matplotlib",
                "Author": "CT data by G. Angelotti et al., Vesuvius Challenge (2026)",
                "Copyright": "Derived CT imagery, CC BY-NC 4.0. https://creativecommons.org/licenses/by-nc/4.0/"})
    plt.close(fig)
    # Verify the actual exported image, including orientation and scale.
    with Image.open(path) as png:
        raster = np.asarray(png.convert("RGB"))
        sx, sy = raster.shape[1] / W, raster.shape[0] / ax.get_ylim()[0]
        for x, y, w, rgb in log:
            centers = (np.arange(SIDE) + .5) * w / SIDE
            row, col = ((centers + y) * sy).astype(int), ((centers + x) * sx).astype(int)
            check(np.array_equal(raster[row[:, None], col[None, :]], rgb), "Rendered samples disagree")
        for x, y, d, width, um in bars:
            # Count contiguous bar pixels against the physical pitch on the actual output.
            a, b = round((x - 2) * sx), round((x + d + 2) * sx)
            length = int((raster[round(y * sy), a:b, 0] < 135).sum())
            expected = um / PITCH_B * (width * sx / SIDE)
            check(abs(length - expected) <= 1.5, f"Scale bar length {length} px vs {expected} expected")
    return dict(filename=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                width_px=int(raster.shape[1]), height_px=int(raster.shape[0]),
                checked_CT_panels=len(log), checked_RGB_samples=SIDE * SIDE * len(log),
                scale_bar_um=bars[0][-1], scale_bar_pixels=length)


def sections_figure(images, records, out):
    page_info = page(690, "01    /    CENTRAL XY SECTIONS",
                     "One source section, two alignments to the remount",
                     "Each row uses the same 25 × 25 source samples. The two maps select different 99 keV locations for those samples.")
    fig, ax, log, bars = page_info
    x0, step, w = 175.2, 154.2, 144
    bar(ax, bars, 24, 119, w)
    text(ax, 24, 137, "All panels  ·  X right, Y down", 9.4, MUTED)
    headings = [("Source B", "116 keV, native"), ("Remount C", "Affine + mean"),
                ("Remount C", "ScrollPhase"), ("Overlay", "Affine + mean"), ("Overlay", "ScrollPhase")]
    for i, (heading, desc) in enumerate(headings):
        x = x0 + step * i + w / 2
        text(ax, x, 115, heading, 11, MUTED, align="center")
        text(ax, x, 134, desc, 11.8, INK, True, "center")
    for j, (case, record) in enumerate(zip(images[:3], records[:3])):
        y = 150 + j * 156
        for i, rgb in enumerate(channels(case["XY"])):
            tile(ax, log, x0 + step * i, y, w, rgb)
        text(ax, 24, y + 10, record["group"], 12.5, TEAL if j != 2 else BASELINE, True)
        text(ax, 24, y + 30, f"Site {record['site_index']}   ·   Band {record['band']}", 10.2, MUTED)
        text(ax, 24, y + 55, "FFT distance, C voxels", 9.5, MUTED)
        text(ax, 24, y + 70, f"{record['fft_baseline_voxels']:.3f}  →  {record['fft_direct_voxels']:.3f}", 11.1, INK, True)
        for i, (name, key) in enumerate((("3D grid r", "grid"), ("XY section r", "XY"))):
            metrics = record[key]
            text(ax, 24, y + 87 + 32 * i, name, 9.5, MUTED)
            text(ax, 24, y + 101 + 32 * i, f"{metrics['baseline_r']:.3f}  →  {metrics['direct_r']:.3f}", 10.9)
    rule(ax, 24, 936, 618, INK, 1)
    text(ax, 24, 634, "Arrows run from affine + mean to ScrollPhase. Distances use a separate local FFT match. The two correlations use 729 grid and 625 section samples.", 9.8, MUTED)
    text(ax, 24, 652, "The rows illustrate the median distance change, a reduction above one voxel and a reversal. Similar overlay intensities cannot prove sheet identity.", 9.8, MUTED)
    credit(ax, 674)
    return save(page_info, out, "ct_sections")


def orthogonal_figure(images, records, out):
    page_info = page(630, "02    /    ORTHOGONAL SECTIONS",
                     "The same three sites in two other planes",
                     "The left and right triplets share a central Z axis. Each overlay uses the unchanged source section in the first column of its triplet.")
    fig, ax, log, bars = page_info
    width, step = 120, 129
    bar(ax, bars, 24, 116, width)
    text(ax, 24, 137, "Z increases down", 9.6, MUTED)
    for k, plane in enumerate(("XZ", "YZ")):
        x0 = 153 + k * 405
        text(ax, x0 + 189, 113, plane + " section    ·    " + plane[0] + " increases right", 11.5, INK, True, "center")
        for i, heading in enumerate(("Source B", "B + affine mean", "B + ScrollPhase")):
            text(ax, x0 + i * step + width / 2, 135, heading, 10.5, MUTED, align="center")
        for j, (case, record) in enumerate(zip(images[:3], records[:3])):
            y = 147 + j * 135
            if k == 0:
                text(ax, 24, y + 42, record["group"], 11.6, TEAL if j != 2 else BASELINE, True)
                text(ax, 24, y + 64, f"Site {record['site_index']}", 11)
                text(ax, 24, y + 83, f"Band {record['band']}", 10.5, MUTED)
            panels = channels(case[plane])
            for i, p in enumerate((0, 3, 4)):
                tile(ax, log, x0 + step * i, y, width, panels[p])
    rule(ax, 24, 936, 553, INK, 1)
    text(ax, 24, 570, "The source grid is 8.640 µm in both dimensions. All panels use one linear 0–255 intensity scale. The remount is trilinearly sampled on that grid.", 10.1, MUTED)
    text(ax, 24, 589, "The three views of each block intersect at one fixed center. They provide different perspectives on the same evidence.", 10.1, MUTED)
    credit(ax, 611)
    return save(page_info, out, "ct_orthogonal")


def focus_figure(images, records, out):
    j = next(i for i, r in enumerate(records) if r["site_index"] == 915)
    record, im = records[j], images[j]["XY"]
    page_info = page(732, f"03    /    SITE {record['site_index']}    /    XY SECTION",
                     "A closer look at a change of more than one voxel",
                     "Of 319 accepted sites, 12 had a reduction above one C voxel. Sites 635 and 915 straddle the median of those 12 reductions.")
    fig, ax, log, bars = page_info
    metrics = record["XY"]
    labels = [("Native source B", "116 keV"),
              ("B + affine mean", f"Section r = {metrics['baseline_r']:.3f}"),
              ("B + ScrollPhase", f"Section r = {metrics['direct_r']:.3f}")]
    panels = channels(im)
    for k, idx in enumerate((0, 3, 4)):
        x, y, w = 28.8 + k * 307.2, 148.8, 288
        text(ax, x + w / 2, 115, labels[k][0], 13.5, INK, True, "center")
        text(ax, x + w / 2, 134, labels[k][1], 11, MUTED, align="center")
        tile(ax, log, x, y, w, panels[idx])
        for xp in (x - 4.8, x + w + 4.8):
            ax.plot(xp, y + w / 2, ">" if xp < x else "<", ms=6, color=TEAL, mec="none")
    bar(ax, bars, 29, 455, w)
    text(ax, 185, 455, "Side marks locate the center row traced below. X increases right and Y increases down.", 10.8, MUTED)
    rule(ax, 24, 936, 473)
    text(ax, 28, 494, "Intensity along the center row", 12, INK, True)
    for x, color, desc in ((372, INK, "Source B"), (522, BASELINE, "C via affine + mean"), (739, DIRECT, "C via ScrollPhase")):
        rule(ax, x, x + 20, 494, color, 2)
        text(ax, x + 28, 494, desc, 10.1, color, True)
    left, right, top, bottom = 65, 916, 518, 605
    vals = im[:, R, :]
    for tick in (0, 64, 128, 192, 255):
        y = bottom - (bottom - top) * tick / 255
        text(ax, left - 10, y, str(tick), 9.2, MUTED, align="right")
        rule(ax, left, right, y)
    xs = np.linspace(left, right, SIDE)
    for i in range(0, SIDE, 3):
        text(ax, xs[i], 618, str(i - R), 9.5, MUTED, align="center")
    text(ax, 490, 635, "Offset from the center in B voxels   ·   8.640 µm per step", 10.5, MUTED, align="center")
    for trace, color, marker in zip(vals, (INK, BASELINE, DIRECT), ("o", "s", "D")):
        ys = bottom - (bottom - top) * trace / 255
        ax.plot(xs, ys, lw=1.5, marker=marker, ms=3.2, mec="white", mew=.3, color=color, zorder=4)
    rule(ax, 24, 936, 653, INK, 1)
    text(ax, 24, 672, f"At the local FFT reference the distance fell from {record['fft_baseline_voxels']:.4f} to {record['fft_direct_voxels']:.4f} C voxels. The reduction of "
         f"{record['change_C_voxels']:.4f} C voxels corresponds to {PITCH_C * record['change_C_voxels']:.2f} µm.", 10.2, INK)
    text(ax, 24, 690, "The profile follows one row of this section. The FFT distance compares three-dimensional positions and depends on the accuracy of the reference.", 10.1, MUTED)
    credit(ax, 714)
    return save(page_info, out, "ct_detail")


def render(args):
    images, records = select(args)
    args.out.mkdir(parents=True, exist_ok=True)
    figures = [f(images, records, args.out) for f in (sections_figure, orthogonal_figure, focus_figure)]
    evidence = dict(source_id=RECON, remount_id=REMOUNT, source_pitch_um=PITCH_B,
                    remount_pitch_um=PITCH_C, input_sha256=PINS, records=records, figures=figures)
    (args.out / "ct_sections.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(figures, indent=2))


if __name__ == "__main__":
    render(arguments())
