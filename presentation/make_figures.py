"""Regenerate the static PHerc. 1447 figures and CSV summaries without CT data."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from summarize import (BASE, CANDIDATE, EXTRA, MEAN, N_BAND, N_DRAW, SOURCES,
                       SPLITS, arguments, band_rows, load_scores, summarize)


INK, MUTED, RULE = "#112D40", "#455F71", "#CDDAE1"
BLUE, TEAL, OCHRE, RUST = "#244D87", "#006F6B", "#995307", "#AD401F"
LIGHT, SUBTLE = "#ECF6F5", "#F4F7F9"
SPLIT_STYLE = {"eval": ("Evaluation", BLUE, "o"), "reserve": ("Reserve", TEAL, "s")}
SOURCE_TITLE = {"sharp": "B → C    Sharper reconstruction", "old": "A → C    Original reconstruction"}
W = 960
DPI = 300
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "figure.facecolor": "white", "text.color": INK,
                     "axes.facecolor": "white", "axes.unicode_minus": True})


def page(height):
    fig = plt.figure(figsize=(W / 72, height / 72), dpi=100)
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(height, 0))
    canvas.axis("off")
    return fig, canvas


def label(ax, x, y, message, size=10, color=INK, bold=False, align="left", **kwargs):
    return ax.text(x, y, message, fontsize=size, fontweight="bold" if bold else "normal",
                   va="center", ha=align, color=color, **kwargs)


def line(ax, x, x2, y, color=RULE, lw=.7, z=1):
    ax.plot([x, x2], [y, y], color=color, lw=lw, zorder=z, solid_capstyle="round")


def band(ax, left, top, width, height, fill):
    ax.add_patch(Rectangle((left, top), width, height, color=fill, lw=0, zorder=0))


def header(ax, number, title, subtitle):
    label(ax, 27, 24, f"PHerc. 1447    /    {number}", 10, TEAL, True)
    label(ax, 27, 52, title, 22, bold=True)
    label(ax, 28, 77, subtitle, 11.4, MUTED)
    line(ax, 27, W - 27, 96, INK, 1.1)


def save(fig, out, name):
    fig.canvas.draw()
    # Guard against cropped text when Matplotlib or fonts change.
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent()
        if box.width and not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
            raise ValueError(f"Text leaves page in {name}: {text.get_text()}")
    fig.savefig(out / (name + ".png"), dpi=DPI, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def method_name(source, key):
    if key == CANDIDATE:
        return "ScrollPhase  ·  direct" if source == "sharp" else "ScrollPhase  ·  via B"
    if key == "best_prior":
        return ("Best of six" if source == "sharp" else "Best of two") + " per site †"
    parts = key.split("_")
    bridge = {"harmos": "HARMOS", "carryover": "Carryover", "affine": "Affine"}
    end = {"ck": "ckchmod", "relink": "scroll-relink", "average": "Mean of maps *"}[parts[-1]]
    return (bridge[parts[0]] + " → " if len(parts) == 2 else "") + end


def benchmark_plot(stats, out):
    fig, ax = page(795)
    header(ax, "01    /    REGISTRATION", "Transfer from 116 keV to the 99 keV remount",
           "Distances use accepted FFT correspondences. Correlations use a separate, shared grid of tissue samples.")
    for x, (name, color, marker) in zip((746, 850), SPLIT_STYLE.values()):
        ax.plot(x, 25, marker=marker, ms=6, color=color, mec=color, mfc=color if marker == "o" else "white")
        label(ax, x + 10, 25, name, 10.5, color, True)
    # Each panel reserves a narrow right column for the numerical point estimate.
    columns = [
        ("errors", "median",  259, 426, 469, "Median distance ↓", [0, .3, .6, .9, 1.2]),
        ("errors", "p90",     491, 658, 701, "90th percentile ↓", [0, .6, 1.2, 1.8, 2.4]),
        ("grid",   "median",  723, 890, 933, "Median Pearson r ↑", [.82, .85, .88, .91, .94])]
    label(ax, 28, 116, "Coordinate map", 11.8, bold=True)
    label(ax, 28, 135, "One C voxel = 8.139 µm", 10.2, MUTED)
    for ep, metric, x1, x2, end, heading, ticks in columns:
        label(ax, x1, 116, heading + ("   (voxels)" if ep == "errors" else ""), 11.2, bold=True)
        for tick, x in zip(ticks, np.linspace(x1, x2, len(ticks))):
            label(ax, x, 136, f"{tick:g}", 9.4, MUTED, align="center")
    for source, top in (("sharp", 161), ("old", 517)):
        method_list = (CANDIDATE, *BASE[source], *EXTRA[source], "best_prior")
        label(ax, 28, top, SOURCE_TITLE[source], 12.8, bold=True)
        for split, x in (("eval", 384), ("reserve", 681)):
            e, g = (stats[source, split, ep, CANDIDATE] for ep in ("errors", "grid"))
            name, color, marker = SPLIT_STYLE[split]
            label(ax, x, top, f"{name}   {e['scored']} FFT  ·  {g['scored']} grid  /  {e['attempted']} sites",
                  10.4, color, True)
        first, step = top + 28, 29
        bottom = first + (len(method_list) - 1) * step
        band(ax, 23, first - 14, W - 46, 28, LIGHT)
        band(ax, 23, bottom - 14, W - 46, 28, SUBTLE)
        for ep, metric, x1, x2, end, heading, ticks in columns:
            for x in np.linspace(x1, x2, len(ticks)):
                ax.plot([x, x], [first - 14, bottom + 14], lw=.6, color=RULE, zorder=1)
        for i, key in enumerate(method_list):
            y = first + i * step
            if key == EXTRA[source][0]:
                line(ax, 27, 932, y - step / 2)
            label(ax, 28, y, method_name(source, key), 11, TEAL if i == 0 else INK, i == 0)
            for ep, metric, x1, x2, end, heading, ticks in columns:
                def scale(value):
                    if not (ticks[0] <= value <= ticks[-1]):
                        raise ValueError(f"Clipped interval for {source}, {key}, {ep}")
                    return x1 + (x2 - x1) * (value - ticks[0]) / (ticks[-1] - ticks[0])
                for split, dy in (("eval", -5.8), ("reserve", 5.8)):
                    row = stats[source, split, ep, key]
                    name, color, marker = SPLIT_STYLE[split]
                    xx = scale(row[metric])
                    a, b = scale(row[metric + "_lo"]), scale(row[metric + "_hi"])
                    line(ax, a, b, y + dy, color, 1.25, 2)
                    ax.plot(xx, y + dy, marker, ms=4.7, mec=color, mew=1.05,
                            mfc=color if split == "eval" else "white", zorder=3)
                    label(ax, end, y + dy, f"{row[metric]:.3f}", 9.2, color, i == 0, "right")
    line(ax, 27, W - 27, 691, INK, 1)
    notes = [
        f"Whiskers span the central 95% of {N_DRAW:,} bootstrap estimates resampling 24 whole height bands. Adjacent bands can be correlated.",
        "*  These additional baselines average the two remount coordinate predictions before scoring. The affine bridge comes from scroll-relink.",
        "†  The best map per site uses the observed score for each endpoint. It excludes the averaged maps and cannot be used prospectively.",
        "A and B reconstruct the same acquisition. Local agreement on one scroll cannot establish physical accuracy or sheet identity."]
    for i, note in enumerate(notes):
        label(ax, 28, 710 + 18.3 * i, note, 10.2, MUTED)
    save(fig, out, "registration")


def height_plot(groups, stats, out):
    fig, ax = page(827)
    header(ax, "02    /    HEIGHT BANDS", "Local discrepancies across the sampled height",
           "Every accepted match is shown. Counts below each panel give rejected FFT references by band. Lower distances are better.")
    x0, dx = 100, 35.45
    x = x0 + np.arange(N_BAND) * dx
    left, right = x[0] - dx / 2, x[-1] + dx / 2
    # Markers use different shapes as well as color to preserve grayscale legibility.
    ax.plot(32, 115, "o", ms=4.3, color="#738EA3")
    label(ax, 43, 115, "ScrollPhase site", 10.1)
    line(ax, 183, 201, 115, TEAL, 3)
    label(ax, 212, 115, "ScrollPhase median", 10.1)
    ax.plot(385, 115, "D", ms=5.1, mec=OCHRE, mfc="white", mew=1.35)
    label(ax, 398, 115, "Averaged-map median", 10.1)
    label(ax, 933, 115, "Euclidean distance in C voxels   ·   8.139 µm each", 10.1, MUTED, align="right")
    panel_keys = [(s, sp) for s in SOURCES for sp in SPLITS]
    for j, (source, split) in enumerate(panel_keys):
        top = 142 + 151 * j
        y0, unit = top + 113, 39.5
        rows = groups[source, split, "errors"]
        score = stats[source, split, "errors", CANDIDATE]
        n = score["attempted"] // N_BAND
        label(ax, 27, top, SOURCE_TITLE[source] + "    /    " + SPLIT_STYLE[split][0], 11.5, bold=True)
        label(ax, 933, top, f"{score['scored']} of {score['attempted']} accepted     ·     "
              f"{score['gt1']} above 1 voxel     ·     {score['gt2']} above 2 voxels", 10.2, MUTED, align="right")
        for k in range(0, N_BAND, 2):
            band(ax, x[k] - dx / 2, y0 - 2.5 * unit, dx, 2.5 * unit, SUBTLE)
        for tick in (0, 1, 2):
            y = y0 - unit * tick
            line(ax, left, right, y, color=MUTED if not tick else RULE, lw=.7)
            label(ax, left - 9, y, str(tick), 9.3, MUTED, align="right")
        label(ax, left - 9, y0 + 12, "Rejected", 9.4, RUST, align="right")
        for k, mid in enumerate(x):
            group = [r for r in rows if int(r["band"]) == k]
            valid = [r for r in group if r["status"] == "ok"]
            missing = n - len(valid)
            a, b = (np.array([float(r[key]) for r in valid]) for key in (CANDIDATE, MEAN[source]))
            if max(max(a), np.median(b)) > 2.5:
                raise ValueError("Height plot would clip an observation")
            offsets = np.linspace(-.36 * dx, .36 * dx, n)
            jitter = [offset for offset, r in zip(offsets, group) if r["status"] == "ok"]
            ax.scatter(mid + np.asarray(jitter), y0 - unit * a, s=13.2, color="#617F97", alpha=.79,
                       edgecolors="white", linewidths=.32, zorder=2)
            ymed = y0 - unit * np.median(a)
            line(ax, mid - 8.8, mid + 8.8, ymed, "white", 4.2, 3)
            line(ax, mid - 8.8, mid + 8.8, ymed, TEAL, 2.4, 4)
            ax.plot(mid, y0 - unit * np.median(b), "D", ms=4.65, mew=1.2, mec=OCHRE, mfc="white", zorder=5)
            label(ax, mid, y0 + 12, str(missing) if missing else "·", 9.8,
                  RUST if missing else "#A8B8C4", bool(missing), "center")
            if j == 3:
                label(ax, mid, y0 + 33, str(k), 10, INK, align="center")
    label(ax, left - 9, y0 + 33, "Band", 10, INK, True, "right")
    line(ax, 27, W - 27, 756, INK, 1)
    label(ax, 28, 775, "Band IDs follow increasing Z in the original scan. Each band has 14 evaluation sites and 8 reserve sites. A dot in the rejection row means zero.", 10, MUTED)
    label(ax, 28, 793, "Diamonds summarize the mean of the ckchmod and scroll-relink coordinate predictions, after the affine bridge for B. Site offsets are for visibility.", 10, MUTED)
    label(ax, 28, 811, "Rejected matches have no reference distance. A low discrepancy measures agreement with an automated local match on this scroll.", 10, MUTED)
    save(fig, out, "height")


def paired_plot(groups, stats, out):
    fig, ax = page(675)
    header(ax, "03    /    PAIRED COMPARISONS", "How often did ScrollPhase improve agreement?",
           "Each site is compared with the same averaged-map baseline. Positive changes favor ScrollPhase on both measures.")
    line(ax, 29, 57, 116, BLUE, 2)
    ax.plot(43, 116, "o", ms=6.5, color=BLUE)
    label(ax, 68, 116, "Median paired change and 95% band bootstrap interval", 10.3)
    ax.plot(458, 116, "o", ms=4.3, color="#738EA3")
    label(ax, 469, 116, "One median per height band", 10.3)
    label(ax, 933, 116, "Wins count strictly better sites", 10.3, MUTED, align="right")
    keys = [(s, sp) for s in SOURCES for sp in SPLITS]
    summaries = {(s, sp): list(band_rows(s, sp, groups[s, sp, "errors"], groups[s, sp, "grid"]))
                 for s, sp in keys}
    panels = [
        (149, "errors", "fft", "Distance reduction", "C voxels", [-.2, 0, .2, .4, .6, .8, 1, 1.2], 3),
        (375, "grid", "grid", "Correlation increase", "Pearson r", [-.02, 0, .02, .04, .06, .08], 4)]
    for top, ep, column, title, units, ticks, places in panels:
        label(ax, 28, top, title, 12, bold=True)
        label(ax, 209, top, f"Paired change in {units}", 10.5, MUTED)
        label(ax, 719, top, "Median [95% interval]", 10.5, bold=True, align="center")
        label(ax, 933, top, "Wins / sites", 10.5, bold=True, align="right")
        left, right, step = 209, 595, 43
        def pos(v):
            return left + (v - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)
        for i in (0, 2):
            band(ax, 23, top + 19 + step * i, W - 46, step, SUBTLE)
        for tick in ticks:
            ax.plot([pos(tick)] * 2, [top + 19, top + 19 + step * 4],
                    lw=1.1 if tick == 0 else .65, color=MUTED if tick == 0 else RULE, zorder=1)
            label(ax, pos(tick), top + 201, f"{tick:g}".replace("-", "−"), 9.5, MUTED, align="center")
        for i, (source, split) in enumerate(keys):
            row = stats[source, split, ep, MEAN[source]]
            y = top + 40 + step * i
            name, color, marker = SPLIT_STYLE[split]
            route = "B → C" if source == "sharp" else "A → C"
            label(ax, 28, y, route, 11.2, bold=True)
            label(ax, 86, y, name, 11.2, color)
            med, lo, hi = (row["paired_gain" + k] for k in ("", "_lo", "_hi"))
            band_values = [r[column + "_paired_gain"] for r in summaries[source, split]]
            if not (ticks[0] <= min(*band_values, med, lo) <= max(*band_values, med, hi) <= ticks[-1]):
                raise ValueError("Paired plot would clip a band or interval")
            # Jitter only along the unmeasured axis, using a fixed band order.
            offsets = ((np.arange(N_BAND) * 7) % 5 - 2) * 2.2
            ax.scatter([pos(v) for v in band_values], y + 6 + offsets, s=13, color="#718BA1",
                       edgecolor="white", linewidth=.25, alpha=.85, zorder=2)
            line(ax, pos(lo), pos(hi), y - 7, color, 2.3, 3)
            ax.plot(pos(med), y - 7, marker, ms=6.4, mfc=color if split == "eval" else "white",
                    mec=color, mew=1.35, zorder=4)
            estimate = f"{med:.{places}f}  [{lo:.{places}f}, {hi:.{places}f}]"
            label(ax, 719, y, estimate, 10.5, color, True, "center")
            label(ax, 933, y, f"{row['candidate_wins']} / {row['scored']}", 11.2, INK, True, "right")
    line(ax, 27, W - 27, 595, INK, 1)
    notes = [
        "B is the sharper reconstruction and A the original. The baseline averages ckchmod and scroll-relink predictions, after an affine B → A step for B.",
        "Distance change subtracts ScrollPhase from the baseline. Correlation change subtracts the baseline from ScrollPhase using all eligible grids.",
        f"The interval resamples 24 whole bands {N_DRAW:,} times. Nearby bands can covary. These results describe local agreement on one scroll."]
    for i, text in enumerate(notes):
        label(ax, 28, 613 + 19 * i, text, 10, MUTED)
    save(fig, out, "paired")


if __name__ == "__main__":
    args = arguments()
    data = load_scores(args.input)
    results = summarize(data, args.out)
    benchmark_plot(results, args.out)
    height_plot(data, results, args.out)
    paired_plot(data, results, args.out)
