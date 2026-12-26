"""Render the four original PHerc. 1447 central XY sections offline. No fits or downloads."""

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

CENTERS = {
    631: (6236, 3627, 10018),
    635: (3559, 4823, 9835),
    991: (6369, 2788, 14743),
    915: (1705, 3878, 13410),
}
DIRECT = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"
DENSE = "bd570869f2a25cc198568cb3b043dfc9ee5a90788e8be910c98943445f04baca"
PIXELS = "0c0979da64a9424ad6fabfedc9297c6afdc55f17e8561f295093a07e04515cb3"
CREDIT = (
    "CT adapted from G. Angelotti et al., Vesuvius Challenge (2026)  ·  "
    "Biblioteca Nazionale di Napoli  ·  ESRF  ·  CC BY-NC 4.0"
)


def frozen(path, expected):
    record = json.loads(path.read_bytes())
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if sha256(raw.encode()).hexdigest() != expected:
        raise ValueError(f"Unexpected fit: {path.name}")
    return record


def load(repo, cache, refit, dense):
    """Return (site, scores, display bytes) in the original publication order."""
    repo, cache = Path(repo).resolve(), Path(cache)
    sys.path[:0] = [str(repo / "sections"), str(repo)]
    import sections as s
    from scrollphase.prior import apply_map

    original = s.Maps(cache)
    direct, bend = frozen(Path(refit), DIRECT), frozen(Path(dense), DENSE)

    # Both scroll-relink JSONs store C to B. Use their full B to C branches.
    def predict(p):
        return (
            apply_map(direct, p, inverse=True),
            original.direct.old_to_new(p),
            np.vstack(
                [apply_map(bend, p[j : j + 512], inverse=True) for j in range(0, len(p), 512)]
            ),
        )

    maps = SimpleNamespace(predict=predict)
    sites = json.loads(s.pinned(repo / "sites.json"))
    refs, errors, grid = (
        s.rows(repo / "results" / f) for f in ("eval.jsonl", "eval_errors.csv", "eval_grid.csv")
    )
    rows = []
    for i, center in CENTERS.items():
        prior, record = s.read_case(
            i, SimpleNamespace(cache=cache), original, sites, refs, errors, grid
        )
        s.check(tuple(record["center_B_xyz"]) == center, "Original section center changed")
        b0, c0 = (64 * np.array(sites[i][k]) for k in ("sharp", "dec"))
        b, c = (
            s.decode_block(cache, k, sites[i][k], record[f"{name}_sha256"])
            for k, name in (("sharp", "source"), ("dec", "target"))
        )
        fft = predict(np.array([record["fft_B_xyz"]]))
        scores = {"d": [float(np.linalg.norm(q[0] - record["fft_C_xyz"])) for q in fft]}
        s.check(abs(scores["d"][1] - record["fft_direct_voxels"]) < 1e-8, "FFT mismatch")
        for plane in ("grid", "XY"):
            raw, _ = s.section(s.points(np.asarray(center), plane), maps, b, c, b0, c0, strict=True)
            scores[plane] = [s.corr(raw[0], v) for v in raw[1:]]
            s.check(
                abs(scores[plane][1] - record[plane]["direct_r"]) < 1e-8,
                "Correlation mismatch",
            )
        xy = raw.reshape(4, 25, 25)
        s.check(np.array_equal(xy[[0, 2]], prior["XY"][[0, 2]]), "Original XY changed")
        signal = np.rint(xy).astype(np.uint8)
        rgb = np.broadcast_to(signal[0, :, :, None], (4, 25, 25, 3)).copy()
        rgb[:, :, :, 0] = signal
        rows.append((i, scores, rgb))
    return rows


def draw(rows, out):
    from matplotlib import get_data_path

    page = Image.new("RGB", (1440, 1696), "white")
    pen = ImageDraw.Draw(page)
    ink, muted, rule = "#142F40", "#445F70", "#C2CED5"

    def text(x, y, label, size=22, color=ink, bold=False, anchor="lm", width=1368):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)
        a, b, c, d = pen.textbbox((x, y), label, anchor=anchor, font=font)
        if a < 0 or b < 0 or c > page.width or d > page.height or c - a > width:
            raise ValueError(f"Label does not fit: {label}")
        pen.text((x, y), label, color, font, anchor=anchor)

    text(36, 30, "PHerc. 1447    /    CENTRAL XY SECTIONS", 18, "#006F6B", True)
    for x, color, label in (
        (778, "#006B85", "B brighter"),
        (956, "#AE3441", "C brighter"),
        (1134, "#626C72", "Similar intensities"),
    ):
        pen.rectangle((x, 21, x + 17, 38), fill=color)
        text(x + 28, 30, label, 19, muted)
    text(36, 76, "How three maps align the same CT sections", 40, bold=True)
    text(
        36,
        119,
        "Each overlay compares the 116 keV source (B) with the 99 keV remount (C). Color shows intensity differences.",
        23,
        muted,
    )
    xs = (200, 509, 818, 1127)
    titles = [
        ("Source B", "Native 116 keV"),
        ("scroll-relink", "Direct refit · 216 pairs"),
        ("Remount 1447", "Released · 4,429 pairs"),
        ("Dense Bend", "Same 4,429 pairs"),
    ]
    for x, (title, detail) in zip(xs, titles):
        text(x + 137, 171, title, 26, ink, True, "mm", 280)
        text(x + 137, 204, detail, 20, muted, False, "mm", 280)
    for j, (site, metrics, rgb) in enumerate(rows):
        y = 230 + 336 * j
        text(36, y + 115, f"Site {site}", 27, ink, True, width=155)
        text(36, y + 154, f"Z = {CENTERS[site][2]}", 19, muted, width=155)
        for k, x in enumerate(xs):
            tile = np.repeat(np.repeat(rgb[k], 11, axis=0), 11, axis=1)
            page.paste(Image.fromarray(tile), (x, y))
            if k:
                label = f"r  {metrics['XY'][k - 1]:.3f}      d  {metrics['d'][k - 1]:.3f}"
                text(x + 137, y + 299, label, 22, ink, False, "mm", 275)
        pen.rectangle((200, y + 297, 263, y + 301), fill=ink)
        text(278, y + 299, "50 µm", 21)
    for y in (144, 554, 890, 1226, 1566):
        pen.line((36, y, 1404, y), fill=rule, width=2)
    text(
        36,
        1594,
        "Higher r means closer XY agreement. Lower d means a shorter distance to the 3D FFT match, in C voxels.",
        21,
        bold=True,
    )
    text(
        36,
        1630,
        "These four sites were selected against an earlier baseline. All panels span 216 µm. X increases right and Y down.",
        21,
        muted,
    )
    text(36, 1670, CREDIT, 18, muted)
    info = PngImagePlugin.PngInfo()
    info.add_text("Copyright", CREDIT + " · https://creativecommons.org/licenses/by-nc/4.0/")
    # Check the 10,000 displayed sample centers independently of font rendering.
    raster = np.asarray(page)
    check = sha256()
    for y in (230, 566, 902, 1238):
        for x in xs:
            check.update(raster[y + 5 : y + 275 : 11, x + 5 : x + 275 : 11].tobytes())
    if check.hexdigest() != PIXELS:
        raise ValueError("Section samples changed")
    with out.open("xb") as sink:
        page.save(sink, format="PNG", pnginfo=info, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    for name in ("cache", "refit", "dense", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cases = load(args.repo, args.cache, args.refit, args.dense)
    draw(cases, args.out)
    print("site,method,xy_r,grid_r,fft_voxels")
    for i, score, _ in cases:
        for k, name in enumerate(("direct216", "remount", "dense4429")):
            print(f"{i},{name},{score['XY'][k]:.9f},{score['grid'][k]:.9f},{score['d'][k]:.9f}")
