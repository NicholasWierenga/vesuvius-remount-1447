"""Regenerate the frozen image-only evaluation with a trusted Remount 1447 checkout."""

import argparse
import json
import os
import sys
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/segments/"
HAR_URL = "https://raw.githubusercontent.com/AndreasHad04/vctomo-align/a257f104a8124a20679e09ee5203cf07704103d5/transforms/PHerc1447/20261223155235-to-20250521151220/transform.json"
LOCKED = "7d96f3c5fe7b3beb0825606f1cd1cc354fd8e63eaf70e9f3f11726388d0e5595"


def obtain(path, url, allowed):
    if not path.is_file():
        if not allowed:
            raise FileNotFoundError(
                f"{path} missing. To download public data use --fetch."
            )
        import requests

        response = requests.get(url, timeout=(12, 60))
        response.raise_for_status()
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(response.content)
        tmp.replace(path)


def run(args):
    work = args.work.resolve()
    reg = args.registration.resolve()
    if work.is_relative_to(HERE) or work.is_relative_to(reg):
        raise ValueError("Choose private work outside the source trees")
    if not (reg / "scrollphase" / "model.py").is_file():
        raise ValueError("Supply the trusted registration package root")
    work.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(work / "mpl")
    sys.path.insert(0, str(reg))
    from scrollphase import model, prior

    if Path(model.__file__).resolve() != reg / "scrollphase" / "model.py":
        raise RuntimeError("Unexpected module path")
    from acquire import fetch
    from coordinates import generate
    from evaluate_surface import analyze, sample_all
    from grids.source_grids import FILES, SEGMENTS
    from selection import prepare
    from visual.sections import draw, load

    cache = work / "data"
    mirror = work / "mirror"
    job = work / "evaluation"
    for segment in SEGMENTS:
        folder = f"{segment}/mesh/{segment[:14]}-on-20250521151220-8.64um.tifxyz"
        for file in FILES:
            path = mirror / "PHerc1447" / "segments" / folder / file
            obtain(path, BUCKET + folder + "/" + file, args.fetch)
    for name in ("ck", "relink"):
        obtain(cache / (name + ".json"), prior.PRIOR[name], args.fetch)
    obtain(cache / "harm1447.json", HAR_URL, args.fetch)
    prepare(mirror, reg, cache, job)
    if json.loads((job / "design.json").read_text())["ids_sha256"] != LOCKED:
        raise ValueError("Cohort differs from frozen selection")
    roots = {
        "cache": args.cache or work / "ct",
        "parent_data": args.parent_data or work / "unused",
        "ink_chunks": args.ink_chunks or work / "unused",
    }
    fetch(job, allow=args.fetch, workers=args.workers, roots=roots)
    # The coordinates are cheap relative to CT acquisition. Always rebuild
    # them so a change in model code cannot reuse a stale surface field.
    generate(cache, job)
    sample_all(job, roots=roots)
    analyze(job)
    fig = draw(*load(job / "sections.npz"))
    fig.canvas.print_png(
        job / "sections.png", metadata={"Software": "PHerc1447 section figure"}
    )
    fig.clear()
    print("Results:", job / "summary.json", job / "sections.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registration", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cache", type=Path, help="Override the private writable CT cache")
    p.add_argument(
        "--parent-data",
        type=Path,
        help="Optional existing read-only ScrollPhase caches",
    )
    p.add_argument(
        "--ink-chunks",
        type=Path,
        help="Optional existing read-only Reader data/chunks cache",
    )
    run(p.parse_args())
