"""Reproduce the paired PHerc1447 ink check from a trusted sibling ScrollPhase checkout."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHT_HASH = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"
SOURCE_HASHES = {
    "0f582a83128e2303ece3b4c8ea7f6a2b049d32ec7055920ea9acf5f9152067ae",
    "a11288661a57bd1f9bbd2b29b018c7cc822b7f16a5dcecf429067c818fd8f8ed",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard(work, source):
    if work.is_relative_to(HERE) or work.is_relative_to(source):
        raise ValueError(
            "Use a separate private working directory outside the two source trees."
        )
    package = source / "scrollphase"
    for name in ("__init__.py", "model.py", "pherc1447.npz"):
        if not (package / name).is_file():
            raise ValueError(f"Missing {name}. Pass the folder containing scrollphase.")
    if sha(package / "pherc1447.npz") != WEIGHT_HASH:
        raise ValueError("ScrollPhase calibration differs from the one under test.")
    normalized = hashlib.sha256(
        (package / "model.py").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if normalized not in SOURCE_HASHES:
        raise ValueError(
            "Use a trusted checkout with the documented ScrollPhase model revision."
        )
    recipe = {
        "phase_parameters": WEIGHT_HASH,
        "phase_source": normalized,
        "reader_batch": 4,
        "files": {
            f.name: sha(f)
            for f in sorted(HERE.glob("*.py"))
            if not f.name.startswith("test")
        },
        "inputs": sha(HERE / "inputs.json"),
    }
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "recipe.json"
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf8")) != recipe:
            raise ValueError(
                "The cached recipe changed. Choose a fresh work directory."
            )
    else:
        if any((work / "maps").glob("*.npy")) or any((work / "data").glob("*.npy")):
            raise ValueError(
                "Cannot verify pre-existing array cache. Choose a fresh directory."
            )
        manifest.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf8")
    return recipe


def run(args):
    source = args.scrollphase.resolve()
    work = args.work.resolve()
    guard(work, source)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def stage(script, *parts, uses_phase=False):
        settings = env.copy()
        if uses_phase:
            settings["PYTHONPATH"] = str(source)
            settings["INK_PHASE_ROOT"] = str(source)
        subprocess.run(
            [sys.executable, "-B", str(HERE / script), *map(str, parts)],
            env=settings,
            check=True,
        )

    data = work / "data"
    maps = work / "maps"
    stage("fetch.py", data)
    if args.inputs_only:
        return
    stage("render.py", data, "--workers", args.workers, uses_phase=True)
    if args.render_only:
        return
    from render import PANELS, TARGETS

    stacks = [data / f"{p}-{k}.npy" for p in PANELS for k in TARGETS]
    unfinished = [p for p in stacks if not (maps / (p.stem + "-384-0.npy")).is_file()]
    if unfinished:
        stage("infer.py", data / "reader-v3.pth", maps, *unfinished, "--batch", 4)
    stage("score.py", data, maps, work / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scrollphase",
        type=Path,
        required=True,
        help="Folder containing the trusted scrollphase package",
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="Separate, private output directory"
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel CT reads")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inputs-only", action="store_true")
    modes.add_argument("--render-only", action="store_true")
    run(parser.parse_args())
