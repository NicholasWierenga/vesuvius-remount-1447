"""Time the two repository B to C evaluators. No fitting, HTTP, CT or labels."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

for name in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import scipy
import threadpoolctl
from fit_direct import verify_frozen

SOURCE = {
    "__init__.py": "e58c2c42a2749f5e951c7ae0046edff0adaa0970eb7dac40922572b046960e31",
    "prior.py": "cb5205bd03a39d3dc37db59e588ee92450e3fc2c02afdf122ebcda6b8ae90040",
    "model.py": "0f582a83128e2303ece3b4c8ea7f6a2b049d32ec7055920ea9acf5f9152067ae",
    "pherc1447.npz": "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1",
}
N = 32768
XYZ_SHA = "3314994bfc1903edb3870e2e61b5792503a7d23fb6672a283521d4856ff55107"


def positions(folder):
    parts = []
    for start in (0, 12):
        with np.load(folder / f"q{start:05}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["rows"], np.arange(start, start + 12)):
                raise ValueError("Wrong query batch order")
            xyz = data["B"]
            if xyz.shape != (12, 9, 17, 17, 3):
                raise ValueError("Unexpected XYZ shape")
            parts.append(xyz.reshape(-1, 3))
    x = np.ascontiguousarray(np.concatenate(parts)[:N], dtype="<f8")
    if not np.isfinite(x).all() or hashlib.sha256(x).hexdigest() != XYZ_SHA:
        raise ValueError("Positions differ from the fixed query set")
    x.flags.writeable = False
    return x


def methods(repo, frozen):
    package = repo.resolve() / "scrollphase"
    for name, expected in SOURCE.items():
        b = (package / name).read_bytes()
        if name.endswith(".py"):
            b = b.replace(b"\r\n", b"\n")
        if hashlib.sha256(b).hexdigest() != expected:
            raise ValueError(f"Different release file {name}")
    if not verify_frozen(frozen)["matches_reference"]:
        raise ValueError("Use the verified direct fit")
    spec = importlib.util.spec_from_file_location(
        "scrollphase", package / "__init__.py"
    )
    package_module = importlib.util.module_from_spec(spec)
    sys.modules["scrollphase"] = package_module
    spec.loader.exec_module(package_module)
    from scrollphase.model import load_model
    from scrollphase.prior import apply_map

    direct = json.loads(frozen.read_bytes())
    remount = load_model("PHerc1447-sharp")
    return {
        "direct_inverse": lambda x: apply_map(direct, x, inverse=True),
        "remount": remount.old_to_new,
    }


def benchmark(fns, x):
    durations = {k: [] for k in fns}
    refs = {name: f(x) for name, f in fns.items()}
    if not all(y.shape == x.shape and np.isfinite(y).all() for y in refs.values()):
        raise ValueError("Invalid model output")
    order = []
    for r in range(5):
        pair = list(fns) if r % 2 == 0 else list(reversed(fns))
        order.append(pair)
        for name in pair:
            method = fns[name]
            start = time.perf_counter_ns()
            y = method(x)
            elapsed = time.perf_counter_ns() - start
            durations[name].append(elapsed)
            np.testing.assert_array_equal(y, refs[name])
            del y
    return {
        "order": order,
        "nanoseconds": durations,
        "milliseconds": {
            k: {
                "median": statistics.median(v) / 1e6,
                "min": min(v) / 1e6,
                "max": max(v) / 1e6,
            }
            for k, v in durations.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", default=platform.processor())
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output file")
    x = positions(args.queries)
    fns = methods(args.repo, args.frozen)
    clock = time.get_clock_info("perf_counter")
    with threadpoolctl.threadpool_limits(limits=1):
        pools = [
            {k: d.get(k) for k in ("internal_api", "num_threads", "version")}
            for d in threadpoolctl.threadpool_info()
        ]
        if any(d["num_threads"] != 1 for d in pools):
            raise ValueError("A numerical thread pool is not single-threaded")
        report = {
            "utc": datetime.now(UTC).isoformat(),
            "cpu": args.cpu,
            "system": platform.system() + " " + platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "threadpoolctl": threadpoolctl.__version__,
            "pools": pools,
            "clock": clock.implementation,
            "resolution_seconds": clock.resolution,
            "queries": N,
            "xyz_f64_le_sha256": XYZ_SHA,
            "warmups_per_method": 1,
            **benchmark(fns, x),
        }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))
