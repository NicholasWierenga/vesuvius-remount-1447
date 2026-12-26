"""Offline PHerc1447 original A to remount C control and candidate replay.

Read only the published split, precomputed FFT matches, verified raw CT cubes
and the pre-fitted maps. Write per-site data and coordinate queries privately.
"""

from __future__ import annotations

import os

for _name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SPLITS = {"eval": 336, "reserve": 192}
ROUTES = ("scrollphase", "harmos_remount", "harmos_refit", "average", "relink", "ck")
OLD = ("scrollphase", "average", "relink", "ck")
PINS = {
    "scrollphase/__init__.py": "e58c2c42a2749f5e951c7ae0046edff0adaa0970eb7dac40922572b046960e31",
    "scrollphase/cohort.py": "8b9fc71fd198d8fadfb2fd17b357b3d915ef4ac8b48f6dbf9caaf2295db3ef73",
    "scrollphase/compare.py": "579e76877aba6178219d0727b21b540391afffa9dd5cbb09991d47ede7a825b7",
    "scrollphase/model.py": "0f582a83128e2303ece3b4c8ea7f6a2b049d32ec7055920ea9acf5f9152067ae",
    "scrollphase/prior.py": "cb5205bd03a39d3dc37db59e588ee92450e3fc2c02afdf122ebcda6b8ae90040",
    "scroll1447/volumes.py": "278eb3145e97ae7f9676c226448521f7543b4086d9546ba21de004bd4bc27a2a",
    "scroll1447/__init__.py": "0bff8e3e3a2cf9a444afd6c6fe838c23dd4e8d9059d84c148e474cdc0710113e",
}
REPLAY_SHA = "4561f648673a0eb4da9dd6febf42e9db3c53e1e8807483b017acc5b2b6a1a5da"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(file):
    buf = file.read_bytes()
    if file.suffix in (".py", ".json", ".jsonl", ".csv"):
        buf = buf.replace(b"\r\n", b"\n")
    return hashlib.sha256(buf).hexdigest()


def setup(repo, data, fit, refit):
    driver = refit / "direct_replay.py"
    require(sha(driver) == REPLAY_SHA, "Unreviewed refit driver")
    spec = importlib.util.spec_from_file_location("_frozen_direct", driver)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    pins = {
        k: v
        for k, v in frozen.PINS.items()
        if k.startswith("results/") or k in ("sites.json", "scrollphase/pherc1447.npz")
    }
    for path, digest in (PINS | pins).items():
        require(sha(repo / path) == digest, f"Pinned release file changed: {path}")
    sys.path.insert(0, str(repo))
    from scrollphase import compare
    from scrollphase.model import load_model

    require(
        Path(compare.__file__).resolve() == repo / "scrollphase" / "compare.py",
        "Incorrect comparison module",
    )
    # Only four artifacts are required for A-source controls. No network fallback.
    for filename in ("ck.json", "relink.json", "harmalign.py", "harm1447.json"):
        expected = compare.EXTERNAL[filename][1]
        require(
            hashlib.sha256((data / filename).read_bytes()).hexdigest() == expected,
            f"Wrong comparison input {filename}",
        )
    ctx = SimpleNamespace(
        ck=json.loads((data / "ck.json").read_bytes()),
        rl=json.loads((data / "relink.json").read_bytes()),
    )
    module = compare.import_pinned("_a1447_harmos", data / "harmalign.py")
    harmonic = module.Transform(data / "harm1447.json")
    direct, digest = frozen.direct_map(fit / "frozen.json")
    require(digest == frozen.REFERENCE_FIT, "Direct comparator differs from frozen fit")
    remount = load_model("PHerc1447-sharp")

    def controls(x):
        p = compare.Comparisons.predict(ctx, x, "old")
        b = harmonic(x)
        p["harmos_remount"] = remount.old_to_new(b)
        p["harmos_refit"] = direct(b)
        return {key: p[key] for key in ROUTES}

    return (
        frozen,
        controls,
        lambda site, ct: compare.grid_for_site(site, "old", ct, ctx),
    )


def roster(repo, split, sites, frozen):
    names = ("errors", "grid")
    old = {}
    for key in names:
        rows = [
            r
            for r in frozen.read_csv(repo / "results" / f"{split}_{key}.csv")
            if r["source"] == "old"
        ]
        old[key] = {int(r["site_index"]): r for r in rows}
        require(
            len(rows) == len(old[key]) == SPLITS[split], "Published roster mismatch"
        )
    raw = [
        json.loads(line)
        for line in (repo / "results" / f"{split}.jsonl").read_text().splitlines()
    ]
    refs = [r for r in raw if r["source"] == "old"]
    ids = [i for i, site in enumerate(sites) if site["split"] == split]
    d = {r["site_index"]: r for r in refs}
    require(
        len(ids) == len(d) == len(refs) == SPLITS[split]
        and set(ids) == set(d) == set(old["errors"]) == set(old["grid"]),
        "Missing or duplicate site",
    )
    for i in ids:
        site = sites[i]
        r = d[i]
        e = old["errors"][i]
        g = old["grid"][i]
        require(
            r["target"] == "dec"
            and r["split"] == e["split"] == g["split"] == split
            and r["source_block_xyz"] == site["old"]
            and r["target_block_xyz"] == site["dec"]
            and r["band"] == site["band"] == int(e["band"]) == int(g["band"])
            and r["status"] == e["status"],
            f"Frozen record mismatch at site {i}",
        )
    return ids, d, old


def evaluate(controls, x, scrollread, flagger):
    x = np.ascontiguousarray(x, dtype=np.float64)
    require(
        x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), "Invalid XYZ input"
    )
    x.flags.writeable = False
    p = controls(x)
    if scrollread is not None:
        p["scrollread"] = np.asarray(scrollread(x), np.float64)
    for key, y in p.items():
        require(
            y.shape == x.shape and np.isfinite(y).all(), f"Nonfinite result in {key}"
        )
    flags = None
    if flagger is not None:
        flags = np.asarray(flagger(x))
        require(
            flags.shape == (len(x),) and flags.dtype == np.uint8,
            "Invalid diagnostic flags",
        )
    return p, flags


def support(local, routes, count):
    use = np.ones(count, dtype=bool)
    for key in routes:
        use &= np.all((local[key] >= 0) & (local[key] <= 63), axis=1)
    return use


def metrics(v, c, local, routes, frozen):
    use = support(local, routes, len(v))
    n, status, scores = frozen.grid_score(v, c, {k: local[k] for k in routes})
    require(n == int(use.sum()), "Grid mask inconsistency")
    return use, status, scores


def append_query(storage, **arrays):
    for key, value in arrays.items():
        storage.setdefault(key, []).append(value)


def compare_values(expected, measured, tol):
    for k, v in measured.items():
        np.testing.assert_allclose(v, float(expected[k]), rtol=0, atol=tol)


def score_split(repo, data, sites, split, ctx, scrollread, flagger, queries):
    frozen, controls, grid_for = ctx
    ids, refs, old = roster(repo, split, sites, frozen)
    xyz = np.array([refs[i]["source_xyz"] for i in ids], np.float64)
    target = np.array([refs[i]["target_xyz"] for i in ids], np.float64)
    require(
        target.shape == xyz.shape and np.isfinite(target).all(), "Invalid FFT target"
    )
    mapped, flags = evaluate(controls, xyz, scrollread, flagger)
    errors = {key: np.linalg.norm(y - target, axis=1) for key, y in mapped.items()}
    routes = tuple(mapped)
    records = {}
    for j, i in enumerate(ids):
        r = refs[i]
        row = records[i] = {
            "split": split,
            "site_index": i,
            "band": r["band"],
            "fft_status": r["status"],
        }
        ok = r["status"] == "ok"
        if ok:
            compare_values(old["errors"][i], {k: errors[k][j] for k in OLD}, 1e-8)
        for key in routes:
            row[f"fft_{key}"] = errors[key][j] if ok else ""
            row[f"attempt_fft_{key}"] = errors[key][j]
        if flags is not None:
            row["fft_flags"] = int(flags[j])
    append_query(
        queries,
        fft_xyz=xyz,
        fft_target_xyz=target,
        fft_site_index=np.asarray(ids),
        fft_status=np.asarray([refs[i]["status"] for i in ids]),
        fft_split=np.repeat(split, len(ids)),
    )
    if flags is not None:
        append_query(queries, fft_flags=flags)
    for k in range(0, len(ids), 10):
        group = []
        for i in ids[k : k + 10]:
            r = refs[i]
            site = sites[i]
            a = frozen.cube(data, "old", site["old"], r["source_sha256"])
            c = frozen.cube(data, "dec", site["dec"], r["target_sha256"]).astype(
                np.float32
            )
            pts, v = grid_for(site, a)
            group.append((i, c, pts, v))
        x = np.concatenate([g[2] for g in group])
        predicted, flags = evaluate(controls, x, scrollread, flagger)
        pos = 0
        for i, c, points, v in group:
            sl = slice(pos, pos + len(v))
            pos += len(v)
            base = 64 * np.asarray(sites[i]["dec"])
            local = {key: q[sl] - base for key, q in predicted.items()}
            prior, ps, original = metrics(v, c, local, OLD, frozen)
            six, ss, controls_grid = metrics(v, c, local, ROUTES, frozen)
            full, fs, scores = (
                metrics(v, c, local, routes, frozen)
                if scrollread is not None
                else (six, ss, controls_grid)
            )
            expected = old["grid"][i]
            require(
                len(v) == int(expected["n_source"])
                and int(prior.sum()) == int(expected["n_shared"])
                and ps == expected["status"],
                f"Published support changed at {i}",
            )
            compare_values(expected, original, 1e-7)
            require(
                not np.any(full & ~six) and not np.any(six & ~prior), "Mask expansion"
            )
            row = records[i]
            row.update(
                n_source=len(v),
                old_shared=int(prior.sum()),
                old_grid_status=ps,
                six_shared=int(six.sum()),
                six_grid_status=ss,
                shared=int(full.sum()),
                grid_status=fs,
            )
            for keys, prefix, values in [
                (OLD, "old_grid_", original),
                (ROUTES, "six_grid_", controls_grid),
                (routes, "grid_", scores),
            ]:
                row.update({prefix + name: values.get(name, "") for name in keys})
            append_query(
                queries,
                grid_xyz=points,
                grid_site_index=np.full(len(v), i),
                grid_split=np.repeat(split, len(v)),
                grid_old_mask=prior,
                grid_six_mask=six,
                grid_shared_mask=full,
            )
            if flags is not None:
                bits = flags[sl]
                append_query(queries, grid_flags=bits)
                for bit in (1, 2, 4, 8):
                    row[f"grid_flag{bit}"] = int(np.count_nonzero(bits & bit))
                    row[f"shared_flag{bit}"] = int(np.count_nonzero((bits & bit)[full]))
        require(pos == len(x), "Unassigned queries")
    return list(records.values())


def summary(rows):
    counts = {
        k: dict(Counter(r[k] for r in rows))
        for k in ("fft_status", "old_grid_status", "six_grid_status", "grid_status")
    }
    n = {
        k: sum(r[k] for r in rows)
        for k in ("n_source", "old_shared", "six_shared", "shared")
    }
    diagnostic = {}
    if "fft_flags" in rows[0]:
        for bit in (1, 2, 4, 8):
            diagnostic[str(bit)] = {
                "fft_attempts": sum(bool(r["fft_flags"] & bit) for r in rows),
                "fft_eligible": sum(
                    bool(r["fft_flags"] & bit) and r["fft_status"] == "ok" for r in rows
                ),
                "grid_points": sum(r[f"grid_flag{bit}"] for r in rows),
                "grid_shared_points": sum(r[f"shared_flag{bit}"] for r in rows),
            }
    return {
        "flags": diagnostic,
        "attempts": len(rows),
        "verified_cube_reads": len(rows) * 2,
        **counts,
        **n,
        "prior_to_six_loss": n["old_shared"] - n["six_shared"],
        "six_to_all_loss": n["six_shared"] - n["shared"],
        "prior_changed_sites": sum(r["six_shared"] != r["old_shared"] for r in rows),
        "candidate_changed_sites": sum(r["shared"] != r["six_shared"] for r in rows),
    }


def run(repo, data, fit, out, *, refit=None, scrollread=None, flagger=None):
    repo, data, fit, out = (Path(p).resolve() for p in (repo, data, fit, out))
    refit = Path(refit).resolve() if refit else repo / "refit"
    require(
        not out.is_relative_to(repo),
        "Keep the private output outside the published source tree",
    )
    require(
        all(
            not (out / k).exists()
            for k in ("queries.npz", "comparison.csv", "support.json")
        ),
        "Use a new work folder",
    )
    require(
        flagger is None or scrollread is not None,
        "Diagnostic flags require an active candidate",
    )
    ctx = setup(repo, data, fit, refit)
    sites = json.loads((repo / "sites.json").read_bytes())
    rows = []
    queries = {}
    stats = {}
    for split in SPLITS:
        part = score_split(repo, data, sites, split, ctx, scrollread, flagger, queries)
        rows.extend(part)
        stats[split] = summary(part)
        print(
            split,
            len(part),
            "verified",
            2 * len(part),
            "decoded grid hashes",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    data_arrays = {k: np.concatenate(v) for k, v in queries.items()}
    np.savez(out / "queries.npz", **data_arrays)
    ctx[0].save_csv(out / "comparison.csv", rows)
    receipt = {
        "routes": list(ROUTES) + (["scrollread"] if scrollread is not None else []),
        "splits": stats,
        "query_hashes": {
            k: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
            for k, a in data_arrays.items()
        },
    }
    (out / "support.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--refit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
