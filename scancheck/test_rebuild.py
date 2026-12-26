"""Regression checks for repeat runs and the original study receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

import rebuild
from run_comparison import validate_inputs


def test_requests_keep_locations_and_multiplicity():
    def as_bytes(rows):
        return b"".join(
            json.dumps(dict(seq=i, volume=222, low=p)).encode() + b"\n"
            for i, p in enumerate(rows, 1)
        )
    x, y = [1, 2, 3], [4, 5, 6]
    a = rebuild.windows(as_bytes([x, x, y]))
    assert a == rebuild.windows(as_bytes([x, y, x]))
    assert a != rebuild.windows(as_bytes([x, y, y]))
    assert a != rebuild.windows(as_bytes([x, y]))
    assert a != rebuild.windows(as_bytes([x, y, [1, 2, 4]]))
    with pytest.raises(ValueError):
        rebuild.windows(b'{"seq":2,"some":1}\n')


def test_cube_order_and_cache_reuse():
    def signature(s):
        return rebuild.cubes(b"cube,decoded_sha256,requests,decodes\n" + s)
    x = signature(b"x,1,3,1\ny,2,2,1\n")
    assert x == signature(b"y,2,2,2\nx,1,3,2\n")
    assert x != signature(b"x,1,4,1\ny,2,2,1\n")
    assert x != signature(b"x,3,3,1\ny,2,2,1\n")
    with pytest.raises(ValueError):
        signature(b"x,1,1,2\n")
    with pytest.raises(ValueError):
        signature(b"x,1,1\n")


def test_parameter_comparison_is_exact(tmp_path):
    a = tmp_path / "test.npz"
    num = np.arange(6, dtype=np.float64)
    np.savez(a, matrix=num, shift=num + 1)
    base = rebuild.parameters(a)
    np.savez_compressed(a, shift=num + 1, matrix=num)
    assert base == rebuild.parameters(a)
    for alt in (num.astype("f4"), num.reshape(2, 3), np.nextafter(num, np.inf)):
        np.savez(a, matrix=alt, shift=num + 1)
        assert base != rebuild.parameters(a)


def test_original_pins_and_separation(tmp_path):
    raw = tmp_path / "anything.npz"
    np.savez(raw, a=[1, 2, 3])
    with pytest.raises(ValueError, match="Different second"):
        validate_inputs(raw, None, None)
    with pytest.raises(ValueError, match="SHA-256"):
        rebuild.audit(tmp_path, None)
    args = argparse.Namespace(rebuild_work=tmp_path, controls_only=True)
    with pytest.raises(SystemExit):
        rebuild.configure(args, argparse.ArgumentParser())


@pytest.mark.parametrize("mutation", ["finest", "move", "missing", "integer", "catalog"])
def test_settings_cannot_contradict_plan(mutation):
    plan = json.loads((Path(__file__).resolve().parents[1] /
                       "scrollread-fit" / "preflight.json").read_bytes())
    info = {
        "site": plan["site"], "source": plan["source"],
        "source_files": dict(plan["files"]), "options": dict(plan["options"]),
        "catalog": plan["catalogs"][plan["site"]],
        "driver_sha256": plan["files"]["fit.py"],
        "index_audit_sha256": plan["files"]["fetch.py"],
    }
    rebuild.check_settings(info, plan)
    if mutation == "finest":
        info["options"]["finest"] = 4
    elif mutation == "move":
        info["source_files"]["upstream/scrollread/move.py"] = "0" * 64
    elif mutation == "missing":
        del info["source_files"]["upstream/scrollread/move.py"]
    elif mutation == "integer":
        info["options"]["threads"] = True
    else:
        info["catalog"] = "7" * 64
    with pytest.raises(ValueError, match="Wrong producer setting"):
        rebuild.check_settings(info, plan)


def test_local_rebuild():
    folder = os.getenv("PHERC1447_REBUILD")
    seal = os.getenv("PHERC1447_REBUILD_SHA256")
    if not folder and not seal:
        pytest.skip("Optional complete fit receipt is not configured")
    assert folder and seal
    model, trace, windows, identity = rebuild.audit(Path(folder), seal)
    assert identity["lock_sha256"] == seal.lower()
    for f, key in ((model, "sha256"), (trace, "storage_sha256"), (windows, "boxes_sha256")):
        assert hashlib.sha256(f.read_bytes()).hexdigest() == identity[key]
    with pytest.raises(ValueError, match="lock digest"):
        rebuild.audit(Path(folder), "f" * 64)
