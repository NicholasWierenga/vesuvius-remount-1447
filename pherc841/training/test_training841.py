"""Synthetic tests for the training-only adapter. No assessment data required."""

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import run841
from reader.reader841 import check_pairs


def test_pair_associations_and_roles():
    pairs = np.arange(12, dtype="i8").reshape(2, 2, 3)
    api = SimpleNamespace(
        pool=lambda role: pairs,
        full=lambda frame, xyz: np.ones(len(xyz), bool),
        block_roles=lambda frame, xyz: np.full(len(xyz), "dev"),
    )
    got = check_pairs(api, "dev", pairs[::-1])
    np.testing.assert_array_equal(got, pairs[::-1])
    assert not np.shares_memory(got, pairs)
    switched = pairs.copy()
    switched[:, 1] = pairs[::-1, 1]
    with pytest.raises(PermissionError, match="absent"):
        check_pairs(api, "dev", switched, pool=pairs)
    with pytest.raises(PermissionError, match="Wrong role"):
        check_pairs(api, "train", pairs)
    with pytest.raises(PermissionError):
        check_pairs(api, "excluded", pairs)
    with pytest.raises(IndexError):
        check_pairs(api, "dev", np.full_like(pairs, -1))
    with pytest.raises(ValueError):
        check_pairs(api, "dev", pairs.astype(float))
    api.full = lambda f, x: np.full(len(x), f == "D", bool)
    with pytest.raises(IndexError, match="Incomplete F"):
        check_pairs(api, "dev", pairs)


def test_order_pin_and_read_fence(monkeypatch, tmp_path):
    plan = tmp_path / "PLAN.md"
    plan.write_bytes(b"fixture")
    pair = SimpleNamespace(
        __file__=tmp_path / "pair841.py", read=lambda: pytest.fail("CT requested")
    )
    sample = np.arange(12, dtype="i4").reshape(2, 2, 3)
    driver = SimpleNamespace(select=lambda role: sample)
    wanted = hashlib.sha256(sample.astype("<i8").tobytes()).hexdigest()
    monkeypatch.setattr(run841, "ORDER", {"train": (2, wanted)})
    with pytest.raises(ValueError, match="PLAN"):
        run841.check_order(driver, pair)
    monkeypatch.setattr(
        run841, "PLAN_SHA", hashlib.sha256(plan.read_bytes()).hexdigest()
    )
    assert run841.check_order(driver, pair)["train"]["sha256"] == wanted
    driver.select = lambda role: sample[::-1]
    with pytest.raises(ValueError, match="population differs"):
        run841.check_order(driver, pair)
    driver.select = lambda role: pair.read()
    with pytest.raises(RuntimeError, match="No CT"):
        run841.check_order(driver, pair)


def test_stage_paths_and_offline_acquisition(tmp_path, monkeypatch):
    training, assessment = tmp_path / "training", tmp_path / "assessment"
    (training / "reader").mkdir(parents=True)
    assessment.mkdir()
    monkeypatch.setattr(run841, "__file__", str(training / "run841.py"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for path in (
        training / "acquire841.py",
        assessment / "pair841.py",
        training / "reader" / "reader841.py",
    ):
        path.write_text("")
    calls, hooks = [], []
    driver = SimpleNamespace(
        __file__=training / "acquire841.py",
        acquire=lambda *a, **kw: calls.append((a, kw)),
    )
    helper = SimpleNamespace(__file__=assessment / "pair841.py")
    shim = SimpleNamespace(__file__=training / "reader" / "reader841.py")
    monkeypatch.setitem(sys.modules, "acquire841", driver)
    monkeypatch.setitem(sys.modules, "pair841", helper)
    monkeypatch.setitem(sys.modules, "reader", SimpleNamespace(reader841=shim))
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    monkeypatch.setattr(run841, "check_order", lambda *a: {})
    monkeypatch.setattr(
        sys, "argv", ["run841.py", "acquire", "dev", "0", "2", str(tmp_path / "out")]
    )
    run841.main()
    assert sys.path[:3] == list(map(str, (training, assessment, tmp_path)))
    assert hooks == [run841.deny_network]
    with pytest.raises(PermissionError):
        hooks[0]("socket.connect", None)
    assert calls == [((tmp_path / "out", "dev", 0, 2), {"workers": 1})]
