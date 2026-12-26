"""Offline controls. Run this file with pytest from the Remount repository root."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import audit_fairfit as audit
import check_fairfit as check
import fit_bend as fitter
import numpy as np
import pytest
import score_fairfit as scorer


def test_aggregate_and_all_fixed_draws():
    data = audit.audit()
    assert audit.compare(audit.EVIDENCE) == "all 26 fits"
    assert len(data["paired"]) == 96
    assert sum(bool(r["low"]) for r in data["paired"].values()) == 48


def test_changed_aggregate_rejected(tmp_path):
    directory = tmp_path / "broken"
    shutil.copytree(audit.EVIDENCE, directory)
    p = directory / "performance.csv"
    p.write_text(
        p.read_text(encoding="utf8").replace("0.24808723813898512", "0.2480"),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="Difference"):
        audit.compare(directory)


def test_duplicate_landmarks_and_nonfinite_values_rejected():
    pts = np.eye(3)
    with pytest.raises(ValueError, match="Duplicate"):
        fitter.Data("test", pts, np.ones((3, 3)), None)
    with pytest.raises(ValueError, match="Invalid XYZ"):
        fitter.Data("test", pts, pts * np.nan, None)
    with pytest.raises(ValueError, match="Invalid NCC"):
        fitter.Data("test", pts, pts, np.array([0.98, 0.1, 0.95]))


def test_wrong_revision_before_import(monkeypatch, tmp_path):
    monkeypatch.setattr(
        fitter.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="other-commit")
    )
    with pytest.raises(ValueError, match="Use scroll-relink"):
        fitter.check_checkout(tmp_path)


def test_modified_checkout_before_import(monkeypatch, tmp_path):
    output = iter([fitter.REVISION, " M scroll_relink/bend.py"])
    monkeypatch.setattr(
        fitter.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(output))
    )
    with pytest.raises(ValueError, match="unmodified"):
        fitter.check_checkout(tmp_path)


def test_content_pin_rejects_changes(tmp_path):
    p = tmp_path / "known.py"
    p.write_bytes(b"")
    pins = {"known.py": fitter.SOURCE["scroll_relink/__init__.py"]}
    fitter.verify(tmp_path, pins)
    p.write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="Unexpected input"):
        fitter.verify(tmp_path, pins)


def test_public_landmark_order_and_draws():
    # This import is the Remount package already installed or on the root Python path.
    from scrollphase import fit

    root = Path(fit.__file__).resolve().parents[1]
    fitter.verify(root, fitter.REMOUNT)
    generated = list(fitter.groups(root, None, fit))
    expected = audit.tables(audit.EVIDENCE)["fit_settings"]
    assert len(generated) == 25
    for group in generated:
        assert group.digest() == expected[(group.name,)]["input_sha256"]
        assert len(group.b) == (4429 if group.name == "dense4429" else 216)


def test_continuous_affine_reproduction():
    from scrollphase import fit

    rng = np.random.default_rng(1447)
    b = rng.uniform(1000.0, 6000.0, (48, 3))
    x = rng.uniform(1500.0, 5000.0, (7, 3))
    a = np.array([[-0.95, 0.01, 0.002], [-0.011, -0.96, -0.002], [0.001, 0.003, 1.06]])
    shift = [7800.0, 8100.0, -340.0]
    expected = x @ a + shift
    actual = scorer.continuous(fit, b, b @ a + shift, np.full(len(b), 0.9), x)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)


def test_direction_and_common_weights():
    # A synthetic upstream object consumes ZYX. The fixed-to-moving call must be backward.
    rng = np.random.default_rng(3)
    b = rng.uniform(1500.0, 4000.0, (16, 3))
    shift = np.array([-21.0, 9.0, 43.0])
    group = fitter.Data("draw00", b, b + shift, np.linspace(0.68, 0.97, len(b)))
    model = SimpleNamespace(backward=lambda v: v + shift[::-1])

    def fit_smooth(x, y, cc, legacy):
        np.testing.assert_array_equal(cc, np.full(len(x), 0.9))
        assert legacy is False
        return np.vstack([np.eye(3), shift]), lambda x: np.zeros_like(x)

    x = b[:3] * 0.8
    err, _, _ = scorer.evaluate(
        group,
        model,
        np.ones(len(b), bool),
        SimpleNamespace(fit_smooth=fit_smooth),
        x,
        x + shift,
        None,
        None,
    )
    assert max(err["bend"]) == 0 and max(err["uniform"]) == 0


def test_interval_is_paired_by_whole_height():
    bands = np.repeat(np.arange(24), np.arange(24) % 4 + 1)
    gain = np.sin(bands / 2.0) + np.arange(len(bands)) * 0.0001
    literal = scorer.interval(gain, bands)
    ordered = check.exact_interval(gain, bands)
    np.testing.assert_allclose(literal, ordered, rtol=0, atol=1e-12)


def test_positive_gain_and_tie_policy():
    scores = {
        "bend": np.array([0.25, 0.22, 0.4]),
        "uniform": np.array([0.15, 0.22 + 0.5e-8, 0.6]),
    }
    out = scorer.contrast(
        {}, "bend", "uniform", scores, np.arange(3), np.arange(3), False
    )
    assert (out["wins"], out["ties"], out["losses"], out["worst_site"]) == (1, 1, 1, 2)
    assert out["max_worsening"] == pytest.approx(0.2)
