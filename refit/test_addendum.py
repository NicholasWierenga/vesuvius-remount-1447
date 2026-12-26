"""Small offline failures and direction checks, without CT or fitted data."""

import json

import direct_texture as tx
import external48 as e
import numpy as np
import pytest
import verify_refit as verify


def test_main_inputs_and_negative_control(tmp_path):
    report = verify.checks()
    test = json.loads(json.dumps(report))
    assert verify.compare(test, report) > 1000
    test["height_summary.json"]["splits"]["eval"]["fft"]["paired"]["median"] += 0.01
    with pytest.raises(ValueError):
        verify.compare(test, report)
    with pytest.raises(ValueError):
        verify.compare({"x": True}, {"x": 1})
    with pytest.raises(ValueError):
        verify.compare(float("nan"), 1.0)
    (tmp_path / "frozen.json").write_text("{}")
    with pytest.raises(ValueError):
        tx.verified_map(tmp_path)


def test_mask_identity_and_nesting(tmp_path):
    src = {"id": np.array([10, 11, 12]), "strict": np.array([True, True, False])}
    file = tmp_path / "m.npz"

    def save(ids, correct):
        np.savez(
            file,
            id=ids,
            strict=src["strict"],
            eligible_disjoint=np.array([True, False, True]),
            strict_disjoint=np.array([True, False, not correct]),
        )

    save(src["id"], True)
    assert tx.populations(src, file)["strict_disjoint"].sum() == 1
    save(src["id"][::-1], True)
    with pytest.raises(ValueError):
        tx.populations(src, file)
    save(src["id"], False)
    with pytest.raises(ValueError):
        tx.populations(src, file)


def test_external_units_and_signs():
    a = np.array([0.5, 0.4, 0.1, 0.2])
    b = np.array([0.6, 0.3, 0.1, 0.8])
    z = e.contrast(None, a, b, np.ones(4, bool))
    assert (z["wins"], z["ties"], z["losses"]) == (2, 1, 1)
    assert np.isclose(z["median_paired_advantage"], 0.05)
    assert "paired_median_ci" not in z
    assert z["strata"] == 1
