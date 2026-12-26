"""Check sign, gating, sampled support and threshold accounting on synthetic profiles."""

from collections import Counter
import csv
import json

import numpy as np
import pytest

from surface.scoring import DEPTHS, HERE, LAGS, aggregate, inputs, match, profile


def measured(t):
    return (
        85
        + 60 * np.exp(-(((t - 3) / 1.4) ** 2))
        + 27 * np.exp(-(((t + 3.75) / 2.2) ** 2))
    )


@pytest.mark.parametrize("offset", [-3, -1.28, -0.25, 0.0, 0.62, 2.5])
def test_lag_sign_and_refinement(offset):
    a = measured(DEPTHS)
    c = measured(DEPTHS[None, :] + LAGS[:, None] - offset)
    record, _ = match(a, c)
    assert record["status"] == "ok"
    assert abs(record["reference"] - offset) < 0.004


def test_decline_flat_ambiguous_and_boundary():
    a = measured(DEPTHS)
    c = measured(DEPTHS[None, :] + LAGS[:, None] - 4.25)
    assert match(a, c)[0]["status"] == "boundary"
    assert match(np.ones_like(a), c)[0]["status"] == "source_contrast"
    assert match(a, np.ones_like(c))[0]["status"] == "target_contrast"
    assert match(None, c)[0]["status"] == "missing"
    c = measured(DEPTHS[None, :] + LAGS[:, None])
    c[4] = a
    assert match(a, c)[0]["status"] == "ambiguous"


def test_contributing_zero_is_an_exclusion():
    b = np.full((64, 64, 64), 87, dtype=np.uint8)
    b[2, 3, 4] = 0
    q = np.array([[[4.5, 3.0, 2.0]]])
    assert profile(b, q) is None
    q[0, 0, 0] = 5
    np.testing.assert_array_equal(profile(b, q), [87.0])
    q[0, 0, 2] = 63.1
    with pytest.raises(ValueError):
        profile(b, q)


def test_panel_accounting():
    rows = inputs()
    assert [r["id"] for r in rows] == list(range(527))
    assert Counter(r["segment"] for r in rows) == {
        seg: data["chosen"]
        for seg, data in json.loads((HERE / "sites.json").read_bytes())[
            "counts"
        ].items()
    }
    centers = np.array([v["source"] for v in rows])
    cells = centers // 256
    assert len(np.unique(cells, axis=0)) == 527
    np.testing.assert_array_equal(cells.sum(axis=1) % 2, np.ones(527))
    assert np.min(centers % 256) >= 16 and np.max(centers % 256) <= 239
    with (HERE / "scores/profiles.csv").open(encoding="utf-8") as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 527
    for point, row in zip(rows, scores):
        assert point["id"] == int(row["id"]) and point["segment"] == row["segment"]
        for key in row:
            if key.endswith(("_error", "_r")) and row[key]:
                row[key] = float(row[key])
    recomputed = list(aggregate(scores))
    with (HERE / "scores/summary.csv").open(encoding="utf-8") as f:
        tables = list(csv.DictReader(f))
    assert len(recomputed) == len(tables) == 35
    for d, row in zip(recomputed, tables):
        for k, v in d.items():
            if isinstance(v, str):
                assert row[k] == v
            else:
                assert v == pytest.approx(float(row[k]), abs=1e-12)
