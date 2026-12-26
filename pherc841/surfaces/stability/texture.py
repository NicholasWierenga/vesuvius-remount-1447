"""Signed zero-shift texture agreement on one fixed pair of NVU patches.

The caller owns geometric, role and interpolation-tap support checks. A
nonfinite sample marks unavailable support. No tap can be inferred from the
interpolated value alone, even when that value is strictly positive.
"""

import numpy as np


_SHAPE = (9, 17, 17)
_FAILURES = ("out_of_volume", "all_zero", "nonpositive", "low_contrast", "low_band")


def _smooth(a):
    """One valid binomial pass over V and U. N is never smoothed."""
    rows = (a[:, :-2, :] + 2.0 * a[:, 1:-1, :] + a[:, 2:, :]) * 0.25
    return (rows[:, :, :-2] + 2.0 * rows[:, :, 1:-1] + rows[:, :, 2:]) * 0.25


def _band(a):
    first = _smooth(a)
    return first[:, 2:-2, 2:-2] - _smooth(_smooth(first))


def _center(a):
    centered = a.ravel() - a.mean()
    sd = float(np.sqrt(np.mean(centered * centered)))
    return centered, sd


def _inspect(patch):
    a = np.asarray(patch, dtype=np.float64)
    if a.shape != _SHAPE:
        raise ValueError("Expected a 9 by 17 by 17 patch in N,V,U order")
    if not np.isfinite(a).all():
        return "out_of_volume", None, None, None, None
    raw, sd = _center(a)
    band, band_sd = _center(_band(a))
    if not a.any():
        status = "all_zero"
    elif a.min() <= 0:
        status = "nonpositive"
    elif sd < 2:
        status = "low_contrast"
    elif band_sd <= 1e-8:
        status = "low_band"
    else:
        status = "ok"
    return status, sd, band_sd, raw, band


def _correlation(d, f, d_sd, f_sd):
    value = np.mean(d * f) / (d_sd * f_sd)
    return float(np.clip(value, -1.0, 1.0))


def measure(d_patch, f_patch):
    """Measure a D0/F2 pair, using unit D-grid increments in local N,V,U.

    Each input must have shape (9, 17, 17). The primary correlation r uses
    all 9 by 11 by 11 bandpass samples with one pooled mean per volume. It
    requires status 'ok'. The diagnostic raw score is still defined for
    'low_band' when both finite positive patches pass the raw SD gate.
    Standard deviations are population values. Missing scores are None.
    """
    ds, d_sd, d_band_sd, d_raw, d_band = _inspect(d_patch)
    fs, f_sd, f_band_sd, f_raw, f_band = _inspect(f_patch)
    status = next((failure for failure in _FAILURES if failure in (ds, fs)), "ok")
    result = dict(status=status, d_status=ds, f_status=fs,
                  d_sd=d_sd, f_sd=f_sd, d_band_sd=d_band_sd, f_band_sd=f_band_sd,
                  r=None, raw=None)
    if status in ("ok", "low_band"):
        result["raw"] = _correlation(d_raw, f_raw, d_sd, f_sd)
    if status == "ok":
        result["r"] = _correlation(d_band, f_band, d_band_sd, f_band_sd)
    return result

