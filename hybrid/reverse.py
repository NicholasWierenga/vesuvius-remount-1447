"""Checked C to A point inversion for the pinned PHerc. 1447 calibrations."""

import numpy as np

AXIS_RADIUS = 1.30
EXTRA = 12
# C rechecks within 10^-8 voxel of a face can change sign with last-bit
# arithmetic. A return address on this thin boundary is not accepted.
EDGE = 1e-8
TOL = 1e-4


class Refusal(ValueError):
    def __init__(self, code, index, detail):
        self.code, self.index, self.detail = code, int(index), detail
        super().__init__(f"{code} index={index} {detail}")


def checked(x, shape, frame, count=None):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or (count is not None and len(a) != count):
        raise ValueError(f"Transform changed the number or shape of {frame} points")
    good = np.isfinite(a).all(1) & (a >= 0).all(1) & (a <= np.asarray(shape)[::-1] - 1).all(1)
    if not good.all():
        raise Refusal(
            frame + "_BOUNDS",
            np.flatnonzero(~good)[0],
            f"Nonfinite or outside {frame}. Check source ID and native level-zero XYZ.",
        )
    return a


def _fail_if(mask, code, reason, rows=None):
    bad = np.flatnonzero(mask)
    if len(bad):
        i = bad[0]
        raise Refusal(code, i if rows is None else rows[i], reason)


def _sharp_back(sharp, c):
    # Field.inverse in scrollphase/model.py stops the whole batch together.
    # Use exactly the same update, limits and stop test for each row instead.
    field = getattr(sharp, "remount", None)
    if field is None:
        return sharp.new_to_old(c, corrected=True)
    p = (c - field.affine[3]) @ field.inv
    active = np.arange(len(c))
    for _ in range(10):
        err = c[active] - field.forward(p[active])
        update = np.max(abs(err), axis=1) >= 1.5e-5
        active = active[update]
        if not len(active):
            return p
        p[active] += err[update] @ field.inv
    _fail_if(
        np.max(abs(c[active] - field.forward(p[active])), axis=1) > TOL,
        "SHARP_INVERSE",
        "Inverse C to B did not converge. Keep the source point.",
        active,
    )
    return p


def inverse_chunk(model, c, b_shape):
    """Keep the public four-step estimate unless its forward check fails."""
    h = model._h
    b = checked(_sharp_back(model._sharp, c), b_shape, "B", len(c))
    a = checked(h.to_old(b, "point", None), model.old_shape, "A", len(c))
    active = np.arange(len(c))
    for step in range(EXTRA + 1):
        q = a[active]
        _fail_if(
            np.hypot(q[:, 0] - 4171.0, q[:, 1] - 4171.0) <= AXIS_RADIUS,
            "NEAR_AXIS",
            "Inverse near the detector axis can be ambiguous. Use known original A coordinates.",
            active,
        )
        try:
            b2, c2 = model.stages(q)
        except Refusal as exc:
            raise Refusal(exc.code, active[exc.index], exc.detail) from None
        last = np.asarray(model.new_shape[::-1]) - 1
        _fail_if(
            ((c2 <= EDGE) | (c2 >= last - EDGE)).any(1),
            "C_BOUNDS",
            "C re-projection too close to an array boundary to confirm support.",
            active,
        )
        err = b2 - b[active]
        retry = (np.max(abs(err), axis=1) > TOL) | (np.max(abs(c2 - c[active]), axis=1) > TOL)
        if not retry.any():
            return a
        active = active[retry]
        if step == EXTRA or not hasattr(h, "new_to_old"):
            raise Refusal(
                "INVERSE_CYCLE",
                active[0],
                "Inverse failed its B or C forward check. Keep the source point.",
            )
        # Continue the same HARMOS point iteration on failing rows only.
        a[active] -= err[retry] @ h.new_to_old[:3, :3].T
        try:
            checked(a[active], model.old_shape, "A", len(active))
        except Refusal as exc:
            raise Refusal(exc.code, active[exc.index], exc.detail) from None
