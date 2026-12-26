"""Native 255-valued interpolation can be a few ULP above the convex limit."""
import numpy as np
from .render_panel import _sample


def test_uint8_maximum_and_exterior():
    v = np.full((64,)*3,255,np.uint8)
    p = np.random.default_rng(123).uniform(.1,62.9,(33,41,3))
    p[0,0,0] = 63.01
    data, inside = _sample(v,np.zeros(3,int),p,(64,64,64))
    assert np.isnan(data[0,0]) and not inside[0,0]
    assert np.max(data[inside]) <= 255
    assert np.max(abs(data[inside]-255)) < 1e-12
